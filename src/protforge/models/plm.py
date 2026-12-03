"""Protein Language Model (ESM-2) zero-shot scoring and embedding extraction with disk caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from protforge.config import ESM2_MODELS, STANDARD_AAS, configure_local_hf_cache, default_cache_root
from protforge.io.sequence import blosum62_delta

AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(STANDARD_AAS)}


class PLMScorerProtocol(Protocol):
    """Interface shared by ESM-2 scorers and lightweight offline/mock scorers."""

    @property
    def model_id(self) -> str: ...

    def score_landscape(self, sequence: str) -> np.ndarray:
        """Return (L, 20) log-likelihood ratio matrix indexed by STANDARD_AAS."""
        ...

    def get_residue_embeddings(self, sequence: str) -> np.ndarray:
        """Return (L, D) per-residue wild-type contextual embeddings."""
        ...


class BLOSUMFallbackScorer:
    """Zero-download deterministic evolutionary scorer based on BLOSUM62 (ideal for CI/tests)."""

    def __init__(self, embedding_dim: int = 32) -> None:
        self._model_id = "blosum62-fallback"
        self._embedding_dim = embedding_dim

    @property
    def model_id(self) -> str:
        return self._model_id

    def score_landscape(self, sequence: str) -> np.ndarray:
        seq = sequence.strip().upper()
        llr = np.zeros((len(seq), len(STANDARD_AAS)), dtype=np.float32)
        for i, wt in enumerate(seq):
            for j, aa in enumerate(STANDARD_AAS):
                llr[i, j] = blosum62_delta(wt, aa)
        return llr

    def get_residue_embeddings(self, sequence: str) -> np.ndarray:
        seq = sequence.strip().upper()
        emb = np.zeros((len(seq), self._embedding_dim), dtype=np.float32)
        for i, aa in enumerate(seq):
            aa_idx = AA_TO_IDX[aa]
            emb[i, aa_idx % self._embedding_dim] = 1.0
            # Encode position smoothly
            emb[i, -2] = np.sin(i / max(len(seq), 1) * np.pi)
            emb[i, -1] = np.cos(i / max(len(seq), 1) * np.pi)
        return emb


class ESM2Scorer:
    """Zero-shot evolutionary mutation scorer & embedding extractor backed by Meta ESM-2."""

    def __init__(
        self,
        model_name: str = "esm2_150m",
        *,
        device: Literal["auto", "cuda", "cpu"] = "auto",
        use_fp16: bool = True,
        strategy: Literal["wt-marginal", "masked-marginal"] = "masked-marginal",
        batch_size: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        configure_local_hf_cache()
        self._model_id = ESM2_MODELS.get(model_name.lower(), model_name)
        self.device_pref = device
        self.use_fp16 = use_fp16
        self.strategy = strategy
        self._batch_size_arg = batch_size
        self.cache_dir = (cache_dir or default_cache_root()) / "plm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._tokenizer = None
        self._model = None
        self._device: str | None = None
        self._aa_token_ids: list[int] | None = None
        self._mem_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def resolved_device(self) -> str:
        if self._device is None:
            import torch

            if self.device_pref == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = self.device_pref
        return self._device

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        dev = self.resolved_device
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_id)
        dtype = torch.float16 if (dev == "cuda" and self.use_fp16) else torch.float32
        self._model = AutoModelForMaskedLM.from_pretrained(self._model_id, dtype=dtype)
        self._model.to(dev)
        self._model.eval()
        self._aa_token_ids = [
            int(self._tokenizer.convert_tokens_to_ids(aa)) for aa in STANDARD_AAS
        ]

    def _cache_key(self, sequence: str) -> str:
        payload = f"{self._model_id}|{self.strategy}|{sequence}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    def _compute_and_cache(self, sequence: str) -> tuple[np.ndarray, np.ndarray]:
        seq = sequence.strip().upper()
        key = self._cache_key(seq)
        if key in self._mem_cache:
            return self._mem_cache[key]

        cache_file = self.cache_dir / f"{key}.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            llr, emb = data["llr"], data["embeddings"]
            self._mem_cache[key] = (llr, emb)
            return llr, emb

        self._ensure_loaded()
        import torch
        import torch.nn.functional as F

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._aa_token_ids is not None

        dev = self.resolved_device
        bs_eff = self._batch_size_arg or (32 if dev == "cuda" else 16)
        encoded = self._tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        input_ids = encoded["input_ids"].to(dev)  # (1, L + 2)
        seq_len = len(seq)
        aa_ids_t = torch.tensor(self._aa_token_ids, device=dev, dtype=torch.long)

        use_amp = dev == "cuda" and self.use_fp16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            # Always run wild-type pass to get contextual embeddings (and WT-marginal logits)
            wt_out = self._model(input_ids=input_ids, output_hidden_states=True)
            # Last hidden state excluding <cls> and <eos>
            wt_emb = wt_out.hidden_states[-1][0, 1 : seq_len + 1, :].float().cpu().numpy()

            if self.strategy == "wt-marginal":
                logits = wt_out.logits[0, 1 : seq_len + 1, :].float()  # (L, V)
                log_probs = F.log_softmax(logits, dim=-1)[:, aa_ids_t]  # (L, 20)
                wt_indices = torch.tensor([AA_TO_IDX[aa] for aa in seq], device=dev)
                wt_lp = log_probs[torch.arange(seq_len, device=dev), wt_indices].unsqueeze(1)
                llr = (log_probs - wt_lp).cpu().numpy().astype(np.float32)
            else:
                # Masked-marginal scoring: mask each residue position i in mini-batches
                mask_id = int(self._tokenizer.mask_token_id)
                llr = np.zeros((seq_len, len(STANDARD_AAS)), dtype=np.float32)
                for start in range(0, seq_len, bs_eff):
                    end = min(start + bs_eff, seq_len)
                    bs = end - start
                    batch_ids = input_ids.repeat(bs, 1)
                    positions = torch.arange(start, end, device=dev)
                    batch_ids[torch.arange(bs, device=dev), positions + 1] = mask_id

                    out = self._model(input_ids=batch_ids)
                    pos_logits = out.logits[torch.arange(bs, device=dev), positions + 1, :].float()
                    log_probs = F.log_softmax(pos_logits, dim=-1)[:, aa_ids_t]  # (bs, 20)
                    wt_indices = torch.tensor(
                        [AA_TO_IDX[seq[p]] for p in range(start, end)], device=dev
                    )
                    wt_lp = log_probs[torch.arange(bs, device=dev), wt_indices].unsqueeze(1)
                    llr[start:end] = (log_probs - wt_lp).cpu().numpy().astype(np.float32)

        np.savez_compressed(cache_file, llr=llr, embeddings=wt_emb.astype(np.float32))
        self._mem_cache[key] = (llr, wt_emb.astype(np.float32))
        return llr, wt_emb.astype(np.float32)

    def score_landscape(self, sequence: str) -> np.ndarray:
        """Return (L, 20) zero-shot LLR matrix for all single-point mutations."""
        llr, _ = self._compute_and_cache(sequence)
        return llr

    def get_residue_embeddings(self, sequence: str) -> np.ndarray:
        """Return (L, D) contextual residue embeddings from the final Transformer layer."""
        _, emb = self._compute_and_cache(sequence)
        return emb
