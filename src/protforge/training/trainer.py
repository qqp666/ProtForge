"""CUDA AMP training engine for GeoEpiNet and Deep Ensemble cross-protein optimization."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from protforge.eval.metrics import spearman_correlation
from protforge.nn.geoepinet import GeoEpiEnsemble, GeoEpiNet, GeoEpiNetConfig
from protforge.nn.losses import CompositeRankingLoss
from protforge.training.dataset import ProteinAssaySample


@dataclass
class TrainConfig:
    """Training hyperparameters for GeoEpiNet."""

    epochs: int = 28
    batch_size: int = 768
    lr: float = 1e-3
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    use_amp: bool = True
    seed: int = 42
    max_variants_per_assay_epoch: int = 1536


def _sample_to_device_tensors(
    sample: ProteinAssaySample,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    g_t = sample.graph.to_torch(device)
    return {
        **g_t,
        "plm_emb": torch.tensor(sample.plm_emb, dtype=torch.float32, device=device),
        "plm_llr": torch.tensor(sample.plm_llr, dtype=torch.float32, device=device),
        "wt_aa_idx": torch.tensor(sample.wt_aa_idx, dtype=torch.long, device=device),
        "vp": torch.tensor(sample.var_pos_idx, dtype=torch.long, device=device),
        "vw": torch.tensor(sample.var_wt_idx, dtype=torch.long, device=device),
        "vm": torch.tensor(sample.var_mut_idx, dtype=torch.long, device=device),
        "mk": torch.tensor(sample.var_mask, dtype=torch.bool, device=device),
        "pe": torch.tensor(sample.pair_edge_feat, dtype=torch.float32, device=device),
        "fitness": torch.tensor(sample.fitness, dtype=torch.float32, device=device),
    }


class GeoEpiTrainer:
    """Trains GeoEpiNet (and ensembles) across heterogeneous DMS assays."""

    def __init__(
        self,
        model_config: GeoEpiNetConfig,
        train_config: TrainConfig | None = None,
        *,
        device: str | torch.device = "auto",
    ) -> None:
        self.model_config = model_config
        self.train_config = train_config or TrainConfig()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.criterion = CompositeRankingLoss()

    def _evaluate_cached(
        self,
        model: GeoEpiNet,
        samples: Sequence[ProteinAssaySample],
        cached_tensors: Sequence[dict[str, torch.Tensor]],
    ) -> float:
        if not samples:
            return 0.0
        model.eval()
        rhos: list[float] = []
        with torch.no_grad():
            for s, dev_t in zip(samples, cached_tensors, strict=True):
                node_z, _ = model.forward_protein(dev_t, dev_t["plm_emb"], dev_t["wt_aa_idx"])
                preds: list[np.ndarray] = []
                bs = self.train_config.batch_size
                for start in range(0, s.n_variants, bs):
                    end = min(start + bs, s.n_variants)
                    mu, _, _, _ = model.score_variants(
                        node_z,
                        dev_t["plm_llr"],
                        dev_t["vp"][start:end],
                        dev_t["vw"][start:end],
                        dev_t["vm"][start:end],
                        dev_t["mk"][start:end],
                        dev_t["pe"][start:end],
                    )
                    preds.append(mu.cpu().numpy())
                y_pred = np.concatenate(preds)
                rhos.append(spearman_correlation(s.fitness, y_pred))
        return float(np.mean(rhos))

    def train_single(
        self,
        train_samples: Sequence[ProteinAssaySample],
        *,
        val_samples: Sequence[ProteinAssaySample] = (),
        seed: int | None = None,
    ) -> tuple[GeoEpiNet, list[dict[str, float]]]:
        """Train one GeoEpiNet model with AMP and assay-grouped ranking batches."""
        cfg = self.train_config
        run_seed = cfg.seed if seed is None else seed
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)
        rng = np.random.default_rng(run_seed)

        model = GeoEpiNet(self.model_config).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs)
        )
        use_amp = cfg.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Pre-upload static per-protein graph, PLM, and variant tensors to device ONCE
        cached_dev = [_sample_to_device_tensors(s, self.device) for s in train_samples]
        cached_val = (
            [_sample_to_device_tensors(s, self.device) for s in val_samples]
            if val_samples
            else []
        )

        best_val = -1e9
        best_state = copy.deepcopy(model.state_dict())
        history: list[dict[str, float]] = []

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            epoch_losses: list[float] = []

            # Build shuffled assay-chunk steps across all training proteins
            steps: list[tuple[int, np.ndarray]] = []
            for p_idx, s in enumerate(train_samples):
                perm = rng.permutation(s.n_variants)
                cap = min(len(perm), cfg.max_variants_per_assay_epoch)
                perm = perm[:cap]
                for start in range(0, cap, cfg.batch_size):
                    chunk = perm[start : start + cfg.batch_size]
                    if len(chunk) >= 4:
                        steps.append((p_idx, chunk))
            rng.shuffle(steps)  # type: ignore[arg-type]

            for p_idx, chunk in steps:
                dev_t = cached_dev[p_idx]
                idx_t = torch.as_tensor(chunk, dtype=torch.long, device=self.device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    node_z, _ = model.forward_protein(
                        dev_t, dev_t["plm_emb"], dev_t["wt_aa_idx"]
                    )
                    mu, log_var, _, _ = model.score_variants(
                        node_z,
                        dev_t["plm_llr"],
                        dev_t["vp"][idx_t],
                        dev_t["vw"][idx_t],
                        dev_t["vm"][idx_t],
                        dev_t["mk"][idx_t],
                        dev_t["pe"][idx_t],
                    )
                    loss, _ = self.criterion(mu.float(), log_var.float(), dev_t["fitness"][idx_t].float())

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                epoch_losses.append(float(loss.detach().item()))

            scheduler.step()
            val_rho = (
                self._evaluate_cached(model, val_samples, cached_val)
                if val_samples
                else 0.0
            )
            if val_samples and val_rho >= best_val:
                best_val = val_rho
                best_state = copy.deepcopy(model.state_dict())

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
                    "val_spearman": val_rho,
                }
            )

        if val_samples:
            model.load_state_dict(best_state)
        return model, history

    def train_ensemble(
        self,
        train_samples: Sequence[ProteinAssaySample],
        *,
        val_samples: Sequence[ProteinAssaySample] = (),
        n_members: int = 3,
    ) -> tuple[GeoEpiEnsemble, list[list[dict[str, float]]]]:
        """Train an E-member Deep Ensemble of GeoEpiNet models."""
        models: list[GeoEpiNet] = []
        histories: list[list[dict[str, float]]] = []
        base_seed = self.train_config.seed
        for m_idx in range(n_members):
            model, hist = self.train_single(
                train_samples,
                val_samples=val_samples,
                seed=base_seed + m_idx * 101,
            )
            models.append(model)
            histories.append(hist)
        return GeoEpiEnsemble(models, device=self.device), histories
