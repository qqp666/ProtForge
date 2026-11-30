"""Configuration and model registry for ProtForge."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ESM2_MODELS: dict[str, str] = {
    "esm2_8m": "facebook/esm2_t6_8M_UR50D",
    "esm2_35m": "facebook/esm2_t12_35M_UR50D",
    "esm2_150m": "facebook/esm2_t30_150M_UR50D",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
}

STANDARD_AAS: str = "ACDEFGHIKLMNPQRSTVWY"
AA_SET: frozenset[str] = frozenset(STANDARD_AAS)


class ProtForgeConfig(BaseModel):
    """Global runtime configuration for ProtForge pipelines."""

    model_name: str = Field(
        default="esm2_35m",
        description="ESM-2 alias (esm2_8m, esm2_35m, esm2_150m, esm2_650m) or HuggingFace repo ID.",
    )
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto",
        description="Compute device for ESM-2 inference.",
    )
    use_fp16: bool = Field(
        default=True,
        description="Use float16 autocast when running on CUDA.",
    )
    scoring_strategy: Literal["wt-marginal", "masked-marginal"] = Field(
        default="masked-marginal",
        description="Zero-shot PLM log-likelihood scoring mode.",
    )
    cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "protforge",
        description="Local cache directory for AlphaFold structures and PLM outputs.",
    )
    plm_weight: float = Field(
        default=0.72,
        ge=0.0,
        le=1.0,
        description="Weight for rank-calibrated evolutionary PLM score in GeoPLM-Fusion.",
    )
    struct_weight: float = Field(
        default=0.28,
        ge=0.0,
        le=1.0,
        description="Weight for 3D structure-aware biophysical stability score in GeoPLM-Fusion.",
    )
    epistasis_weight: float = Field(
        default=0.35,
        ge=0.0,
        description="Scaling factor for 3D spatial epistasis coupling term on multi-point mutations.",
    )
    contact_cutoff: float = Field(
        default=8.0,
        gt=0.0,
        description="C-beta distance cutoff (Angstroms) for spatial contact graph.",
    )

    def resolve_model_id(self) -> str:
        """Resolve short alias to full HuggingFace model identifier."""
        return ESM2_MODELS.get(self.model_name.lower(), self.model_name)

    def ensure_cache_dir(self) -> Path:
        """Ensure cache directories exist and return base cache path."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "structures").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "plm").mkdir(parents=True, exist_ok=True)
        return self.cache_dir
