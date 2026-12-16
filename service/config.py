"""Runtime configuration for VenusSketch."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


_SERVICE_ROOT = Path(__file__).resolve().parent
_PROJECT_ROOT = _SERVICE_ROOT.parent


@dataclass(frozen=True)
class Settings:
    workspace: Path = _PROJECT_ROOT
    jobs_root: Path = _PROJECT_ROOT / "runtime_jobs"
    device: str = "cuda:0"
    max_residues: int = 256

    # Stage 1: 2D sketch lifting & SSE prediction (code bundled in service/stage1)
    stage1_checkpoint: Path = _PROJECT_ROOT / "checkpoints" / "stage1" / "best.pt"
    stage1_image_size: int = 518

    # Stage 2: local flow-matching refinement (code bundled in service/stage2)
    stage2_checkpoint: Path = _PROJECT_ROOT / "checkpoints" / "stage2" / "latest.pt"
    stage2_config: Path = _SERVICE_ROOT / "stage2" / "config.yaml"
    stage2_steps: int = 50
    stage2_t_start: float = 0.85

    # Refold: CA-ProteinMPNN + ESMFold self-consistency
    performance_eval_root: Path = _PROJECT_ROOT / "external" / "Performance_eval"
    proteinmpnn_root: Path = _PROJECT_ROOT / "external" / "ProteinMPNN"
    esmfold_model: str = "facebook/esmfold_v1"
    refold_timeout: int = 3600

    def __post_init__(self) -> None:
        if not 3 <= self.max_residues <= 9999:
            raise ValueError("VENUS_MAX_RESIDUES must fit a PDB residue number and allow at least three residues")
        if self.stage1_image_size <= 0:
            raise ValueError("VENUS_STAGE1_IMAGE_SIZE must be positive")
        if self.stage2_steps < 1 or not 0 <= self.stage2_t_start < 1:
            raise ValueError("VENUS_STAGE2_STEPS must be positive and VENUS_STAGE2_T_START must be in [0, 1)")
        if self.refold_timeout < 1:
            raise ValueError("VENUS_REFOLD_TIMEOUT must be positive")

    @classmethod
    def from_environment(cls) -> "Settings":
        defaults = cls()

        def path(name: str, default: Path) -> Path:
            return Path(os.environ.get(name, str(default))).expanduser().resolve()

        return cls(
            workspace=path("VENUS_WORKSPACE", defaults.workspace),
            jobs_root=path("VENUS_JOBS_ROOT", defaults.jobs_root),
            device=os.environ.get("VENUS_DEVICE", defaults.device),
            max_residues=int(os.environ.get("VENUS_MAX_RESIDUES", defaults.max_residues)),
            stage1_checkpoint=path("VENUS_STAGE1_CHECKPOINT", defaults.stage1_checkpoint),
            stage1_image_size=int(os.environ.get("VENUS_STAGE1_IMAGE_SIZE", defaults.stage1_image_size)),
            stage2_checkpoint=path("VENUS_STAGE2_CHECKPOINT", defaults.stage2_checkpoint),
            stage2_config=path("VENUS_STAGE2_CONFIG", defaults.stage2_config),
            stage2_steps=int(os.environ.get("VENUS_STAGE2_STEPS", defaults.stage2_steps)),
            stage2_t_start=float(os.environ.get("VENUS_STAGE2_T_START", defaults.stage2_t_start)),
            performance_eval_root=path("VENUS_PERFORMANCE_EVAL_ROOT", defaults.performance_eval_root),
            proteinmpnn_root=path("VENUS_PROTEINMPNN_ROOT", defaults.proteinmpnn_root),
            esmfold_model=os.environ.get("VENUS_ESMFOLD_MODEL", defaults.esmfold_model),
            refold_timeout=int(os.environ.get("VENUS_REFOLD_TIMEOUT", defaults.refold_timeout)),
        )
