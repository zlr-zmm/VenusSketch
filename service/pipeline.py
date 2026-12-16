"""Two-stage inference pipeline orchestrating Stage 1 and Stage 2."""
from __future__ import annotations

import gc

import numpy as np
import torch

from .config import Settings
from .pdb import TraceLayout
from .schemas import CreateJobRequest
from .stage1 import Stage1Model, Stage1Output
from .stage2 import Stage2Model


def resolve_device(value: str) -> torch.device:
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; set VENUS_DEVICE=cpu for CPU execution")
    return torch.device(value)


class TwoStagePipeline:
    """Single-GPU two-stage inference pipeline (Stage 1 lifting -> Stage 2 refinement)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = resolve_device(settings.device)
        self.stage1 = Stage1Model(settings, self.device)
        self.stage2 = Stage2Model(settings, self.device)

    def run_stage1(self, request: CreateJobRequest, layout: TraceLayout) -> Stage1Output:
        return self.stage1.predict(request, layout)

    def run_stage2(
        self,
        stage1_out: Stage1Output,
        *,
        seed: int = 42,
        generated_sse: list[int] | None = None,
    ) -> np.ndarray:
        return self.stage2.refine(stage1_out, seed=seed, generated_sse=generated_sse)

    def release(self) -> None:
        """Unload Stage 1 and Stage 2 weights to free GPU VRAM before refolding."""
        self.stage1.model = None
        self.stage2.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
