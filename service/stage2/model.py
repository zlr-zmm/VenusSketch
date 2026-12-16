"""Stage 2 flow-matching local refiner loader and inference wrapper."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from ..config import Settings
from ..stage1.model import Stage1Output
from .refiner import FullContextProteinaRefiner
from .transformer import ProteinaTransformerAF3WithPARCond


def apply_generated_sse(
    stage1_sse: torch.Tensor, repair_mask: torch.Tensor, generated_sse: list[int] | None
) -> torch.Tensor:
    """Override SSE labels on the redesigned span when user constraints are provided."""
    if generated_sse is None:
        return stage1_sse
    override = torch.as_tensor(generated_sse, dtype=torch.long, device=stage1_sse.device)
    return stage1_sse.clone().masked_scatter(repair_mask, override)


def build_stage2_refiner(config_path: Path) -> FullContextProteinaRefiner:
    with config_path.open(encoding="utf-8") as handle:
        decoder_config = yaml.safe_load(handle)
    return FullContextProteinaRefiner(ProteinaTransformerAF3WithPARCond(**decoder_config))


class Stage2Model:
    """Refines the Stage 1 CA trace via full-context flow matching and maps back to world coordinates."""

    def __init__(self, settings: Settings, device: torch.device) -> None:
        self.settings = settings
        self.device = device
        self.model: FullContextProteinaRefiner | None = None
        self.noise_std: float = 20.0

    def load(self) -> None:
        if self.model is not None:
            return
        model = build_stage2_refiner(self.settings.stage2_config)
        checkpoint = torch.load(self.settings.stage2_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        self.model = model.to(self.device).eval()
        self.noise_std = float((checkpoint.get("training_contract") or {}).get("noise_std", 20.0))

    def refine(
        self,
        stage1: Stage1Output,
        *,
        seed: int = 42,
        generated_sse: list[int] | None = None,
    ) -> np.ndarray:
        self.load()
        with torch.inference_mode():
            sse = apply_generated_sse(stage1.sse, stage1.repair_mask, generated_sse)
            breaks = torch.zeros_like(stage1.repair_mask)
            torch.manual_seed(seed)
            refined_view = self.model.sample(
                stage1.coords_view,
                stage1.repair_mask,
                stage1.valid_mask,
                breaks,
                sse,
                t_start=self.settings.stage2_t_start,
                steps=self.settings.stage2_steps,
                noise_std=self.noise_std,
            )[0]
        return stage1.frame.to_world(refined_view.detach().cpu().numpy())
