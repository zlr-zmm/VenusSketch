"""Full-context local refinement wrapper around the Stage 2 decoder."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LocalRefinementOutput:
    velocity: torch.Tensor
    clean_coords: torch.Tensor
    decoder_output: dict[str, torch.Tensor]


class FullContextProteinaRefiner(nn.Module):
    """Mask-aware flow-matching refiner conditioning on fixed scaffold coordinates."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    @staticmethod
    def _time_field(t: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        t_field = t[:, None].expand(-1, coords.shape[1]) if t.ndim == 1 else t
        return t_field.to(device=coords.device, dtype=coords.dtype)

    @staticmethod
    def flow_state(
        native_coords: torch.Tensor,
        redesign_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        t: torch.Tensor,
        noise_std: float,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build an iid-Gaussian flow state centered on the fixed-context centroid."""
        t_field = FullContextProteinaRefiner._time_field(t, native_coords)
        valid = valid_mask.bool()
        redesign = redesign_mask.bool() & valid
        context = valid & ~redesign
        if noise is None:
            noise = torch.randn_like(native_coords)
        weight = context.unsqueeze(-1).to(native_coords)
        content_center = (native_coords * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1.0)
        x0 = torch.where(context.unsqueeze(-1), native_coords, content_center + noise_std * noise)
        x_t = (1.0 - t_field[..., None]) * x0 + t_field[..., None] * native_coords
        return torch.where(context.unsqueeze(-1), native_coords, x_t), x0

    def forward(
        self,
        x_t: torch.Tensor,
        context_coords: torch.Tensor,
        redesign_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        chain_breaks: torch.Tensor,
        t: torch.Tensor,
        sse: torch.Tensor,
        x_sc: torch.Tensor | None = None,
    ) -> LocalRefinementOutput:
        t_field = self._time_field(t, x_t)
        valid = valid_mask.bool()
        redesign = redesign_mask.bool() & valid
        context = valid & ~redesign
        x_motif = context_coords * context.unsqueeze(-1)
        fixed_pair = context[:, :, None] & context[:, None, :]
        length = x_t.shape[1]
        int_pos = torch.linspace(0.0, 1.0, length, device=x_t.device, dtype=x_t.dtype).expand(x_t.shape[0], -1)
        batch = {
            "x_t": torch.where(context.unsqueeze(-1), context_coords, x_t),
            "t": t_field,
            "mask": valid,
            "x_motif": x_motif,
            "motif_mask": context,
            "fixed_structure_mask": fixed_pair,
            "chain_breaks_per_residue": chain_breaks,
            "int_pos_idx": int_pos,
            "cur_scale": torch.zeros(1, device=x_t.device, dtype=torch.long),
            "sse": sse.long(),
        }
        if x_sc is not None:
            batch["x_sc"] = torch.where(context.unsqueeze(-1), context_coords, x_sc)
        decoder_output = self.decoder(batch)
        velocity = decoder_output["coors_pred"] * redesign.unsqueeze(-1)
        clean = x_t + (1.0 - t_field[..., None]) * velocity
        clean = torch.where(context.unsqueeze(-1), context_coords, clean) * valid.unsqueeze(-1)
        return LocalRefinementOutput(velocity=velocity, clean_coords=clean, decoder_output=decoder_output)

    @staticmethod
    def loss(
        output: LocalRefinementOutput,
        native_coords: torch.Tensor,
        x0: torch.Tensor,
        redesign_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        chain_breaks: torch.Tensor,
        bond_weight: float = 10.0,
        ideal_ca_distance: float = 3.8,
    ) -> dict[str, torch.Tensor]:
        """Redesign flow loss plus C-alpha bond closure at context boundaries."""
        valid = valid_mask.bool()
        redesign = redesign_mask.bool() & valid
        target_velocity = (native_coords - x0) * redesign.unsqueeze(-1)
        flow = ((output.velocity - target_velocity).square().mean(-1) * redesign).sum() / redesign.sum().clamp_min(1)
        adjacent = valid[:, :-1] & valid[:, 1:] & ~chain_breaks[:, 1:].bool()
        adjacent &= redesign[:, :-1] | redesign[:, 1:]
        distances = torch.linalg.vector_norm(output.clean_coords[:, 1:] - output.clean_coords[:, :-1], dim=-1)
        bond = ((distances - ideal_ca_distance).square() * adjacent).sum() / adjacent.sum().clamp_min(1)
        total = flow + bond_weight * bond
        return {"total": total, "flow": flow, "ca_bond": bond}

    @torch.no_grad()
    def sample(
        self,
        stage1_coords: torch.Tensor,
        redesign_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        chain_breaks: torch.Tensor,
        sse: torch.Tensor,
        t_start: float = 0.85,
        steps: int = 50,
        noise_std: float = 10.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate the redesign flow ODE from t_start to 1."""
        # A broadcastable mask can silently select the entire chain or reuse
        # another sample's edit region. Require an explicit mask per trace.
        for mask in (redesign_mask, valid_mask):
            if mask is None or mask.shape != stage1_coords.shape[:2]:
                raise ValueError("Sampling masks must match the batch and residue dimensions")
        valid = valid_mask.bool()
        redesign = redesign_mask.bool() & valid
        context = valid & ~redesign
        if not (redesign.any(dim=1) & context.any(dim=1)).all():
            raise ValueError("Local sampling requires edited and fixed residues in every trace")
        t0 = torch.full(
            stage1_coords.shape[:2], t_start,
            device=stage1_coords.device, dtype=stage1_coords.dtype,
        )
        t0 = torch.where(context, torch.ones_like(t0), t0)

        weight = context.unsqueeze(-1).to(stage1_coords)
        center = (stage1_coords * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1.0)
        reference = center + noise_std * torch.randn(
            stage1_coords.shape,
            device=stage1_coords.device,
            dtype=stage1_coords.dtype,
            generator=generator,
        )
        x = t0[..., None] * stage1_coords + (1.0 - t0[..., None]) * reference
        x = torch.where(context.unsqueeze(-1), stage1_coords, x) * valid.unsqueeze(-1)
        x_sc = None
        dt = (1.0 - t0) / steps
        for step in range(steps):
            t = t0 + step * dt
            output = self(
                x,
                stage1_coords,
                redesign_mask,
                valid_mask,
                chain_breaks,
                t,
                sse,
                x_sc=x_sc,
            )
            x = x + dt[..., None] * output.velocity
            x = torch.where(context.unsqueeze(-1), stage1_coords, x) * valid.unsqueeze(-1)
            x_sc = output.clean_coords
        return x
