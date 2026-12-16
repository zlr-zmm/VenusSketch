"""Stage 1 curve-image lifting and secondary-structure prediction network."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dinov3 import FrozenDinoV3, LayerScale
from .geometry import bilinear_sample_2d, pixel_to_perspective_ray


@dataclass
class BackboneConfig:
    variant: str = "dinov3_small"
    pretrain_dir: Optional[str] = None
    img_size: int = 518
    patch_size: int = 16
    freeze: bool = True


@dataclass
class Stage1ModelConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    dim: int = 384
    curve_cnn_channels: int = 128
    curve_n_layers: int = 1
    cross_n_layers: int = 3
    num_heads: int = 16
    ffn_hidden: int = 1024
    dropout: float = 0.0
    drop_path: float = 0.1
    init_values: float = 1e-5
    cross_init_values: float = 1e-5
    sse_classes: int = 3
    coord_mlp_hidden: int = 256
    coordinate_scale_A: float = 10.0
    camera_feature_dim: int = 4
    pixel_delta_max: float = 20.0
    depth_log_delta_max: float = 0.1
    use_anchor_depth_init: bool = True


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


def sinusoid_pe_1d(length: int, dim: int, device, dtype=torch.float32, positions: Optional[Tensor] = None) -> Tensor:
    pos = (
        torch.arange(length, device=device, dtype=dtype).unsqueeze(-1)
        if positions is None
        else positions.to(device=device, dtype=dtype).clamp_min(0).unsqueeze(-1)
    )
    inv_freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
    pe = torch.zeros(*pos.shape[:-1], dim, device=device, dtype=dtype)
    pe[..., 0::2] = torch.sin(pos * inv_freq)
    pe[..., 1::2] = torch.cos(pos * inv_freq)
    return pe


def make_2d_sinusoid_pe(grid_h: int, grid_w: int, dim: int, device, dtype=torch.float32) -> Tensor:
    y = torch.arange(grid_h, device=device, dtype=dtype).unsqueeze(1)
    x = torch.arange(grid_w, device=device, dtype=dtype).unsqueeze(1)
    half = dim // 2
    inv_freq = torch.exp(torch.arange(0, half, 2, device=device, dtype=dtype) * (-math.log(10000.0) / half))
    y_pe = torch.zeros(grid_h, half, device=device, dtype=dtype)
    x_pe = torch.zeros(grid_w, half, device=device, dtype=dtype)
    y_pe[:, 0::2], y_pe[:, 1::2] = torch.sin(y * inv_freq), torch.cos(y * inv_freq)
    x_pe[:, 0::2], x_pe[:, 1::2] = torch.sin(x * inv_freq), torch.cos(x * inv_freq)
    return torch.cat([y_pe.unsqueeze(1).expand(grid_h, grid_w, half), x_pe.unsqueeze(0).expand(grid_h, grid_w, half)], dim=-1).reshape(grid_h * grid_w, dim)


def gather_patch_at_residues(z_tokens: Tensor, coords: Tensor, grid: int) -> Tensor:
    B, _, D = z_tokens.shape
    cx = coords[..., 0].floor().long().clamp(0, grid - 1)
    cy = coords[..., 1].floor().long().clamp(0, grid - 1)
    idx = (cy * grid + cx).long().unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(z_tokens, dim=1, index=idx)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        B, Lq, D = q.shape
        Lk = k.shape[1]
        qh = self.q_proj(q).reshape(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).reshape(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).reshape(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        attn_bias = None
        if key_padding_mask is not None:
            attn_bias = torch.zeros(B, 1, 1, Lk, device=q.device, dtype=q.dtype).masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_bias)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, Lq, D)))


class TransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden: int = 1024,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        init_values: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, proj_drop=dropout)
        self.ls1 = LayerScale(dim, init_values)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_hidden, dim), nn.Dropout(dropout),
        )
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        q = self.norm1(x)
        x = x + self.drop_path(self.ls1(self.attn(q, q, q, key_padding_mask=key_padding_mask)))
        return x + self.drop_path(self.ls2(self.ffn(self.norm2(x))))


class CrossAttentionLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden: int = 1024,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        init_values: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, proj_drop=dropout)
        self.ls1 = LayerScale(dim, init_values)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_hidden, dim), nn.Dropout(dropout),
        )
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, q: Tensor, kv: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        a = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), key_padding_mask=key_padding_mask)
        x = q + self.drop_path(self.ls1(a))
        return x + self.drop_path(self.ls2(self.ffn(self.norm_ffn(x))))


class CurveEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        cnn_channels: int = 128,
        input_dim: int = 5,
        num_heads: int = 16,
        ffn_hidden: int = 1024,
        n_layers: int = 1,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        init_values: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, cnn_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(cnn_channels, dim)
        self.layers = nn.ModuleList([
            TransformerLayer(dim, num_heads, ffn_hidden, dropout, drop_path, init_values)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        sequence_features: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        sequence_positions: Optional[Tensor] = None,
    ) -> Tensor:
        _, L, _ = sequence_features.shape
        x = self.proj(self.cnn(sequence_features.transpose(1, 2)).transpose(1, 2))
        pe = sinusoid_pe_1d(L, self.dim, device=x.device, dtype=x.dtype, positions=sequence_positions)
        if sequence_positions is None:
            pe = pe.unsqueeze(0)
        x = x + pe
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return self.norm(x)


class ImageEncoder(nn.Module):
    def __init__(self, cfg: Stage1ModelConfig) -> None:
        super().__init__()
        bb = cfg.backbone
        self.dino = FrozenDinoV3(
            variant=bb.variant,
            pretrain_dir=bb.pretrain_dir,
            img_size=bb.img_size,
            patch_size=bb.patch_size,
        )
        self.grid = bb.img_size // bb.patch_size
        self.feat_dim = self.dino.embed_dim
        self.dim = cfg.dim
        self.image_linear = nn.Linear(self.feat_dim, self.dim)
        pe_flat = make_2d_sinusoid_pe(self.grid, self.grid, self.dim, device="cpu")
        self.register_buffer(
            "pe_2d_map",
            pe_flat.reshape(1, self.grid, self.grid, self.dim).permute(0, 3, 1, 2).contiguous(),
            persistent=False,
        )
        self.sketch_patch_token = nn.Parameter(torch.zeros(self.dim))
        nn.init.trunc_normal_(self.sketch_patch_token, std=0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        return self

    def _patch_type_tokens(self, residue_grid: Tensor, sketch_mask: Tensor) -> Tensor:
        B = residue_grid.shape[0]
        H = W = self.grid
        ix = residue_grid[..., 0].floor().long().clamp(0, W - 1)
        iy = residue_grid[..., 1].floor().long().clamp(0, H - 1)
        counts = torch.zeros(B, H * W, device=residue_grid.device, dtype=torch.float32)
        counts.scatter_add_(1, iy * W + ix, sketch_mask.bool().float())
        return (counts > 0).to(torch.float32).unsqueeze(-1) * self.sketch_patch_token

    def encode(self, image: Tensor, residue_grid: Tensor, sketch_mask: Tensor):
        feat, grid = self.dino(image)
        x = self.image_linear(feat.flatten(2).transpose(1, 2))
        return x + self._patch_type_tokens(residue_grid, sketch_mask), grid

    def sample_pe_2d(self, coords: Tensor) -> Tensor:
        pe_map = self.pe_2d_map.to(coords.device, coords.dtype).expand(coords.shape[0], -1, -1, -1)
        return bilinear_sample_2d(pe_map, coords)


class Heads(nn.Module):
    def __init__(self, dim: int, sse_classes: int, coordinate_hidden: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.sse_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, sse_classes),
        )
        self.xy_head = nn.Sequential(
            nn.Linear(dim, coordinate_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(coordinate_hidden, coordinate_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(coordinate_hidden, 2),
        )
        self.depth_head = nn.Sequential(
            nn.Linear(dim, coordinate_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(coordinate_hidden, coordinate_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(coordinate_hidden, 1),
        )
        for head in (self.xy_head, self.depth_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)


class CurveRepairModel(nn.Module):
    """Lifts a perspective 2D sketch + PyMOL context image to 3D CA coordinates and SSE logits."""

    def __init__(self, cfg: Stage1ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.curve_encoder = CurveEncoder(
            dim=cfg.dim,
            cnn_channels=cfg.curve_cnn_channels,
            input_dim=5,
            num_heads=cfg.num_heads,
            ffn_hidden=cfg.ffn_hidden,
            n_layers=cfg.curve_n_layers,
            dropout=cfg.dropout,
            drop_path=cfg.drop_path,
            init_values=cfg.init_values,
        )
        self.image_encoder = ImageEncoder(cfg)
        self.residue_type_embedding = nn.Embedding(2, cfg.dim)
        self.camera_feature_mlp = nn.Sequential(
            nn.Linear(cfg.camera_feature_dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim),
        )
        self.joint_feature_proj = nn.Linear(2 * cfg.dim, cfg.dim)
        self.cross_layers = nn.ModuleList([
            CrossAttentionLayer(
                cfg.dim, cfg.num_heads, cfg.ffn_hidden, cfg.dropout, cfg.drop_path, cfg.cross_init_values,
            )
            for _ in range(cfg.cross_n_layers)
        ])
        self.norm_fused = nn.LayerNorm(cfg.dim)
        self.heads = Heads(cfg.dim, cfg.sse_classes, cfg.coord_mlp_hidden, cfg.dropout)

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        images = batch["images"]
        residue_grid = batch["residue_grid"]
        curve_input_norm = batch["curve_input_norm"]
        prior_xy_rel_norm = batch["prior_xy_rel_norm"]
        depth_prior_rel_norm = batch["depth_prior_rel_norm"]
        ray_input = batch["ray_input"]
        camera_depth_prior_A = batch["camera_depth_prior_A"]
        coords2d_input_px = batch["coords2d_input_px"]
        focal_length_px = batch["focal_length_px"]
        image_width = batch["image_width"]
        image_height = batch["image_height"]
        camera_calibration = batch["camera_calibration"]
        repair_mask = batch["repair_mask"]
        valid_mask = batch["valid_mask"]
        xyz_input_view_norm = batch["xyz_input_view_norm"]
        seq_idx = batch["seq_idx"]

        valid_f = valid_mask.unsqueeze(-1).to(curve_input_norm.dtype)
        h_structure = self.curve_encoder(
            curve_input_norm * valid_f, key_padding_mask=~valid_mask, sequence_positions=seq_idx,
        )
        h_structure = (
            h_structure
            + self.residue_type_embedding(repair_mask.long())
            + self.camera_feature_mlp(camera_calibration).unsqueeze(1)
        ) * valid_f

        z_tokens, _ = self.image_encoder.encode(images, residue_grid, repair_mask)
        h_image = (
            gather_patch_at_residues(z_tokens, residue_grid, self.image_encoder.grid)
            + self.image_encoder.sample_pe_2d(residue_grid)
        ) * valid_f

        h_joint = self.joint_feature_proj(torch.cat([h_image, h_structure], dim=-1)) * valid_f
        sse_logits = self.heads.sse_head(h_structure)

        h_fused = h_structure
        for layer in self.cross_layers:
            h_fused = layer(h_fused, h_joint, key_padding_mask=~valid_mask) * valid_f
        h_fused = self.norm_fused(h_fused) * valid_f

        xy_residual = self.heads.xy_head(h_fused)
        depth_residual = self.heads.depth_head(h_fused)
        base_depth_norm = (
            depth_prior_rel_norm.unsqueeze(-1)
            if self.cfg.use_anchor_depth_init
            else torch.zeros_like(depth_residual)
        )

        depth_prior_A = camera_depth_prior_A.unsqueeze(-1)
        scale_A = batch["coordinate_scale_A"].float().view(-1, 1, 1).clamp_min(1e-6)
        corrected_pixel = coords2d_input_px + xy_residual.clamp(-self.cfg.pixel_delta_max, self.cfg.pixel_delta_max)
        ray_pred = pixel_to_perspective_ray(
            corrected_pixel,
            focal_length_px.to(corrected_pixel.dtype).view(-1, 1),
            image_width.to(corrected_pixel.dtype).view(-1, 1),
            image_height.to(corrected_pixel.dtype).view(-1, 1),
        )
        camera_depth_pred_A = depth_prior_A * torch.exp(torch.tanh(depth_residual) * self.cfg.depth_log_delta_max)
        xy_norm = prior_xy_rel_norm + (ray_pred * camera_depth_pred_A - ray_input * depth_prior_A) / scale_A
        z_norm = base_depth_norm + (depth_prior_A - camera_depth_pred_A) / scale_A
        xyz_pred_view_norm = torch.where(
            repair_mask.unsqueeze(-1), torch.cat([xy_norm, z_norm], dim=-1), xyz_input_view_norm,
        )
        return {
            "xyz_pred_view_norm": xyz_pred_view_norm,
            "sse_logits": sse_logits,
            "corrected_pixel": corrected_pixel,
            "ray_pred": ray_pred,
            "camera_depth_pred_A": camera_depth_pred_A.squeeze(-1),
        }
