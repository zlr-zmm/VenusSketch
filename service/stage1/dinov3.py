"""Frozen DINOv3 ViT backbone for Stage 1 visual patch feature extraction."""
from __future__ import annotations

import math
import os
from functools import partial
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


_DINOV3_CONFIGS = {
    "dinov3_small": {"embed_dim": 384, "depth": 12, "num_heads": 6, "ffn_ratio": 4.0, "n_storage_tokens": 4, "layerscale_init": 1e-5},
    "dinov3_base":  {"embed_dim": 768, "depth": 12, "num_heads": 12, "ffn_ratio": 4.0, "n_storage_tokens": 4, "layerscale_init": 1e-5},
    "dinov3_large": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "ffn_ratio": 4.0, "n_storage_tokens": 4, "layerscale_init": 1e-5},
}


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, bias: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 518, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 384) -> None:
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.unflatten(-1, (2, x.shape[-1] // 2)).unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


class RopePositionEmbedding(nn.Module):
    """2D RoPE matching DINOv3 checkpoint key `rope_embed.periods`."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        base: float = 100.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.head_dim = embed_dim // num_heads
        self.n_freqs = self.head_dim // 4
        max_period = base * (2 * self.n_freqs - 1)
        self.periods = nn.Parameter(torch.linspace(base, max_period, self.n_freqs, dtype=dtype))

    @staticmethod
    def _normalize_separate(coords: Tensor) -> Tensor:
        mins = coords.amin(dim=0, keepdim=True)
        maxs = coords.amax(dim=0, keepdim=True)
        scale = (maxs - mins).clamp(min=1e-6) / 2.0
        return (coords - (mins + maxs) / 2.0) / scale

    def forward(self, H: int, W: int) -> Tensor:
        device, dtype = self.periods.device, self.periods.dtype
        ys = torch.arange(H, device=device, dtype=dtype)
        xs = torch.arange(W, device=device, dtype=dtype)
        coords = self._normalize_separate(torch.cartesian_prod(ys, xs)[:, [1, 0]])
        periods = self.periods.abs().clamp_min(1e-6)
        angles = 2.0 * math.pi * coords.unsqueeze(-1) / periods
        cos_half = torch.cat([angles.cos()[:, 0], angles.cos()[:, 1]], dim=-1)
        sin_half = torch.cat([angles.sin()[:, 0], angles.sin()[:, 1]], dim=-1)
        cos_full = torch.cat([cos_half, cos_half], dim=-1)
        sin_full = torch.cat([sin_half, sin_half], dim=-1)
        return torch.stack([cos_full, sin_full], dim=0)


class QKVLinear(nn.Module):
    """Linear with bias_mask buffer matching DINOv3 checkpoint keys."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.register_buffer("bias_mask", torch.ones(out_features), persistent=True)

    def forward(self, x: Tensor) -> Tensor:
        if self.bias is None:
            return F.linear(x, self.weight)
        return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))


class DinoAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, patch_offset: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = QKVLinear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj_drop = nn.Dropout(0.0)
        self.patch_offset = patch_offset

    def forward(self, x: Tensor, rope_sincos: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        off = self.patch_offset
        cos = rope_sincos[0].to(q.dtype)
        sin = rope_sincos[1].to(q.dtype)
        q_p, k_p = q[:, :, off:], k[:, :, off:]
        q = torch.cat([q[:, :, :off], (q_p * cos) + (_rotate_half(q_p) * sin)], dim=2)
        k = torch.cat([k[:, :, :off], (k_p * cos) + (_rotate_half(k_p) * sin)], dim=2)
        attn = (torch.einsum("bhnd,bhmd->bhnm", q, k) * self.scale).softmax(dim=-1)
        out = torch.einsum("bhnm,bhmd->bhnd", self.attn_drop(attn), v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float,
        init_values: float,
        patch_offset: int,
    ) -> None:
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.attn = DinoAttention(dim, num_heads=num_heads, patch_offset=patch_offset)
        self.ls1 = LayerScale(dim, init_values=init_values)
        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * ffn_ratio), bias=True)
        self.ls2 = LayerScale(dim, init_values=init_values)

    def forward(self, x: Tensor, rope_sincos: Tensor) -> Tensor:
        x = x + self.drop_path(self.ls1(self.attn(self.norm1(x), rope_sincos)))
        x = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 518,
        patch_size: int = 16,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        ffn_ratio: float = 4.0,
        layerscale_init: float = 1e-5,
        n_storage_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.n_storage_tokens = n_storage_tokens
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, n_storage_tokens, embed_dim))
        self.rope_embed = RopePositionEmbedding(embed_dim=embed_dim, num_heads=num_heads)
        self.blocks = nn.ModuleList([
            SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio,
                init_values=layerscale_init,
                patch_offset=1 + n_storage_tokens,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

    def forward(self, x: Tensor) -> Dict[str, Tensor | Tuple[int, int]]:
        patches = self.patch_embed(x)
        B, H, W, _ = patches.shape
        tokens = torch.cat(
            [
                (self.cls_token + 0 * self.mask_token).expand(B, -1, -1),
                self.storage_tokens.expand(B, -1, -1),
                patches.flatten(1, 2),
            ],
            dim=1,
        )
        rope_sincos = self.rope_embed(H=H, W=W)
        for blk in self.blocks:
            tokens = blk(tokens, rope_sincos)
        patch_tokens = self.norm(tokens)[:, 1 + self.n_storage_tokens :]
        return {
            "last_feat": patch_tokens.reshape(B, H, W, -1).permute(0, 3, 1, 2),
            "grid": (H, W),
        }


def _find_dinov3_checkpoint(pretrain_dir: str, variant: str) -> str:
    tag = {"dinov3_small": "vits16", "dinov3_base": "vitb16", "dinov3_large": "vitl16"}[variant]
    candidates = [
        os.path.join(pretrain_dir, name)
        for name in os.listdir(pretrain_dir)
        if tag in name.split("?", 1)[0] and name.split("?", 1)[0].endswith(".pth")
    ]
    candidates.sort(key=os.path.getsize, reverse=True)
    return candidates[0]


class FrozenDinoV3(nn.Module):
    """Frozen DINOv3 last-layer patch feature extractor."""

    def __init__(
        self,
        variant: str = "dinov3_small",
        pretrain_dir: Optional[str] = None,
        img_size: int = 518,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        cfg = _DINOV3_CONFIGS[variant]
        self.variant = variant
        self.patch_size = patch_size
        self.embed_dim = cfg["embed_dim"]
        self.img_size = img_size
        model = DinoVisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=cfg["embed_dim"],
            depth=cfg["depth"],
            num_heads=cfg["num_heads"],
            ffn_ratio=cfg["ffn_ratio"],
            layerscale_init=cfg["layerscale_init"],
            n_storage_tokens=cfg["n_storage_tokens"],
        )
        if pretrain_dir is not None:
            state = torch.load(_find_dinov3_checkpoint(pretrain_dir, variant), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model

    @torch.no_grad()
    def forward(self, image: Tensor) -> Tuple[Tensor, Tuple[int, int]]:
        out = self.model(image)
        return out["last_feat"], out["grid"]
