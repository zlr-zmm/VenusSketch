# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Adapted from https://github.com/lucidrains/alphafold3-pytorch

import torch
from torch.nn import functional as F


class AdaptiveLayerNorm(torch.nn.Module):
    """Adaptive layer norm conditioned on an external embedding."""

    def __init__(self, *, dim: int, dim_cond: int):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_cond = torch.nn.LayerNorm(dim_cond)
        self.to_gamma = torch.nn.Sequential(
            torch.nn.Linear(dim_cond, dim), torch.nn.Sigmoid()
        )
        self.to_beta = torch.nn.Linear(dim_cond, dim, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        normed_cond = self.norm_cond(cond)
        out = normed * self.to_gamma(normed_cond) + self.to_beta(normed_cond)
        return out * mask[..., None]


class AdaptiveLayerNormOutputScale(torch.nn.Module):
    """Adaptive zero-initialized residual gating."""

    def __init__(self, *, dim: int, dim_cond: int, adaln_zero_bias_init_value: float = -2.0):
        super().__init__()
        linear = torch.nn.Linear(dim_cond, dim)
        torch.nn.init.zeros_(linear.weight)
        torch.nn.init.constant_(linear.bias, adaln_zero_bias_init_value)
        self.to_adaln_zero_gamma = torch.nn.Sequential(linear, torch.nn.Sigmoid())

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return x * self.to_adaln_zero_gamma(cond) * mask[..., None]


class SwiGLU(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gates = x.chunk(2, dim=-1)
        return F.silu(gates) * x


class Transition(torch.nn.Module):
    """SwiGLU feed-forward transition layer."""

    def __init__(self, dim: int, expansion_factor: int = 4, layer_norm: bool = False):
        super().__init__()
        dim_inner = int(dim * expansion_factor)
        self.use_layer_norm = layer_norm
        if self.use_layer_norm:
            self.ln = torch.nn.LayerNorm(dim)
        self.swish_linear = torch.nn.Sequential(
            torch.nn.Linear(dim, dim_inner * 2, bias=False),
            SwiGLU(),
        )
        self.linear_out = torch.nn.Linear(dim_inner, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.use_layer_norm:
            x = self.ln(x)
        return self.linear_out(self.swish_linear(x)) * mask[..., None]
