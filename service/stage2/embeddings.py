# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# The implementation here is referenced from https://github.com/NVIDIA-Digital-Bio/proteina.
# The original codebase was released under NVIDIA license, with the full License text available at
# https://github.com/NVIDIA-Digital-Bio/proteina/blob/main/LICENSE.

import math

import torch
from torch.nn import functional as F


def get_index_embedding(indices: torch.Tensor, edim: int, max_len: int = 2056) -> torch.Tensor:
    """Sinusoidal positional embedding from residue positions."""
    k = torch.arange(edim // 2, device=indices.device)
    if indices.ndim == 1:
        k = k[None, ...]
    elif indices.ndim == 2:
        k = k[None, None, ...]
    angles = indices[..., None] * math.pi / (max_len ** (2 * k / edim))
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def get_time_embedding(t: torch.Tensor, edim: int, max_positions: int = 2000) -> torch.Tensor:
    """Sinusoidal embedding for global, per-residue, or pairwise flow times."""
    t = t * max_positions
    half_dim = edim // 2
    emb = math.log(max_positions) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=t.device) * -emb)
    emb = t.float()[..., None] * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if edim % 2 == 1:
        emb = F.pad(emb, (0, 1), mode="constant")
    return emb
