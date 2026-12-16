# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Minimal OpenFold pair-update primitives used by the Stage 2 decoder."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def permute_final_dims(tensor: torch.Tensor, inds: Sequence[int]) -> torch.Tensor:
    zero_index = -len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])


class PairTransition(nn.Module):
    """AlphaFold2 Algorithm 15 pair transition."""

    def __init__(self, c_z: int, n: int):
        super().__init__()
        self.c_z = c_z
        self.n = n
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_1 = nn.Linear(c_z, n * c_z)
        self.relu = nn.ReLU()
        self.linear_2 = nn.Linear(n * c_z, c_z)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.layer_norm(z)
        return self.linear_2(self.relu(self.linear_1(z))) * mask.unsqueeze(-1)


class _TriangleMultiplicativeUpdate(nn.Module):
    """AlphaFold2 Algorithms 11 and 12 base module."""

    def __init__(self, c_z: int, c_hidden: int):
        super().__init__()
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.linear_a_p = nn.Linear(c_z, c_hidden)
        self.linear_a_g = nn.Linear(c_z, c_hidden)
        self.linear_b_p = nn.Linear(c_z, c_hidden)
        self.linear_b_g = nn.Linear(c_z, c_hidden)
        self.linear_g = nn.Linear(c_z, c_z)
        self.linear_z = nn.Linear(c_hidden, c_z)
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.layer_norm_out = nn.LayerNorm(c_hidden)
        self.sigmoid = nn.Sigmoid()

    def _combine_projections(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.unsqueeze(-1)
        z = self.layer_norm_in(z)
        a = self.linear_a_p(z) * self.sigmoid(self.linear_a_g(z)) * mask
        b = self.linear_b_p(z) * self.sigmoid(self.linear_b_g(z)) * mask
        x = self._combine_projections(a, b)
        x = self.linear_z(self.layer_norm_out(x))
        return x * self.sigmoid(self.linear_g(z))


class TriangleMultiplicationOutgoing(_TriangleMultiplicativeUpdate):
    """AlphaFold2 Algorithm 11."""

    def _combine_projections(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        p = torch.matmul(
            permute_final_dims(a, (2, 0, 1)),
            permute_final_dims(b, (2, 1, 0)),
        )
        return permute_final_dims(p, (1, 2, 0))


class TriangleMultiplicationIncoming(_TriangleMultiplicativeUpdate):
    """AlphaFold2 Algorithm 12."""

    def _combine_projections(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        p = torch.matmul(
            permute_final_dims(a, (2, 1, 0)),
            permute_final_dims(b, (2, 0, 1)),
        )
        return permute_final_dims(p, (1, 2, 0))
