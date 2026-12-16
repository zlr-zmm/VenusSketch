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

from __future__ import annotations

import math
from typing import Dict, List, Literal

import torch
import torch.nn as nn

from .embeddings import get_index_embedding, get_time_embedding


def bin_and_one_hot(tensor: torch.Tensor, bin_limits: torch.Tensor) -> torch.Tensor:
    bin_indices = torch.bucketize(tensor, bin_limits)
    return torch.nn.functional.one_hot(bin_indices, len(bin_limits) + 1) * 1.0


def bin_pairwise_distances(x: torch.Tensor, min_dist: float, max_dist: float, dim: int) -> torch.Tensor:
    pair_dists_angstrom = torch.norm(x[:, :, None, :] - x[:, None, :, :], dim=-1)
    bin_limits = torch.linspace(min_dist, max_dist, dim - 1, device=x.device)
    return bin_and_one_hot(pair_dists_angstrom, bin_limits)


class Feature(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def get_dim(self) -> int:
        return self.dim


class ZeroFeat(Feature):
    def __init__(self, dim_feats_out: int, mode: Literal["seq", "pair"]):
        super().__init__(dim=dim_feats_out)
        self.mode = mode

    def forward(self, batch: Dict):
        xt = batch["x_t"]
        b, n = xt.shape[0], xt.shape[1]
        if self.mode == "seq":
            return torch.zeros((b, n, self.dim), device=xt.device)
        return torch.zeros((b, n, n, self.dim), device=xt.device)


class TimeEmbeddingSeqFeat(Feature):
    def __init__(self, t_emb_dim: int, **kwargs):
        super().__init__(dim=t_emb_dim)

    def forward(self, batch: Dict):
        t = batch["t"]
        t_emb = get_time_embedding(t, edim=self.dim)
        if t.ndim == 1:
            return t_emb[:, None, :].expand(-1, batch["x_t"].shape[1], -1)
        return t_emb


class TimeEmbeddingPairFeat(Feature):
    def __init__(self, t_emb_dim: int, **kwargs):
        super().__init__(dim=t_emb_dim)

    def forward(self, batch: Dict):
        t = batch["t"]
        n = batch["x_t"].shape[1]
        t_emb = get_time_embedding(t, edim=self.dim)
        if t.ndim == 1:
            return t_emb[:, None, None, :].expand(-1, n, n, -1)
        pair_mean = 0.5 * (t_emb[:, :, None, :] + t_emb[:, None, :, :])
        delta_t = (t[:, :, None] - t[:, None, :]).abs()
        delta_emb = get_time_embedding(delta_t, edim=self.dim)
        zero_emb = get_time_embedding(torch.zeros(1, device=t.device, dtype=t.dtype), edim=self.dim)[0]
        return pair_mean + 0.5 * (delta_emb - zero_emb)


class ChainBreakPerResidueSeqFeat(Feature):
    def __init__(self, **kwargs):
        super().__init__(dim=1)

    def forward(self, batch: Dict):
        return (batch["chain_breaks_per_residue"] * 1.0)[..., None]


class XscSeqFeat(Feature):
    def __init__(self, structure_dim: int = 3, **kwargs):
        super().__init__(dim=structure_dim)

    def forward(self, batch: Dict):
        if "x_sc" in batch:
            return batch["x_sc"] * batch["mask"][..., None]
        x = batch["x_t"]
        return torch.zeros(x.shape[0], x.shape[1], self.dim, device=x.device)


class MotifX1SeqFeat(Feature):
    def __init__(self, **kwargs):
        super().__init__(dim=3)

    def forward(self, batch: Dict):
        return batch["x_motif"]


class MotifMaskSeqFeat(Feature):
    def __init__(self, **kwargs):
        super().__init__(dim=1)

    def forward(self, batch: Dict):
        return batch["motif_mask"].unsqueeze(-1)


class MotifStructureMaskFeat(Feature):
    def __init__(self, **kwargs):
        super().__init__(dim=1)

    def forward(self, batch: Dict):
        return batch["fixed_structure_mask"].unsqueeze(-1)


class MotifX1PairwiseDistancesPairFeat(Feature):
    def __init__(
        self, x_motif_pair_dist_dim: int, x_motif_pair_dist_min: float, x_motif_pair_dist_max: float, **kwargs
    ):
        super().__init__(dim=x_motif_pair_dist_dim)
        self.min_dist = x_motif_pair_dist_min
        self.max_dist = x_motif_pair_dist_max

    def forward(self, batch: Dict):
        return (
            bin_pairwise_distances(batch["x_motif"], self.min_dist, self.max_dist, self.dim)
            * batch["fixed_structure_mask"].unsqueeze(-1)
        )


class SequenceSeparationPairFeat(Feature):
    def __init__(self, seq_sep_dim: int, **kwargs):
        super().__init__(dim=seq_sep_dim)

    def forward(self, batch: Dict):
        xt = batch["x_t"]
        b, n = xt.shape[0], xt.shape[1]
        inds = torch.arange(1, n + 1, device=xt.device, dtype=torch.float32).unsqueeze(0).expand(b, -1)
        seq_sep = inds[:, :, None] - inds[:, None, :]
        low = -(self.dim / 2.0 - 1)
        high = self.dim / 2.0 - 1
        bin_limits = torch.linspace(low, high, self.dim - 1, device=xt.device)
        return bin_and_one_hot(seq_sep, bin_limits)


class XtPairwiseDistancesPairFeat(Feature):
    def __init__(self, xt_pair_dist_dim: int, xt_pair_dist_min: float, xt_pair_dist_max: float, **kwargs):
        super().__init__(dim=xt_pair_dist_dim)
        self.min_dist = xt_pair_dist_min
        self.max_dist = xt_pair_dist_max

    def forward(self, batch: Dict):
        return bin_pairwise_distances(batch["x_t"], self.min_dist, self.max_dist, self.dim)


class XscPairwiseDistancesPairFeat(Feature):
    def __init__(
        self, x_sc_pair_dist_dim: int, x_sc_pair_dist_min: float, x_sc_pair_dist_max: float, **kwargs
    ):
        super().__init__(dim=x_sc_pair_dist_dim)
        self.min_dist = x_sc_pair_dist_min
        self.max_dist = x_sc_pair_dist_max

    def forward(self, batch: Dict):
        if "x_sc" in batch:
            return bin_pairwise_distances(batch["x_sc"], self.min_dist, self.max_dist, self.dim)
        x = batch["x_t"]
        return torch.zeros(x.shape[0], x.shape[1], x.shape[1], self.dim, device=x.device)


class InterpolatedPositionEmbedding(Feature):
    def __init__(self, idx_emb_dim: int, **kwargs):
        super().__init__(dim=idx_emb_dim)

    def forward(self, batch: Dict):
        pos_emb = get_index_embedding(batch["int_pos_idx"], edim=self.dim)
        return pos_emb * batch["mask"][..., None]


class LevelEmbedding(Feature):
    def __init__(self, idx_emb_dim: int, num_local_centroids: list[int], **kwargs):
        super().__init__(dim=idx_emb_dim)
        self.num_local_centroids = num_local_centroids
        self.lvl_embed = nn.Embedding(len(num_local_centroids), self.dim)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean=0, std=math.sqrt(1 / self.dim))

    def forward(self, batch: Dict):
        b, n = batch["mask"].shape
        lvl_emb = self.lvl_embed(batch["cur_scale"].expand(b, n))
        return lvl_emb * batch["mask"][..., None]


_SEQ_FEATURES = {
    "time_emb": TimeEmbeddingSeqFeat,
    "int_pos_emb": InterpolatedPositionEmbedding,
    "lvl_emb": LevelEmbedding,
    "chain_break_per_res": ChainBreakPerResidueSeqFeat,
    "x_sc": XscSeqFeat,
    "motif_x1": MotifX1SeqFeat,
    "motif_sequence_mask": MotifMaskSeqFeat,
}

_PAIR_FEATURES = {
    "xt_pair_dists": XtPairwiseDistancesPairFeat,
    "x_sc_pair_dists": XscPairwiseDistancesPairFeat,
    "rel_seq_sep": SequenceSeparationPairFeat,
    "time_emb": TimeEmbeddingPairFeat,
    "motif_x1_pair_dists": MotifX1PairwiseDistancesPairFeat,
    "motif_structure_mask": MotifStructureMaskFeat,
}


class FeatureFactory(torch.nn.Module):
    def __init__(
        self,
        feats: List[str],
        dim_feats_out: int,
        use_ln_out: bool,
        mode: Literal["seq", "pair"],
        **kwargs,
    ):
        super().__init__()
        self.mode = mode
        self.ret_zero = not feats
        if self.ret_zero:
            self.zero_creator = ZeroFeat(dim_feats_out=dim_feats_out, mode=mode)
            self.dim_feats_in = [0]
            return

        registry = _SEQ_FEATURES if mode == "seq" else _PAIR_FEATURES
        self.feat_creators = torch.nn.ModuleList([registry[f](**kwargs) for f in feats])
        self.ln_out = torch.nn.LayerNorm(dim_feats_out) if use_ln_out else torch.nn.Identity()
        self.dim_feats_in = [c.get_dim() for c in self.feat_creators]
        self.linear_out = torch.nn.Linear(sum(self.dim_feats_in), dim_feats_out, bias=False)

    def apply_padding_mask(self, feature_tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.mode == "seq":
            return feature_tensor * mask[..., None]
        mask_pair = mask[:, None, :] * mask[:, :, None]
        return feature_tensor * mask_pair[..., None]

    def forward(self, batch: Dict) -> torch.Tensor:
        if self.ret_zero:
            return self.zero_creator(batch)
        features = torch.cat([creator(batch) for creator in self.feat_creators], dim=-1)
        features = self.apply_padding_mask(features, batch["mask"])
        features_proc = self.ln_out(self.linear_out(features))
        return self.apply_padding_mask(features_proc, batch["mask"])
