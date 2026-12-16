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

from typing import Dict

import torch

from .attention import PairBiasAttention
from .features import FeatureFactory
from .modules import AdaptiveLayerNorm, AdaptiveLayerNormOutputScale, Transition
from .openfold_ops import (
    PairTransition,
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)


class MultiHeadBiasedAttentionADALN_MM(torch.nn.Module):
    """Pair-biased multi-head self-attention with adaptive layer norm and output scaling."""

    def __init__(self, dim_token: int, dim_pair: int, nheads: int, dim_cond: int, use_qkln: bool):
        super().__init__()
        self.adaln = AdaptiveLayerNorm(dim=dim_token, dim_cond=dim_cond)
        self.mha = PairBiasAttention(
            node_dim=dim_token,
            dim_head=dim_token // nheads,
            heads=nheads,
            bias=True,
            dim_out=dim_token,
            qkln=use_qkln,
            pair_dim=dim_pair,
        )
        self.scale_output = AdaptiveLayerNormOutputScale(dim=dim_token, dim_cond=dim_cond)

    def forward(self, x: torch.Tensor, pair_rep: torch.Tensor | None, cond: torch.Tensor, mask: torch.Tensor):
        pair_mask = mask[:, :, None] * mask[:, None, :]
        x = self.adaln(x, cond, mask)
        x = self.mha(node_feats=x, pair_feats=pair_rep, mask=pair_mask)
        x = self.scale_output(x, cond, mask)
        return x * mask[..., None]


class TransitionADALN(torch.nn.Module):
    """Transition layer with adaptive layer norm and output scaling."""

    def __init__(self, *, dim: int, dim_cond: int, expansion_factor: int = 4):
        super().__init__()
        self.adaln = AdaptiveLayerNorm(dim=dim, dim_cond=dim_cond)
        self.transition = Transition(dim=dim, expansion_factor=expansion_factor, layer_norm=False)
        self.scale_output = AdaptiveLayerNormOutputScale(dim=dim, dim_cond=dim_cond)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor):
        x = self.adaln(x, cond, mask)
        x = self.transition(x, mask)
        x = self.scale_output(x, cond, mask)
        return x * mask[..., None]


class MultiheadAttnAndTransition(torch.nn.Module):
    """Single transformer block with pair-biased attention and transition."""

    def __init__(
        self,
        dim_token: int,
        dim_pair: int,
        nheads: int,
        dim_cond: int,
        residual_mha: bool,
        residual_transition: bool,
        parallel_mha_transition: bool,
        use_attn_pair_bias: bool,
        use_qkln: bool,
        expansion_factor: int = 4,
    ):
        super().__init__()
        self.parallel = parallel_mha_transition
        self.use_attn_pair_bias = use_attn_pair_bias
        self.residual_mha = residual_mha
        self.residual_transition = False if (self.parallel and residual_mha) else residual_transition

        self.mhba = MultiHeadBiasedAttentionADALN_MM(
            dim_token=dim_token,
            dim_pair=dim_pair,
            nheads=nheads,
            dim_cond=dim_cond,
            use_qkln=use_qkln,
        )
        self.transition = TransitionADALN(
            dim=dim_token, dim_cond=dim_cond, expansion_factor=expansion_factor
        )

    def _apply_mha(self, x, pair_rep, cond, mask):
        x_attn = self.mhba(x, pair_rep, cond, mask)
        if self.residual_mha:
            x_attn = x_attn + x
        return x_attn * mask[..., None]

    def _apply_transition(self, x, cond, mask):
        x_tr = self.transition(x, cond, mask)
        if self.residual_transition:
            x_tr = x_tr + x
        return x_tr * mask[..., None]

    def forward(self, x, pair_rep, cond, mask):
        x = x * mask[..., None]
        if self.parallel:
            x = self._apply_mha(x, pair_rep, cond, mask) + self._apply_transition(x, cond, mask)
        else:
            x = self._apply_mha(x, pair_rep, cond, mask)
            x = self._apply_transition(x, cond, mask)
        return x * mask[..., None]


class PairReprUpdate(torch.nn.Module):
    """Updates pair representation via outer sum, triangular multiplications, and transition."""

    def __init__(
        self,
        token_dim: int,
        pair_dim: int,
        expansion_factor_transition: int = 2,
        use_tri_mult: bool = False,
        tri_mult_c: int = 196,
    ):
        super().__init__()
        self.use_tri_mult = use_tri_mult
        self.layer_norm_in = torch.nn.LayerNorm(token_dim)
        self.linear_x = torch.nn.Linear(token_dim, 2 * pair_dim, bias=False)
        if use_tri_mult:
            tri_mult_c = min(pair_dim, tri_mult_c)
            self.tri_mult_out = TriangleMultiplicationOutgoing(c_z=pair_dim, c_hidden=tri_mult_c)
            self.tri_mult_in = TriangleMultiplicationIncoming(c_z=pair_dim, c_hidden=tri_mult_c)
        self.transition_out = PairTransition(c_z=pair_dim, n=expansion_factor_transition)

    def forward(self, x: torch.Tensor, pair_rep: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pair_mask = mask[:, None, :] * mask[:, :, None]
        pair_mask_float = pair_mask * 1.0
        x = x * mask[..., None]
        x_proj_1, x_proj_2 = self.linear_x(self.layer_norm_in(x)).chunk(2, dim=-1)
        pair_rep = (pair_rep + x_proj_1[:, None, :, :] + x_proj_2[:, :, None, :]) * pair_mask[..., None]
        if self.use_tri_mult:
            pair_rep = (pair_rep + self.tri_mult_out(pair_rep, pair_mask_float)) * pair_mask[..., None]
            pair_rep = (pair_rep + self.tri_mult_in(pair_rep, pair_mask_float)) * pair_mask[..., None]
        pair_rep = (pair_rep + self.transition_out(pair_rep, pair_mask_float)) * pair_mask[..., None]
        return pair_rep


class PairReprBuilder(torch.nn.Module):
    """Builds the initial pair representation with optional adaptive conditioning."""

    def __init__(self, feats_repr, feats_cond, dim_feats_out: int, dim_cond_pair: int, **kwargs):
        super().__init__()
        self.init_repr_factory = FeatureFactory(
            feats=feats_repr,
            dim_feats_out=dim_feats_out,
            use_ln_out=True,
            mode="pair",
            **kwargs,
        )
        self.cond_factory = None
        if feats_cond:
            self.cond_factory = FeatureFactory(
                feats=feats_cond,
                dim_feats_out=dim_cond_pair,
                use_ln_out=True,
                mode="pair",
                **kwargs,
            )
            self.adaln = AdaptiveLayerNorm(dim=dim_feats_out, dim_cond=dim_cond_pair)

    def forward(self, batch_nn: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch_nn["mask"]
        pair_mask = mask[:, :, None] * mask[:, None, :]
        pair_repr = self.init_repr_factory(batch_nn)
        if self.cond_factory is not None:
            pair_repr = self.adaln(pair_repr, self.cond_factory(batch_nn), pair_mask)
        return pair_repr


class ProteinaTransformerAF3WithPARCond(torch.nn.Module):
    """Pair-biased Proteina/AF3-style coordinate decoder with SSE and motif conditioning."""

    def __init__(self, **kwargs):
        super().__init__()
        self.use_attn_pair_bias = kwargs["use_attn_pair_bias"]
        self.nlayers = kwargs["nlayers"]
        self.token_dim = kwargs["token_dim"]
        self.pair_repr_dim = kwargs["pair_repr_dim"]
        self.update_pair_repr = kwargs.get("update_pair_repr", False) and self.use_attn_pair_bias
        self.update_pair_repr_every_n = kwargs.get("update_pair_repr_every_n", 2)
        self.use_tri_mult = kwargs.get("use_tri_mult", False)
        self.use_qkln = kwargs.get("use_qkln", False)
        self.num_buckets_predict_pair = kwargs.get("num_buckets_predict_pair", None)
        self.structure_dim = kwargs.get("structure_dim", 3)

        self.num_registers = int(kwargs.get("num_registers") or 0)
        self.registers = (
            torch.nn.Parameter(torch.randn(self.num_registers, self.token_dim) / 20.0)
            if self.num_registers > 0
            else None
        )

        self.num_sse_classes = int(kwargs.get("num_sse_classes", 4))
        self.sse_embedding = torch.nn.Embedding(self.num_sse_classes, self.token_dim)
        torch.nn.init.zeros_(self.sse_embedding.weight)

        self.linear_3d_embed = torch.nn.Linear(self.structure_dim, self.token_dim, bias=False)
        self.structure_repr_factory = FeatureFactory(
            feats=kwargs["feats_structure_seq"],
            dim_feats_out=self.token_dim,
            use_ln_out=kwargs["feats_structure_norm"],
            mode="seq",
            **kwargs,
        )
        self.init_repr_factory = FeatureFactory(
            feats=kwargs["feats_init_seq"],
            dim_feats_out=self.token_dim,
            use_ln_out=False,
            mode="seq",
            **kwargs,
        )
        self.cond_factory = FeatureFactory(
            feats=kwargs["feats_cond_seq"],
            dim_feats_out=kwargs["dim_cond"],
            use_ln_out=False,
            mode="seq",
            **kwargs,
        )
        self.transition_c_1 = Transition(kwargs["dim_cond"], expansion_factor=2)
        self.transition_c_2 = Transition(kwargs["dim_cond"], expansion_factor=2)

        if self.use_attn_pair_bias:
            self.pair_repr_builder = PairReprBuilder(
                feats_repr=kwargs["feats_pair_repr"],
                feats_cond=kwargs["feats_pair_cond"],
                dim_feats_out=self.pair_repr_dim,
                dim_cond_pair=kwargs["dim_cond"],
                **kwargs,
            )

        self.transformer_layers = torch.nn.ModuleList(
            [
                MultiheadAttnAndTransition(
                    dim_token=self.token_dim,
                    dim_pair=self.pair_repr_dim,
                    nheads=kwargs["nheads"],
                    dim_cond=kwargs["dim_cond"],
                    residual_mha=kwargs["residual_mha"],
                    residual_transition=kwargs["residual_transition"],
                    parallel_mha_transition=kwargs["parallel_mha_transition"],
                    use_attn_pair_bias=self.use_attn_pair_bias,
                    use_qkln=self.use_qkln,
                )
                for _ in range(self.nlayers)
            ]
        )

        if self.update_pair_repr:
            self.pair_update_layers = torch.nn.ModuleList(
                [
                    PairReprUpdate(
                        token_dim=self.token_dim,
                        pair_dim=self.pair_repr_dim,
                        use_tri_mult=self.use_tri_mult,
                    )
                    if i % self.update_pair_repr_every_n == 0
                    else None
                    for i in range(self.nlayers - 1)
                ]
            )
            if self.num_buckets_predict_pair is not None:
                self.pair_head_prediction = torch.nn.Sequential(
                    torch.nn.LayerNorm(self.pair_repr_dim),
                    torch.nn.Linear(self.pair_repr_dim, self.num_buckets_predict_pair),
                )

        self.coors_3d_decoder = torch.nn.Sequential(
            torch.nn.LayerNorm(self.token_dim),
            torch.nn.Linear(self.token_dim, self.structure_dim, bias=False),
        )

    def _extend_w_registers(self, seqs, pair, mask, cond_seq):
        if self.num_registers == 0:
            return seqs, pair, mask, cond_seq

        b, n, _ = seqs.shape
        r = self.num_registers
        dim_cond = cond_seq.shape[-1]

        reg_expanded = self.registers[None, :, :].expand(b, -1, -1)
        seqs = torch.cat([reg_expanded, seqs], dim=1)
        mask = torch.cat([torch.ones(b, r, dtype=torch.bool, device=seqs.device), mask], dim=1)

        if pair is not None:
            dim_pair = pair.shape[-1]
            pair = torch.cat([torch.zeros(b, r, n, dim_pair, device=seqs.device), pair], dim=1)
            pair = torch.cat([torch.zeros(b, r + n, r, dim_pair, device=seqs.device), pair], dim=2)

        cond_seq = torch.cat([torch.zeros(b, r, dim_cond, device=seqs.device), cond_seq], dim=1)
        return seqs, pair, mask, cond_seq

    def _undo_registers(self, seqs, pair, mask):
        if self.num_registers == 0:
            return seqs, pair, mask
        r = self.num_registers
        pair_without_pad = pair[:, r:, r:, :] if pair is not None else None
        return seqs[:, r:, :], pair_without_pad, mask[:, r:]

    def forward(self, batch_nn: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mask = batch_nn["mask"]
        sse = batch_nn["sse"].long()

        c = self.cond_factory(batch_nn)
        c = self.transition_c_2(self.transition_c_1(c, mask), mask)

        coors_embed = self.linear_3d_embed(batch_nn["x_t"] * mask[..., None]) * mask[..., None]
        seq_f_repr = self.init_repr_factory(batch_nn)
        sse_repr = self.sse_embedding(sse) * mask[..., None]
        seq_s_repr = self.structure_repr_factory(batch_nn)
        seqs = (coors_embed + seq_f_repr + sse_repr + seq_s_repr) * mask[..., None]

        pair_rep = self.pair_repr_builder(batch_nn) if self.use_attn_pair_bias else None
        seqs, pair_rep, mask, c = self._extend_w_registers(seqs, pair_rep, mask, c)

        for i in range(self.nlayers):
            seqs = self.transformer_layers[i](seqs, pair_rep, c, mask)
            if self.update_pair_repr and i < self.nlayers - 1 and self.pair_update_layers[i] is not None:
                pair_rep = self.pair_update_layers[i](seqs, pair_rep, mask)

        seqs, pair_rep, mask = self._undo_registers(seqs, pair_rep, mask)
        final_coors = self.coors_3d_decoder(seqs) * mask[..., None]

        nn_out = {"coors_pred": final_coors}
        if self.update_pair_repr and self.num_buckets_predict_pair is not None:
            nn_out["pair_pred"] = self.pair_head_prediction(pair_rep)
        return nn_out
