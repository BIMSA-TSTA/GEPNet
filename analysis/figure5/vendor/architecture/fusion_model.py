#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_environment_holdout_joint_holdout_seed3407 (Fig5: D enabled)
"""Controlled fusion ablations for V15-Dosage FIP Yield environment_holdout/joint_holdout.

This module preserves the protected V15-A encoders, train-only EMMAX priors,
dominance/heterozygosity construction, one fused Environment Cross-Attention,
Block Transformer, and prediction heads.  Only the pre-FusedCA four-branch
fusion operator is changed.

G-main remains the explicit residual/main branch in every variant.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ordered_gate_model as teacher

original = teacher.original

FUSION_MODES = (
    "branchnorm_sum",
    "global_weighted",
    "concat_linear",
)


class V15FusionAblationTransformer(teacher.V15TeacherOrderGateTransformer):
    """No-gate FusedCA model with a replaceable, controlled fusion operator."""

    def __init__(
        self,
        *args: Any,
        fusion_mode: str,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
        **kwargs: Any,
    ) -> None:
        mode = str(fusion_mode).lower()
        if mode not in FUSION_MODES:
            raise ValueError(f"Unknown fusion_mode={mode!r}; expected {FUSION_MODES}")

        # Build the exact current NoGateFusion -> FusedCA backbone first.
        super().__init__(
            *args,
            ablation_mode="nogate_fusedca",
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            **kwargs,
        )

        self.fusion_mode = mode
        self.use_new_non_g_gate = False
        self.cross_attention_order = f"{mode}_fusion_then_single_fused_environment_CA"
        self.g_main_is_ungated_residual = True

        names = {
            "branchnorm_sum": "V15-Dosage-BranchNormSumFusion-ThenFusedCA",
            "global_weighted": "V15-Dosage-GlobalWeightedFusion-ThenFusedCA",
            "concat_linear": "V15-Dosage-ConcatLinearFusion-ThenFusedCA",
        }
        self.ablation_architecture = names[mode]

        self.fusion_linear: nn.Linear | None = None
        self.register_parameter("global_non_g_logits", None)

        if mode == "global_weighted":
            # Three global non-G coefficients in (0,2), initialized exactly at 1.
            # This begins from the current sum-fusion model.
            self.global_non_g_logits = nn.Parameter(torch.zeros(3))
        elif mode == "concat_linear":
            # G remains the residual.  The three non-G branches are concatenated
            # and projected to one delta.  Initialization reproduces
            # G + GxE + D + H exactly.
            self.fusion_linear = nn.Linear(3 * d_model, d_model, bias=True)
            with torch.no_grad():
                self.fusion_linear.weight.zero_()
                eye = torch.eye(d_model, dtype=self.fusion_linear.weight.dtype)
                for index in range(3):
                    start = index * d_model
                    self.fusion_linear.weight[:, start : start + d_model].copy_(eye)
                self.fusion_linear.bias.zero_()

    @staticmethod
    def _parameter_free_branch_norm(branch: torch.Tensor) -> torch.Tensor:
        """Layer-normalize each token without affine parameters."""
        return F.layer_norm(
            branch,
            normalized_shape=(branch.shape[-1],),
            weight=None,
            bias=None,
            eps=1e-5,
        )

    def _fuse_branches(
        self,
        branch_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(branch_list) != 4:
            raise ValueError(f"Expected four branches, got {len(branch_list)}")
        g_main, gxe, dominance, heterozygosity = branch_list

        if self.fusion_mode == "branchnorm_sum":
            # G remains the residual/main branch.  Normalize only the three
            # auxiliary branches so one branch cannot dominate only because its
            # feature scale is larger.
            fused = (
                g_main
                + self._parameter_free_branch_norm(gxe)
                + self._parameter_free_branch_norm(dominance)
                + self._parameter_free_branch_norm(heterozygosity)
            )
            contribution = g_main.new_full((4,), 0.25)

        elif self.fusion_mode == "global_weighted":
            assert self.global_non_g_logits is not None
            # Range (0,2); zero initialization gives [1,1,1].
            non_g_weights = 2.0 * torch.sigmoid(self.global_non_g_logits.float())
            non_g_weights = non_g_weights.to(dtype=g_main.dtype)
            fused = (
                g_main
                + non_g_weights[0] * gxe
                + non_g_weights[1] * dominance
                + non_g_weights[2] * heterozygosity
            )
            raw = torch.cat([g_main.new_ones(1), non_g_weights])
            contribution = raw / raw.sum().clamp_min(1e-8)

        elif self.fusion_mode == "concat_linear":
            assert self.fusion_linear is not None
            non_g_delta = self.fusion_linear(
                torch.cat([gxe, dominance, heterozygosity], dim=-1)
            )
            fused = g_main + non_g_delta

            # Diagnostic only: normalized Frobenius strength of the G identity
            # residual and the three input blocks of the learned linear map.
            weight = self.fusion_linear.weight.reshape(
                self.fusion_linear.out_features, 3, self.fusion_linear.out_features
            )
            non_g_strength = weight.float().square().sum(dim=(0, 2)).sqrt()
            g_strength = non_g_strength.new_tensor(
                float(self.fusion_linear.out_features) ** 0.5
            )
            raw = torch.cat([g_strength.view(1), non_g_strength])
            contribution = (raw / raw.sum().clamp_min(1e-8)).to(g_main.dtype)

        else:  # pragma: no cover
            raise RuntimeError(self.fusion_mode)

        return fused, contribution

    def forward(
        self, snp_x: torch.Tensor, env_x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = snp_x.shape[0]

        blocks = self._make_chromosome_blocks(snp_x)
        g_tokens = self.block_mlp(blocks * self.g_block_weight.unsqueeze(0))
        if original.CFG.disable_g_main_branch:
            g_tokens = torch.zeros_like(g_tokens)

        gxe_tokens = self.block_mlp(blocks * self.gxe_block_weight.unsqueeze(0))
        if original.CFG.disable_gxe_branch:
            gxe_tokens = torch.zeros_like(gxe_tokens)

        dominance_blocks, heterozygosity = self._dominance_and_heterozygosity(blocks)
        if self.disable_dominance:
            dominance_scale = blocks.new_zeros(())
            dominance_tokens = torch.zeros_like(g_tokens)
        else:
            dominance_scale = self.dominance_max_scale * torch.sigmoid(
                self.dominance_scale_logit
            )
            dominance_tokens = self.dominance_block_mlp(
                dominance_blocks.to(dtype=blocks.dtype)
            )

        if self.disable_heterozygosity:
            heterozygosity_scale = blocks.new_zeros(())
        else:
            heterozygosity_scale = self.heterozygosity_max_scale * torch.sigmoid(
                self.heterozygosity_scale_logit
            )

        heterozygosity_tokens = self._make_heterozygosity_block_tokens(
            heterozygosity, g_tokens
        )
        scaled_dominance_tokens = dominance_scale * dominance_tokens
        scaled_heterozygosity_tokens = (
            heterozygosity_scale * heterozygosity_tokens
        )

        env = self.env_mlp(env_x)
        block_context = self.pos_embedding + self.chrom_embedding(
            self.block_chrom_ids
        ).unsqueeze(0)
        position_context = block_context.expand(batch_size, -1, -1)
        environment_tokens = self._environment_tokens(env_x)

        branch_list = [
            g_tokens,
            gxe_tokens,
            scaled_dominance_tokens,
            scaled_heterozygosity_tokens,
        ]

        fused, branch_contribution = self._fuse_branches(branch_list)
        fused = self.teacher_fusion_norm(fused)
        tokens, cross_scale, env_attention_entropy, env_attention_mean = (
            self._single_fused_cross_attention(
                fused, environment_tokens, position_context
            )
        )

        # Keep downstream protected V15-A path unchanged.
        tokens = tokens + block_context
        tokens = self.transformer(tokens)
        genome_mean = self.genome_norm(tokens.mean(dim=1))

        if self.disable_heterozygosity:
            genome_augmented = genome_mean
        else:
            heterozygosity_embedding = self.heterozygosity_mlp(
                heterozygosity.to(dtype=genome_mean.dtype)
            )
            genome_augmented = (
                genome_mean + heterozygosity_scale * heterozygosity_embedding
            )

        genetic_prediction = self.genetic_head(genome_augmented).squeeze(1)
        if getattr(self, "disable_environment", False):
            environment_prediction = torch.zeros_like(genetic_prediction)
        else:
            environment_prediction = self.environment_main_effect_head(env).squeeze(1)
        prediction = genetic_prediction + environment_prediction

        # The existing training loop expects these diagnostics.  They are not
        # used to change the loss except gate_l2, which is exactly zero here.
        alpha = branch_contribution[1].expand(batch_size, self.n_tokens)
        branch_entropy = -(
            branch_contribution.clamp_min(1e-8)
            * torch.log(branch_contribution.clamp_min(1e-8))
        ).sum()

        genome_cross_scale = genome_mean.new_zeros(())
        uniform_block_attention = 1.0 / max(self.n_tokens, 1)
        aux = {
            "alpha": alpha,
            "alpha_mean": alpha.mean(),
            "alpha_std": alpha.std(unbiased=False),
            "alpha_min": alpha.min(),
            "alpha_max": alpha.max(),
            "gate_l2": genome_mean.new_zeros(()),
            "non_g_gate_mean": branch_contribution[1:],
            "dominance_scale": dominance_scale,
            "heterozygosity_scale": heterozygosity_scale,
            "global_heterozygosity": heterozygosity[:, 0],
            "chromosome_heterozygosity": heterozygosity[:, 1:],
            "branch_cross_scale": cross_scale,
            "branch_attention_mean": branch_contribution,
            "branch_attention_entropy": branch_entropy,
            "branch_environment_attention_entropy": env_attention_entropy,
            "branch_environment_attention_mean": env_attention_mean,
            "genetic_prediction_mean": genetic_prediction.mean(),
            "environment_prediction_mean": environment_prediction.mean(),
            "genome_cross_scale": genome_cross_scale,
            "genome_attention_mean": genome_mean.new_tensor(
                uniform_block_attention
            ),
            "genome_attention_std": genome_mean.new_zeros(()),
            "genome_attention_max": genome_mean.new_tensor(
                uniform_block_attention
            ),
        }
        return prediction, aux


def instantiate_model_fusion_ablation(
    args: Any,
    n_snps: int,
    env_dim: int,
    g_weight: np.ndarray,
    gxe_weight: np.ndarray,
    block_starts: np.ndarray,
    block_ends: np.ndarray,
    block_chrom_ids: np.ndarray,
    n_chromosomes: int,
    snp_mean: np.ndarray | None,
    snp_std: np.ndarray | None,
    device: torch.device,
    *,
    fusion_mode: str,
) -> V15FusionAblationTransformer:
    return V15FusionAblationTransformer(
        n_snps=n_snps,
        env_dim=env_dim,
        g_weight=g_weight,
        gxe_weight=gxe_weight,
        block_starts=block_starts,
        block_ends=block_ends,
        block_chrom_ids=block_chrom_ids,
        n_chromosomes=n_chromosomes,
        snp_mean=snp_mean,
        snp_std=snp_std,
        snp_standardized=not args.no_snp_standardize,
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        base_gxe_scale=args.base_gxe_scale,
        gate_delta=args.gate_delta,
        dominance_mode=args.resolved_dominance_mode,
        dominance_init_scale=args.dominance_init_scale,
        dominance_max_scale=args.dominance_max_scale,
        heterozygosity_init_scale=args.heterozygosity_init_scale,
        heterozygosity_max_scale=args.heterozygosity_max_scale,
        disable_dominance=args.disable_dominance,
        disable_heterozygosity=args.disable_heterozygosity,
        use_film=False,
        film_gamma_scale=args.film_gamma_scale,
        film_beta_scale=args.film_beta_scale,
        fusion_mode=fusion_mode,
    ).to(device)
