"""Controlled component ablations for the FIP GEPNet architecture."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
import sys

import numpy as np
import torch

from .ablation_contract import ABLATIONS


def _load_architecture(architecture_dir: Path):
    architecture_dir = Path(architecture_dir).resolve()
    if not architecture_dir.is_dir():
        raise FileNotFoundError(architecture_dir)
    if str(architecture_dir) not in sys.path:
        sys.path.insert(0, str(architecture_dir))
    import fusion_model as fusion

    return fusion


def _configure_full_model(fusion: Any, args: Any) -> None:
    fusion.original.CFG = replace(
        fusion.original.CFG,
        variant="A",
        disable_g_main_branch=False,
        disable_gxe_branch=False,
    )
    args.disable_dominance = False
    args.disable_heterozygosity = False


def _ablation_class(fusion: Any):
    original = fusion.original
    base_class = fusion.V15FusionAblationTransformer

    class GEPNetComponentAblation(base_class):
        def __init__(self, *args: Any, component_ablation: str, **kwargs: Any):
            self.component_ablation = str(component_ablation).upper()
            if self.component_ablation not in ABLATIONS:
                raise ValueError(self.component_ablation)
            super().__init__(*args, **kwargs)

            if getattr(self, "dominance_scale_logit", None) is not None:
                self.dominance_scale_logit.requires_grad_(False)
            if getattr(self, "heterozygosity_scale_logit", None) is not None:
                self.heterozygosity_scale_logit.requires_grad_(False)
            if (
                self.fused_environment_attention is None
                or self.fused_cross_scale_logit is None
            ):
                raise RuntimeError("The full GEPNet architecture requires fused environment attention")
            self.fused_cross_scale_logit.requires_grad_(True)

            self.ablation_architecture = f"GEPNet-{self.component_ablation}"
            self.cross_attention_order = (
                "fusion_then_single_fused_environment_cross_attention"
            )
            self.g_main_is_ungated_residual = True

            if self.remove_environment_head:
                self.env_mlp = None
                self.environment_main_effect_head = None

        @property
        def remove_g(self) -> bool:
            return self.component_ablation in {"NO_G", "NO_G_GXE"}

        @property
        def remove_gxe(self) -> bool:
            return self.component_ablation in {"NO_GXE", "NO_G_GXE"}

        @property
        def remove_d(self) -> bool:
            return self.component_ablation in {"NO_D", "NO_D_H"}

        @property
        def remove_h(self) -> bool:
            return self.component_ablation in {"NO_H", "NO_D_H"}

        @property
        def remove_cross_attention(self) -> bool:
            return self.component_ablation == "NO_CA_ENT"

        @property
        def remove_environment_head(self) -> bool:
            return self.component_ablation == "NO_ENV_HEAD"

        def _environment_cross_attention(
            self, fused, environment_tokens, position_context
        ):
            query = self.fused_query_norm(fused + position_context)
            output, weights = self.fused_environment_attention(
                query=query,
                key=environment_tokens,
                value=environment_tokens,
                need_weights=True,
            )
            scale = original.CFG.branch_residual_max * torch.sigmoid(
                self.fused_cross_scale_logit
            )
            tokens = self.fused_cross_norm(fused + scale * output)
            probability = weights.clamp_min(1e-8)
            entropy = -(probability * torch.log(probability)).sum(dim=-1).mean()
            mean = (
                weights.mean(dim=(0, 1))
                .unsqueeze(0)
                .expand(len(self.BRANCH_NAMES), -1)
            )
            return tokens, scale, entropy, mean

        def forward(self, snp_x: torch.Tensor, env_x: torch.Tensor):
            batch_size = snp_x.shape[0]
            blocks = self._make_chromosome_blocks(snp_x)

            g_tokens = self.block_mlp(blocks * self.g_block_weight.unsqueeze(0))
            if self.remove_g:
                g_tokens = torch.zeros_like(g_tokens)

            gxe_tokens = self.block_mlp(blocks * self.gxe_block_weight.unsqueeze(0))
            if self.remove_gxe:
                gxe_tokens = torch.zeros_like(gxe_tokens)

            dominance_blocks, heterozygosity = self._dominance_and_heterozygosity(
                blocks
            )
            dominance_tokens = self.dominance_block_mlp(
                dominance_blocks.to(dtype=blocks.dtype)
            )
            if self.remove_d:
                dominance_tokens = torch.zeros_like(dominance_tokens)

            heterozygosity_tokens = self._make_heterozygosity_block_tokens(
                heterozygosity, g_tokens
            )
            if self.remove_h:
                heterozygosity_tokens = torch.zeros_like(heterozygosity_tokens)

            dominance_scale = (
                blocks.new_zeros(()) if self.remove_d else blocks.new_ones(())
            )
            heterozygosity_scale = (
                blocks.new_zeros(()) if self.remove_h else blocks.new_ones(())
            )

            block_context = self.pos_embedding + self.chrom_embedding(
                self.block_chrom_ids
            ).unsqueeze(0)
            position_context = block_context.expand(batch_size, -1, -1)

            branches = [
                g_tokens,
                gxe_tokens,
                dominance_tokens,
                heterozygosity_tokens,
            ]
            fused, branch_contribution = self._fuse_branches(branches)
            fused = self.teacher_fusion_norm(fused)

            if self.remove_cross_attention:
                tokens = fused
                cross_scale = fused.new_zeros(())
                environment_attention_entropy = fused.new_zeros(())
                environment_attention_mean = fused.new_zeros(
                    (len(self.BRANCH_NAMES), self.n_tokens)
                )
            else:
                environment_tokens = self._environment_tokens(env_x)
                (
                    tokens,
                    cross_scale,
                    environment_attention_entropy,
                    environment_attention_mean,
                ) = self._environment_cross_attention(
                    fused, environment_tokens, position_context
                )

            tokens = self.transformer(tokens + block_context)
            genome_mean = self.genome_norm(tokens.mean(dim=1))

            if self.remove_h:
                genome_augmented = genome_mean
            else:
                heterozygosity_embedding = self.heterozygosity_mlp(
                    heterozygosity.to(dtype=genome_mean.dtype)
                )
                genome_augmented = genome_mean + heterozygosity_embedding

            genetic_prediction = self.genetic_head(genome_augmented).squeeze(1)
            if self.remove_environment_head:
                environment_prediction = torch.zeros_like(genetic_prediction)
                prediction = genetic_prediction
            else:
                environment_embedding = self.env_mlp(env_x)
                environment_prediction = self.environment_main_effect_head(
                    environment_embedding
                ).squeeze(1)
                prediction = genetic_prediction + environment_prediction

            mask = branch_contribution.new_tensor(
                [
                    0.0 if self.remove_g else 1.0,
                    0.0 if self.remove_gxe else 1.0,
                    0.0 if self.remove_d else 1.0,
                    0.0 if self.remove_h else 1.0,
                ]
            )
            diagnostic_contribution = branch_contribution * mask
            if float(diagnostic_contribution.sum().detach().cpu()) > 0:
                diagnostic_contribution = diagnostic_contribution / (
                    diagnostic_contribution.sum().clamp_min(1e-8)
                )

            alpha = diagnostic_contribution[1].expand(batch_size, self.n_tokens)
            probability = diagnostic_contribution.clamp_min(1e-8)
            branch_entropy = -(probability * torch.log(probability)).sum()
            zero = genome_mean.new_zeros(())
            uniform = 1.0 / max(self.n_tokens, 1)
            auxiliary = {
                "alpha": alpha,
                "alpha_mean": alpha.mean(),
                "alpha_std": alpha.std(unbiased=False),
                "alpha_min": alpha.min(),
                "alpha_max": alpha.max(),
                "gate_l2": zero,
                "non_g_gate_mean": diagnostic_contribution[1:],
                "dominance_scale": dominance_scale,
                "heterozygosity_scale": heterozygosity_scale,
                "global_heterozygosity": (
                    heterozygosity[:, 0]
                    if not self.remove_h
                    else torch.zeros_like(heterozygosity[:, 0])
                ),
                "chromosome_heterozygosity": heterozygosity[:, 1:],
                "branch_cross_scale": cross_scale,
                "branch_attention_mean": diagnostic_contribution,
                "branch_attention_entropy": branch_entropy,
                "branch_environment_attention_entropy": environment_attention_entropy,
                "branch_environment_attention_mean": environment_attention_mean,
                "genetic_prediction_mean": genetic_prediction.mean(),
                "environment_prediction_mean": environment_prediction.mean(),
                "genome_cross_scale": zero,
                "genome_attention_mean": genome_mean.new_tensor(uniform),
                "genome_attention_std": zero,
                "genome_attention_max": genome_mean.new_tensor(uniform),
            }
            return prediction, auxiliary

    GEPNetComponentAblation.__name__ = "GEPNetComponentAblation"
    return GEPNetComponentAblation


def instantiate_component_ablation(
    *,
    architecture_dir: Path,
    args: Any,
    component_ablation: str,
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
):
    fusion = _load_architecture(architecture_dir)
    _configure_full_model(fusion, args)
    model_class = _ablation_class(fusion)
    model = model_class(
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
        disable_dominance=False,
        disable_heterozygosity=False,
        use_film=False,
        film_gamma_scale=args.film_gamma_scale,
        film_beta_scale=args.film_beta_scale,
        fusion_mode="concat_linear",
        component_ablation=component_ablation,
    ).to(device)
    return model, fusion


def architecture_audit(component_ablation: str) -> dict[str, Any]:
    component_ablation = component_ablation.upper()
    if component_ablation not in ABLATIONS:
        raise ValueError(component_ablation)
    return {
        "base_model": "GEPNet",
        "component_ablation": component_ablation,
        "fusion": "G + Linear(concat(GxE,D,H)); surviving D/H scale=1",
        "cross_attention": "bounded residual GQ/EKV unless NO_CA_ENT",
        "environment_head": "removed only for NO_ENV_HEAD",
        "full_model_retrained": False,
    }
