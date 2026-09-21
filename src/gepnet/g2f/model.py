#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
from typing import Any
from dataclasses import replace
import sys
import numpy as np
import torch
import torch.nn as nn

MODEL_MODE = "FULL"

def _load(architecture_dir: Path):
    architecture_dir = Path(architecture_dir).resolve()
    if str(architecture_dir) not in sys.path:
        sys.path.insert(0, str(architecture_dir))
    import fusion_model as fusion
    return fusion

def _configure_base(fusion: Any, args: Any):
    fusion.original.CFG = replace(
        fusion.original.CFG,
        variant="A",
        disable_g_main_branch=False,
        disable_gxe_branch=False,
    )
    args.disable_dominance = False
    args.disable_heterozygosity = False

def _class_for(fusion: Any):
    original = fusion.original
    base_cls = fusion.V15FusionAblationTransformer

    class GEPNetG2FLD16815(base_cls):
        def __init__(self, *a: Any, **kw: Any):
            self.ablation = MODEL_MODE
            super().__init__(*a, **kw)

            # GEPNet: D/H are fixed at 1.0, CA is V15 learned bounded residual.
            if getattr(self, "dominance_scale_logit", None) is not None:
                self.dominance_scale_logit.requires_grad_(False)
            if getattr(self, "heterozygosity_scale_logit", None) is not None:
                self.heterozygosity_scale_logit.requires_grad_(False)
            if self.fused_environment_attention is None or self.fused_cross_scale_logit is None:
                raise RuntimeError("GEPNet requires fused environment Cross-Attention")
            self.fused_cross_scale_logit.requires_grad_(True)

            # Metadata expected by the active FIP teacher-ordergate training common.
            self.ablation_mode = "nogate_fusedca"
            self.ablation_architecture = "GEPNet-FULL-LD16815"
            self.cross_attention_order = "fusion_then_single_fused_environment_CA"
            self.use_new_non_g_gate = False
            self.g_main_is_ungated_residual = True

        @property
        def remove_g(self): return False
        @property
        def remove_gxe(self): return False
        @property
        def remove_d(self): return False
        @property
        def remove_h(self): return False
        @property
        def remove_ca(self): return False
        @property
        def remove_env_head(self): return False

        def _gepnet_ca(self, fused, environment_tokens, position_context):
            query = self.fused_query_norm(fused + position_context)
            output, weights = self.fused_environment_attention(
                query=query, key=environment_tokens, value=environment_tokens,
                need_weights=True,
            )
            scale = original.CFG.branch_residual_max * torch.sigmoid(
                self.fused_cross_scale_logit
            )
            tokens = self.fused_cross_norm(fused + scale * output)
            p = weights.clamp_min(1e-8)
            entropy = -(p * torch.log(p)).sum(dim=-1).mean()
            mean = weights.mean(dim=(0,1)).unsqueeze(0).expand(len(self.BRANCH_NAMES), -1)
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

            dominance_blocks, heterozygosity = self._dominance_and_heterozygosity(blocks)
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

            # Exact GEPNet fixed D/H scale for surviving branches.
            dominance_scale = blocks.new_zeros(()) if self.remove_d else blocks.new_ones(())
            heterozygosity_scale = blocks.new_zeros(()) if self.remove_h else blocks.new_ones(())

            block_context = self.pos_embedding + self.chrom_embedding(
                self.block_chrom_ids
            ).unsqueeze(0)
            position_context = block_context.expand(batch_size, -1, -1)

            branch_list = [g_tokens, gxe_tokens, dominance_tokens, heterozygosity_tokens]
            fused, branch_contribution = self._fuse_branches(branch_list)
            fused = self.teacher_fusion_norm(fused)

            if self.remove_ca:
                # Ablation 2: remove CA + environment-token (ENT) path.
                # The already-normalized FGT is sent directly into self-attention.
                tokens = fused
                cross_scale = fused.new_zeros(())
                env_attention_entropy = fused.new_zeros(())
                env_attention_mean = fused.new_zeros((len(self.BRANCH_NAMES), self.n_tokens))
            else:
                environment_tokens = self._environment_tokens(env_x)
                tokens, cross_scale, env_attention_entropy, env_attention_mean = (
                    self._gepnet_ca(fused, environment_tokens, position_context)
                )

            tokens = tokens + block_context
            tokens = self.transformer(tokens)
            genome_mean = self.genome_norm(tokens.mean(dim=1))

            if self.remove_h:
                genome_augmented = genome_mean
            else:
                heterozygosity_embedding = self.heterozygosity_mlp(
                    heterozygosity.to(dtype=genome_mean.dtype)
                )
                # Exact GEPNet global H residual = 1.0
                genome_augmented = genome_mean + heterozygosity_embedding

            genetic_prediction = self.genetic_head(genome_augmented).squeeze(1)

            if self.remove_env_head:
                environment_prediction = genetic_prediction.new_zeros(genetic_prediction.shape)
                prediction = genetic_prediction
            else:
                env = self.env_mlp(env_x)
                environment_prediction = self.environment_main_effect_head(env).squeeze(1)
                prediction = genetic_prediction + environment_prediction

            # Diagnostics: mask removed genetic branches so summaries do not report
            # a nonzero structural strength for a branch whose tensor is identically zero.
            mask = branch_contribution.new_tensor([
                0.0 if self.remove_g else 1.0,
                0.0 if self.remove_gxe else 1.0,
                0.0 if self.remove_d else 1.0,
                0.0 if self.remove_h else 1.0,
            ])
            diag = branch_contribution * mask
            if float(diag.sum().detach().cpu()) > 0:
                diag = diag / diag.sum().clamp_min(1e-8)

            alpha = diag[1].expand(batch_size, self.n_tokens)
            p = diag.clamp_min(1e-8)
            branch_entropy = -(p * torch.log(p)).sum()
            zero = genome_mean.new_zeros(())
            uniform = 1.0 / max(self.n_tokens, 1)
            aux = {
                "alpha": alpha,
                "alpha_mean": alpha.mean(),
                "alpha_std": alpha.std(unbiased=False),
                "alpha_min": alpha.min(),
                "alpha_max": alpha.max(),
                "gate_l2": zero,
                "non_g_gate_mean": diag[1:],
                "dominance_scale": dominance_scale,
                "heterozygosity_scale": heterozygosity_scale,
                "global_heterozygosity": heterozygosity[:,0] if not self.remove_h else torch.zeros_like(heterozygosity[:,0]),
                "chromosome_heterozygosity": heterozygosity[:,1:],
                "branch_cross_scale": cross_scale,
                "branch_attention_mean": diag,
                "branch_attention_entropy": branch_entropy,
                "branch_environment_attention_entropy": env_attention_entropy,
                "branch_environment_attention_mean": env_attention_mean,
                "genetic_prediction_mean": genetic_prediction.mean(),
                "environment_prediction_mean": environment_prediction.mean(),
                "genome_cross_scale": zero,
                "genome_attention_mean": genome_mean.new_tensor(uniform),
                "genome_attention_std": zero,
                "genome_attention_max": genome_mean.new_tensor(uniform),
            }
            return prediction, aux

    GEPNetG2FLD16815.__name__ = "GEPNetG2FLD16815"
    return GEPNetG2FLD16815

def instantiate_gepnet_full(
    *, architecture_dir: Path, args: Any, n_snps: int, env_dim: int,
    g_weight: np.ndarray, gxe_weight: np.ndarray, block_starts: np.ndarray,
    block_ends: np.ndarray, block_chrom_ids: np.ndarray, n_chromosomes: int,
    snp_mean: np.ndarray|None, snp_std: np.ndarray|None, device: torch.device,
):
    fusion = _load(architecture_dir)
    _configure_base(fusion, args)
    cls = _class_for(fusion)
    model = cls(
        n_snps=n_snps, env_dim=env_dim, g_weight=g_weight, gxe_weight=gxe_weight,
        block_starts=block_starts, block_ends=block_ends,
        block_chrom_ids=block_chrom_ids, n_chromosomes=n_chromosomes,
        snp_mean=snp_mean, snp_std=snp_std,
        snp_standardized=not args.no_snp_standardize,
        block_size=args.block_size, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, dropout=args.dropout,
        base_gxe_scale=args.base_gxe_scale, gate_delta=args.gate_delta,
        dominance_mode=args.resolved_dominance_mode,
        dominance_init_scale=args.dominance_init_scale,
        dominance_max_scale=args.dominance_max_scale,
        heterozygosity_init_scale=args.heterozygosity_init_scale,
        heterozygosity_max_scale=args.heterozygosity_max_scale,
        disable_dominance=False, disable_heterozygosity=False,
        use_film=False, film_gamma_scale=args.film_gamma_scale,
        film_beta_scale=args.film_beta_scale, fusion_mode="concat_linear",
    ).to(device)
    return model, fusion

def architecture_audit() -> dict[str, Any]:
    return {
        "base_model":"GEPNet",
        "model_mode":"FULL",
        "fusion":"FGT = G + Linear(concat(GxE,D,H)); D/H scale=1",
        "ca":"V15 learned bounded residual; FGT is Q and E is K/V",
        "environment_head":"enabled; y_hat = y_G + y_E",
        "loss":"paired PCC/MSE validation search",
        "snp_panel":"exact GE-BiFormer G2F LD16815",
        "full_gepnet_retrained":True,
    }


def patch_g2f_base(*, architecture_dir: Path, args: Any):
    """Patch the established trainer to instantiate full GEPNet on LD16815."""
    fusion = _load(architecture_dir)
    _configure_base(fusion, args)
    base = fusion.original.base

    def factory(
        args, n_snps, env_dim, g_weight, gxe_weight, block_starts, block_ends,
        block_chrom_ids, n_chromosomes, snp_mean, snp_std, device,
    ):
        model, _ = instantiate_gepnet_full(
            architecture_dir=architecture_dir,
            args=args,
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
            device=device,
        )
        return model

    base.instantiate_model = factory
    from training_epoch import run_epoch_gepnet
    base.run_epoch_v13 = run_epoch_gepnet
    print("GEPNet G2F MODEL=FULL SAME_PANEL=LD16815", flush=True)
    print("GEPNet: G/FGT is Q; E is K/V; V15 bounded residual CA", flush=True)
    print("LOSS: 1.5*MacroPCC + 0.5*MSE only", flush=True)
    return base
