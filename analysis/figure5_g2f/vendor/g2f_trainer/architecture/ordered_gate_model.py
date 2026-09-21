#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_environment_holdout_joint_holdout_seed3407 (Fig5: D enabled)
"""Teacher-proposed order/gating ablations for V15-Dosage FIP Yield environment_holdout/joint_holdout.

Four controlled variants are implemented from two teacher-proposed pipelines:

1. ``shared_branchca_gated`` / ``shared_branchca_nogate``
   Shared branch-wise Environment Cross-Attention is applied independently to
   G-main, GxE, Dominance and Heterozygosity using ONE shared attention module.
   G-main is retained as the residual/main branch.  The other three adapted
   branches are either environment-gated or passed without the new gate, then
   fused before the Block Transformer.

2. ``gated_fusedca`` / ``nogate_fusedca``
   G-main is retained as the residual/main branch.  The other three branches
   are either environment-gated or passed without the new gate, fused with
   G-main, and the single fused token sequence then performs ONE Environment
   Cross-Attention before the Block Transformer.

All four variants use the same downstream path:
Block Transformer -> genome mean pooling -> separate genetic head + separate
Environment main-effect head.  Prediction is the sum of the two scalar heads.

The protected Job-15557 V15-A SNP/block encoders, train-only EMMAX priors,
chromosome-aware blocks, dominance and heterozygosity representations are not
modified.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


THIS_FILE = Path(__file__).resolve()
ORIGINAL_SCRIPT = THIS_FILE.with_name(
    "cross_attention_model.py"
)
if not ORIGINAL_SCRIPT.is_file():
    raise FileNotFoundError(f"Missing protected V15 source: {ORIGINAL_SCRIPT}")

_spec = importlib.util.spec_from_file_location(
    "v15_job15557_original_for_teacher_ordergate", ORIGINAL_SCRIPT
)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Unable to import protected V15 source: {ORIGINAL_SCRIPT}")
original = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = original
_spec.loader.exec_module(original)
if original.CFG.variant != "A":
    original.CFG = replace(original.CFG, variant="A")
base = original.base

ABLATION_MODES = (
    "shared_branchca_gated",
    "shared_branchca_nogate",
    "gated_fusedca",
    "nogate_fusedca",
)
SHARED_BRANCH_CA_MODES = ABLATION_MODES[:2]
FUSED_CA_MODES = ABLATION_MODES[2:]
GATED_MODES = ("shared_branchca_gated", "gated_fusedca")


def _zero_attention_output(attention: nn.MultiheadAttention) -> None:
    nn.init.zeros_(attention.out_proj.weight)
    if attention.out_proj.bias is not None:
        nn.init.zeros_(attention.out_proj.bias)


def _small_output_init(module: nn.Linear, std: float = 1e-3) -> None:
    nn.init.normal_(module.weight, mean=0.0, std=std)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class V15TeacherOrderGateTransformer(original.V15CrossAttentionTransformer):
    """Protected V15-A encoders with teacher-proposed CA/gate ordering."""

    NON_G_BRANCH_NAMES = ("GxE", "Dominance", "Heterozygosity")

    def __init__(
        self,
        *args: Any,
        ablation_mode: str,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
        **kwargs: Any,
    ) -> None:
        mode = str(ablation_mode).lower()
        env_dim_value = kwargs.get("env_dim")
        if env_dim_value is None:
            raise ValueError("env_dim must be supplied as a keyword argument")
        if mode not in ABLATION_MODES:
            raise ValueError(f"Unknown ablation_mode={mode!r}; expected {ABLATION_MODES}")

        super().__init__(
            *args,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            **kwargs,
        )
        if getattr(self, "v15_variant", None) != "A":
            raise RuntimeError("Teacher order/gate experiments require protected V15-A")

        self.ablation_mode = mode
        self.environment_feature_count = int(env_dim_value)
        self.environment_attention_heads = int(original.CFG.cross_attn_heads)
        self.cross_attention_dropout = float(original.CFG.cross_attn_dropout)
        self.use_new_non_g_gate = mode in GATED_MODES
        self.cross_attention_order = (
            "shared_branchwise_CA_then_gate_fusion"
            if mode in SHARED_BRANCH_CA_MODES
            else "gate_fusion_then_single_fused_CA"
        )
        self.g_main_is_ungated_residual = True
        self.separate_genetic_and_environment_heads = True
        architecture_names = {
            "shared_branchca_gated": "V15-Dosage-SharedBranchCA-ThenGatedFusion",
            "shared_branchca_nogate": "V15-Dosage-SharedBranchCA-ThenNoGateFusion",
            "gated_fusedca": "V15-Dosage-GatedFusion-ThenFusedCA",
            "nogate_fusedca": "V15-Dosage-NoGateFusion-ThenFusedCA",
        }
        self.ablation_architecture = architecture_names[mode]

        # Remove the inherited branch-fusion attention and inherited concat head.
        # The protected SNP/block encoders and heterozygosity token MLP remain.
        self.use_branch_cross_attention = False
        self.branch_query_mlp = None
        self.branch_cross_attention = None
        self.branch_cross_norm = None
        self.branch_cross_scale_logit = None
        self.gate_router = None  # replaced by the explicit three-branch gate below
        self.head = None

        # Environment feature tokens used as K,V in both teacher pipelines.
        self.environment_value_projection = nn.Linear(1, d_model)
        self.environment_feature_embedding = nn.Embedding(
            self.environment_feature_count, d_model
        )
        self.environment_token_norm = nn.LayerNorm(d_model)
        nn.init.trunc_normal_(self.environment_feature_embedding.weight, std=0.02)

        # The optional gate router is created LAST so that, after resetting the
        # same seed, every parameter shared by the gated and no-gate members of
        # a pair receives exactly the same initialization.
        self.non_g_gate_router = None

        self.teacher_fusion_norm = nn.LayerNorm(d_model)

        # Pipeline 1: ONE shared MHA is reused for all four branches.
        if mode in SHARED_BRANCH_CA_MODES:
            self.shared_branch_query_norm = nn.LayerNorm(d_model)
            self.shared_branch_environment_attention = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=self.environment_attention_heads,
                dropout=self.cross_attention_dropout,
                batch_first=True,
            )
            _zero_attention_output(self.shared_branch_environment_attention)
            self.shared_branch_scale_logit = nn.Parameter(
                original.bounded_scale_logit(
                    original.CFG.branch_residual_init,
                    original.CFG.branch_residual_max,
                )
            )
            self.fused_query_norm = None
            self.fused_environment_attention = None
            self.fused_cross_norm = None
            self.register_parameter("fused_cross_scale_logit", None)
        else:
            self.shared_branch_query_norm = None
            self.shared_branch_environment_attention = None
            self.register_parameter("shared_branch_scale_logit", None)

            # Pipeline 2: only the already-fused sequence queries Environment.
            self.fused_query_norm = nn.LayerNorm(d_model)
            self.fused_environment_attention = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=self.environment_attention_heads,
                dropout=self.cross_attention_dropout,
                batch_first=True,
            )
            _zero_attention_output(self.fused_environment_attention)
            self.fused_cross_norm = nn.LayerNorm(d_model)
            self.fused_cross_scale_logit = nn.Parameter(
                original.bounded_scale_logit(
                    original.CFG.branch_residual_init,
                    original.CFG.branch_residual_max,
                )
            )

        # Teacher-proposed additive decomposition of prediction.
        self.genetic_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.environment_main_effect_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        _small_output_init(self.environment_main_effect_head[-1], std=1e-3)

        # A single environment-conditioned gate for GxE, Dominance and
        # Heterozygosity.  2*sigmoid(logit) has range (0,2) and equals 1 at
        # zero initialization, so the gated model starts from its no-gate pair.
        if self.use_new_non_g_gate:
            # Preserve the global RNG state so gated/no-gate pair members use
            # identical downstream stochastic sequences during training.
            cpu_rng_state = torch.random.get_rng_state()
            self.non_g_gate_router = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, len(self.NON_G_BRANCH_NAMES)),
            )
            nn.init.zeros_(self.non_g_gate_router[-1].weight)
            nn.init.zeros_(self.non_g_gate_router[-1].bias)
            torch.random.set_rng_state(cpu_rng_state)

    def _environment_tokens(self, env_x: torch.Tensor) -> torch.Tensor:
        if env_x.ndim != 2 or env_x.shape[1] != self.environment_feature_count:
            raise ValueError(
                f"Environment shape mismatch: expected [B,{self.environment_feature_count}], "
                f"got {tuple(env_x.shape)}"
            )
        values = self.environment_value_projection(env_x.unsqueeze(-1))
        feature_ids = torch.arange(self.environment_feature_count, device=env_x.device)
        identities = self.environment_feature_embedding(feature_ids).unsqueeze(0)
        return self.environment_token_norm(values + identities)

    def _non_g_gates(
        self,
        env_context: torch.Tensor,
        position_context: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_new_non_g_gate:
            gates = torch.ones(
                (*env_context.shape[:2], len(self.NON_G_BRANCH_NAMES)),
                dtype=dtype,
                device=env_context.device,
            )
            return gates, gates.new_zeros(())

        router_input = torch.cat([env_context, position_context], dim=-1)
        # Keep the tiny router in FP32 under the outer AMP context.
        with torch.autocast(device_type=router_input.device.type, enabled=False):
            logits = self.non_g_gate_router(router_input.float())
            gates_fp32 = 2.0 * torch.sigmoid(logits)
            gate_l2 = (gates_fp32 - 1.0).square().mean()
        return gates_fp32.to(dtype=dtype), gate_l2

    @staticmethod
    def _fusion_diagnostics(gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        one = torch.ones((*gates.shape[:2], 1), dtype=gates.dtype, device=gates.device)
        contribution = torch.cat([one, gates], dim=-1)
        probability = contribution / contribution.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        entropy = -(probability.clamp_min(1e-8) * torch.log(probability.clamp_min(1e-8))).sum(dim=-1).mean()
        return probability.mean(dim=(0, 1)), entropy

    def _shared_branchwise_cross_attention(
        self,
        branch_list: list[torch.Tensor],
        environment_tokens: torch.Tensor,
        position_context: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = original.CFG.branch_residual_max * torch.sigmoid(
            self.shared_branch_scale_logit
        )
        adapted: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        means: list[torch.Tensor] = []
        for branch_index, branch in enumerate(branch_list):
            branch_type = self.branch_type_embedding.weight[branch_index].view(1, 1, -1)
            query = self.shared_branch_query_norm(
                branch + position_context + branch_type
            )
            output, weights = self.shared_branch_environment_attention(
                query=query,
                key=environment_tokens,
                value=environment_tokens,
                need_weights=True,
            )
            adapted.append(branch + scale * output)
            probability = weights.clamp_min(1e-8)
            entropies.append(-(probability * torch.log(probability)).sum(dim=-1).mean())
            means.append(weights.mean(dim=(0, 1)))
        return adapted, scale, torch.stack(entropies).mean(), torch.stack(means)

    def _single_fused_cross_attention(
        self,
        fused: torch.Tensor,
        environment_tokens: torch.Tensor,
        position_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        mean = weights.mean(dim=(0, 1)).unsqueeze(0).expand(
            len(self.BRANCH_NAMES), -1
        )
        return tokens, scale, entropy, mean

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
        scaled_heterozygosity_tokens = heterozygosity_scale * heterozygosity_tokens

        env = self.env_mlp(env_x)
        block_context = self.pos_embedding + self.chrom_embedding(
            self.block_chrom_ids
        ).unsqueeze(0)
        env_context = env.unsqueeze(1).expand(-1, self.n_tokens, -1)
        position_context = block_context.expand(batch_size, -1, -1)
        environment_tokens = self._environment_tokens(env_x)

        gates, gate_l2 = self._non_g_gates(
            env_context, position_context, g_tokens.dtype
        )
        branch_list = [
            g_tokens,
            gxe_tokens,
            scaled_dominance_tokens,
            scaled_heterozygosity_tokens,
        ]

        if self.ablation_mode in SHARED_BRANCH_CA_MODES:
            adapted, cross_scale, env_attention_entropy, env_attention_mean = (
                self._shared_branchwise_cross_attention(
                    branch_list, environment_tokens, position_context
                )
            )
            # G-main is the ungated residual/main branch.  Only GxE/D/H use gates.
            fused = (
                adapted[0]
                + gates[..., 0:1] * adapted[1]
                + gates[..., 1:2] * adapted[2]
                + gates[..., 2:3] * adapted[3]
            )
            tokens = self.teacher_fusion_norm(fused)
        else:
            # Gate (or no gate) first, fuse once, then one fused Environment CA.
            fused = (
                branch_list[0]
                + gates[..., 0:1] * branch_list[1]
                + gates[..., 1:2] * branch_list[2]
                + gates[..., 2:3] * branch_list[3]
            )
            fused = self.teacher_fusion_norm(fused)
            tokens, cross_scale, env_attention_entropy, env_attention_mean = (
                self._single_fused_cross_attention(
                    fused, environment_tokens, position_context
                )
            )

        branch_attention_mean, branch_attention_entropy = self._fusion_diagnostics(gates)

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
        environment_prediction = self.environment_main_effect_head(env).squeeze(1)
        prediction = genetic_prediction + environment_prediction

        alpha = gates[..., 0]
        genome_cross_scale = genome_mean.new_zeros(())
        uniform_block_attention = 1.0 / max(self.n_tokens, 1)
        aux = {
            "alpha": alpha,
            "alpha_mean": alpha.mean(),
            "alpha_std": alpha.std(unbiased=False),
            "alpha_min": alpha.min(),
            "alpha_max": alpha.max(),
            "gate_l2": gate_l2,
            "non_g_gate_mean": gates.mean(dim=(0, 1)),
            "dominance_scale": dominance_scale,
            "heterozygosity_scale": heterozygosity_scale,
            "global_heterozygosity": heterozygosity[:, 0],
            "chromosome_heterozygosity": heterozygosity[:, 1:],
            "branch_cross_scale": cross_scale,
            "branch_attention_mean": branch_attention_mean,
            "branch_attention_entropy": branch_attention_entropy,
            "branch_environment_attention_entropy": env_attention_entropy,
            "branch_environment_attention_mean": env_attention_mean,
            "genetic_prediction_mean": genetic_prediction.mean(),
            "environment_prediction_mean": environment_prediction.mean(),
            "genome_cross_scale": genome_cross_scale,
            "genome_attention_mean": genome_mean.new_tensor(uniform_block_attention),
            "genome_attention_std": genome_mean.new_zeros(()),
            "genome_attention_max": genome_mean.new_tensor(uniform_block_attention),
        }
        return prediction, aux


def instantiate_model_teacher_ordergate(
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
    ablation_mode: str,
) -> V15TeacherOrderGateTransformer:
    return V15TeacherOrderGateTransformer(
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
        ablation_mode=ablation_mode,
    ).to(device)


def run_epoch_v15_teacher_ordergate(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    train: bool,
    y_mean: float,
    y_std: float,
    use_amp: bool,
    pcc_loss_weight: float,
    within_env_weight: float,
    rank_weight: float,
    gate_l2_weight: float,
    min_group_size: int,
    rmse_weight: float = 0.5,
):
    """V15 loss = w_pcc * MacroPCC + w_rmse * standardized MSE (grid-tunable).

    Within-env centered MSE / pairwise rank / gate-L2 are still computed for
    diagnostics but do NOT contribute to the training loss.
    """
    model.train(train)
    total_keys = [
        "loss",
        "mse",
        "pcc_loss",
        "within_env",
        "rank",
        "gate_l2",
        "alpha_mean",
        "alpha_std",
        "alpha_min",
        "alpha_max",
        "dominance_scale",
        "heterozygosity_scale",
        "global_heterozygosity",
        "branch_cross_scale",
        "branch_attention_entropy",
        "branch_environment_attention_entropy",
        "branch_weight_G_main",
        "branch_weight_GxE",
        "branch_weight_Dominance",
        "branch_weight_Heterozygosity",
        "genetic_prediction_mean",
        "environment_prediction_mean",
        "genome_cross_scale",
        "genome_attention_std",
        "genome_attention_max",
    ]
    totals = {key: [] for key in total_keys}
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for snp_x, env_x, y, env_ids in loader:
        snp_x = snp_x.to(device, non_blocking=True)
        env_x = env_x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        env_ids = env_ids.to(device, non_blocking=True)
        normalized_target = (y - y_mean) / y_std
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            normalized_prediction, aux = model(snp_x, env_x)
            global_mse = F.mse_loss(normalized_prediction, normalized_target)
            macro_pcc = original.macro_pcc_loss_torch(
                normalized_prediction,
                normalized_target,
                env_ids,
                min_group_size=original.CFG.macro_pcc_min_group_size,
            )
            centered_mse = base.within_environment_centered_mse(
                normalized_prediction, normalized_target, env_ids, min_group_size=2
            )
            rank_loss = base.within_environment_pairwise_rank_loss(
                normalized_prediction,
                normalized_target,
                env_ids,
                min_group_size=min_group_size,
            )
            gate_l2 = aux["gate_l2"]
            loss = (
                pcc_loss_weight * macro_pcc
                + rmse_weight * global_mse
            )

        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

        branch_weights = aux["branch_attention_mean"]
        values = {
            "loss": loss,
            "mse": global_mse,
            "pcc_loss": macro_pcc,
            "within_env": centered_mse,
            "rank": rank_loss,
            "gate_l2": gate_l2,
            "alpha_mean": aux["alpha_mean"],
            "alpha_std": aux["alpha_std"],
            "alpha_min": aux["alpha_min"],
            "alpha_max": aux["alpha_max"],
            "dominance_scale": aux["dominance_scale"],
            "heterozygosity_scale": aux["heterozygosity_scale"],
            "global_heterozygosity": aux["global_heterozygosity"].mean(),
            "branch_cross_scale": aux["branch_cross_scale"],
            "branch_attention_entropy": aux["branch_attention_entropy"],
            "branch_environment_attention_entropy": aux[
                "branch_environment_attention_entropy"
            ],
            "branch_weight_G_main": branch_weights[0],
            "branch_weight_GxE": branch_weights[1],
            "branch_weight_Dominance": branch_weights[2],
            "branch_weight_Heterozygosity": branch_weights[3],
            "genetic_prediction_mean": aux["genetic_prediction_mean"],
            "environment_prediction_mean": aux["environment_prediction_mean"],
            "genome_cross_scale": aux["genome_cross_scale"],
            "genome_attention_std": aux["genome_attention_std"],
            "genome_attention_max": aux["genome_attention_max"],
        }
        for key, value in values.items():
            totals[key].append(base.safe_float(value))

        predictions.append(
            normalized_prediction.detach().cpu().numpy() * y_std + y_mean
        )
        targets.append(y.detach().cpu().numpy())

    if not targets:
        raise RuntimeError("DataLoader returned no batches")
    statistics = {
        key: float(np.mean(value)) if value else float("nan")
        for key, value in totals.items()
    }
    return statistics, np.concatenate(targets), np.concatenate(predictions)
