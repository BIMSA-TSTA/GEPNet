#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_env_g_and_e_seed3407 (Fig5: D enabled)
from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Load the underlying V13/V14-D workflow.
# ============================================================

THIS_FILE = Path(__file__).resolve()
BASE_SCRIPT = THIS_FILE.with_name(
    "base_genotype_model.py"
)

if not BASE_SCRIPT.is_file():
    raise FileNotFoundError(
        "Cannot find the V13 base script: \n"
        f"{BASE_SCRIPT}\n"
        "V15 reuses preprocessing, pseudo-joint holdout, and refitting from this script."
    )

spec = importlib.util.spec_from_file_location(
    "v15_base_workflow",
    BASE_SCRIPT,
)

if spec is None or spec.loader is None:
    raise ImportError(
        f"Cannot import the base script: {BASE_SCRIPT}"
    )

base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


# ============================================================
# V15-specific parameters
# Remove handled arguments from sys.argv before running the base parser.
# ============================================================

def pop_cli_option(
    name: str,
    default: Any,
    cast,
):
    for index in range(1, len(sys.argv)):
        token = sys.argv[index]

        if token == name:
            if index + 1 >= len(sys.argv):
                raise ValueError(
                    f"Missing value for {name}"
                )

            value = sys.argv[index + 1]
            del sys.argv[index:index + 2]
            return cast(value)

        prefix = name + "="

        if token.startswith(prefix):
            value = token[len(prefix):]
            del sys.argv[index]
            return cast(value)

    return default


@dataclass(frozen=True)
class V15Config:
    variant: str

    cross_attn_heads: int
    cross_attn_dropout: float

    branch_residual_init: float
    branch_residual_max: float

    genome_cross_residual_init: float
    genome_cross_residual_max: float

    global_mse_weight: float
    macro_pcc_min_group_size: int

    disable_gxe_branch: bool
    disable_g_main_branch: bool


CFG = V15Config(
    variant=pop_cli_option(
        "--v15-variant",
        "C",
        str,
    ).upper(),

    cross_attn_heads=pop_cli_option(
        "--cross-attn-heads",
        4,
        int,
    ),

    cross_attn_dropout=pop_cli_option(
        "--cross-attn-dropout",
        0.15,
        float,
    ),

    branch_residual_init=pop_cli_option(
        "--branch-residual-init",
        0.05,
        float,
    ),

    branch_residual_max=pop_cli_option(
        "--branch-residual-max",
        0.25,
        float,
    ),

    genome_cross_residual_init=pop_cli_option(
        "--genome-cross-residual-init",
        0.05,
        float,
    ),

    genome_cross_residual_max=pop_cli_option(
        "--genome-cross-residual-max",
        0.25,
        float,
    ),

    global_mse_weight=pop_cli_option(
        "--global-mse-weight",
        0.10,
        float,
    ),

    macro_pcc_min_group_size=pop_cli_option(
        "--macro-pcc-min-group-size",
        3,
        int,
    ),

    disable_gxe_branch=bool(
        pop_cli_option(
            "--disable-gxe-branch",
            0,
            int,
        )
    ),

    disable_g_main_branch=bool(
        pop_cli_option(
            "--disable-g-main-branch",
            0,
            int,
        )
    ),
)

if CFG.variant not in {"A", "B", "C"}:
    raise ValueError(
        "--v15-variant must be A, B, or C"
    )

if CFG.cross_attn_heads <= 0:
    raise ValueError(
        "--cross-attn-heads must be positive"
    )

if not 0.0 <= CFG.cross_attn_dropout < 1.0:
    raise ValueError(
        "--cross-attn-dropout must be in [0, 1)"
    )

if CFG.global_mse_weight < 0:
    raise ValueError(
        "--global-mse-weight cannot be negative"
    )


def bounded_scale_logit(
    initial_scale: float,
    maximum_scale: float,
) -> torch.Tensor:
    if not 0.0 < initial_scale < maximum_scale:
        raise ValueError(
            "The initial residual scale must satisfy: "
            "0 < initial_scale < maximum_scale"
        )

    probability = initial_scale / maximum_scale
    probability = min(
        max(probability, 1e-5),
        1.0 - 1e-5,
    )

    value = math.log(
        probability / (1.0 - probability)
    )

    return torch.tensor(
        value,
        dtype=torch.float32,
    )


# ============================================================
# V15 model
# ============================================================

class V15CrossAttentionTransformer(
    base.AdditiveDominanceHeterozygosityTransformer
):
    """
    V15-A:
        Environment-conditioned four-branch cross-attention
        + original final concatenation

    V15-B:
        Original four-branch fusion
        + Environment-to-Genome Cross-Attention

    V15-C:
        Both cross-attention stages are enabled

    First stage: 
        Q = environment + chromosome/block context
        K,V = main genetic, GxE, dominance, and heterozygosity branches

    Second stage: 
        Q = environment token
        K,V = genome block tokens
    """

    BRANCH_NAMES = (
        "G_main",
        "GxE",
        "Dominance",
        "Heterozygosity",
    )

    def __init__(
        self,
        *args,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            **kwargs,
        )

        self.v15_variant = CFG.variant
        self.d_model_v15 = int(d_model)

        self.use_branch_cross_attention = (
            CFG.variant in {"A", "C"}
        )

        self.use_genome_cross_attention = (
            CFG.variant in {"B", "C"}
        )

        if d_model % CFG.cross_attn_heads != 0:
            raise ValueError(
                f"d_model={d_model} is not divisible by "
                f"cross_attn_heads={CFG.cross_attn_heads}"
            )

        # ----------------------------------------------------
        # First stage: Environment-conditioned four-branch cross-attention
        # ----------------------------------------------------

        if self.use_branch_cross_attention:
            self.branch_type_embedding = nn.Embedding(
                len(self.BRANCH_NAMES),
                d_model,
            )

            nn.init.trunc_normal_(
                self.branch_type_embedding.weight,
                std=0.02,
            )

            self.branch_query_mlp = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(
                    CFG.cross_attn_dropout
                ),
                nn.Linear(d_model, d_model),
            )

            self.branch_cross_attention = (
                nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=CFG.cross_attn_heads,
                    dropout=CFG.cross_attn_dropout,
                    batch_first=True,
                )
            )

            # Initialize close to the V14-D configuration.
            nn.init.zeros_(
                self.branch_cross_attention.out_proj.weight
            )

            if (
                self.branch_cross_attention
                .out_proj.bias is not None
            ):
                nn.init.zeros_(
                    self.branch_cross_attention
                    .out_proj.bias
                )

            self.branch_cross_norm = nn.LayerNorm(
                d_model
            )

            self.branch_cross_scale_logit = (
                nn.Parameter(
                    bounded_scale_logit(
                        CFG.branch_residual_init,
                        CFG.branch_residual_max,
                    )
                )
            )

            if not self.disable_heterozygosity:
                heterozygosity_hidden = max(
                    16,
                    d_model // 2,
                )

                # Use the following features for each block:
                # [genome-wide heterozygosity, chromosome heterozygosity]
                self.heterozygosity_block_mlp = (
                    nn.Sequential(
                        nn.Linear(
                            2,
                            heterozygosity_hidden,
                        ),
                        nn.LayerNorm(
                            heterozygosity_hidden
                        ),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(
                            heterozygosity_hidden,
                            d_model,
                        ),
                    )
                )
            else:
                self.heterozygosity_block_mlp = None

        else:
            self.branch_type_embedding = None
            self.branch_query_mlp = None
            self.branch_cross_attention = None
            self.branch_cross_norm = None
            self.heterozygosity_block_mlp = None

            self.register_parameter(
                "branch_cross_scale_logit",
                None,
            )

        # ----------------------------------------------------
        # Second stage: The environment queries all genomic blocks.
        # ----------------------------------------------------

        if self.use_genome_cross_attention:
            self.genome_query_norm = nn.LayerNorm(
                d_model
            )

            self.genome_key_norm = nn.LayerNorm(
                d_model
            )

            self.genome_cross_attention = (
                nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=CFG.cross_attn_heads,
                    dropout=CFG.cross_attn_dropout,
                    batch_first=True,
                )
            )

            nn.init.zeros_(
                self.genome_cross_attention.out_proj.weight
            )

            if (
                self.genome_cross_attention
                .out_proj.bias is not None
            ):
                nn.init.zeros_(
                    self.genome_cross_attention
                    .out_proj.bias
                )

            self.genome_cross_norm = nn.LayerNorm(
                d_model
            )

            self.genome_cross_scale_logit = (
                nn.Parameter(
                    bounded_scale_logit(
                        CFG.genome_cross_residual_init,
                        CFG.genome_cross_residual_max,
                    )
                )
            )

            # The production configuration disables FiLM.
            # Keep support for compatible configurations.
            if self.use_film:
                final_head_dim = d_model * 4
            else:
                final_head_dim = d_model * 3

            self.head = nn.Sequential(
                nn.Linear(
                    final_head_dim,
                    d_model * 2,
                ),
                nn.LayerNorm(
                    d_model * 2
                ),
                nn.GELU(),
                nn.Dropout(dropout),

                nn.Linear(
                    d_model * 2,
                    d_model,
                ),
                nn.GELU(),
                nn.Dropout(dropout),

                nn.Linear(
                    d_model,
                    1,
                ),
            )

        else:
            self.genome_query_norm = None
            self.genome_key_norm = None
            self.genome_cross_attention = None
            self.genome_cross_norm = None

            self.register_parameter(
                "genome_cross_scale_logit",
                None,
            )

    def _make_heterozygosity_block_tokens(
        self,
        heterozygosity: torch.Tensor,
        reference_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.disable_heterozygosity
            or self.heterozygosity_block_mlp is None
        ):
            return torch.zeros_like(
                reference_tokens
            )

        global_rate = heterozygosity[
            :,
            0:1,
        ]

        chromosome_rates = heterozygosity[
            :,
            1:,
        ]

        token_chromosome_rates = (
            chromosome_rates[
                :,
                self.block_chrom_ids,
            ]
        )

        expanded_global_rate = global_rate.expand(
            -1,
            self.n_tokens,
        )

        features = torch.stack(
            [
                expanded_global_rate,
                token_chromosome_rates,
            ],
            dim=-1,
        )

        return self.heterozygosity_block_mlp(
            features.to(
                dtype=reference_tokens.dtype
            )
        )

    def forward(
        self,
        snp_x: torch.Tensor,
        env_x: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        batch_size = snp_x.shape[0]

        # ----------------------------------------------------
        # Three SNP block representations
        # ----------------------------------------------------

        blocks = self._make_chromosome_blocks(
            snp_x
        )

        g_tokens = self.block_mlp(
            blocks
            * self.g_block_weight.unsqueeze(0)
        )

        if CFG.disable_g_main_branch:
            g_tokens = torch.zeros_like(g_tokens)

        gxe_tokens = self.block_mlp(
            blocks
            * self.gxe_block_weight.unsqueeze(0)
        )

        dominance_blocks, heterozygosity = (
            self._dominance_and_heterozygosity(
                blocks
            )
        )

        if self.disable_dominance:
            dominance_scale = (
                blocks.new_zeros(())
            )

            dominance_tokens = (
                torch.zeros_like(g_tokens)
            )
        else:
            dominance_scale = (
                self.dominance_max_scale
                * torch.sigmoid(
                    self.dominance_scale_logit
                )
            )

            dominance_tokens = (
                self.dominance_block_mlp(
                    dominance_blocks.to(
                        dtype=blocks.dtype
                    )
                )
            )

        if self.disable_heterozygosity:
            heterozygosity_scale = (
                blocks.new_zeros(())
            )
        else:
            heterozygosity_scale = (
                self.heterozygosity_max_scale
                * torch.sigmoid(
                    self.heterozygosity_scale_logit
                )
            )

        # ----------------------------------------------------
        # Environmental encoding and the original dynamic GxE gate
        # ----------------------------------------------------

        env = self.env_mlp(env_x)

        block_context = (
            self.pos_embedding
            + self.chrom_embedding(
                self.block_chrom_ids
            ).unsqueeze(0)
        )

        env_context = env.unsqueeze(1).expand(
            -1,
            self.n_tokens,
            -1,
        )

        position_context = (
            block_context.expand(
                batch_size,
                -1,
                -1,
            )
        )

        gate_input = torch.cat(
            [
                env_context,
                position_context,
            ],
            dim=-1,
        )

        gate_logit = self.gate_router(
            gate_input
        ).squeeze(-1)

        alpha = (
            self.base_gxe_scale
            + self.gate_delta
            * torch.tanh(gate_logit)
        )

        if CFG.disable_gxe_branch:
            alpha = torch.zeros_like(alpha)
            gxe_tokens = torch.zeros_like(gxe_tokens)

        scaled_gxe_tokens = (
            alpha.unsqueeze(-1)
            * gxe_tokens
        )

        scaled_dominance_tokens = (
            dominance_scale
            * dominance_tokens
        )

        # Use the original V14-D fusion as the backbone.
        baseline_fused_tokens = (
            g_tokens
            + scaled_gxe_tokens
            + scaled_dominance_tokens
        )

        branch_attention_mean = (
            g_tokens.new_full(
                (len(self.BRANCH_NAMES),),
                0.25,
            )
        )

        branch_attention_entropy = (
            g_tokens.new_zeros(())
        )

        branch_cross_scale = (
            g_tokens.new_zeros(())
        )

        # ----------------------------------------------------
        # First-stage cross-attention
        # ----------------------------------------------------

        if self.use_branch_cross_attention:
            heterozygosity_tokens = (
                self._make_heterozygosity_block_tokens(
                    heterozygosity,
                    g_tokens,
                )
            )

            scaled_heterozygosity_tokens = (
                heterozygosity_scale
                * heterozygosity_tokens
            )

            branch_tokens = torch.stack(
                [
                    g_tokens,
                    scaled_gxe_tokens,
                    scaled_dominance_tokens,
                    scaled_heterozygosity_tokens,
                ],
                dim=2,
            )

            branch_type_embedding = (
                self.branch_type_embedding.weight
                .view(
                    1,
                    1,
                    len(self.BRANCH_NAMES),
                    self.d_model_v15,
                )
            )

            branch_tokens = (
                branch_tokens
                + branch_type_embedding
            )

            branch_query = (
                self.branch_query_mlp(
                    torch.cat(
                        [
                            env_context,
                            position_context,
                        ],
                        dim=-1,
                    )
                )
            )

            # [B,T,1,D] -> [B*T,1,D]
            branch_query_flat = (
                branch_query.reshape(
                    batch_size
                    * self.n_tokens,
                    1,
                    self.d_model_v15,
                )
            )

            # [B,T,4,D] -> [B*T,4,D]
            branch_tokens_flat = (
                branch_tokens.reshape(
                    batch_size
                    * self.n_tokens,
                    len(self.BRANCH_NAMES),
                    self.d_model_v15,
                )
            )

            disabled_branch_mask = torch.zeros(
                (
                    batch_size
                    * self.n_tokens,
                    len(self.BRANCH_NAMES),
                ),
                dtype=torch.bool,
                device=snp_x.device,
            )

            if CFG.disable_g_main_branch:
                disabled_branch_mask[:, 0] = True

            if CFG.disable_gxe_branch:
                disabled_branch_mask[:, 1] = True

            if self.disable_dominance:
                disabled_branch_mask[:, 2] = True

            if self.disable_heterozygosity:
                disabled_branch_mask[:, 3] = True

            (
                branch_cross_output,
                branch_attention_weights,
            ) = self.branch_cross_attention(
                query=branch_query_flat,
                key=branch_tokens_flat,
                value=branch_tokens_flat,
                key_padding_mask=(
                    disabled_branch_mask
                ),
                need_weights=True,
            )

            branch_cross_output = (
                branch_cross_output.reshape(
                    batch_size,
                    self.n_tokens,
                    self.d_model_v15,
                )
            )

            branch_attention_weights = (
                branch_attention_weights
                .reshape(
                    batch_size,
                    self.n_tokens,
                    len(self.BRANCH_NAMES),
                )
            )

            branch_cross_scale = (
                CFG.branch_residual_max
                * torch.sigmoid(
                    self.branch_cross_scale_logit
                )
            )

            fused_tokens = (
                baseline_fused_tokens
                + branch_cross_scale
                * branch_cross_output
            )

            tokens = self.branch_cross_norm(
                fused_tokens
            )

            branch_attention_mean = (
                branch_attention_weights.mean(
                    dim=(0, 1)
                )
            )

            probability = (
                branch_attention_weights
                .clamp_min(1e-8)
            )

            branch_attention_entropy = (
                -(
                    probability
                    * torch.log(probability)
                )
                .sum(dim=-1)
                .mean()
            )

        else:
            tokens = self.fusion_norm(
                baseline_fused_tokens
            )

        # ----------------------------------------------------
        # Genomic-block transformer
        # ----------------------------------------------------

        tokens = tokens + block_context
        tokens = self.transformer(tokens)

        genome_mean = self.genome_norm(
            tokens.mean(dim=1)
        )

        # Retain the V14-D global heterozygosity residual.
        if self.disable_heterozygosity:
            genome_augmented = genome_mean
        else:
            heterozygosity_embedding = (
                self.heterozygosity_mlp(
                    heterozygosity.to(
                        dtype=genome_mean.dtype
                    )
                )
            )

            genome_augmented = (
                genome_mean
                + heterozygosity_scale
                * heterozygosity_embedding
            )

        genome_cross_scale = (
            genome_mean.new_zeros(())
        )

        genome_attention_mean = (
            genome_mean.new_tensor(
                1.0 / max(
                    self.n_tokens,
                    1,
                )
            )
        )

        genome_attention_std = (
            genome_mean.new_zeros(())
        )

        genome_attention_max = (
            genome_mean.new_tensor(
                1.0 / max(
                    self.n_tokens,
                    1,
                )
            )
        )

        # ----------------------------------------------------
        # Second-stage cross-attention
        # ----------------------------------------------------

        if self.use_genome_cross_attention:
            genome_query = (
                self.genome_query_norm(env)
                .unsqueeze(1)
            )

            genome_keys = (
                self.genome_key_norm(tokens)
            )

            (
                genome_cross_output,
                genome_attention_weights,
            ) = self.genome_cross_attention(
                query=genome_query,
                key=genome_keys,
                value=genome_keys,
                need_weights=True,
            )

            genome_cross_output = (
                self.genome_cross_norm(
                    genome_cross_output.squeeze(1)
                )
            )

            genome_cross_scale = (
                CFG.genome_cross_residual_max
                * torch.sigmoid(
                    self.genome_cross_scale_logit
                )
            )

            environment_conditioned_genome = (
                genome_cross_scale
                * genome_cross_output
            )

            genome_attention_weights = (
                genome_attention_weights
                .squeeze(1)
            )

            genome_attention_mean = (
                genome_attention_weights.mean()
            )

            genome_attention_std = (
                genome_attention_weights.std(
                    unbiased=False
                )
            )

            genome_attention_max = (
                genome_attention_weights.max()
            )

            if self.use_film:
                gamma = (
                    1.0
                    + self.film_gamma_scale
                    * torch.tanh(
                        self.film_gamma(env)
                    )
                )

                beta = (
                    self.film_beta_scale
                    * self.film_beta(env)
                )

                genome_film = (
                    gamma
                    * genome_augmented
                    + beta
                )

                final_input = torch.cat(
                    [
                        genome_augmented,
                        env,
                        genome_film
                        - genome_augmented,
                        environment_conditioned_genome,
                    ],
                    dim=1,
                )
            else:
                final_input = torch.cat(
                    [
                        genome_augmented,
                        env,
                        environment_conditioned_genome,
                    ],
                    dim=1,
                )

        else:
            if self.use_film:
                gamma = (
                    1.0
                    + self.film_gamma_scale
                    * torch.tanh(
                        self.film_gamma(env)
                    )
                )

                beta = (
                    self.film_beta_scale
                    * self.film_beta(env)
                )

                genome_film = (
                    gamma
                    * genome_augmented
                    + beta
                )

                final_input = torch.cat(
                    [
                        genome_augmented,
                        env,
                        genome_film
                        - genome_augmented,
                    ],
                    dim=1,
                )
            else:
                final_input = torch.cat(
                    [
                        genome_augmented,
                        env,
                    ],
                    dim=1,
                )

        prediction = self.head(
            final_input
        ).squeeze(1)

        normalized_deviation = (
            (
                alpha
                - self.base_gxe_scale
            )
            / max(
                self.gate_delta,
                1e-8,
            )
        )

        aux = {
            # Maintain compatibility with the base training and prediction functions.
            "alpha": alpha,
            "alpha_mean": alpha.mean(),
            "alpha_std": alpha.std(
                unbiased=False
            ),
            "alpha_min": alpha.min(),
            "alpha_max": alpha.max(),

            "gate_l2": (
                normalized_deviation
                .square()
                .mean()
            ),

            "dominance_scale": (
                dominance_scale
            ),

            "heterozygosity_scale": (
                heterozygosity_scale
            ),

            "global_heterozygosity": (
                heterozygosity[:, 0]
            ),

            "chromosome_heterozygosity": (
                heterozygosity[:, 1:]
            ),

            # V15 diagnostics.
            "branch_cross_scale": (
                branch_cross_scale
            ),

            "branch_attention_mean": (
                branch_attention_mean
            ),

            "branch_attention_entropy": (
                branch_attention_entropy
            ),

            "genome_cross_scale": (
                genome_cross_scale
            ),

            "genome_attention_mean": (
                genome_attention_mean
            ),

            "genome_attention_std": (
                genome_attention_std
            ),

            "genome_attention_max": (
                genome_attention_max
            ),
        }

        return prediction, aux


# ============================================================
# Macro-PCC loss
# ============================================================

def macro_pcc_loss_torch(
    prediction: torch.Tensor,
    target: torch.Tensor,
    environment_ids: torch.Tensor,
    min_group_size: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    losses = []

    for environment_id in torch.unique(
        environment_ids
    ):
        mask = environment_ids.eq(
            environment_id
        )

        if (
            int(mask.sum().item())
            < int(min_group_size)
        ):
            continue

        current_prediction = prediction[mask]
        current_target = target[mask]

        centered_prediction = (
            current_prediction
            - current_prediction.mean()
        )

        centered_target = (
            current_target
            - current_target.mean()
        )

        prediction_variance = (
            centered_prediction
            .square()
            .sum()
        )

        target_variance = (
            centered_target
            .square()
            .sum()
        )

        if (
            float(
                prediction_variance
                .detach()
                .cpu()
            )
            <= eps
            or float(
                target_variance
                .detach()
                .cpu()
            )
            <= eps
        ):
            continue

        denominator = torch.sqrt(
            torch.clamp(
                prediction_variance
                * target_variance,
                min=eps,
            )
        )

        correlation = (
            centered_prediction
            * centered_target
        ).sum() / denominator

        losses.append(
            1.0 - correlation
        )

    if losses:
        return torch.stack(
            losses
        ).mean()

    if prediction.numel() > 1:
        return base.pcc_loss_torch(
            prediction,
            target,
        )

    return prediction.new_zeros(())


# ============================================================
# Training epoch using the V14-D loss
# ============================================================

def run_epoch_v15(
    model: nn.Module,
    loader,
    optimizer,
    scaler,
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
):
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

        "genome_cross_scale",
        "genome_attention_std",
        "genome_attention_max",
    ]

    totals = {
        key: []
        for key in total_keys
    }

    predictions = []
    targets = []

    for (
        snp_x,
        env_x,
        y,
        env_ids,
    ) in loader:
        snp_x = snp_x.to(
            device,
            non_blocking=True,
        )

        env_x = env_x.to(
            device,
            non_blocking=True,
        )

        y = y.to(
            device,
            non_blocking=True,
        )

        env_ids = env_ids.to(
            device,
            non_blocking=True,
        )

        normalized_target = (
            y - y_mean
        ) / y_std

        if train:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.cuda.amp.autocast(
            enabled=use_amp
        ):
            (
                normalized_prediction,
                aux,
            ) = model(
                snp_x,
                env_x,
            )

            global_mse = F.mse_loss(
                normalized_prediction,
                normalized_target,
            )

            macro_pcc = macro_pcc_loss_torch(
                normalized_prediction,
                normalized_target,
                env_ids,
                min_group_size=(
                    CFG.macro_pcc_min_group_size
                ),
            )

            centered_mse = (
                base.within_environment_centered_mse(
                    normalized_prediction,
                    normalized_target,
                    env_ids,
                    min_group_size=2,
                )
            )

            rank_loss = (
                base.within_environment_pairwise_rank_loss(
                    normalized_prediction,
                    normalized_target,
                    env_ids,
                    min_group_size=(
                        min_group_size
                    ),
                )
            )

            gate_l2 = aux["gate_l2"]

            loss = (
                CFG.global_mse_weight
                * global_mse

                + pcc_loss_weight
                * macro_pcc

                + within_env_weight
                * centered_mse

                + rank_weight
                * rank_loss

                + gate_l2_weight
                * gate_l2
            )

        if train:
            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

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

            "dominance_scale": (
                aux["dominance_scale"]
            ),

            "heterozygosity_scale": (
                aux["heterozygosity_scale"]
            ),

            "global_heterozygosity": (
                aux["global_heterozygosity"]
                .mean()
            ),

            "branch_cross_scale": (
                aux["branch_cross_scale"]
            ),

            "branch_attention_entropy": (
                aux[
                    "branch_attention_entropy"
                ]
            ),

            "genome_cross_scale": (
                aux["genome_cross_scale"]
            ),

            "genome_attention_std": (
                aux["genome_attention_std"]
            ),

            "genome_attention_max": (
                aux["genome_attention_max"]
            ),
        }

        for key, value in values.items():
            totals[key].append(
                base.safe_float(value)
            )

        predictions.append(
            normalized_prediction
            .detach()
            .cpu()
            .numpy()
            * y_std
            + y_mean
        )

        targets.append(
            y.detach()
            .cpu()
            .numpy()
        )

    if not targets:
        raise RuntimeError(
            "The DataLoader returned no batches"
        )

    statistics = {
        key: (
            float(np.mean(value))
            if value
            else float("nan")
        )
        for key, value in totals.items()
    }

    return (
        statistics,
        np.concatenate(targets),
        np.concatenate(predictions),
    )


# ============================================================
# Replace the base workflow model factory.
# ============================================================

def instantiate_model_v15(
    args,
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
    return V15CrossAttentionTransformer(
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

        snp_standardized=(
            not args.no_snp_standardize
        ),

        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,

        base_gxe_scale=(
            args.base_gxe_scale
        ),

        gate_delta=args.gate_delta,

        dominance_mode=(
            args.resolved_dominance_mode
        ),

        dominance_init_scale=(
            args.dominance_init_scale
        ),

        dominance_max_scale=(
            args.dominance_max_scale
        ),

        heterozygosity_init_scale=(
            args.heterozygosity_init_scale
        ),

        heterozygosity_max_scale=(
            args.heterozygosity_max_scale
        ),

        disable_dominance=(
            args.disable_dominance
        ),

        disable_heterozygosity=(
            args.disable_heterozygosity
        ),

        use_film=args.use_film,

        film_gamma_scale=(
            args.film_gamma_scale
        ),

        film_beta_scale=(
            args.film_beta_scale
        ),
    ).to(device)


# ============================================================
# Postprocess output files.
# ============================================================

def get_cli_path(
    option_name: str,
) -> Path | None:
    for index, token in enumerate(
        sys.argv
    ):
        if (
            token == option_name
            and index + 1 < len(sys.argv)
        ):
            return Path(
                sys.argv[index + 1]
            )

        prefix = option_name + "="

        if token.startswith(prefix):
            return Path(
                token[len(prefix):]
            )

    return None


def postprocess_metrics(
    output_dir: Path,
) -> None:
    metrics_path = (
        output_dir / "metrics.json"
    )

    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Training finished but the metrics file was not found: {metrics_path}"
        )

    metrics = json.loads(
        metrics_path.read_text(
            encoding="utf-8"
        )
    )

    architecture_name = (
        "V15A_cross_branch_attention"
        if CFG.variant == "A"
        else
        "V15B_environment_to_genome_cross_attention"
        if CFG.variant == "B"
        else
        "V15C_two_level_cross_attention"
    )

    metrics["architecture"] = (
        architecture_name
    )

    metrics["v15_config"] = asdict(
        CFG
    )

    metrics["loss_config"] = {
        "macro_pcc_weight": 1.0,
        "global_mse_weight": (
            CFG.global_mse_weight
        ),
        "within_environment_centered_mse_weight": (
            0.10
        ),
        "rank_weight": 0.0,
        "environment_balanced_samples_per_env": (
            16
        ),
    }

    metrics["v15_design"] = {
        "variant": CFG.variant,

        "branch_cross_attention_enabled": (
            CFG.variant in {"A", "C"}
        ),
            "gxe_branch_disabled": bool(CFG.disable_gxe_branch),
            "g_main_branch_disabled": bool(CFG.disable_g_main_branch),

        "environment_to_genome_cross_attention_enabled": (
            CFG.variant in {"B", "C"}
        ),

        "branch_attention_query": (
            "environment embedding + chromosome/block context"
        ),

        "branch_attention_keys_values": [
            "G-main block token",
            "dynamic GxE block token",
            "dominance block token",
            "global/chromosome heterozygosity block token",
        ],

        "genome_cross_attention_query": (
            "environment embedding"
        ),

        "genome_cross_attention_keys_values": (
            "post-Transformer chromosome-aware genome block tokens"
        ),

        "residual_initialization": (
            "zero-initialized attention output projections "
            "plus bounded small residual scales"
        ),
    }

    metrics_path.write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    config_path = (
        output_dir
        / "architecture_config.json"
    )

    config_path.write_text(
        json.dumps(
            {
                "architecture": (
                    architecture_name
                ),
                "config": asdict(CFG),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# Entry point
# ============================================================

def main() -> None:
    output_dir = get_cli_path(
        "--output-dir"
    )

    if output_dir is None:
        raise ValueError(
            "--output-dir is required"
        )

    print(
        "=" * 80,
        flush=True,
    )

    print(
        f"V15 variant: {CFG.variant}",
        flush=True,
    )

    print(
        json.dumps(
            asdict(CFG),
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )

    print(
        f"Base workflow: {BASE_SCRIPT}",
        flush=True,
    )

    print(
        "=" * 80,
        flush=True,
    )

    # Replace global functions before calling base.main.
    base.instantiate_model = (
        instantiate_model_v15
    )

    base.run_epoch_v13 = (
        run_epoch_v15
    )

    base.main()

    postprocess_metrics(
        output_dir
    )

    print(
        "=" * 80,
        flush=True,
    )

    print(
        f"V15-{CFG.variant} completed: "
        f"{output_dir}",
        flush=True,
    )

    print(
        "=" * 80,
        flush=True,
    )


if __name__ == "__main__":
    main()
