#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_environment_holdout_joint_holdout_seed3407 (Fig5: D enabled)
"""V15 component ablations with dominance (D) and heterozygosity (H) retained.

Baseline = V15-Dosage-ConcatLinearFusion-ThenFusedCA with Dominance removed and
Heterozygosity kept. Five modes: baseline / no_g / no_gxe / no_env / no_ca.

no_ca removes the fused Environment Cross-Attention AND the GxE branch
(with CA gone the model reduces to G + D + H + Env).
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from typing import Any
import sys
import numpy as np
import torch

MODES = ("baseline", "no_g", "no_gxe", "no_env", "no_ca")
LABELS = {
    "baseline": "V15 baseline (G+GxE+D+H+Env+CA)",
    "no_g": "V15 w/o G-main (D+H retained)",
    "no_gxe": "V15 w/o GxE (D+H retained)",
    "no_env": "V15 w/o Env head (D+H retained)",
    "no_ca": "V15 w/o FusedCA (+GxE; G+D+H+Env)",
}

MODE_FLAGS = {
    "baseline": {"g": False, "gxe": False, "h": False, "env": False, "ca": False},
    "no_g":     {"g": True,  "gxe": False, "h": False, "env": False, "ca": False},
    "no_gxe":   {"g": False, "gxe": True,  "h": False, "env": False, "ca": False},
    "no_env":   {"g": False, "gxe": False, "h": False, "env": True,  "ca": False},
    "no_ca":    {"g": False, "gxe": True,  "h": False, "env": False, "ca": True},
}

def _load(architecture_dir: Path):
    architecture_dir = Path(architecture_dir).resolve()
    if not architecture_dir.is_dir(): raise FileNotFoundError(architecture_dir)
    if str(architecture_dir) not in sys.path: sys.path.insert(0, str(architecture_dir))
    import fusion_model as fusion
    return fusion

def configure(fusion: Any, args: Any, mode: str) -> None:
    if mode not in MODES: raise ValueError(f"Unknown component ablation {mode!r}")
    flags = MODE_FLAGS[mode]
    fusion.original.CFG = replace(
        fusion.original.CFG,
        variant="A",
        disable_g_main_branch=flags["g"],
        disable_gxe_branch=flags["gxe"],
    )
    args.disable_dominance = False
    args.disable_heterozygosity = False
    args.disable_environment = flags["env"]
    args.disable_fused_ca = flags["ca"]

def instantiate_component(
    *, architecture_dir: Path, args: Any, mode: str, n_snps: int, env_dim: int,
    g_weight: np.ndarray, gxe_weight: np.ndarray, block_starts: np.ndarray,
    block_ends: np.ndarray, block_chrom_ids: np.ndarray, n_chromosomes: int,
    snp_mean: np.ndarray | None, snp_std: np.ndarray | None, device: torch.device,
):
    fusion = _load(architecture_dir)
    configure(fusion, args, mode)
    base_cls = fusion.V15FusionAblationTransformer
    if mode == "no_ca":
        class V15NoFusedCrossAttention(base_cls):
            def _single_fused_cross_attention(self, fused, environment_tokens, position_context):
                zero = fused.new_zeros(())
                mean = fused.new_zeros((len(self.BRANCH_NAMES), environment_tokens.shape[1]))
                return fused, zero, zero, mean
        cls = V15NoFusedCrossAttention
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
            disable_dominance=args.disable_dominance,
            disable_heterozygosity=args.disable_heterozygosity,
            use_film=False, film_gamma_scale=args.film_gamma_scale,
            film_beta_scale=args.film_beta_scale, fusion_mode="concat_linear",
        ).to(device)
    else:
        model = fusion.instantiate_model_fusion_ablation(
            args=args, n_snps=n_snps, env_dim=env_dim, g_weight=g_weight,
            gxe_weight=gxe_weight, block_starts=block_starts, block_ends=block_ends,
            block_chrom_ids=block_chrom_ids, n_chromosomes=n_chromosomes,
            snp_mean=snp_mean, snp_std=snp_std, device=device,
            fusion_mode="concat_linear",
        )
    model.component_ablation = mode
    model.component_ablation_label = LABELS[mode]
    model.disable_environment = bool(getattr(args, "disable_environment", False))
    return model, fusion


def patch_g2f_base(*, architecture_dir: Path, args: Any, mode: str):
    fusion = _load(architecture_dir)
    configure(fusion, args, mode)
    base = fusion.original.base
    def factory(args, n_snps, env_dim, g_weight, gxe_weight, block_starts, block_ends,
                block_chrom_ids, n_chromosomes, snp_mean, snp_std, device):
        model, _ = instantiate_component(
            architecture_dir=architecture_dir, args=args, mode=mode, n_snps=n_snps,
            env_dim=env_dim, g_weight=g_weight, gxe_weight=gxe_weight,
            block_starts=block_starts, block_ends=block_ends,
            block_chrom_ids=block_chrom_ids, n_chromosomes=n_chromosomes,
            snp_mean=snp_mean, snp_std=snp_std, device=device,
        )
        return model
    base.instantiate_model = factory
    base.run_epoch_v13 = fusion.teacher.run_epoch_v15_teacher_ordergate
    print(f"Architecture source: {fusion.__file__}", flush=True)
    print(f"Component ablation: {mode} ({LABELS[mode]})", flush=True)
    print("D and H retained; G/GxE/Env/CA follow per-mode switches", flush=True)
    return base
