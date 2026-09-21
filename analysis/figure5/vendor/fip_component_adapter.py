#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_environment_holdout_joint_holdout_seed3407 (Fig5: D enabled)
from __future__ import annotations
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from component_model import instantiate_component

ARCHITECTURE_DIR = Path(__file__).resolve().parents[1] / "vendor/architecture"

def build_chromosome_blocks(snp_index: pd.DataFrame, n_snps: int, block_size: int):
    if block_size <= 0: raise ValueError("block_size must be positive")
    selected = snp_index.iloc[:n_snps].copy()
    if len(selected) != n_snps: raise ValueError("SNP index is shorter than n_snps")
    labels = selected["chromosome_block"].astype(str).tolist()
    chromosome_order = list(dict.fromkeys(labels))
    chromosome_to_id = {label:i for i,label in enumerate(chromosome_order)}
    starts=[]; ends=[]; chromosome_ids=[]; run_start=0
    while run_start < n_snps:
        label=labels[run_start]; run_end=run_start+1
        while run_end<n_snps and labels[run_end]==label: run_end+=1
        for start in range(run_start, run_end, block_size):
            starts.append(start); ends.append(min(start+block_size,run_end)); chromosome_ids.append(chromosome_to_id[label])
        run_start=run_end
    info={"n_blocks":len(starts),"n_chromosomes":len(chromosome_order),"chromosome_order":chromosome_order,
          "block_size":block_size,"block_starts":starts,"block_ends":ends,"block_chromosome_ids":chromosome_ids}
    return np.asarray(starts,np.int64),np.asarray(ends,np.int64),np.asarray(chromosome_ids,np.int64),info

def model_namespace(block_size=2048,d_model=64,n_heads=4,n_layers=2,dropout=.15):
    return Namespace(no_snp_standardize=False,block_size=block_size,d_model=d_model,n_heads=n_heads,n_layers=n_layers,
        dropout=dropout,base_gxe_scale=.49,gate_delta=.10,resolved_dominance_mode="hard",dominance_init_scale=.05,
        dominance_max_scale=.25,heterozygosity_init_scale=.05,heterozygosity_max_scale=.25,disable_dominance=False,
        disable_heterozygosity=False,use_film=False,film_gamma_scale=.10,film_beta_scale=.10)

def instantiate_wheat_component(args,n_snps,env_dim,block_starts,block_ends,block_chromosome_ids,n_chromosomes,
                                snp_mean,snp_std,device,g_weight,gxe_weight,component_ablation):
    model,fusion = instantiate_component(architecture_dir=ARCHITECTURE_DIR,args=args,mode=component_ablation,n_snps=n_snps,
        env_dim=env_dim,g_weight=g_weight,gxe_weight=gxe_weight,block_starts=block_starts,block_ends=block_ends,
        block_chrom_ids=block_chromosome_ids,n_chromosomes=n_chromosomes,snp_mean=snp_mean,snp_std=snp_std,device=device)
    return model,fusion
