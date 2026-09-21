#!/usr/bin/env python3
from __future__ import annotations
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
from .paths import package_root
from .model import instantiate_gepnet
from .ablation_contract import ABLATIONS
from .ablation_model import instantiate_component_ablation
ARCHITECTURE_DIR=package_root()/'vendor/architecture'

def build_chromosome_blocks(snp_index:pd.DataFrame,n_snps:int,block_size:int):
    if block_size<=0: raise ValueError('block_size must be positive')
    selected=snp_index.iloc[:n_snps].copy()
    if len(selected)!=n_snps: raise ValueError('SNP index is shorter than n_snps')
    labels=selected['chromosome_block'].astype(str).tolist(); order=list(dict.fromkeys(labels)); toid={x:i for i,x in enumerate(order)}
    starts=[];ends=[];ids=[];run=0
    while run<n_snps:
        lab=labels[run]; end=run+1
        while end<n_snps and labels[end]==lab:end+=1
        for s in range(run,end,block_size): starts.append(s);ends.append(min(s+block_size,end));ids.append(toid[lab])
        run=end
    info={'n_blocks':len(starts),'n_chromosomes':len(order),'chromosome_order':order,'block_size':block_size,'block_starts':starts,'block_ends':ends,'block_chromosome_ids':ids}
    return np.asarray(starts,np.int64),np.asarray(ends,np.int64),np.asarray(ids,np.int64),info

def model_namespace(block_size=2048,d_model=64,n_heads=4,n_layers=2,dropout=.15):
    return Namespace(no_snp_standardize=False,block_size=block_size,d_model=d_model,n_heads=n_heads,n_layers=n_layers,dropout=dropout,
        base_gxe_scale=.49,gate_delta=.10,resolved_dominance_mode='hard',dominance_init_scale=.05,dominance_max_scale=.25,
        heterozygosity_init_scale=.05,heterozygosity_max_scale=.25,disable_dominance=False,disable_heterozygosity=False,
        use_film=False,film_gamma_scale=.10,film_beta_scale=.10)

def instantiate_wheat_gepnet(args,n_snps,env_dim,block_starts,block_ends,block_chromosome_ids,n_chromosomes,snp_mean,snp_std,device,g_weight,gxe_weight,component_ablation="FULL"):
    component_ablation = str(component_ablation).upper()
    shared = dict(architecture_dir=ARCHITECTURE_DIR,args=args,n_snps=n_snps,env_dim=env_dim,g_weight=g_weight,gxe_weight=gxe_weight,
        block_starts=block_starts,block_ends=block_ends,block_chrom_ids=block_chromosome_ids,n_chromosomes=n_chromosomes,
        snp_mean=snp_mean,snp_std=snp_std,device=device)
    if component_ablation == "FULL":
        return instantiate_gepnet(**shared)
    if component_ablation not in ABLATIONS:
        raise ValueError(f"Unknown component ablation: {component_ablation}")
    return instantiate_component_ablation(component_ablation=component_ablation, **shared)
