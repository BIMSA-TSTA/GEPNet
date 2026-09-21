#!/usr/bin/env python3
"""GEPNet controlled experiment: GEPNet + restore V15 learned bounded residual CA only.

Relative to GEPNet, only fused Environment Cross-Attention is restored to V15:
  scale_CA = 0.25 * sigmoid(fused_cross_scale_logit), initialized at 0.05.
  tokens = LN(FGT + scale_CA * CA(FGT,E,E)).
  The V15 MHA output projection zero initialization is also retained.
Everything else remains GEPNet: D=1, H=1 (local and global), restored y_E, and
loss paired PCC/MSE validation search.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from typing import Any
import sys
import numpy as np
import torch
import torch.nn as nn

MODEL_NAME="GEPNet-Dosage-V15ResidualCA-EnvHead-FixedDH"
FUSION_EQUATION="G + Linear(concat(GxE, D, H)); D=1; H=1"
CA_EQUATION="LN(FGT + s_CA*CA(Q=FGT+Pos,K=E,V=E)); V15 learned bounded s_CA init=.05 max=.25"
PREDICTION_EQUATION="y_hat = y_G + y_E"

def _load(architecture_dir:Path):
    architecture_dir=Path(architecture_dir).resolve()
    if not architecture_dir.is_dir(): raise FileNotFoundError(architecture_dir)
    if str(architecture_dir) not in sys.path: sys.path.insert(0,str(architecture_dir))
    import fusion_model as fusion
    return fusion

def _configure_v15_base(fusion:Any,args:Any)->None:
    fusion.original.CFG=replace(fusion.original.CFG,variant="A",disable_g_main_branch=False,disable_gxe_branch=False)
    args.disable_dominance=False;args.disable_heterozygosity=False

def _gepnet_class(fusion:Any):
    original=fusion.original;base_cls=fusion.V15FusionAblationTransformer
    class GEPNetV15ResidualCAEnvHeadFixedDH(base_cls):
        def __init__(self,*a:Any,**kw:Any)->None:
            super().__init__(*a,**kw)
            self.model_name=MODEL_NAME;self.cross_attention_order="concat_linear_fusion_then_V15_residual_environment_CA_then_env_head_addition"
            self.separate_genetic_and_environment_heads=True;self.dominance_fixed_scale=1.0;self.heterozygosity_fixed_scale=1.0
            self.fused_ca_uses_v15_bounded_scale=True;self.fused_ca_has_input_residual=True;self.environment_main_effect_restored=True
            # IMPORTANT: do NOT Xavier-reinitialize CA out_proj. Base V15 constructor has exact zero output init.
            if self.fused_environment_attention is None or self.fused_cross_scale_logit is None: raise RuntimeError("GEPNet requires V15 fused CA")
            self.fused_cross_scale_logit.requires_grad_(True)
            if getattr(self,"dominance_scale_logit",None) is not None: self.dominance_scale_logit.requires_grad_(False)
            if getattr(self,"heterozygosity_scale_logit",None) is not None: self.heterozygosity_scale_logit.requires_grad_(False)
            if self.env_mlp is None or self.environment_main_effect_head is None: raise RuntimeError("GEPNet requires environment branch")

        def _single_fused_cross_attention(self,fused,environment_tokens,position_context):
            query=self.fused_query_norm(fused+position_context)
            output,weights=self.fused_environment_attention(query=query,key=environment_tokens,value=environment_tokens,need_weights=True)
            scale=original.CFG.branch_residual_max*torch.sigmoid(self.fused_cross_scale_logit)
            tokens=self.fused_cross_norm(fused+scale*output)
            probability=weights.clamp_min(1e-8);entropy=-(probability*torch.log(probability)).sum(dim=-1).mean()
            mean=weights.mean(dim=(0,1)).unsqueeze(0).expand(len(self.BRANCH_NAMES),-1)
            return tokens,scale,entropy,mean

        def forward(self,snp_x:torch.Tensor,env_x:torch.Tensor):
            batch_size=snp_x.shape[0];blocks=self._make_chromosome_blocks(snp_x)
            g_tokens=self.block_mlp(blocks*self.g_block_weight.unsqueeze(0))
            if original.CFG.disable_g_main_branch:g_tokens=torch.zeros_like(g_tokens)
            gxe_tokens=self.block_mlp(blocks*self.gxe_block_weight.unsqueeze(0))
            if original.CFG.disable_gxe_branch:gxe_tokens=torch.zeros_like(gxe_tokens)
            dominance_blocks,heterozygosity=self._dominance_and_heterozygosity(blocks)
            dominance_tokens=self.dominance_block_mlp(dominance_blocks.to(dtype=blocks.dtype))
            heterozygosity_tokens=self._make_heterozygosity_block_tokens(heterozygosity,g_tokens)
            dominance_scale=blocks.new_ones(());heterozygosity_scale=blocks.new_ones(())
            env=self.env_mlp(env_x)
            block_context=self.pos_embedding+self.chrom_embedding(self.block_chrom_ids).unsqueeze(0)
            position_context=block_context.expand(batch_size,-1,-1);environment_tokens=self._environment_tokens(env_x)
            branch_list=[g_tokens,gxe_tokens,dominance_tokens,heterozygosity_tokens]
            fused,branch_contribution=self._fuse_branches(branch_list);fused=self.teacher_fusion_norm(fused)
            tokens,cross_scale,env_attention_entropy,env_attention_mean=self._single_fused_cross_attention(fused,environment_tokens,position_context)
            tokens=tokens+block_context;tokens=self.transformer(tokens);genome_mean=self.genome_norm(tokens.mean(dim=1))
            heterozygosity_embedding=self.heterozygosity_mlp(heterozygosity.to(dtype=genome_mean.dtype));genome_augmented=genome_mean+heterozygosity_embedding
            genetic_prediction=self.genetic_head(genome_augmented).squeeze(1);environment_prediction=self.environment_main_effect_head(env).squeeze(1);prediction=genetic_prediction+environment_prediction
            alpha=branch_contribution[1].expand(batch_size,self.n_tokens);branch_entropy=-(branch_contribution.clamp_min(1e-8)*torch.log(branch_contribution.clamp_min(1e-8))).sum()
            uniform=1.0/max(self.n_tokens,1);zero=genome_mean.new_zeros(())
            aux={"alpha":alpha,"alpha_mean":alpha.mean(),"alpha_std":alpha.std(unbiased=False),"alpha_min":alpha.min(),"alpha_max":alpha.max(),"gate_l2":zero,"non_g_gate_mean":branch_contribution[1:],
                 "dominance_scale":dominance_scale,"heterozygosity_scale":heterozygosity_scale,"global_heterozygosity":heterozygosity[:,0],"chromosome_heterozygosity":heterozygosity[:,1:],
                 "branch_cross_scale":cross_scale,"branch_attention_mean":branch_contribution,"branch_attention_entropy":branch_entropy,"branch_environment_attention_entropy":env_attention_entropy,
                 "branch_environment_attention_mean":env_attention_mean,"genetic_prediction_mean":genetic_prediction.mean(),"environment_prediction_mean":environment_prediction.mean(),"genome_cross_scale":zero,
                 "genome_attention_mean":genome_mean.new_tensor(uniform),"genome_attention_std":zero,"genome_attention_max":genome_mean.new_tensor(uniform)}
            return prediction,aux
    GEPNetV15ResidualCAEnvHeadFixedDH.__name__="GEPNetV15ResidualCAEnvHeadFixedDH";return GEPNetV15ResidualCAEnvHeadFixedDH

def instantiate_gepnet(*,architecture_dir:Path,args:Any,n_snps:int,env_dim:int,g_weight:np.ndarray,gxe_weight:np.ndarray,block_starts:np.ndarray,block_ends:np.ndarray,block_chrom_ids:np.ndarray,n_chromosomes:int,snp_mean:np.ndarray|None,snp_std:np.ndarray|None,device:torch.device):
    fusion=_load(architecture_dir);_configure_v15_base(fusion,args);cls=_gepnet_class(fusion)
    model=cls(n_snps=n_snps,env_dim=env_dim,g_weight=g_weight,gxe_weight=gxe_weight,block_starts=block_starts,block_ends=block_ends,block_chrom_ids=block_chrom_ids,n_chromosomes=n_chromosomes,snp_mean=snp_mean,snp_std=snp_std,snp_standardized=not args.no_snp_standardize,block_size=args.block_size,d_model=args.d_model,n_heads=args.n_heads,n_layers=args.n_layers,dropout=args.dropout,base_gxe_scale=args.base_gxe_scale,gate_delta=args.gate_delta,dominance_mode=args.resolved_dominance_mode,dominance_init_scale=args.dominance_init_scale,dominance_max_scale=args.dominance_max_scale,heterozygosity_init_scale=args.heterozygosity_init_scale,heterozygosity_max_scale=args.heterozygosity_max_scale,disable_dominance=False,disable_heterozygosity=False,use_film=False,film_gamma_scale=args.film_gamma_scale,film_beta_scale=args.film_beta_scale,fusion_mode="concat_linear").to(device)
    return model,fusion

def architecture_audit(model:nn.Module|None=None)->dict[str,Any]:
    a={"model_name":MODEL_NAME,"fusion":FUSION_EQUATION,"g_main_ungated_residual":True,"gxe_retained":True,"dominance_fixed_scale":1.0,"heterozygosity_token_fixed_scale":1.0,
       "heterozygosity_global_residual_fixed_scale":1.0,"cross_attention":CA_EQUATION,"fused_ca_scale":"V15 learned bounded; init 0.05 max 0.25","fused_ca_has_fgt_residual":True,
       "standalone_environment_head":True,"prediction":PREDICTION_EQUATION,"transformer_layers":2,"loss":"paired PCC/MSE weights selected by validation MacroPCC","controlled_difference_from_gepnet":"restore V15 learned bounded residual CA only"}
    if model is not None:a.update({"model_class":model.__class__.__name__,"fused_cross_scale_logit_trainable":model.fused_cross_scale_logit.requires_grad,
      "environment_main_effect_head_is_none":model.environment_main_effect_head is None,"env_mlp_is_none":model.env_mlp is None})
    return a


def patch_g2f_base(*, architecture_dir: Path, args: Any):
    fusion = _load(architecture_dir)
    _configure_v15_base(fusion, args)
    base = fusion.original.base
    def factory(args, n_snps, env_dim, g_weight, gxe_weight, block_starts, block_ends,
                block_chrom_ids, n_chromosomes, snp_mean, snp_std, device):
        model, _ = instantiate_gepnet(
            architecture_dir=architecture_dir, args=args, n_snps=n_snps, env_dim=env_dim,
            g_weight=g_weight, gxe_weight=gxe_weight, block_starts=block_starts,
            block_ends=block_ends, block_chrom_ids=block_chrom_ids,
            n_chromosomes=n_chromosomes, snp_mean=snp_mean, snp_std=snp_std, device=device,
        )
        return model
    base.instantiate_model = factory
    from training_epoch import run_epoch_gepnet
    base.run_epoch_v13 = run_epoch_gepnet
    print('FINAL4 GEPNet: G/FGT is Q; E is K/V; V15 bounded residual CA; y_G+y_E', flush=True)
    print('FINAL4 loss: 1.5*MacroPCCLoss + 0.5*MSE only', flush=True)
    return base
