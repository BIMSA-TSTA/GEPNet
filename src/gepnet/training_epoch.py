#!/usr/bin/env python3
from __future__ import annotations
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

MACRO_PCC_WEIGHT = 1.5
MSE_WEIGHT = 0.5


def run_epoch_gepnet(model, loader, optimizer, scaler, device, train, y_mean, y_std, use_amp,
                  pcc_loss_weight=MACRO_PCC_WEIGHT, global_mse_weight=MSE_WEIGHT,
                  within_env_weight=0.0, rank_weight=0.0, gate_l2_weight=0.0,
                  min_group_size=3, **kwargs):
    """GEPNet objective with explicitly recorded, configurable loss weights."""
    if pcc_loss_weight < 0 or global_mse_weight < 0 or pcc_loss_weight + global_mse_weight <= 0:
        raise ValueError('Loss weights must be nonnegative and not both zero')
    # Import the exact V15 macro-PCC implementation from the model's source tree.
    module = __import__(model.__class__.__mro__[1].__module__, fromlist=['original'])
    original = module.original
    model.train(train)
    totals = {k: [] for k in (
        'loss','mse','pcc_loss','within_env','rank','gate_l2','alpha_mean','alpha_std',
        'alpha_min','alpha_max','dominance_scale','heterozygosity_scale','global_heterozygosity',
        'branch_cross_scale','branch_attention_entropy','branch_environment_attention_entropy',
        'branch_weight_G_main','branch_weight_GxE','branch_weight_Dominance','branch_weight_Heterozygosity',
        'genetic_prediction_mean','environment_prediction_mean','genome_cross_scale',
        'genome_attention_std','genome_attention_max')}
    predictions, targets = [], []
    for snp_x, env_x, y, env_ids in loader:
        snp_x=snp_x.to(device,non_blocking=True); env_x=env_x.to(device,non_blocking=True)
        y=y.to(device,non_blocking=True); env_ids=env_ids.to(device,non_blocking=True)
        normalized_target=(y-y_mean)/y_std
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train), torch.cuda.amp.autocast(enabled=use_amp):
            normalized_prediction, aux = model(snp_x,env_x)
            mse = F.mse_loss(normalized_prediction, normalized_target)
            macro_pcc = original.macro_pcc_loss_torch(
                normalized_prediction, normalized_target, env_ids,
                min_group_size=min_group_size,
            )
            loss = global_mse_weight*mse + pcc_loss_weight*macro_pcc
        if train:
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.0)
            scaler.step(optimizer); scaler.update()
        bw=aux['branch_attention_mean']
        zero=loss.detach().new_zeros(())
        values={
            'loss':loss,'mse':mse,'pcc_loss':macro_pcc,'within_env':zero,'rank':zero,'gate_l2':zero,
            'alpha_mean':aux['alpha_mean'],'alpha_std':aux['alpha_std'],'alpha_min':aux['alpha_min'],'alpha_max':aux['alpha_max'],
            'dominance_scale':aux['dominance_scale'],'heterozygosity_scale':aux['heterozygosity_scale'],
            'global_heterozygosity':aux['global_heterozygosity'].mean(),'branch_cross_scale':aux['branch_cross_scale'],
            'branch_attention_entropy':aux['branch_attention_entropy'],
            'branch_environment_attention_entropy':aux['branch_environment_attention_entropy'],
            'branch_weight_G_main':bw[0],'branch_weight_GxE':bw[1],'branch_weight_Dominance':bw[2],
            'branch_weight_Heterozygosity':bw[3],'genetic_prediction_mean':aux['genetic_prediction_mean'],
            'environment_prediction_mean':aux['environment_prediction_mean'],'genome_cross_scale':aux['genome_cross_scale'],
            'genome_attention_std':aux['genome_attention_std'],'genome_attention_max':aux['genome_attention_max'],
        }
        for k,v in values.items(): totals[k].append(float(v.detach().cpu().item()))
        predictions.append(normalized_prediction.detach().cpu().numpy()*y_std+y_mean)
        targets.append(y.detach().cpu().numpy())
    if not targets: raise RuntimeError('DataLoader returned no batch')
    stats={k:float(np.mean(v)) for k,v in totals.items()}
    return stats,np.concatenate(targets),np.concatenate(predictions)
