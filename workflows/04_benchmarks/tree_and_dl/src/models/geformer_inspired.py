#!/usr/bin/env python3
"""Train GEFormer-inspired adapted baseline on current v5 data contract."""
from __future__ import annotations
import argparse,json,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.common.current_data_io import TARGET_COL,HYBRID_COL,ENV_COL,SNPMatrix,attach_snp_rows,build_env_matrix,load_index,load_snp_resources
from src.common.metrics import regression_metrics,group_metrics_by_env
from src.common.split_utils import make_train_val_split
from src.common.env_utils import load_env_indices,env_metric_groups
from src.models.geformer_inspired_model import GEFormerInspiredAdapted

def parse_args():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--train-csv',default='data/processed/exgep_training_master_no_genotype.csv');p.add_argument('--test-csv',default='data/processed/exgep_testing_master_no_genotype.csv');p.add_argument('--snp-train-index',default='data/processed/snp_all/hybrid_snp_train_index.csv');p.add_argument('--snp-test-index',default='data/processed/snp_all/hybrid_snp_test_index.csv');p.add_argument('--snp-train-memmap',default='data/processed/snp_all/hybrid_snp_train.memmap');p.add_argument('--snp-test-memmap',default='data/processed/snp_all/hybrid_snp_test.memmap');p.add_argument('--snp-meta',default='data/processed/snp_all/snp_all_meta.json');p.add_argument('--snp-mean',default='data/processed/snp_all/full_snp_train_mean.npy');p.add_argument('--snp-std',default='data/processed/snp_all/full_snp_train_std.npy');p.add_argument('--snp-median',default='data/processed/snp_all/full_snp_train_median.npy');p.add_argument('--emmax-weight',default='data/processed/snp_all/full_snp_emmax_site_score_mean_normalized_no_clip.npy');p.add_argument('--no-emmax-weight',action='store_true')
 p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=80);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--val-ratio',type=float,default=.15);p.add_argument('--patience',type=int,default=15);p.add_argument('--n-snp-tokens',type=int,default=512);p.add_argument('--d-model',type=int,default=128);p.add_argument('--depth',type=int,default=2);p.add_argument('--dropout',type=float,default=.15);p.add_argument('--pcc-loss-weight',type=float,default=0.0);p.add_argument('--amp',action='store_true');p.add_argument('--num-workers',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--setting',choices=['external_2022','random_10fold'],default='external_2022');p.add_argument('--fold-id',type=int,default=0);p.add_argument('--cv-folds',type=int,default=0);p.add_argument('--split-csv');p.add_argument('--output-dir',required=True);p.add_argument('--evaluation-scenario',choices=['random10fold','env_loeo'],default='random10fold');p.add_argument('--target-env');p.add_argument('--inner-val-split-name',default='inner_validation');p.add_argument('--target-test-split-name',default='target_test');p.add_argument('--evaluate-external-2022',action='store_true');return p.parse_args()

def set_seed(s):
 random.seed(s);np.random.seed(s)
 import torch;torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def tokenize(store,rows,n_tokens,weight):
 unique=np.unique(np.asarray(rows,int));n_snps=store.mm.shape[1];edges=np.linspace(0,n_snps,min(n_tokens,n_snps)+1,dtype=int);sizes=np.diff(edges).astype(np.float32);table={}
 for row in unique:
  x=store.get([row])[0]
  if weight is None:t=np.add.reduceat(x,edges[:-1])/sizes
  else:
   wx=x*weight;den=np.add.reduceat(np.abs(weight),edges[:-1]);t=np.divide(np.add.reduceat(wx,edges[:-1]),den,out=np.zeros_like(den),where=den>0)
  table[int(row)]=t.astype(np.float32)
 return table,len(edges)-1

def mapped(table,rows):return np.vstack([table[int(x)] for x in rows]).astype(np.float32)
def pred_frame(df,pred,split):return pd.DataFrame({HYBRID_COL:df[HYBRID_COL].astype(str).values,ENV_COL:df[ENV_COL].values,TARGET_COL:df[TARGET_COL].values,'predicted_Yield_Mg_ha':pred,'split':split})

def main():
 a=parse_args();t0=time.time();set_seed(a.seed);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 import torch
 from torch.utils.data import DataLoader,TensorDataset
 train=attach_snp_rows(pd.read_csv(a.train_csv,low_memory=False),load_index(a.snp_train_index),'train');test=attach_snp_rows(pd.read_csv(a.test_csv,low_memory=False),load_index(a.snp_test_index),'test')
 if any(c not in train for c in [TARGET_COL,HYBRID_COL,ENV_COL]):raise ValueError(f'train must contain {TARGET_COL}, {HYBRID_COL}, {ENV_COL}')
 before=len(train);train=train[train[TARGET_COL].notna()].reset_index(drop=True);print(f'train target non-missing rows={len(train)}, dropped={before-len(train)}')
 cv=a.cv_folds
 if a.setting=='random_10fold' and cv<=1:cv=10
 if a.evaluation_scenario=='env_loeo':tr,va,target_idx,target_seen=load_env_indices(train,a.split_csv,a.target_env,a.inner_val_split_name,a.target_test_split_name);test_run=train.iloc[target_idx].reset_index(drop=True);test_is_train=True
 else:tr,va=make_train_val_split(train,a.seed,a.val_ratio,cv,a.fold_id,a.split_csv);test_run=test;target_seen=None;test_is_train=False
 combined=pd.concat([train.iloc[va],test_run],ignore_index=True);etr,eother,einfo=build_env_matrix(train.iloc[tr],combined);eva=eother[:len(va)];ete=eother[len(va):]
 (out/'env_preprocessing_info.json').write_text(json.dumps(einfo,indent=2,ensure_ascii=False),encoding='utf-8')
 meta,mean,std,median=load_snp_resources(a.snp_meta,a.snp_mean,a.snp_std,a.snp_median);n_snps=int(meta['n_snps']);trs=SNPMatrix(a.snp_train_memmap,(int(meta['n_train_hybrids']),n_snps),mean,std,median);tes=SNPMatrix(a.snp_test_memmap,(int(meta['n_test_hybrids']),n_snps),mean,std,median)
 weight=None if a.no_emmax_weight else np.load(a.emmax_weight).astype(np.float32)
 if weight is not None:
  if len(weight)!=n_snps:raise ValueError('EMMAX weight length != n_snps')
  weight[~np.isfinite(weight)]=0
 train_table,n_tokens=tokenize(trs,train.snp_row_index,a.n_snp_tokens,weight);test_table=None if test_is_train else tokenize(tes,test_run.snp_row_index,a.n_snp_tokens,weight)[0]
 gtr=mapped(train_table,train.iloc[tr].snp_row_index);gva=mapped(train_table,train.iloc[va].snp_row_index);gte=mapped(train_table if test_is_train else test_table,test_run.snp_row_index)
 # Token normalization is fit only on unique training-fold hybrids.
 unique_train=np.vstack([train_table[int(x)] for x in np.unique(train.iloc[tr].snp_row_index)]);gm=unique_train.mean(0);gs=unique_train.std(0);gs[~np.isfinite(gs)|(gs<=0)]=1
 gtr=(gtr-gm)/gs;gva=(gva-gm)/gs;gte=(gte-gm)/gs
 y=train[TARGET_COL].to_numpy(np.float32);ym=float(y[tr].mean());ys=float(y[tr].std());ys=ys if np.isfinite(ys) and ys>0 else 1.0
 def arr(g,e,yy):return (g.astype(np.float32),e.astype(np.float32),((yy-ym)/ys).astype(np.float32))
 def loader(x,shuffle):return DataLoader(TensorDataset(*[torch.from_numpy(z) for z in x]),batch_size=a.batch_size,shuffle=shuffle,num_workers=a.num_workers,pin_memory=True)
 ltr=loader(arr(gtr,etr,y[tr]),True);lva=loader(arr(gva,eva,y[va]),False);lte=loader(arr(gte,ete,test_run[TARGET_COL].to_numpy(np.float32)),False)
 device=torch.device(a.device if a.device!='cuda' or torch.cuda.is_available() else 'cpu');amp=a.amp and device.type=='cuda';model=GEFormerInspiredAdapted(n_tokens,a.d_model,einfo['final_env_dim'],a.dropout,a.depth).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay);scaler=torch.cuda.amp.GradScaler(enabled=amp)
 def evaluate(dl):
  model.eval();ps=[];ys0=[]
  with torch.no_grad():
   for g,e,z in dl:ps.append(model(g.to(device),e.to(device)).cpu().numpy());ys0.append(z.numpy())
  return np.concatenate(ys0)*ys+ym,np.concatenate(ps)*ys+ym
 best=float('inf');best_epoch=0;bad=0;history=[]
 for epoch in range(1,a.epochs+1):
  model.train();losses=[]
  for g,e,z in ltr:
   g,e,z=g.to(device),e.to(device),z.to(device);opt.zero_grad(set_to_none=True)
   with torch.cuda.amp.autocast(enabled=amp):
    p=model(g,e);mse=((p-z)**2).mean();pc=((p-p.mean())*(z-z.mean())).sum()/(torch.sqrt(((p-p.mean())**2).sum()*((z-z.mean())**2).sum())+1e-8);loss=mse+a.pcc_loss_weight*(1-pc)
   scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses.append(loss.item())
  yt,yp=evaluate(lva);vm=regression_metrics(yt,yp);history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),**{f'val_{k}':v for k,v in vm.items()}})
  if vm['rmse']<best:best=vm['rmse'];best_epoch=epoch;bad=0;torch.save({'model_state_dict':model.state_dict(),'best_epoch':epoch,'y_mean':ym,'y_std':ys},out/'best_rmse.pt')
  else:bad+=1
  if bad>=a.patience:break
 pd.DataFrame(history).to_csv(out/'training_history.csv',index=False);ck=torch.load(out/'best_rmse.pt',map_location=device);model.load_state_dict(ck['model_state_dict']);vy,vp=evaluate(lva);ty,tp=evaluate(lte);vout=pred_frame(train.iloc[va],vp,'validation');tout=pred_frame(test_run,tp,'target_test' if test_is_train else 'test');vout.to_csv(out/'predictions_validation.csv',index=False);tout.to_csv(out/'predictions_test.csv',index=False);vg,vs=group_metrics_by_env(vout);tg,ts=group_metrics_by_env(tout);vg.to_csv(out/'validation_group_metrics.csv',index=False);tg.to_csv(out/'test_group_metrics.csv',index=False)
 metrics={'validation_metrics':regression_metrics(vy,vp),'test_metrics':regression_metrics(ty,tp),'validation_group_summary':vs,'test_group_summary':ts,'n_train_rows':int(len(tr)),'n_val_rows':int(len(va)),'n_test_rows':int(len(test_run)),'n_snps':n_snps,'env_dim':int(einfo['final_env_dim']),'seed':a.seed,'elapsed_total_sec':time.time()-t0,'model_name':'GEFormer-inspired adapted baseline using aggregated EXGEP34 environmental features','setting':a.setting,'n_snp_tokens':n_tokens,'d_model':a.d_model,'best_epoch':best_epoch}
 if test_is_train:
  ma,ms,mu=env_metric_groups(test_run,tp,target_seen);metrics.update({'inner_validation_metrics':metrics['validation_metrics'],'target_env_all_metrics':ma,'target_env_seen_metrics':ms,'target_env_unseen_metrics':mu});tout['hybrid_seen_in_other_envs']=target_seen;tout.to_csv(out/'predictions_target_test.csv',index=False)
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8');summary={'model_name':metrics['model_name'],'not_full_geformer_reproduction':True,'reason':'No daily environmental time sequence; TimeFeatureBlock/ODConv/temporal attention are not used.','genotype':'current-v5 standardized full SNP -> optional EMMAX -> block tokens -> gated MLP','environment':'current-v5 EXGEP34 V3 -> MLP','fusion':'CrossGatedFusion(G,E,G*E)','n_snp_tokens':n_tokens,'d_model':a.d_model};(out/'model_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(metrics,indent=2,ensure_ascii=False));print('Output:',out)
if __name__=='__main__':main()
