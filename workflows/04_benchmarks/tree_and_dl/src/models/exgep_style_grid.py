#!/usr/bin/env python3
"""EXGEP-style PCA + four-tree OOF stacking, adapted to current v5 IO."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.common.current_data_io import TARGET_COL,HYBRID_COL,ENV_COL,SNPMatrix,attach_snp_rows,build_env_matrix,load_index,load_snp_resources
from src.common.metrics import regression_metrics,group_metrics_by_env
from src.common.split_utils import make_train_val_split
from src.common.env_utils import load_env_indices,env_metric_groups

def args_parser():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--train-csv',default='data/processed/exgep_training_master_no_genotype.csv');p.add_argument('--test-csv',default='data/processed/exgep_testing_master_no_genotype.csv')
 p.add_argument('--snp-train-index',default='data/processed/snp_all/hybrid_snp_train_index.csv');p.add_argument('--snp-test-index',default='data/processed/snp_all/hybrid_snp_test_index.csv')
 p.add_argument('--snp-train-memmap',default='data/processed/snp_all/hybrid_snp_train.memmap');p.add_argument('--snp-test-memmap',default='data/processed/snp_all/hybrid_snp_test.memmap')
 p.add_argument('--snp-meta',default='data/processed/snp_all/snp_all_meta.json');p.add_argument('--snp-mean',default='data/processed/snp_all/full_snp_train_mean.npy');p.add_argument('--snp-std',default='data/processed/snp_all/full_snp_train_std.npy');p.add_argument('--snp-median',default='data/processed/snp_all/full_snp_train_median.npy')
 p.add_argument('--seed',type=int,default=42);p.add_argument('--n-pcs',type=int,default=128);p.add_argument('--pca-batch-size',type=int,default=256);p.add_argument('--val-ratio',type=float,default=.15)
 p.add_argument('--setting',choices=['external_2022','random_10fold'],default='external_2022');p.add_argument('--fold-id',type=int,default=0);p.add_argument('--cv-folds',type=int,default=0);p.add_argument('--split-csv');p.add_argument('--stack-folds',type=int,default=5);p.add_argument('--n-jobs',type=int,default=8)
 p.add_argument('--max-train-rows',type=int);p.add_argument('--max-val-rows',type=int);p.add_argument('--max-test-rows',type=int);p.add_argument('--output-dir',required=True)
 p.add_argument('--evaluation-scenario',choices=['random10fold','env_loeo'],default='random10fold');p.add_argument('--target-env');p.add_argument('--inner-val-split-name',default='inner_validation');p.add_argument('--target-test-split-name',default='target_test');p.add_argument('--evaluate-external-2022',action='store_true')
 p.add_argument('--param-overrides',default=None,help='JSON {"<base_model>": {"<param>": value, ...}} applied to the base learners (grid search)')
 p.add_argument('--param-gear',default=None,choices=['low','mid','high'],help='shorthand: take tree_grid_3levels.json levels for --single-base-model')
 p.add_argument('--single-base-model',default=None,choices=['lightgbm','xgboost','random_forest','hist_gradient_boosting'],help='fit only this base learner (no stacking) and write per-model predictions')
 return p.parse_args()

def resolve_overrides(a):
 d={}
 if getattr(a,'param_overrides',None):d.update(json.loads(a.param_overrides))
 if getattr(a,'param_gear',None):
  name=a.single_base_model or 'lightgbm'
  from src.models.tree_grid import gear_params
  d.setdefault(name,{}).update(gear_params(name,a.param_gear))
 return d

def fit_pca(store,rows,n_pcs,batch):
 rows=np.unique(np.asarray(rows,int)); n_pcs=min(n_pcs,len(rows)-1,store.mm.shape[1]); batch=max(batch,n_pcs)
 if n_pcs<1:raise ValueError('not enough unique train hybrids for PCA')
 starts=list(range(0,len(rows),batch))
 if len(starts)>1 and len(rows)-starts[-1]<n_pcs:starts.pop()
 model=IncrementalPCA(n_components=n_pcs,batch_size=batch)
 for i,s in enumerate(starts):model.partial_fit(store.get(rows[s:starts[i+1] if i+1<len(starts) else len(rows)]))
 return model,n_pcs

def hybrid_pc_table(store,df,pca,batch=64):
 """Transform each Hybrid once, returning a Hybrid-keyed PC table."""
 if (df.groupby(HYBRID_COL)['snp_row_index'].nunique()>1).any():raise RuntimeError('Hybrid-to-SNP mapping is not one-to-one')
 pairs=df[[HYBRID_COL,'snp_row_index']].drop_duplicates(HYBRID_COL).copy()
 rows=pairs['snp_row_index'].to_numpy(int);chunks=[]
 for s in range(0,len(rows),batch):chunks.append(pca.transform(store.get(rows[s:s+batch])).astype(np.float32))
 pcs=np.vstack(chunks);pc_cols=[f'pc{i+1}' for i in range(pcs.shape[1])]
 return pd.concat([pairs[[HYBRID_COL]].reset_index(drop=True),pd.DataFrame(pcs,columns=pc_cols)],axis=1)

def merge_pc_features(df,pc_table):
 merged=df[[HYBRID_COL]].merge(pc_table,on=HYBRID_COL,how='left',validate='many_to_one')
 if merged.isna().any().any():raise RuntimeError('Missing Hybrid PC features after merge')
 return merged.drop(columns=[HYBRID_COL]).to_numpy(np.float32)

def cap_indices(indices,maximum,seed):
 indices=np.asarray(indices,int)
 if maximum is None or maximum<=0 or len(indices)<=maximum:return np.sort(indices)
 return np.sort(np.random.default_rng(seed).choice(indices,size=maximum,replace=False))

def models(seed,n_jobs,overrides=None):
 try:
  from lightgbm import LGBMRegressor
 except ImportError as e:raise ImportError('Install lightgbm; no silent model substitution is used') from e
 try:
  from xgboost import XGBRegressor
 except ImportError as e:raise ImportError('Install xgboost; no silent model substitution is used') from e
 base={'lightgbm':LGBMRegressor(n_estimators=600,learning_rate=.03,num_leaves=31,subsample=.8,colsample_bytree=.8,random_state=seed,n_jobs=n_jobs,verbosity=-1),
 'xgboost':XGBRegressor(n_estimators=600,learning_rate=.03,max_depth=6,subsample=.8,colsample_bytree=.8,objective='reg:squarederror',random_state=seed,n_jobs=n_jobs),
 'random_forest':RandomForestRegressor(n_estimators=400,max_features=.5,min_samples_leaf=2,random_state=seed,n_jobs=n_jobs),
 'hist_gradient_boosting':HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,l2_regularization=1,random_state=seed)}
 if overrides:
  unknown=set(overrides)-set(base)
  if unknown:raise ValueError(f'unknown base models in --param-overrides: {sorted(unknown)}')
  for name,par in overrides.items():
   if par:base[name].set_params(**par)
 return base

def fit_stack(X,y,base,k,seed):
 names=list(base);oof=np.zeros((len(y),len(names)));kf=KFold(k,shuffle=True,random_state=seed)
 for tr,va in kf.split(X):
  for j,n in enumerate(names):oof[va,j]=clone(base[n]).fit(X[tr],y[tr]).predict(X[va])
 meta=RidgeCV(alphas=np.logspace(-4,4,25)).fit(oof,y);fitted={n:clone(base[n]).fit(X,y) for n in names}
 return names,fitted,meta

def predict_stack(X,names,fitted,meta):return meta.predict(np.column_stack([fitted[n].predict(X) for n in names]))
def output_frame(df,pred,split):
 return pd.DataFrame({HYBRID_COL:df[HYBRID_COL].astype(str).values,ENV_COL:df[ENV_COL].values,TARGET_COL:df[TARGET_COL].values,'predicted_Yield_Mg_ha':pred,'split':split})

def main():
 a=args_parser();t0=time.time();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);np.random.seed(a.seed)
 train=attach_snp_rows(pd.read_csv(a.train_csv,low_memory=False),load_index(a.snp_train_index),'train');test=attach_snp_rows(pd.read_csv(a.test_csv,low_memory=False),load_index(a.snp_test_index),'test')
 if any(c not in train for c in [TARGET_COL,HYBRID_COL,ENV_COL]):raise ValueError(f'train must contain {TARGET_COL}, {HYBRID_COL}, {ENV_COL}')
 before=len(train);train=train[train[TARGET_COL].notna()].reset_index(drop=True);print(f'train target non-missing rows={len(train)}, dropped={before-len(train)}')
 cv=a.cv_folds if a.setting=='random_10fold' and a.cv_folds<=1 else a.cv_folds
 if a.setting=='random_10fold' and cv<=1:cv=10
 if a.evaluation_scenario=='env_loeo':tr,va,target_idx,target_seen=load_env_indices(train,a.split_csv,a.target_env,a.inner_val_split_name,a.target_test_split_name)
 else:tr,va=make_train_val_split(train,a.seed,a.val_ratio,cv,a.fold_id,a.split_csv);target_idx=None;target_seen=None
 tr=cap_indices(tr,a.max_train_rows,a.seed+101);va=cap_indices(va,a.max_val_rows,a.seed+102)
 if target_idx is not None:test_run=train.iloc[target_idx].reset_index(drop=True);target_seen=np.asarray(target_seen);test_is_train=True
 else:test_idx=cap_indices(np.arange(len(test)),a.max_test_rows,a.seed+103);test_run=test.iloc[test_idx].reset_index(drop=True);test_is_train=False
 combined=pd.concat([train.iloc[va],test_run],ignore_index=True);env_tr,env_other,env_info=build_env_matrix(train.iloc[tr],combined);env_va=env_other[:len(va)];env_te=env_other[len(va):]
 Path(out/'env_preprocessing_info.json').write_text(json.dumps(env_info,indent=2,ensure_ascii=False),encoding='utf-8')
 meta,mean,std,median=load_snp_resources(a.snp_meta,a.snp_mean,a.snp_std,a.snp_median);n_snps=int(meta['n_snps'])
 train_store=SNPMatrix(a.snp_train_memmap,(int(meta['n_train_hybrids']),n_snps),mean,std,median);test_store=SNPMatrix(a.snp_test_memmap,(int(meta['n_test_hybrids']),n_snps),mean,std,median)
 train_fit_df=train.iloc[tr];val_run_df=train.iloc[va]
 n_unique_train=int(train_fit_df[HYBRID_COL].nunique());n_unique_test=int(test_run[HYBRID_COL].nunique())
 pca,n_pcs=fit_pca(train_store,train_fit_df.snp_row_index,a.n_pcs,a.pca_batch_size)
 train_pc=hybrid_pc_table(train_store,train_fit_df,pca);val_pc=hybrid_pc_table(train_store,val_run_df,pca);test_pc=hybrid_pc_table(train_store if test_is_train else test_store,test_run,pca)
 Xtr=np.hstack([merge_pc_features(train_fit_df,train_pc),env_tr]);Xva=np.hstack([merge_pc_features(val_run_df,val_pc),env_va]);Xte=np.hstack([merge_pc_features(test_run,test_pc),env_te])
 print('========== EXGEP-style effective data ==========',flush=True)
 print(f'n_train_rows={len(tr)}',flush=True);print(f'n_val_rows={len(va)}',flush=True);print(f'n_test_rows={len(test_run)}',flush=True)
 print(f'n_unique_train_hybrids_for_pca={n_unique_train}',flush=True);print(f'n_unique_test_hybrids_for_pca={n_unique_test}',flush=True)
 print(f'n_snps={n_snps}',flush=True);print(f'n_pcs={n_pcs}',flush=True);print(f'env_dim={env_info["final_env_dim"]}',flush=True)
 overrides=resolve_overrides(a);base=models(a.seed,a.n_jobs,overrides)
 if a.single_base_model:
  m=clone(base[a.single_base_model]).fit(Xtr,train.iloc[tr][TARGET_COL].to_numpy(float));names=[a.single_base_model];fitted={a.single_base_model:m};meta_model=None;vp=m.predict(Xva);tp=m.predict(Xte)
 else:
  names,fitted,meta_model=fit_stack(Xtr,train.iloc[tr][TARGET_COL].to_numpy(float),base,a.stack_folds,a.seed);vp=predict_stack(Xva,names,fitted,meta_model);tp=predict_stack(Xte,names,fitted,meta_model)
 vout=output_frame(val_run_df,vp,'validation');tout=output_frame(test_run,tp,'test')
 vout.to_csv(out/'predictions_validation.csv',index=False);tout.to_csv(out/'predictions_test.csv',index=False)
 if a.single_base_model:
  pmdir=out/a.single_base_model;pmdir.mkdir(parents=True,exist_ok=True);vout.to_csv(pmdir/'predictions_validation.csv',index=False);tout.to_csv(pmdir/'predictions_test.csv',index=False)
 vg,vs=group_metrics_by_env(vout);vg.to_csv(out/'validation_group_metrics.csv',index=False);tg,ts=group_metrics_by_env(tout);tg.to_csv(out/'test_group_metrics.csv',index=False)
 metrics={'validation_metrics':regression_metrics(vout[TARGET_COL],vp),'test_metrics':regression_metrics(tout[TARGET_COL],tp),'validation_group_summary':vs,'test_group_summary':ts,'n_train_rows':int(len(tr)),'n_val_rows':int(len(va)),'n_test_rows':int(len(test_run)),'n_unique_train_hybrids_for_pca':n_unique_train,'n_unique_test_hybrids_for_pca':n_unique_test,'n_snps':n_snps,'env_dim':int(env_info['final_env_dim']),'seed':a.seed,'elapsed_total_sec':time.time()-t0,'model_name':'EXGEP-style stacking baseline','setting':a.setting,'n_pcs':n_pcs}
 if target_idx is not None:
  ma,ms,mu=env_metric_groups(test_run,tp,target_seen);metrics.update({'inner_validation_metrics':metrics['validation_metrics'],'target_env_all_metrics':ma,'target_env_seen_metrics':ms,'target_env_unseen_metrics':mu});tout['hybrid_seen_in_other_envs']=target_seen;tout.to_csv(out/'predictions_target_test.csv',index=False)
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8');summary={'model_name':'EXGEP-style baseline (not exact reproduction)','base_models':names,'meta_model':'RidgeCV' if meta_model is not None else None,'meta_alpha':float(meta_model.alpha_) if meta_model is not None else None,'n_pcs':n_pcs,'environment':'current v5 EXGEP34 V3 mapping','preprocessing':'environment stats and PCA fit on training fold only','single_base_model':a.single_base_model,'param_overrides':overrides,'param_gear':getattr(a,'param_gear',None)};(out/'model_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
 if a.single_base_model:(out/a.single_base_model).mkdir(parents=True,exist_ok=True);(out/a.single_base_model/'model_summary.json').write_text(json.dumps({**summary,'params':overrides.get(a.single_base_model,{})},indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(metrics,indent=2,ensure_ascii=False));print('Output:',out)
if __name__=='__main__':main()
