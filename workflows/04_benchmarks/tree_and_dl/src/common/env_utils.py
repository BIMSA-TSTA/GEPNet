from __future__ import annotations
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from .current_data_io import ENV_COL,HYBRID_COL,TARGET_COL

def load_env_indices(df,split_csv,target_env,inner='inner_validation',target='target_test'):
 s=pd.read_csv(split_csv)
 req={'row_index','Env','Hybrid','split','target_env','hybrid_seen_in_other_envs'}
 if not req<=set(s):raise ValueError(f'ENV split missing columns: {sorted(req-set(s))}')
 if len(s)!=len(df) or sorted(s.row_index.tolist())!=list(range(len(df))):raise ValueError('ENV split must cover each paper109 row exactly once')
 if not (s.Env.astype(str).to_numpy()==df[ENV_COL].astype(str).to_numpy()).all() or not (s.Hybrid.astype(str).to_numpy()==df[HYBRID_COL].astype(str).to_numpy()).all():raise ValueError('ENV split row order/identity differs from attached paper109 data')
 if set(s.target_env.astype(str))!={str(target_env)}:raise ValueError('split target_env does not match --target-env')
 tr=np.flatnonzero(s.split.eq('train'));va=np.flatnonzero(s.split.eq(inner));te=np.flatnonzero(s.split.eq(target))
 if not len(tr) or not len(va) or not len(te):raise ValueError('empty ENV split')

 target_labels=s['environment_cluster'].astype(str) if 'environment_cluster' in s.columns else df[ENV_COL].astype(str)
 if str(target_env) in set(target_labels.iloc[tr]) or str(target_env) in set(target_labels.iloc[va]):raise RuntimeError('target environment/cluster leaked into train/inner validation')
 if set(target_labels.iloc[te])!={str(target_env)}:raise RuntimeError('target_test is not exactly one target environment or one target environment_cluster')
 return tr,va,te,s.hybrid_seen_in_other_envs.astype(bool).to_numpy()[te]

def safe_metrics(y,p):
 y=np.asarray(y,float);p=np.asarray(p,float);ok=np.isfinite(y)&np.isfinite(p);y=y[ok];p=p[ok];reason=None
 if len(y)<2:reason='n_records_lt_2'
 elif np.var(y)==0:reason='zero_true_variance'
 elif np.var(p)==0:reason='zero_prediction_variance'
 pcc=None if reason else float(np.corrcoef(y,p)[0,1])
 return {'n_records':int(len(y)),'pcc':pcc,'pcc_unavailable_reason':reason,'rmse':float(np.sqrt(mean_squared_error(y,p))) if len(y) else None,'mae':float(mean_absolute_error(y,p)) if len(y) else None,'r2':float(r2_score(y,p)) if len(y)>=2 else None}

def env_metric_groups(target_df,pred,seen):
 y=target_df[TARGET_COL].to_numpy(float);seen=np.asarray(seen,bool)
 def one(mask):
  m=safe_metrics(y[mask],np.asarray(pred)[mask]);m['n_unique_hybrids']=int(target_df.loc[mask,HYBRID_COL].nunique());return m
 return one(np.ones(len(y),bool)),one(seen),one(~seen)
