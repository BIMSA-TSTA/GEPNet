#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,shlex,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from g2f_common import extension_gwas_row,resolve_under

VARIANT = 'full_snp_gepnet'
VARIANT_DESCRIPTION = 'G/FGT is Q; E is K/V; V15 learned bounded CA residual; y_hat=y_G+y_E'

def run(cmd): print('COMMAND:',' '.join(shlex.quote(str(x)) for x in cmd),flush=True);subprocess.run([str(x) for x in cmd],check=True)
def one(frame,col,val):
 x=frame.loc[frame[col].astype(str).eq(str(val))]
 if len(x)!=1:raise ValueError(f'{col}={val} -> {len(x)}')
 return x.iloc[0]
def runtime_external(five,task,dest):
 exp=pd.read_csv(resolve_under(five,task['test_file']),low_memory=False);master=pd.read_csv(resolve_under(five,task['external_master_path']),low_memory=False);ids=exp.source_row_id.astype(str).tolist();lookup=master.assign(source_row_id=master.source_row_id.astype(str)).set_index('source_row_id',drop=False);out=lookup.loc[ids].reset_index(drop=True);p=dest/'_runtime_inputs/external_test_model_input.csv';p.parent.mkdir(parents=True,exist_ok=True);out.to_csv(p,index=False);return p
def yield_expected(row,split):
 master=pd.read_csv(Path(row['historical_train_csv']),low_memory=False).reset_index(drop=True);sf=pd.read_csv(Path(row['split_csv']),low_memory=False).reset_index(drop=True);scenario=str(row.scenario)
 if split=='validation':
  idx=np.flatnonzero(sf['split'].eq('inner_validation')) if scenario=='environment_holdout' else np.flatnonzero(pd.to_numeric(sf.fold).to_numpy(int)==1);frame=master.iloc[idx].reset_index(drop=True)
 elif scenario=='environment_holdout':idx=np.flatnonzero(sf['split'].eq('target_test'));frame=master.iloc[idx].reset_index(drop=True)
 else:frame=pd.read_csv(Path(row['test_csv']),low_memory=False).reset_index(drop=True)
 return pd.DataFrame({'source_row_id':[f"GY::{int(row.task_id)}::{split}::{i}" for i in range(len(frame))],'Hybrid':frame.Hybrid.astype(str),'Env':frame.Env.astype(str),'target':pd.to_numeric(frame.Yield_Mg_ha).astype(float)})
def canonical(raw_path,expected,task,variant,split,out):
 raw=pd.read_csv(raw_path,low_memory=False)
 if len(raw)!=len(expected):raise ValueError('prediction row mismatch')
 for c in ('Hybrid','Env'):
  if raw[c].astype(str).tolist()!=expected[c].astype(str).tolist():raise ValueError(f'{c} identity mismatch')
 pc=next((c for c in ('predicted_Yield_Mg_ha','prediction') if c in raw),None)
 if pc is None:raise KeyError('prediction column')
 pred=pd.to_numeric(raw[pc],errors='raise').astype(float);target=pd.to_numeric(expected.target,errors='raise').astype(float)
 res=pd.DataFrame({'source_row_id':expected.source_row_id.astype(str),'Hybrid':expected.Hybrid.astype(str),'Env':expected.Env.astype(str),'trait':str(task.trait),'target':target,'prediction':pred,'split':split,'variant':variant,'task_id':str(task.source_task_id)})
 out.parent.mkdir(parents=True,exist_ok=True);res.to_csv(out,index=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--array-index',type=int,required=True);p.add_argument('--run-manifest',type=Path,required=True);p.add_argument('--task-map',type=Path,required=True);p.add_argument('--five-trait-root',type=Path,required=True);p.add_argument('--g2f-full-root',type=Path,required=True);p.add_argument('--snp-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--loss-lambda',type=float,default=0.75,choices=[0.50,0.60,0.70,0.75,0.80,0.90]);p.add_argument('--force',action='store_true');a=p.parse_args()
 rm=pd.read_csv(a.run_manifest,low_memory=False);rr=one(rm,'array_index',a.array_index);variant=VARIANT;gidx=int(rr.g2f_index)
 five=a.five_trait_root.resolve();full=a.g2f_full_root.resolve();tm=pd.read_csv(a.task_map,low_memory=False);task=one(tm,'global_index',gidx)
 dest=a.output_root.resolve()/'runs'/variant/str(task.scenario).lower()/str(task.trait)/f'{gidx:03d}'
 if (dest/'COMPLETE').is_file() and (dest/'predictions_test.csv').is_file() and not a.force:print('REUSE',dest);return
 if dest.exists() and any(dest.iterdir()):
  if not a.force:raise RuntimeError(f'Partial output exists: {dest}; use FORCE=1 after audit')
  b=dest.with_name(dest.name+f".superseded_{time.strftime('%Y%m%d_%H%M%S')}");dest.rename(b)
 raw=dest/'raw';raw.mkdir(parents=True,exist_ok=True)
 if str(task.scope)=='yield':
  ym=pd.read_csv(full/'yield_control/exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv',low_memory=False);row=one(ym,'task_id',task.source_task_id);wr=one(ym,'task_id',int(row.weight_task_id));w=full/'yield_control/fast_emmax_weights'/str(wr.output_key);train=Path(row.historical_train_csv);test=Path(row.test_csv);split=Path(row.split_csv);expected_val=yield_expected(row,'validation');expected_test=yield_expected(row,'test');target=str(row.target_label) if str(row.scenario)=='environment_holdout' else None
 else:
  tman=pd.read_csv(five/'data/manifests/task_manifest.csv',low_memory=False);row=one(tman,'task_id',task.source_task_id);gr=extension_gwas_row(five,row);w=full/'extension/fast_emmax/cache'/str(gr.cache_key);train=resolve_under(five,row['historical_master_path']);split=resolve_under(five,row['scenario_split_file']);test=resolve_under(five,row['external_master_path']) if str(row.scenario)=='environment_holdout' else runtime_external(five,row,raw);expected_val=pd.read_csv(resolve_under(five,row['validation_file']),low_memory=False);expected_test=pd.read_csv(resolve_under(five,row['test_file']),low_memory=False);target=str(row.cluster_id) if str(row.scenario)=='environment_holdout' else None
 for f in [train,test,split,w/'g_weight.npy',w/'gxe_weight.npy',w/'gwas_snp_index.csv']:
  if not Path(f).is_file():raise FileNotFoundError(f)
 cmd=[sys.executable,'-u',ROOT/'src/train_full.py','--train-csv',train,'--snp-root',a.snp_root.resolve(),'--scenario',str(task.scenario).lower(),'--fold-id','1','--split-csv',split,'--test-csv',test,'--g-weight-path',w/'g_weight.npy','--gxe-weight-path',w/'gxe_weight.npy','--gwas-snp-index',w/'gwas_snp_index.csv','--output-dir',raw,'--seed','3407','--epochs','60','--patience','7','--batch-size','128','--num-workers','8','--architecture-mode','full','--pcc-loss-weight',str(2*a.loss_lambda),'--global-mse-weight',str(2*(1-a.loss_lambda))]
 if target:cmd+=['--target-env',target]
 run(cmd)
 rv=next((raw/n for n in ('predictions_validation_best_macro_pcc.csv','predictions_validation.csv','predictions_validation_best_rmse.csv') if (raw/n).is_file()),None)
 tv=next((raw/n for n in ('predictions_test_best_macro_pcc.csv','predictions_test.csv') if (raw/n).is_file()),None)
 if rv is None or tv is None:raise FileNotFoundError('best MacroPCC prediction output missing')
 canonical(rv,expected_val,task,variant,'validation',dest/'predictions_validation.csv');canonical(tv,expected_test,task,variant,'test',dest/'predictions_test.csv')
 if (raw/'metrics.json').is_file():shutil.copy2(raw/'metrics.json',dest/'metrics.json')
 meta={'status':'PASS','dataset':'G2F','generalization':'Overall','variant':variant,'variant_label':'GEPNet','variant_description':VARIANT_DESCRIPTION,'trait':str(task.trait),'scenario':str(task.scenario),'g2f_index':gidx,'source_task_id':str(task.source_task_id),'seed':3407,'n_snps':427478,'fast_emmax_dir':str(w),'same_frozen_fast_emmax_prior':True,'loss_lambda':a.loss_lambda,'pcc_loss_weight':2*a.loss_lambda,'mse_loss_weight':2*(1-a.loss_lambda),'checkpoint_selection':'validation Macro PCC'}
 (dest/'run_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8');(dest/'COMPLETE').write_text('PASS\n',encoding='utf-8');print(json.dumps(meta,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
