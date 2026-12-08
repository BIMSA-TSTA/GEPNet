from __future__ import annotations
import numpy as np
import pandas as pd

def pearson_corr(y_true,y_pred):
    a,b=np.asarray(y_true,float),np.asarray(y_pred,float); ok=np.isfinite(a)&np.isfinite(b); a,b=a[ok],b[ok]
    if len(a)<2 or np.std(a)==0 or np.std(b)==0:return float("nan")
    return float(np.corrcoef(a,b)[0,1])

def regression_metrics(y_true,y_pred):
    a,b=np.asarray(y_true,float),np.asarray(y_pred,float); ok=np.isfinite(a)&np.isfinite(b); a,b=a[ok],b[ok]
    if not len(a):return {"n":0,"pcc":float("nan"),"rmse":float("nan"),"mae":float("nan"),"r2":float("nan")}
    err=b-a; sst=np.sum((a-a.mean())**2)
    return {"n":int(len(a)),"pcc":pearson_corr(a,b),"rmse":float(np.sqrt(np.mean(err**2))),"mae":float(np.mean(np.abs(err))),"r2":float(1-np.sum(err**2)/sst) if sst>0 else float("nan")}

def group_metrics_by_env(df,true_col="Yield_Mg_ha",pred_col="predicted_Yield_Mg_ha",env_col="Env"):
    rows=[]
    for env,g in df.groupby(env_col,dropna=False): rows.append({env_col:env,**regression_metrics(g[true_col],g[pred_col])})
    table=pd.DataFrame(rows); summary={"n_env_groups":int(len(table)),"mean_pcc_across_env":float(table.pcc.mean()),"mean_rmse_across_env":float(table.rmse.mean()),"median_pcc_across_env":float(table.pcc.median()),"median_rmse_across_env":float(table.rmse.median())}
    return table,summary
