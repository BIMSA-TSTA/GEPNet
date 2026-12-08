from __future__ import annotations
import numpy as np
import pandas as pd

def make_train_val_split(df,seed=42,val_ratio=.15,cv_folds=0,fold_id=0,split_csv=None):
    n=len(df)
    if split_csv:
        s=pd.read_csv(split_csv)
        if "fold" not in s: raise ValueError("split CSV must contain fold")
        if len(s)!=n: raise ValueError(f"split CSV rows {len(s)} != attached training rows {n}")
        val=np.flatnonzero(s.fold.to_numpy()==fold_id); train=np.flatnonzero(s.fold.to_numpy()!=fold_id)
    else:
        idx=np.arange(n); np.random.default_rng(seed).shuffle(idx)
        if cv_folds and cv_folds>1:
            if not 0<=fold_id<cv_folds: raise ValueError("fold-id outside cv-folds")
            folds=np.array_split(idx,cv_folds); val=np.sort(folds[fold_id]); train=np.sort(np.concatenate([x for i,x in enumerate(folds) if i!=fold_id]))
        else:
            nv=max(1,int(round(n*val_ratio))); val=np.sort(idx[:nv]); train=np.sort(idx[nv:])
    if not len(train) or not len(val): raise ValueError("empty train or validation split")
    return np.asarray(train),np.asarray(val)
