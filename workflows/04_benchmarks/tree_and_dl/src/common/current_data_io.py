"""Data IO copied/adapted from the working v5 no-token-gate script.

The contract is deliberately fixed: Yield_Mg_ha, Hybrid, Env, float32 memmaps,
and exactly the EXGEP34 V3 feature mapping. It never selects arbitrary numeric
columns from the ~953-column master tables.
"""
from __future__ import annotations
import json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd

TARGET_COL = "Yield_Mg_ha"
HYBRID_COL = "Hybrid"
ENV_COL = "Env"


def load_index(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if HYBRID_COL not in df.columns: raise ValueError(f"{path} must contain column: {HYBRID_COL}")
    if "row_index" not in df.columns:
        df = df.copy(); df["row_index"] = np.arange(len(df), dtype=int)
    keep = [HYBRID_COL, "row_index"]
    if "vcf_sample" in df.columns: keep.append("vcf_sample")
    return df[keep].copy()


def attach_snp_rows(master: pd.DataFrame, index_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    master, index_df = master.copy(), index_df.copy()
    master[HYBRID_COL] = master[HYBRID_COL].astype(str); index_df[HYBRID_COL] = index_df[HYBRID_COL].astype(str)
    master = master.reset_index(drop=False).rename(columns={"index": "original_row_index"})
    merged = master.merge(index_df, on=HYBRID_COL, how="left", suffixes=("", "_snp")); n0 = len(merged)
    merged = merged[merged["row_index"].notna()].copy(); merged["snp_row_index"] = merged["row_index"].astype(int)
    merged = merged.drop(columns=["row_index"])
    print(f"{split_name}: original rows={n0}, matched SNP rows={len(merged)}, dropped={n0-len(merged)}", flush=True)
    return merged.reset_index(drop=True)


# Canonical name, exact candidates, aliases, forbidden substrings. Exact V3
# candidates are first so ppm K/Ca/Mg/Na cannot collide with % saturation.
EXGEP34_SPECS = [
 ("T2MWET",["weather_T2MWET_mean"],["T2MWET","WetBulbTemperature"],[]),
 ("QV2M",["weather_QV2M_mean"],["QV2M","SpecificHumidity"],[]),
 ("RH2M",["weather_RH2M_mean"],["RH2M","RelativeHumidity"],[]),
 ("T2MMAX",["weather_T2M_max","weather_T2MMAX_mean","weather_T2MMAX_max"],["T2MMAX","MaximumTemperature"],["t2mmin","t2mdew","t2mwet"]),
 ("SWDIR",["weather_ALLSKY_SFC_SW_DWN_mean","weather_SWDIR_mean"],["SWDIR","ALLSKY_SFC_SW_DWN","SolarRadiation"],[]),
 ("PS",["weather_PS_mean"],["PS","SurfacePressure"],["psmc"]),
 ("T2MDEW",["weather_T2MDEW_mean"],["T2MDEW","DewPoint"],[]),
 ("WS2M",["weather_WS2M_mean"],["WS2M","WindSpeed"],[]),
 ("T2MMIN",["weather_T2M_min","weather_T2MMIN_mean","weather_T2MMIN_min"],["T2MMIN","MinimumTemperature"],["t2mmax","t2mdew","t2mwet"]),
 ("T2M",["weather_T2M_mean"],["T2M","MeanTemperature"],["t2mmax","t2mmin","t2mdew","t2mwet"]),
 ("PRECTOTCORR",["weather_PRECTOTCORR_mean"],["PRECTOTCORR","CorrectedPrecipitation","Rainfall"],[]),
 ("SoilDepth",["soil_E Depth_mean","soil_SoilDepth_mean","soil_Soil Depth_mean"],["SoilDepth","Soil Depth"],[]),
 ("PSMC",["soil_Texture No_mean","soil_PSMC_mean"],["PSMC","ParticleSize","Texture"],[]),
 ("SoilpH",["soil_1:1 Soil pH_mean","soil_Soil pH_mean","soil_SoilpH_mean"],["SoilpH","Soil pH"],["wdrf","buffer"]),
 ("WDRFpH",["soil_WDRF Buffer pH_mean","soil_WDRFpH_mean","soil_WDRF pH_mean"],["WDRFpH","Woodruff pH","Buffer pH"],[]),
 ("SSalts",["soil_1:1 S Salts mmho/cm_mean","soil_SSalts_mean","soil_S Salts_mean"],["SSalts","SolubleSalts"],[]),
 ("Organic",["soil_Organic Matter LOI %_mean","soil_Organic_mean","soil_Organic Matter_mean"],["Organic","OrganicMatter"],[]),
 ("NitrateN",["soil_Nitrate-N ppm N_mean","soil_NitrateN_mean","soil_Nitrate N_mean"],["NitrateN","Nitrate-N"],[]),
 ("NitrogenPerAcre",["soil_lbs N/A_mean","soil_NitrogenPerAcre_mean","soil_Nitrogen Per Acre_mean"],["NitrogenPerAcre","Nitrogen Per Acre"],["nitrate"]),
 ("K",["soil_Potassium ppm K_mean","soil_Potassium ppm K","soil_K ppm_mean"],["Potassium","ppm K"],["%k","percentk","pctk","sat","saturation"]),
 ("SulfateS",["soil_Sulfate-S ppm S_mean","soil_SulfateS_mean","soil_Sulfate S_mean"],["SulfateS","Sulfate-S"],[]),
 ("Ca",["soil_Calcium ppm Ca_mean","soil_Calcium ppm Ca","soil_Ca ppm_mean"],["Calcium","ppm Ca"],["%ca","percentca","pctca","sat","saturation"]),
 ("Mg",["soil_Magnesium ppm Mg_mean","soil_Magnesium ppm Mg","soil_Mg ppm_mean"],["Magnesium","ppm Mg"],["%mg","percentmg","pctmg","sat","saturation"]),
 ("Na",["soil_Sodium ppm Na_mean","soil_Sodium ppm Na","soil_Na ppm_mean"],["Sodium","ppm Na"],["%na","percentna","pctna","sat","saturation"]),
 ("CEC",["soil_CEC/Sum of Cations me/100g_mean","soil_CEC_mean"],["CEC","CationExchangeCapacity"],[]),
 ("PercentH",["soil_%H Sat_mean","soil_PercentH_mean","soil_Percent H_mean"],["PercentH","% H","H Sat"],[]),
 ("PercentK",["soil_%K Sat_mean","soil_PercentK_mean","soil_Percent K_mean"],["PercentK","% K","K Sat"],[]),
 ("PercentCa",["soil_%Ca Sat_mean","soil_PercentCa_mean","soil_Percent Ca_mean"],["PercentCa","% Ca","Ca Sat"],[]),
 ("PercentMg",["soil_%Mg Sat_mean","soil_PercentMg_mean","soil_Percent Mg_mean"],["PercentMg","% Mg","Mg Sat"],[]),
 ("PercentNa",["soil_%Na Sat_mean","soil_PercentNa_mean","soil_Percent Na_mean"],["PercentNa","% Na","Na Sat"],[]),
 ("P",["soil_Mehlich P-III ppm P_mean","soil_Phosphorus ppm P_mean","soil_P ppm_mean"],["Phosphorus","ppm P","Mehlich P"],["buffer","percent","sat"]),
 ("PercentSand",["soil_% Sand_mean","soil_PercentSand_mean","soil_Percent Sand_mean"],["PercentSand","% Sand"],[]),
 ("PercentSilt",["soil_% Silt_mean","soil_PercentSilt_mean","soil_Percent Silt_mean"],["PercentSilt","% Silt"],[]),
 ("PercentClay",["soil_% Clay_mean","soil_PercentClay_mean","soil_Percent Clay_mean"],["PercentClay","% Clay"],[]),
]


def _norm(x): return "".join(ch.lower() for ch in str(x) if ch.isalnum())
def _find(columns, exact, aliases, forbidden):
    cols=list(columns); norms={_norm(c):c for c in cols}
    for x in exact:
        if x in cols: return x
        if _norm(x) in norms: return norms[_norm(x)]
    candidates=[]
    for c in cols:
        cl=str(c).lower(); cn=_norm(c)
        if any(_norm(b) in cn for b in forbidden): continue
        score=max([len(_norm(a)) for a in aliases if _norm(a) and _norm(a) in cn] or [0])
        if score: candidates.append((score, -len(str(c)), c))
    return max(candidates)[2] if candidates else None


def build_env_matrix(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray,np.ndarray,dict]:
    """Current v5 EXGEP34 V3 mapping; stats are fitted on train_df only."""
    common=[c for c in train_df.columns if c in test_df.columns]; selected=[]; mapping={}; missing=[]; used=set()
    for name,exact,aliases,forbidden in EXGEP34_SPECS:
        col=_find(common,exact,aliases,forbidden)
        if col is None or col in used:
            missing.append(name); mapping[name]=None if col is None else f"duplicate_skipped:{col}"
        else: selected.append(col); mapping[name]=col; used.add(col)
    if not selected: raise RuntimeError("No EXGEP34 environmental features detected")
    tr=train_df[selected].apply(pd.to_numeric,errors="coerce"); te=test_df[selected].apply(pd.to_numeric,errors="coerce")
    med=tr.median(skipna=True).fillna(0.0); tr=tr.fillna(med); te=te.fillna(med)
    mean=tr.mean(); std=tr.std().replace(0,1.0).fillna(1.0); tr=(tr-mean)/std; te=(te-mean)/std
    info={"env_mode":"EXGEP_34_numeric_weather_soil_only_v3_fixed_soil_ppm_percent_mapping",
          "env_feature_cols":selected,"feature_mapping":mapping,"missing_features":missing,
          "numeric_stats":{"median":{k:float(v) for k,v in med.items()},"mean":{k:float(v) for k,v in mean.items()},"std":{k:float(v) for k,v in std.items()}},
          "final_env_dim":int(len(selected)),"note":"K/Ca/Mg/Na are ppm; PercentK/PercentCa/PercentMg/PercentNa are % saturation."}
    if len(selected)!=34:
        msg=f"WARNING: EXGEP34 final_env_dim={len(selected)}, expected 34; missing={missing}"; warnings.warn(msg); print(msg,flush=True)
    return tr.to_numpy(np.float32),te.to_numpy(np.float32),info


def load_snp_resources(meta_json, mean_path, std_path, median_path):
    meta=json.loads(Path(meta_json).read_text(encoding="utf-8")); required=["n_train_hybrids","n_test_hybrids","n_snps"]
    miss=[k for k in required if k not in meta]
    if miss: raise KeyError(f"SNP meta missing keys: {miss}")
    mean=np.load(mean_path).astype(np.float32); std=np.load(std_path).astype(np.float32); median=np.load(median_path).astype(np.float32)
    n=int(meta["n_snps"])
    if any(len(x)!=n for x in [mean,std,median]): raise ValueError("SNP mean/std/median length != n_snps")
    std[~np.isfinite(std) | (std<=0)]=1.0
    return meta,mean,std,median


class SNPMatrix:
    def __init__(self,path,shape,mean,std,median):
        self.mm=np.memmap(path,dtype="float32",mode="r",shape=tuple(shape)); self.mean=mean; self.std=std; self.median=median
    def get(self,rows):
        x=np.array(self.mm[np.asarray(rows,dtype=np.int64)],dtype=np.float32,copy=True); bad=~np.isfinite(x)
        if bad.any(): x[bad]=np.broadcast_to(self.median,x.shape)[bad]
        x=(x-self.mean)/self.std; x[~np.isfinite(x)]=0.0; return x
