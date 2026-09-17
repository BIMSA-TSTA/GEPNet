#!/usr/bin/env python3
"""Fail-closed environment feature contracts for Fig. 5.

Environment *IDs* (24 G2F site-years; 7 FIP experiments) are observation
contexts.  HSS-IH is defined over the numeric environment *features* below.
The order is part of the model/attribution contract and must never be inferred
from a set or silently changed by a dataframe operation.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


G2F_ENV_FEATURES: tuple[str, ...] = (
    "weather_T2MWET_mean",
    "weather_QV2M_mean",
    "weather_RH2M_mean",
    "weather_T2M_max",
    "weather_ALLSKY_SFC_SW_DWN_mean",
    "weather_PS_mean",
    "weather_T2MDEW_mean",
    "weather_WS2M_mean",
    "weather_T2M_min",
    "weather_T2M_mean",
    "weather_PRECTOTCORR_mean",
    "soil_E Depth_mean",
    "soil_Texture No_mean",
    "soil_1:1 Soil pH_mean",
    "soil_WDRF Buffer pH_mean",
    "soil_1:1 S Salts mmho/cm_mean",
    "soil_Organic Matter LOI %_mean",
    "soil_Nitrate-N ppm N_mean",
    "soil_lbs N/A_mean",
    "soil_Potassium ppm K_mean",
    "soil_Sulfate-S ppm S_mean",
    "soil_Calcium ppm Ca_mean",
    "soil_Magnesium ppm Mg_mean",
    "soil_Sodium ppm Na_mean",
    "soil_CEC/Sum of Cations me/100g_mean",
    "soil_%H Sat_mean",
    "soil_%K Sat_mean",
    "soil_%Ca Sat_mean",
    "soil_%Mg Sat_mean",
    "soil_%Na Sat_mean",
    "soil_Mehlich P-III ppm P_mean",
    "soil_% Sand_mean",
    "soil_% Silt_mean",
    "soil_% Clay_mean",
)

FIP_ENV_FEATURES: tuple[str, ...] = (
    "harvest_year",
    "temperature_air_10cm__mean",
    "temperature_air_10cm__std",
    "temperature_air_10cm__min",
    "temperature_air_10cm__p10",
    "temperature_air_10cm__median",
    "temperature_air_10cm__p90",
    "temperature_air_10cm__max",
    "temperature_air_200cm__mean",
    "temperature_air_200cm__std",
    "temperature_air_200cm__min",
    "temperature_air_200cm__p10",
    "temperature_air_200cm__median",
    "temperature_air_200cm__p90",
    "temperature_air_200cm__max",
    "temperature_soil_5cm__mean",
    "temperature_soil_5cm__std",
    "temperature_soil_5cm__min",
    "temperature_soil_5cm__p10",
    "temperature_soil_5cm__median",
    "temperature_soil_5cm__p90",
    "temperature_soil_5cm__max",
    "humidity_air_10cm__mean",
    "humidity_air_10cm__std",
    "humidity_air_10cm__min",
    "humidity_air_10cm__p10",
    "humidity_air_10cm__median",
    "humidity_air_10cm__p90",
    "humidity_air_10cm__max",
    "humidity_air_10cm__missing_rate",
    "humidity_air_200cm__mean",
    "humidity_air_200cm__std",
    "humidity_air_200cm__min",
    "humidity_air_200cm__p10",
    "humidity_air_200cm__median",
    "humidity_air_200cm__p90",
    "precipitation_200cm__mean",
    "precipitation_200cm__std",
    "precipitation_200cm__p90",
    "precipitation_200cm__max",
    "irradiance_solar_200cm__mean",
    "irradiance_solar_200cm__std",
    "irradiance_solar_200cm__min",
    "irradiance_solar_200cm__p10",
    "irradiance_solar_200cm__median",
    "irradiance_solar_200cm__p90",
    "irradiance_solar_200cm__max",
    "season_days",
    "temperature_air_200cm__frost_hours",
    "temperature_air_200cm__heat_hours",
    "temperature_air_200cm__gdd_sum",
    "precipitation_200cm__sum",
    "precipitation_200cm__wet_hours",
    "irradiance_solar_200cm__sum",
)

EXPECTED_ENV_IDS = {"g2f_ft": 24, "fip_hgr": 7}
MODEL_FEATURES = {"g2f_ft": G2F_ENV_FEATURES, "fip_hgr": FIP_ENV_FEATURES}
HSS_FEATURES = {
    "g2f_ft": G2F_ENV_FEATURES,
    "fip_hgr": tuple(x for x in FIP_ENV_FEATURES if x != "harvest_year"),
}


def feature_contract(task: str) -> dict[str, Any]:
    if task not in MODEL_FEATURES:
        raise KeyError(task)
    model = MODEL_FEATURES[task]
    hss = HSS_FEATURES[task]
    indices = tuple(model.index(name) for name in hss)
    return {
        "task": task,
        "expected_environment_ids": EXPECTED_ENV_IDS[task],
        "model_feature_names": list(model),
        "model_env_dim": len(model),
        "hss_feature_names": list(hss),
        "hss_env_dim": len(hss),
        "hss_feature_indices": list(indices),
        "excluded_from_primary_hss": [x for x in model if x not in hss],
    }


def validate_environment_contract(
    task: str,
    vectors: np.ndarray,
    env_ids: Iterable[Any],
    feature_names: Iterable[Any],
) -> dict[str, Any]:
    contract = feature_contract(task)
    x = np.asarray(vectors)
    ids = [str(value) for value in env_ids]
    names = [str(value) for value in feature_names]
    expected = contract["model_feature_names"]
    wanted_shape = (contract["expected_environment_ids"], contract["model_env_dim"])
    if x.shape != wanted_shape:
        raise ValueError(f"{task} environment matrix shape={x.shape}, expected={wanted_shape}")
    if names != expected:
        mismatch = [
            (i, expected[i] if i < len(expected) else None, names[i] if i < len(names) else None)
            for i in range(max(len(expected), len(names)))
            if i >= len(expected) or i >= len(names) or expected[i] != names[i]
        ]
        raise ValueError(f"{task} environment feature order mismatch: {mismatch[:8]}")
    if len(ids) != len(set(ids)) or len(ids) != contract["expected_environment_ids"]:
        raise ValueError(f"{task} environment IDs are not unique/complete: {ids}")
    if not np.isfinite(x).all():
        bad = np.argwhere(~np.isfinite(x))[:8].tolist()
        raise ValueError(f"{task} environment matrix contains NaN/Inf at {bad}")
    sd = np.std(x.astype(np.float64), axis=0, ddof=0)
    constant = [names[i] for i in np.flatnonzero(sd <= 1e-12)]
    if constant:
        raise ValueError(f"{task} environment features are constant across environments: {constant}")
    return {**contract, "environment_ids": ids, "shape": list(x.shape), "status": "PASS"}

