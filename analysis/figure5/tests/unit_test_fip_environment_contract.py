#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment_contract import FIP_ENV_FEATURES, feature_contract, validate_environment_contract


def main() -> None:
    assert len(FIP_ENV_FEATURES) == 54
    contract = feature_contract("fip_hgr")
    assert len(contract["hss_feature_indices"]) == 53
    assert contract["excluded_from_primary_hss"] == ["harvest_year"]
    vectors = np.arange(7 * 54, dtype=np.float32).reshape(7, 54)
    checked = validate_environment_contract(
        "fip_hgr", vectors, [f"E{index}" for index in range(7)], FIP_ENV_FEATURES,
    )
    assert checked["model_env_dim"] == 54
    assert checked["hss_env_dim"] == 53
    print("UNIT_TEST_FIP_ENVIRONMENT_CONTRACT=PASS")


if __name__ == "__main__":
    main()
