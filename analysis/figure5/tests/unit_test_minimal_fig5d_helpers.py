#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from export_fip_environment_map import environment_value_map


def test_environment_map() -> None:
    ids = [f"E{index}" for index in range(7)]
    names = ["temperature", "humidity"]
    vectors = np.arange(14, dtype=np.float32).reshape(7, 2)
    with tempfile.TemporaryDirectory() as temporary:
        raw_path = Path(temporary) / "raw.csv"
        pd.DataFrame({
            "environment_id": ids,
            "temperature": np.arange(7, dtype=float) + 10.0,
            "humidity": np.arange(7, dtype=float) + 50.0,
        }).to_csv(raw_path, index=False)
        result = environment_value_map(ids, names, vectors, names, raw_path)
    assert len(result) == 14
    assert set(result["plot_scale"]) == {"raw"}


def source_rows(config: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for row in config.itertuples(index=False):
        parts.append(pd.DataFrame({
            "sample_index": np.arange(1_048, dtype=int),
            "snp_alias": str(row.snp_alias),
            "environment_factor": str(row.environment_factor),
            "checkpoint_sha256": "checkpoint",
            "background_sha256": "background",
            "background_n": 128,
        }))
    return pd.concat(parts, ignore_index=True)


def test_gxe_assembler() -> None:
    config = pd.read_csv(
        ROOT / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv",
        low_memory=False, keep_default_na=False,
    )
    gxe = config.loc[config["analysis"].eq("gxe_ih")].copy()
    old = gxe.loc[gxe["compute_group"].eq("reuse_v35")]
    new = gxe.loc[gxe["compute_group"].eq("compute_v37")]
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "config").mkdir()
        config.to_csv(root / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv", index=False)
        old_dir = root / "results/fip_hgr/fig5d_background128_v35"
        new_dir = root / "results/fip_hgr/fig5_candidate_gallery_v37"
        old_dir.mkdir(parents=True)
        new_dir.mkdir(parents=True)
        source_rows(old).to_csv(
            old_dir / "FIP_Fig5D_GxE_record_values_background128_v35.csv.gz",
            index=False,
        )
        source_rows(new).to_csv(
            new_dir / "FIP_Fig5D_six_additional_GxE_record_values_background128_v37.csv.gz",
            index=False,
        )
        subprocess.run([
            sys.executable, str(ROOT / "src/assemble_fip_fig5d_gxe_v37.py"),
            "--root", str(root),
        ], check=True, capture_output=True, text=True)
        merged = pd.read_csv(
            new_dir / "FIP_Fig5D_10_GxE_record_values_background128_v37.csv.gz",
            low_memory=False,
        )
    assert len(merged) == 10 * 1_048
    assert sorted(merged["panel_order"].unique().tolist()) == list(range(1, 11))


def main() -> None:
    test_environment_map()
    test_gxe_assembler()
    print("UNIT_TEST_MINIMAL_FIG5D_HELPERS=PASS")


if __name__ == "__main__":
    main()
