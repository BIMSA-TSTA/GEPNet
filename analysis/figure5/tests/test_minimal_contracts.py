#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    grid = json.loads((ROOT / "config/grid_search.json").read_text(encoding="utf-8"))
    assert grid["parameters"]["loss_lambda"] == [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]

    v19 = (ROOT / "src/fip_top1_hssi_v19.py").read_text(encoding="utf-8")
    v20 = (ROOT / "src/fip_top1_stable99_hssi_v20.py").read_text(encoding="utf-8")
    assert "STRENGTH_FRACTION = 0.01" in v19
    assert "CELLWISE_ALPHA = 0.01" in v19
    assert "STABILITY_THRESHOLD = 0.99" in v20
    assert "CELLWISE_ALPHA = 0.01" in v20

    v16 = (ROOT / "src/fip_global_label_hssi_v16.py").read_text(encoding="utf-8")
    assert "primary_training_contract(root)" in v16
    assert 'contract["pcc_loss_weight"]' in v16
    assert 'contract["mse_loss_weight"]' in v16

    plot = (ROOT / "src/plot_fip_fig5_final_v43.py").read_text(encoding="utf-8")
    assert "SELECTED_D_ORDERS = (1, 3, 5, 8)" in plot
    assert "gradient_shap_genomewide_scores.csv" in plot
    assert "environment_gradient_shap_scores_v17.csv" in plot
    assert "top50_all_snp_IH_heatmap_signed.csv" in plot
    assert "FIP_Fig5D_10_GxE_record_values_background128_v37.csv.gz" in plot

    config = pd.read_csv(ROOT / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv")
    gxe = config.loc[config["analysis"].eq("gxe_ih")]
    assert sorted(gxe["panel_order"].astype(int).tolist()) == list(range(1, 11))
    assert gxe["compute_group"].value_counts().to_dict() == {"compute_v37": 6, "reuse_v35": 4}

    forbidden = ("g2f_", "plot_dml", "fip_dml_", "plot_fip_fig5_final_v39", "plot_fip_fig5_final_v40", "plot_fip_fig5_final_v41", "plot_fip_fig5_final_v42")
    package_files = [str(path.relative_to(ROOT)).lower() for path in ROOT.rglob("*") if path.is_file()]
    for token in forbidden:
        assert not any(token in name for name in package_files), token

    for script in list((ROOT / "scripts").glob("*.sh")) + list((ROOT / "slurm").glob("*.slurm")):
        text = script.read_text(encoding="utf-8")
        references = re.findall(
            r"\$FIG5_ROOT/((?:src|slurm|config)/[A-Za-z0-9_.-]+)", text,
        )
        for candidate in references:
            assert (ROOT / candidate).exists(), f"{script}: missing {candidate}"

    print("MINIMAL_FIGURE5_CONTRACTS=PASS")


if __name__ == "__main__":
    main()
