#!/usr/bin/env python3
"""Run G2F full_weighted across all 180 ENV/G_AND_E tasks for a specified lambda value.
Passes BOTH --pcc-loss-weight (2*lambda) AND --rmse-weight (2*(1-lambda)) to the
exact original GEPNet G2F trainer (train_g2f_external_weights.py).
Supports seamless resume via COMPLETE markers and writes to an isolated work-dir.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


def patch_trainer(original: Path, work: Path) -> Path:
    text = original.read_text(encoding="utf-8")
    architecture_dir = original.parent / "architecture"
    text = text.replace("import argparse\n", "import argparse\nimport os\n", 1)
    text = text.replace(
        'ARCHITECTURE_DIR = PACKAGE_ROOT / "architecture"',
        f'ARCHITECTURE_DIR = Path(r"{architecture_dir}")',
        1,
    )
    old_hash = (
        "    current_train_index_sha256 = hashlib.sha256(\n"
        "        np.asarray(train_idx, dtype=np.int64).tobytes()\n"
        "    ).hexdigest()\n"
    )
    new_hash = (
        '    manifest_index_path = os.environ.get("FAST_EMMAX_MANIFEST_INDEX_PATH")\n'
        "    manifest_train_idx = (\n"
        "        np.load(manifest_index_path, allow_pickle=False).astype(np.int64)\n"
        "        if manifest_index_path\n"
        "        else np.asarray(train_idx, dtype=np.int64)\n"
        "    )\n"
        "    current_train_index_sha256 = hashlib.sha256(\n"
        "        manifest_train_idx.tobytes()\n"
        "    ).hexdigest()\n"
    )
    if text.count(old_hash) != 1:
        raise RuntimeError("original trainer train-index hash block changed")
    text = text.replace(old_hash, new_hash, 1)
    marker = "\ndef main():"
    override = (
        '\nTRAIN_MASTER=Path(os.environ["TRAIN_MASTER"])\n'
        'TEST_MASTER=Path(os.environ.get("TEST_MASTER", os.environ["TRAIN_MASTER"]))\n'
        'SNP_DIR=Path(os.environ["SNP_DIR"])\n'
    )
    if marker not in text:
        raise RuntimeError("original trainer main marker changed")
    text = text.replace(marker, override + marker, 1)
    path = work / "original_g2f_trainer_runtime.py"
    path.write_text(text, encoding="utf-8")
    return path


def metric_summary(path: Path):
    import pandas as pd

    p = path / "predictions_test.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    ycol = next((c for c in ("target", "observed", "phenotype", "Yield_Mg_ha", "y_true") if c in df.columns), None)
    pcol = next((c for c in ("prediction", "predicted", "predicted_Yield_Mg_ha", "y_pred") if c in df.columns), None)
    ecol = next((c for c in ("Env", "environment_id", "environment") if c in df.columns), None)
    if ycol is None or pcol is None:
        raise KeyError(f"Could not identify target/prediction columns in {p}: {list(df.columns)}")
    rows = []
    groups = df.groupby(ecol, sort=True) if ecol else [(None, df)]
    for _, g in groups:
        if len(g) < 3 or g[ycol].std() == 0 or g[pcol].std() == 0:
            continue
        rows.append(float(np.corrcoef(g[ycol], g[pcol])[0, 1]))
    pooled = (
        float(np.corrcoef(df[ycol], df[pcol])[0, 1])
        if len(df) > 1 and df[ycol].std() > 0 and df[pcol].std() > 0
        else float("nan")
    )
    return pooled, float(np.mean(rows)) if rows else float("nan"), len(rows), len(df)


def prepare_g_and_e_inputs(master, split, work: Path, tid: int):
    roles = split["split"].astype(str)
    historical = roles.isin({"train", "inner_validation"})
    if not historical.any() or not roles.eq("inner_validation").any() or not roles.eq("target_test").any():
        raise RuntimeError(f"G_AND_E task {tid} missing required split roles")
    inputs = work / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    train_path = inputs / f"{tid:03d}_g_and_e_train.csv"
    split_path = inputs / f"{tid:03d}_g_and_e_fold_split.csv"
    source_train_index_path = inputs / f"{tid:03d}_g_and_e_source_train_index.npy"

    historical_master = master.loc[historical.to_numpy()].reset_index(drop=True)
    historical_split = split.loc[historical.to_numpy()].reset_index(drop=True).copy()
    historical_split["row_index_in_train_df"] = np.arange(len(historical_split), dtype=int)
    historical_split["fold"] = np.where(historical_split["split"].astype(str).eq("inner_validation"), 0, 1)
    historical_master.to_csv(train_path, index=False)
    historical_split.to_csv(split_path, index=False)
    np.save(source_train_index_path, np.flatnonzero(roles.eq("train").to_numpy()).astype(np.int64))
    return train_path, split_path, source_train_index_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, required=True, help="Loss balance lambda in (0, 1)")
    ap.add_argument("--original-code-root", type=Path, required=True)
    ap.add_argument("--benchmark-root", type=Path, required=True)
    ap.add_argument("--snp-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--scheme", choices=["ENV", "G_AND_E", "both"], default="both")
    ap.add_argument("--run-ids", help="Optional comma-separated global_index subset")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train-python", type=Path, default=Path(sys.executable))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    w_pcc = round(2.0 * a.lam, 6)
    w_mse = round(2.0 * (1.0 - a.lam), 6)
    orig = a.original_code_root.resolve()
    bench = a.benchmark_root.resolve()
    snp = a.snp_root.resolve()
    work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)

    manifest_path = bench / "control/task_manifest_190.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    import pandas as pd

    manifest = pd.read_csv(manifest_path, low_memory=False)
    schemes = {"ENV", "G_AND_E"} if a.scheme == "both" else {a.scheme}
    manifest = manifest.loc[manifest["scheme"].astype(str).isin(schemes)].copy()
    if a.run_ids:
        ids = [int(x) for x in a.run_ids.split(",") if x.strip()]
    elif a.smoke:
        ids = [int(manifest.iloc[0].global_index)]
    else:
        ids = [int(x) for x in manifest.global_index]

    selected = {int(r.global_index): r for _, r in manifest.iterrows()}
    trainer = orig / "code_references/interpretability_v25/vendor/g2f_trainer/train_g2f_external_weights.py"
    arch = trainer.parent / "architecture"
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    runtime = patch_trainer(trainer, work)

    print(f"[G2F] lam={a.lam:.2f} (w_PCC={w_pcc}, w_MSE={w_mse}), tasks={len(ids)}", flush=True)
    rows = []
    c = "full_weighted"
    for tid in ids:
        task = selected[tid]
        source_weights = bench / "fast_emmax_weights" / f"{tid:03d}"
        if not (source_weights / "g_weight.npy").is_file():
            raise FileNotFoundError(source_weights / "g_weight.npy")
        out = work / "results" / c / f"{tid:03d}"
        if (out / "COMPLETE").is_file() and not a.force:
            print(f"SKIP complete lam={a.lam:.2f} task={tid:03d}", flush=True)
        else:
            if out.exists() and any(out.iterdir()) and not a.force:
                out.rename(out.with_name(out.name + ".failed_" + time.strftime("%Y%m%d_%H%M%S")))
            out.mkdir(parents=True, exist_ok=True)
            train_csv = Path(str(task.master_csv))
            split_csv = Path(str(task.split_csv))
            runtime_test = work / "inputs" / f"{tid:03d}_target_test.csv"
            runtime_test.parent.mkdir(parents=True, exist_ok=True)
            master = pd.read_csv(train_csv, low_memory=False)
            split = pd.read_csv(split_csv, low_memory=False)
            if len(master) != len(split):
                raise RuntimeError(f"master/split row mismatch for {tid}")
            target_rows = master.loc[split["split"].astype(str).eq("target_test").to_numpy()].copy()
            target_rows.to_csv(runtime_test, index=False)
            scheme = str(task.scheme).lower()
            if scheme == "g_and_e":
                train_csv, split_csv, manifest_index_path = prepare_g_and_e_inputs(master, split, work, tid)
                fold = "0"
            else:
                manifest_index_path = None
                fold = "1"
            cmd = [
                str(a.train_python), "-u", str(runtime),
                "--scenario", scheme,
                "--fold-id", fold,
                "--split-csv", str(split_csv),
                "--test-csv", str(runtime_test),
                "--g-weight-path", str(source_weights / "g_weight.npy"),
                "--gxe-weight-path", str(source_weights / "gxe_weight.npy"),
                "--gwas-snp-index", str(source_weights / "gwas_snp_index.csv"),
                "--output-dir", str(out),
                "--seed", "3407",
                "--epochs", "60",
                "--patience", "7",
                "--batch-size", "128",
                "--num-workers", "8",
                "--architecture-mode", "full",
                "--pcc-loss-weight", str(w_pcc),
                "--rmse-weight", str(w_mse),
            ]
            if scheme == "env":
                cmd.extend(["--target-env", str(task.target_label)])
            env = dict(os.environ)
            env["TRAIN_MASTER"] = str(train_csv)
            env["TEST_MASTER"] = str(runtime_test)
            env["SNP_DIR"] = str(snp)
            if manifest_index_path is None:
                env.pop("FAST_EMMAX_MANIFEST_INDEX_PATH", None)
            else:
                env["FAST_EMMAX_MANIFEST_INDEX_PATH"] = str(manifest_index_path)
            print("RUN " + " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=arch, env=env, check=True)
            (out / "COMPLETE").write_text("PASS\n", encoding="utf-8")
        mm = metric_summary(out)
        if mm:
            rows.append({
                "lam": a.lam,
                "w_pcc": w_pcc,
                "w_mse": w_mse,
                "condition": c,
                "global_index": tid,
                "trait": task.get("trait", ""),
                "scheme": task.get("scheme", "ENV"),
                "generalization": task.get("generalization", ""),
                "split_key": task.get("split_key", ""),
                "macro_pcc": mm[1],
                "pooled_pcc": mm[0],
                "n_test_environments": mm[2],
                "test_records": mm[3],
            })
    out_csv = work / "g2f_weighted_lambda_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"SUMMARY={out_csv}", flush=True)


if __name__ == "__main__":
    main()
