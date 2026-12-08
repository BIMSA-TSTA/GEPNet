#!/usr/bin/env python3
"""Three-gear (low / mid / high) hyper-parameter grids for the four tree baselines.

Design rules
------------
* `mid` equals the published production value for every parameter, so a grid run at
  gear=mid reproduces the paper's baseline numbers exactly.
* Selection metric is the **validation MacroPCC** (unweighted mean of per-environment
  PCC on the inner_validation split). The test / final2022 split is never used.
* EXGEP (PC764 + 5-fold stack), GEFormer (1024 tokens / lr 1e-4 / wd 5e-4) and V15
  are locked and are not searched -- see config/tree_grid_3levels.json -> "locked".

CLI
---
    python src/models/tree_grid.py --list                 # show the gears
    python src/models/tree_grid.py --model lightgbm --gears
    python src/models/tree_grid.py --model lightgbm --gear mid --json
    python src/models/tree_grid.py --model lightgbm --all --json-lines
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

GEARS = ("low", "mid", "high")
GRID_PATH = Path(__file__).resolve().parents[2] / "config" / "tree_grid_3levels.json"

MODELS = ("lightgbm", "xgboost", "random_forest", "hist_gradient_boosting")


def load(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or GRID_PATH).read_text(encoding="utf-8"))


def spec(model: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load()
    if model not in cfg["models"]:
        raise KeyError(f"unknown model {model!r}; choose from {sorted(cfg['models'])}")
    return cfg["models"][model]


def gear_params(model: str, gear: str, cfg: dict | None = None) -> dict:
    """Full parameter dict for one gear (grid level `i` of every parameter)."""
    s = spec(model, cfg)
    i = GEARS.index(gear)
    out = dict(s.get("fixed", {}))
    for name, levels in s["grid"].items():
        out[name] = levels[i]
    return out


def expand(model: str, cfg: dict | None = None) -> list[dict]:
    """All 3**k combinations as override dicts (k = number of searched parameters)."""
    s = spec(model, cfg)
    keys = list(s["grid"])
    fixed = dict(s.get("fixed", {}))
    combos = []
    for values in itertools.product(*(s["grid"][k] for k in keys)):
        d = dict(fixed)
        d.update(dict(zip(keys, values)))
        combos.append(d)
    return combos


def combo_id(model: str, params: dict) -> str:
    """Compact, filename-safe id, e.g. lgb__n600_lr0.03_l31 or rf__n400_mf0.5_l2."""
    short = {
        "n_estimators": "n", "learning_rate": "lr", "num_leaves": "l",
        "max_depth": "d", "max_iter": "it", "max_features": "mf",
        "min_samples_leaf": "msl", "l2_regularization": "l2",
        "subsample": "ss", "colsample_bytree": "cs",
    }
    parts = []
    for k in ("n_estimators", "max_iter", "learning_rate", "num_leaves",
              "max_depth", "max_features", "min_samples_leaf", "l2_regularization"):
        if k in params:
            v = params[k]
            vs = ("%g" % v) if isinstance(v, (int, float)) else str(v)
            parts.append(f"{short.get(k, k)}{vs}")
    return f"{model.replace('hist_gradient_boosting', 'histgb').replace('random_forest', 'rf')}__" + "_".join(parts)


def override_json(params: dict, model: str | None = None) -> str:
    """JSON string for `--param-overrides` (keyed by base-model name when given)."""
    if model is None:
        return json.dumps(params, sort_keys=True)
    return json.dumps({model: params}, sort_keys=True)


def macro_pcc_from_group_csv(path: str | Path) -> float:
    """validation MacroPCC from a validation_group_metrics.csv produced by the pipeline."""
    import pandas as pd

    d = pd.read_csv(path)
    if "pcc" not in d.columns:
        raise ValueError(f"{path}: no 'pcc' column")
    pcc = pd.to_numeric(d["pcc"], errors="coerce").dropna()
    return float(pcc.mean()) if len(pcc) else float("nan")


def best_of(records: list[dict], cfg: dict | None = None) -> dict:
    """Pick the winner by validation MacroPCC; ties prefer the mid gear."""
    cfg = cfg or load()
    mid = "mid"
    scored = [r for r in records if r.get("validation_macro_pcc") is not None
              and r["validation_macro_pcc"] == r["validation_macro_pcc"]]
    if not scored:
        raise ValueError("no finite validation_macro_pcc in records")

    def key(r):
        gear_rank = 0 if r.get("gear") == mid else 1
        return (-r["validation_macro_pcc"], gear_rank, r.get("combo_id", ""))

    return sorted(scored, key=key)[0]


def _cli() -> None:
    ap = argparse.ArgumentParser(description="three-gear grids for the tree baselines")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--gear", choices=GEARS)
    ap.add_argument("--config", default=None)
    ap.add_argument("--list", action="store_true", help="print the gear table")
    ap.add_argument("--gears", action="store_true", help="print low/mid/high for --model")
    ap.add_argument("--all", action="store_true", help="print every combination")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--json-lines", action="store_true")
    a = ap.parse_args()
    cfg = load(a.config)

    if a.list:
        for m in MODELS:
            s = cfg["models"][m]
            print(f"[{m}]  searched: {', '.join(s['grid'])}   fixed: {s.get('fixed') or '-'}")
            for g in GEARS:
                print(f"    {g:4s}: {gear_params(m, g, cfg)}")
        return

    if not a.model:
        ap.error("--model is required unless --list is used")

    if a.gears:
        for g in GEARS:
            print(f"{g:4s}: {gear_params(a.model, g, cfg)}")
        return

    if a.all:
        combos = expand(a.model, cfg)
        for c in combos:
            if a.json_lines:
                print(override_json({a.model: c}))
            else:
                print(f"{combo_id(a.model, c):28s} {c}")
        print(f"# {len(combos)} combinations", file=sys.stderr)
        return

    if a.gear:
        p = gear_params(a.model, a.gear, cfg)
        print(override_json({a.model: p}) if a.json else f"{a.gear}: {p}")
        return

    ap.error("nothing to do: pass --list / --gears / --gear GEAR / --all")


if __name__ == "__main__":
    _cli()
