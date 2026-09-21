#!/usr/bin/env python3
"""Run the Methods-defined six-candidate loss search for a G2F task."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .loss_grid import methods_loss_candidates


RUNNERS = {
    "full": "gepnet.g2f_full.train_full",
    "ld": "gepnet.g2f.train_ld_panel",
}


def _output_dir(arguments: list[str]) -> Path:
    try:
        return Path(arguments[arguments.index("--output-dir") + 1])
    except (ValueError, IndexError) as exc:
        raise SystemExit("The wrapped trainer arguments must include --output-dir PATH") from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Search six paired loss candidates on validation MacroPCC. "
            "The held-out test set is evaluated only by the optional final run."
        )
    )
    parser.add_argument("--runner", choices=sorted(RUNNERS), required=True)
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-final", action="store_true")
    known, trainer_args = parser.parse_known_args()

    base_output = _output_dir(trainer_args)
    candidates = methods_loss_candidates()
    plan = []
    for index, candidate in enumerate(candidates, start=1):
        trial_dir = known.search_dir / f"candidate_{index:02d}"
        command = [
            sys.executable, "-m", RUNNERS[known.runner], *trainer_args,
            "--pcc-loss-weight", str(candidate["pcc_loss_weight"]),
            "--global-mse-weight", str(candidate["mse_loss_weight"]),
            "--selection-only",
        ]
        output_index = command.index("--output-dir") + 1
        command[output_index] = str(trial_dir)
        plan.append({"candidate": index, **candidate, "output_dir": str(trial_dir)})
        if not known.dry_run:
            subprocess.run(command, check=True)

    known.search_dir.mkdir(parents=True, exist_ok=True)
    (known.search_dir / "loss_search_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )
    if known.dry_run:
        print(json.dumps(plan, indent=2))
        return

    for item in plan:
        metrics = json.loads(
            (Path(item["output_dir"]) / "metrics.json").read_text(encoding="utf-8")
        )
        item["validation_macro_pcc"] = float(metrics["best_validation_macro_pcc"])
    selected = max(plan, key=lambda item: (item["validation_macro_pcc"], -item["candidate"]))
    result = {
        "selection_metric": "validation_macro_pcc",
        "test_used_for_selection": False,
        "selected": selected,
        "candidates": plan,
    }
    (known.search_dir / "loss_search_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    if known.run_final:
        final_command = [
            sys.executable, "-m", RUNNERS[known.runner], *trainer_args,
            "--pcc-loss-weight", str(selected["pcc_loss_weight"]),
            "--global-mse-weight", str(selected["mse_loss_weight"]),
        ]
        final_output_index = final_command.index("--output-dir") + 1
        final_command[final_output_index] = str(base_output)
        subprocess.run(final_command, check=True)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
