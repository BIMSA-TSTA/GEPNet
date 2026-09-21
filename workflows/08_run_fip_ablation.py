#!/usr/bin/env python3
"""Run one controlled FIP component ablation with the selected loss recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gepnet import fip_common as common
from gepnet.ablation_contract import ABLATIONS
from gepnet.loss_grid import METHODS_LOSS_LAMBDAS, loss_weights
from gepnet.reproduction import (
    TRAINING_PROFILE,
    command_for,
    input_fingerprint,
    json_read,
    json_write,
    task_by_id,
    validate_prior,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--component-ablation", choices=ABLATIONS, required=True)
    parser.add_argument(
        "--loss-lambda",
        type=float,
        choices=METHODS_LOSS_LAMBDAS,
        default=0.75,
        help="Use the loss balance selected for the reported controlled ablations.",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    task = task_by_id(args.task_id)
    profile = json_read(TRAINING_PROFILE)
    paired = loss_weights(args.loss_lambda)
    profile.update(paired)
    profile["component_ablation"] = args.component_ablation
    if args.smoke:
        profile.update(epochs=2, patience=2, num_workers=0)

    mode = "smoke" if args.smoke else "formal"
    output = (
        ROOT
        / "results"
        / "ablation"
        / args.component_ablation.lower()
        / mode
        / f"task_{task.task_id}"
    )
    command = command_for(task, output, profile, device=args.device)
    context = {
        "task": common.task_identity(task),
        "component_ablation": args.component_ablation,
        "mode": mode,
        "loss": paired,
        "checkpoint_metric": profile["checkpoint_metric"],
        "test_used_for_selection": False,
        "device": args.device,
    }

    if args.dry_run:
        print(json.dumps({"context": context, "command": command}, indent=2))
        return

    dosage = common.load_dosage_npz()
    prior_audit = validate_prior(task, dosage.marker_ids)
    context["input_fingerprint"] = input_fingerprint(task)
    if (output / "COMPLETE").is_file():
        provenance = json_read(output / "workflow_provenance.json")
        if provenance.get("context") != context:
            raise ValueError("Completed ablation context changed; use a new output directory")
        print(f"ALREADY_COMPLETE={output}")
        return

    subprocess.run(command, check=True)
    json_write(
        output / "workflow_provenance.json",
        {
            "status": "PASS",
            "context": context,
            "prior_alignment": prior_audit,
            "full_model_retrained": False,
        },
    )
    (output / "COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(f"ABLATION_COMPLETE={output}")


if __name__ == "__main__":
    main()
