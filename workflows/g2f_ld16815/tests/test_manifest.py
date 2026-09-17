#!/usr/bin/env python3
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import M2_TASKS, M3_TASKS, SMOKE_IDS, TASKS, TRAITS

frame = pd.read_csv(ROOT / "state/ge_biformer_run_manifest_55.csv", dtype={"source_task_id": str})
assert len(frame) == TASKS == 55
assert frame.run_id.astype(int).tolist() == list(range(55))
assert frame.output_key.astype(str).is_unique
assert set(frame.trait.astype(str)) == set(TRAITS)
assert int(frame.scenario.eq("M2").sum()) == M2_TASKS == 50
assert int(frame.scenario.eq("M3").sum()) == M3_TASKS == 5
assert frame.groupby(["trait", "scenario"]).size().to_dict() == {
    (trait, scenario): 10 if scenario == "M2" else 1
    for trait in TRAITS for scenario in ("M2", "M3")
}
assert tuple(frame.iloc[list(SMOKE_IDS)].run_id.astype(int)) == SMOKE_IDS
print("MANIFEST_55_PASS")
