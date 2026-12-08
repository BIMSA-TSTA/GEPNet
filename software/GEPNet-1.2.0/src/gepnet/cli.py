"""Small package-information command that does not start training."""

from __future__ import annotations

import json

from . import __version__
from .paths import package_root
from .loss_grid import loss_grid_parameters
from .ablation_contract import ABLATIONS


def main() -> None:
    root = package_root()
    base = json.loads((root / "config/training_macro_pcc.json").read_text())
    grid = json.loads((root / "config/grid_search.json").read_text())
    candidates = loss_grid_parameters(base, grid)
    lambdas = grid["parameters"]["loss_lambda"]
    print(f"GEPNet research package {__version__}")
    print(f"FIP_ROOT={root}")
    print("G2F_FULL_427478=available")
    print("G2F_LD16815=available_as_supplement")
    print(f"FIP_COMPONENT_ABLATIONS={len(ABLATIONS)}")
    print(f"LOSS_CANDIDATES={len(candidates)}")
    for loss_lambda, item in zip(lambdas, candidates, strict=True):
        print(
            f"lambda={float(loss_lambda):.2f}; "
            f"PCC={item['pcc_loss_weight']:.2f}; "
            f"MSE={item['mse_loss_weight']:.2f}"
        )


if __name__ == "__main__":
    main()
