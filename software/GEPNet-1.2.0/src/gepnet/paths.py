"""Resolve repository resources for editable and wheel installations."""

from __future__ import annotations

import os
from pathlib import Path


def package_root() -> Path:
    """Return the FIP workflow root without changing scientific defaults."""
    configured = os.environ.get("GEPNET_FIP_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    module_path = Path(__file__).resolve()
    if module_path.parent.parent.name == "src":
        checkout_root = module_path.parents[2]
        if (checkout_root / "config").is_dir() and (checkout_root / "vendor").is_dir():
            return checkout_root

    return module_path.parent
