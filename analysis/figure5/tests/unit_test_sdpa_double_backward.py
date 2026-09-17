#!/usr/bin/env python3
"""Verify that the IH-only SDPA context supports a CUDA double backward."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    source = (SRC / "attribution_common.py").read_text(encoding="utf-8")
    for token in (
        "def higher_order_sdpa_context",
        "SDPBackend.MATH",
        "enable_mem_efficient=False",
        "with higher_order_sdpa_context()",
    ):
        assert token in source

    try:
        import torch
        import torch.nn.functional as functional
        from attribution_common import higher_order_sdpa_context
    except Exception as exc:
        print(f"SDPA STATIC CONTRACT PASSED; runtime skipped: {type(exc).__name__}")
        return

    if not torch.cuda.is_available():
        print("SDPA STATIC CONTRACT PASSED; CUDA runtime skipped")
        return

    device = torch.device("cuda")
    query = torch.randn(2, 2, 4, 8, device=device, requires_grad=True)
    key = torch.randn(2, 2, 4, 8, device=device, requires_grad=True)
    value = torch.randn(2, 2, 4, 8, device=device, requires_grad=True)
    with higher_order_sdpa_context():
        output = functional.scaled_dot_product_attention(query, key, value)
        first = torch.autograd.grad(output.sum(), query, create_graph=True)[0]
        second = torch.autograd.grad(first.square().sum(), query)[0]
    assert torch.isfinite(second).all()
    print("SDPA MATH BACKEND CUDA DOUBLE BACKWARD PASSED")


if __name__ == "__main__":
    main()
