#!/usr/bin/env python3
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from factor_ih import integrated_hessians_snp_factors


class Bilinear(torch.nn.Module):
    def forward(self, x, e):
        y = x[:, 0] * e[:, 0] + 2.0 * x[:, 1] * e[:, 1]
        return y, {}


x = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32)
e = torch.tensor([[6.0, 7.0], [8.0, 9.0]], dtype=torch.float32)
observed = integrated_hessians_snp_factors(
    Bilinear(), x, e, np.array([0, 1]), np.zeros(2, dtype=np.float32),
    np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32),
    n_quad=25, factor_vjp_chunk=2,
).detach().numpy()

expected = np.zeros((2, 2, 2), dtype=np.float32)
expected[:, 0, 0] = x[:, 0].numpy() * e[:, 0].numpy() / 4.0
expected[:, 1, 1] = 2.0 * x[:, 1].numpy() * e[:, 1].numpy() / 4.0
error = float(np.max(np.abs(observed - expected)))
scale = max(float(np.max(np.abs(expected))), 1.0)
relative_error = error / scale
print(f"FACTOR IH max abs error: {error:.8f}")
print(f"FACTOR IH scale-relative error: {relative_error:.8e}")
# The network derivatives and the 25-point quadrature are evaluated in
# float32, as in production.  Use a scale-aware tolerance so the test checks
# the formula rather than failing on harmless float32 accumulation error.
assert relative_error < 5e-6
assert np.max(np.abs(observed[:, 0, 1])) < 2e-6
assert np.max(np.abs(observed[:, 1, 0])) < 2e-6
print("UNIT TEST FACTOR IH V13 PASSED")
