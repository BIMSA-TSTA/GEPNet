#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment_gradient_shap_v17 import expected_gradients_batch


class ToyModel(torch.nn.Module):
    def forward(self, genotype, environment):
        prediction = (genotype[:, :2] * environment).sum(dim=1)
        return prediction, {}


model = ToyModel()
genotype = torch.tensor([[2.0, 3.0], [5.0, 7.0]], dtype=torch.float32)
environment = torch.tensor([[11.0, 13.0], [17.0, 19.0]], dtype=torch.float32)
background = torch.zeros((1, 2), dtype=torch.float32)
observed = expected_gradients_batch(
    model, genotype, environment, background,
    nsamples=5, rng=np.random.default_rng(3407),
)
expected = genotype[:, :2] * environment
assert torch.allclose(observed, expected, rtol=0.0, atol=1e-7), (observed, expected)
print("ENVIRONMENT EXPECTED GRADIENTS: genotype fixed, environment varied")
print("TOY BILINEAR MAX ERROR:", float(torch.max(torch.abs(observed - expected))))
print("UNIT TEST ENVIRONMENT GRADIENTSHAP V17 PASSED")
