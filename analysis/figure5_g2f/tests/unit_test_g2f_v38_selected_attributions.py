#!/usr/bin/env python3
"""Small CPU identities for the selected Expected-Gradients and IH kernels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from export_g2f_record_gradientshap_v38 import selected_expected_gradients  # noqa: E402
from g2f_fig5_common_v38 import integrated_hessians_background  # noqa: E402


class LinearModel(torch.nn.Module):
    def __init__(self, coefficient: torch.Tensor):
        super().__init__()
        self.register_buffer("coefficient", coefficient)

    def forward(self, x: torch.Tensor, environment: torch.Tensor):
        return (x * self.coefficient).sum(dim=1), None


class BilinearModel(torch.nn.Module):
    def __init__(self, matrix: torch.Tensor):
        super().__init__()
        self.register_buffer("matrix", matrix)

    def forward(self, x: torch.Tensor, environment: torch.Tensor):
        return torch.einsum("bi,ij,bj->b", x, self.matrix, environment), None


def test_selected_expected_gradients() -> None:
    coefficient = torch.tensor([0.2, -0.5, 1.2, 0.7, -0.1], dtype=torch.float32)
    foreground = torch.tensor([[1., 2., 3., 4., 5.], [2., 1., 0., 3., 4.]])
    environments = torch.zeros((2, 2), dtype=torch.float32)
    backgrounds = np.asarray([
        [0., 0., 0., 0., 0.], [1., 1., 1., 1., 1.], [2., 2., 2., 2., 2.],
    ], dtype=np.float32)
    selected = np.asarray([1, 3], dtype=np.int64)
    nsamples = 7
    seed = 91
    observed = selected_expected_gradients(
        LinearModel(coefficient), foreground, environments, backgrounds, selected,
        nsamples=nsamples, seed=seed, monte_carlo_batch_size=3,
    )
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(backgrounds), size=(len(foreground), nsamples))
    rng.uniform(0.0, 1.0, size=(len(foreground), nsamples))
    expected = np.empty_like(observed)
    x = foreground.numpy()
    for row in range(len(x)):
        base_mean = backgrounds[choices[row]].mean(axis=0)
        expected[row] = (x[row, selected] - base_mean[selected]) * coefficient.numpy()[selected]
    np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-6)


def test_bilinear_integrated_hessian() -> None:
    matrix = torch.tensor([
        [0.2, 0.5], [-0.4, 0.8], [1.1, -0.3],
    ], dtype=torch.float32)
    foreground = torch.tensor([[2.0, 1.0, 0.5]], dtype=torch.float32)
    baseline = torch.tensor([[0.5, 0.0, 0.5]], dtype=torch.float32)
    environment = torch.tensor([[1.5, -0.5]], dtype=torch.float32)
    reference = np.asarray([0.5, 0.0], dtype=np.float32)
    selected = np.asarray([0, 1], dtype=np.int64)
    observed = integrated_hessians_background(
        BilinearModel(matrix), foreground, environment, baseline, selected,
        reference, factor_indices=np.asarray([0], dtype=np.int64),
        n_quad=25, missing_mask=None,
    ).detach().numpy()[:, :, 0]
    delta_x = (foreground - baseline).numpy()[:, selected]
    delta_e = float(environment[0, 0] - reference[0])
    expected = delta_x * matrix.numpy()[selected, 0][None, :] * delta_e / 4.0
    np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=1e-7)


if __name__ == "__main__":
    test_selected_expected_gradients()
    test_bilinear_integrated_hessian()
    print("G2F_V38_SELECTED_ATTRIBUTION_TESTS=PASS")
