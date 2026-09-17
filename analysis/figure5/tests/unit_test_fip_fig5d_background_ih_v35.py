#!/usr/bin/env python3
"""Small analytic test of the explicit-background IH kernel."""

from __future__ import annotations

import numpy as np
import torch

from export_fip_fig5d_background_ih_v35 import integrated_hessians_background


class Bilinear(torch.nn.Module):
    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("matrix", matrix)

    def forward(self, genotype: torch.Tensor, environment: torch.Tensor):
        prediction = torch.einsum("bi,ij,bj->b", genotype, self.matrix, environment)
        return prediction, {}

    def set_attribution_missing_mask(self, missing_mask: torch.Tensor | None) -> None:
        self._attribution_missing_mask = missing_mask

    def clear_attribution_missing_mask(self) -> None:
        self._attribution_missing_mask = None


def main() -> None:
    torch.set_default_dtype(torch.float64)
    matrix = torch.tensor([[2.0, -1.0], [0.5, 3.0], [-2.0, 0.25]])
    model = Bilinear(matrix)
    foreground = torch.tensor([[1.5, -0.5, 2.0], [0.2, 1.2, -1.0]])
    baseline = torch.tensor([[0.5, 0.0, 1.0], [-0.8, 0.2, 0.5]])
    environment = torch.tensor([[2.0, -1.0], [0.5, 1.5]])
    env_ref = np.asarray([0.0, 0.5], dtype=np.float64)
    selected_snps = np.asarray([0, 2], dtype=np.int64)
    factors = np.asarray([0, 1], dtype=np.int64)
    observed = integrated_hessians_background(
        model, foreground, environment, baseline, selected_snps, env_ref,
        factor_indices=factors, n_quad=50, missing_mask=None,
        factor_vjp_chunk=2,
    ).detach().numpy()
    expected = np.zeros_like(observed)
    for batch in range(len(foreground)):
        for local_snp, snp in enumerate(selected_snps):
            for local_factor, factor in enumerate(factors):
                expected[batch, local_snp, local_factor] = (
                    (foreground[batch, snp].item() - baseline[batch, snp].item())
                    * (environment[batch, factor].item() - env_ref[factor])
                    * matrix[snp, factor].item()
                    / 4.0
                )
    np.testing.assert_allclose(observed, expected, rtol=2.0e-6, atol=2.0e-8)

    missing = torch.zeros_like(foreground, dtype=torch.bool)
    missing[0, 0] = True
    masked = integrated_hessians_background(
        model, foreground, environment, baseline, selected_snps, env_ref,
        factor_indices=factors, n_quad=50, missing_mask=missing,
        factor_vjp_chunk=2,
    ).detach().numpy()
    np.testing.assert_allclose(masked[0, 0], 0.0, atol=1.0e-12)
    print("PASS: explicit-background IH matches the analytic bilinear result")


if __name__ == "__main__":
    main()
