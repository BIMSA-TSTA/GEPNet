#!/usr/bin/env python3
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

try:
    import torch
except ModuleNotFoundError:
    print("V21_CPU_ARCHITECTURE_TEST_DEFERRED: torch is not installed in this packaging environment")
    raise SystemExit(0)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from v21_full_model import instantiate_v21_full

args = SimpleNamespace(
    no_snp_standardize=False, block_size=16, d_model=32, n_heads=4,
    n_layers=2, dropout=.15, base_gxe_scale=.49, gate_delta=.10,
    resolved_dominance_mode="hard", dominance_init_scale=.05,
    dominance_max_scale=.25, heterozygosity_init_scale=.05,
    heterozygosity_max_scale=.25, film_gamma_scale=.1, film_beta_scale=.1,
    disable_dominance=False, disable_heterozygosity=False,
)
n = 64
model, _ = instantiate_v21_full(
    architecture_dir=ROOT / "vendor/g2f_trainer/v15_architecture",
    args=args, n_snps=n, env_dim=6,
    g_weight=np.ones(n, np.float32), gxe_weight=np.ones(n, np.float32),
    block_starts=np.array([0, 16, 32, 48]),
    block_ends=np.array([16, 32, 48, 64]),
    block_chrom_ids=np.array([0, 0, 1, 1]), n_chromosomes=2,
    snp_mean=np.ones(n, np.float32), snp_std=np.ones(n, np.float32),
    device=torch.device("cpu"),
)
x = torch.randint(0, 3, (4, n), dtype=torch.float32)
e = torch.randn(4, 6)
y, aux = model(x, e)
assert y.shape == (4,) and torch.isfinite(y).all()
y.square().mean().backward()
assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
assert not any((model.remove_g, model.remove_gxe, model.remove_d, model.remove_h, model.remove_ca, model.remove_env_head))
assert float(aux["dominance_scale"]) == 1.0
assert float(aux["heterozygosity_scale"]) == 1.0
print("V21_FULL_CPU_FORWARD_BACKWARD_PASS")
