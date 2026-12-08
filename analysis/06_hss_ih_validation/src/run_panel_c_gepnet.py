#!/usr/bin/env python3
"""Panel C: End-to-end GEPNet retraining + true PyTorch Integrated Hessians + HSS-IH validation.

Aligned with Panels A and B across four scenarios (5 independent replicates each = 20 runs):
  1. linear      : 10 planted linear GxE pairs distributed across environments
  2. quadratic   : 10 planted quadratic (G x E^2) pairs distributed across environments
  3. correlated  : 10 planted GxE pairs in 5 driver-decoy correlated environment pairs (rho=0.70)
  4. null        : 0 planted GxE pairs (main effects + environment + noise only)

Each replicate trains the compact simulation GEPNet end-to-end on GPU:
  1. Train-only main-effect GWAS and GxE GWAS weights (-log10(p) scaled).
  2. End-to-end training of the GEPNet architecture (GWAS-weighted G & GxE block encoders,
     dominance/heterozygosity channels, cross-attention, independent environment head,
     within-environment PCC + MSE composite loss).
  3. Exact second-order PyTorch Integrated Hessians (25-point Gauss-Legendre quadrature,
     double backward with math SDPA kernel) -> per-material IH tensor (n_mat x n_snp x n_env).
  4. Archived simulation screening:
       - Top 1% mean |IH| + 100x material bootstrap (>= 99/100)
       - Strongest normalized linear/quadratic environment per SNP
       - Selection-aware maximum-null calibration (999 within-env permutations, p < 0.002).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE_SEED = 3407
SCENARIOS = ("linear", "quadratic", "correlated", "null")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def standardize(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    mean = arr.mean(axis=axis, keepdims=True)
    std = arr.std(axis=axis, keepdims=True)
    return (arr - mean) / np.where(std > 1e-12, std, 1.0)


@contextlib.contextmanager
def math_sdpa_context():
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.MATH]):
            yield
    elif torch.cuda.is_available() and hasattr(torch.backends.cuda, "sdp_kernel"):
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            yield
    else:
        yield


def simulate_dataset(scenario: str, rep: int, n_materials: int = 300, n_envs: int = 10,
                     n_snps: int = 500, n_features: int = 10, n_planted: int = 10,
                     n_main: int = 10, h2: float = 0.60, effect: float = 0.35, rho: float = 0.70) -> dict:
    seed = int(np.random.SeedSequence([BASE_SEED + 909, SCENARIOS.index(scenario), rep]).generate_state(1)[0])
    rng = np.random.default_rng(seed)

    maf = rng.uniform(0.20, 0.45, size=n_snps)
    raw_g = rng.binomial(2, maf, size=(n_materials, n_snps)).astype(np.float32)
    g_std = standardize(raw_g, axis=0).astype(np.float32)
    env = standardize(rng.normal(size=(n_envs, n_features)), axis=0).astype(np.float32)

    if scenario == "correlated":
        n_pairs = n_features // 2
        for k in range(n_pairs):
            drv, dec = 2 * k, 2 * k + 1
            e_drv = env[:, drv].astype(np.float64)
            indep = standardize(rng.normal(size=n_envs))
            proj = np.sum(e_drv * indep) / np.sum(e_drv ** 2)
            indep = standardize(indep - e_drv * proj)
            env[:, dec] = (rho * e_drv + math.sqrt(max(0.0, 1.0 - rho ** 2)) * indep).astype(np.float32)

    usable = np.flatnonzero(raw_g.std(axis=0) > 1e-6)
    causal = rng.choice(usable, size=n_main + n_planted, replace=False)
    main_snps = causal[:n_main]
    inter_snps = causal[n_main:]

    g_main = (g_std[:, main_snps] @ rng.normal(0, 0.18, size=n_main)).astype(np.float64)
    e_main = (env @ rng.normal(0, 0.30, size=n_features)).astype(np.float64)
    genetic = np.broadcast_to(g_main[:, None], (n_materials, n_envs)).copy()

    true_pairs = np.empty((0, 2), dtype=np.int64)
    decoy_pairs = np.empty((0, 2), dtype=np.int64)
    true_snps = np.empty(0, dtype=np.int64)

    if scenario != "null":
        signs = rng.choice((-1.0, 1.0), size=n_planted)
        if scenario == "correlated":
            drivers = np.arange(0, 2 * (n_features // 2), 2, dtype=np.int64)
            f_idx = rng.choice(drivers, size=n_planted, replace=True)
            decoy_pairs = np.column_stack((inter_snps, f_idx + 1))
        else:
            f_idx = rng.integers(n_features, size=n_planted)
        factors = env[:, f_idx].astype(np.float64)
        if scenario == "quadratic":
            factors = standardize(factors ** 2, axis=0)
        genetic += effect * np.einsum("ij,kj->ik", g_std[:, inter_snps] * signs, factors)
        true_pairs = np.column_stack((inter_snps, f_idx))
        true_snps = inter_snps.astype(np.int64)

    noise_sd = float(genetic.std()) * math.sqrt((1.0 - h2) / h2)
    noise = rng.normal(0.0, noise_sd, size=genetic.shape)
    y = (genetic + e_main[None, :] + noise).astype(np.float32)

    return {
        "raw_g": raw_g,
        "g_std": g_std,
        "env": env,
        "y": y,
        "true_pairs": true_pairs,
        "decoy_pairs": decoy_pairs,
        "true_snps": true_snps,
        "seed": seed,
    }


def compute_gwas_weights(g_std: np.ndarray, env: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast train-only main-effect and GxE GWAS -log10(p) weights (normal approximation)."""
    n_mat, n_env = y.shape
    y_env_centered = y - y.mean(axis=0, keepdims=True)

    # 1) Main-effect GWAS: correlation of genotype with material mean phenotype
    y_mat = y_env_centered.mean(axis=1)
    y_mat_std = (y_mat - y_mat.mean()) / (y_mat.std() + 1e-12)
    r_g = (g_std.T @ y_mat_std) / n_mat
    t_g = np.abs(r_g) * math.sqrt(n_mat - 2) / np.sqrt(np.maximum(1e-8, 1.0 - r_g ** 2))
    # Approximate -log10(p) from z^2/2 / ln(10)
    logp_g = np.clip((t_g ** 2) / (2.0 * math.log(10.0)), 0.0, 20.0)
    w_g = (logp_g / (logp_g.mean() + 1e-8)).astype(np.float32)

    # 2) GxE GWAS: max squared correlation across linear & quadratic environment slopes
    e_lin = env.astype(np.float64)
    e_sq = standardize(e_lin ** 2, axis=0)
    g_dot_y = g_std.astype(np.float64).T @ y_env_centered.astype(np.float64)  # (n_snps, n_env)
    g_ss = np.sum(g_std.astype(np.float64) ** 2, axis=0)
    y_ss = float(np.sum(y_env_centered.astype(np.float64) ** 2))
    max_r2 = np.zeros(g_std.shape[1], dtype=np.float64)
    for basis in (e_lin, e_sq):
        b_ss = np.sum(basis ** 2, axis=0)
        num = g_dot_y @ basis
        den = np.sqrt(np.maximum(1e-12, g_ss[:, None] * b_ss[None, :] * y_ss))
        max_r2 = np.maximum(max_r2, np.max((num / den) ** 2, axis=1))
    n_tot = n_mat * n_env
    t_gxe_sq = max_r2 * (n_tot - 2) / np.maximum(1e-8, 1.0 - max_r2)
    logp_gxe = np.clip(t_gxe_sq / (2.0 * math.log(10.0)), 0.0, 20.0)
    w_gxe = (logp_gxe / (logp_gxe.mean() + 1e-8)).astype(np.float32)
    return w_g, w_gxe


class CompactGEPNet(nn.Module):
    """Faithful GEPNet architecture for end-to-end simulation validation:
    - GWAS-weighted G-main branch and GxE branch with chromosome-wise block tokenization
    - Dominance / heterozygosity channels
    - Cross-Attention coupling between genomic block tokens and environmental feature tokens
    - Independent environmental prediction head + environment-conditioned genomic head.
    """

    def __init__(self, n_snps: int, n_env: int, w_g: np.ndarray, w_gxe: np.ndarray,
                 block_size: int = 50, d_model: int = 48, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_snps = n_snps
        self.n_env = n_env
        self.block_size = block_size
        self.n_blocks = math.ceil(n_snps / block_size)
        self.pad_len = self.n_blocks * block_size - n_snps

        self.register_buffer("w_g", torch.as_tensor(w_g, dtype=torch.float32))
        self.register_buffer("w_gxe", torch.as_tensor(w_gxe, dtype=torch.float32))

        # Per-block shared encoders for G-main (additive + smooth dominance) and GxE
        self.g_tok = nn.Sequential(nn.Linear(block_size * 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.gxe_tok = nn.Sequential(nn.Linear(block_size * 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.block_pos = nn.Parameter(torch.randn(1, self.n_blocks, d_model) * 0.02)

        # Per-feature environmental token embeddings
        self.env_val_proj = nn.Linear(1, d_model)
        self.env_id_emb = nn.Parameter(torch.randn(1, n_env, d_model) * 0.02)
        self.env_norm = nn.LayerNorm(d_model)

        # Cross-Attention: genomic GxE tokens query environmental tokens
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )
        self.ffn_norm = nn.LayerNorm(d_model)

        # Heads: G-main head, GxE cross-attended head, independent Env head
        self.g_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.gxe_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.env_head = nn.Sequential(nn.Linear(n_env, 32), nn.GELU(), nn.Linear(32, 1))

    def _blockify(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len))
        return x.view(x.shape[0], self.n_blocks, self.block_size)

    def forward(self, x_std: torch.Tensor, env_x: torch.Tensor) -> torch.Tensor:
        # Smooth dominance proxy (differentiable everywhere for 2nd-order IH)
        dom = torch.exp(-0.5 * (x_std ** 2))

        xg = self._blockify(x_std * self.w_g)
        dg = self._blockify(dom * self.w_g)
        t_g = self.g_tok(torch.cat([xg, dg], dim=-1)) + self.block_pos

        xge = self._blockify(x_std * self.w_gxe)
        dge = self._blockify(dom * self.w_gxe)
        t_gxe = self.gxe_tok(torch.cat([xge, dge], dim=-1)) + self.block_pos

        # Environmental tokens: (B, n_env, d_model)
        e_tok = self.env_norm(self.env_val_proj(env_x.unsqueeze(-1)) + self.env_id_emb)

        # Cross-attention coupling
        attn_out, _ = self.cross_attn(t_gxe, e_tok, e_tok, need_weights=False)
        h = self.attn_norm(t_gxe + attn_out)
        h = self.ffn_norm(h + self.ffn(h))

        pred_g = self.g_head(t_g.mean(dim=1))
        pred_gxe = self.gxe_head(h.mean(dim=1))
        pred_e = self.env_head(env_x)
        return (pred_g + pred_gxe + pred_e).squeeze(-1)


def within_env_pcc_loss(pred: torch.Tensor, target: torch.Tensor, env_idx: torch.Tensor) -> torch.Tensor:
    losses = []
    for e in torch.unique(env_idx):
        mask = env_idx == e
        if mask.sum() < 4:
            continue
        p = pred[mask] - pred[mask].mean()
        t = target[mask] - target[mask].mean()
        r = (p * t).sum() / (torch.sqrt((p ** 2).sum() * (t ** 2).sum()) + 1e-8)
        losses.append(1.0 - r)
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=pred.device)


def train_gepnet(g_std: np.ndarray, env: np.ndarray, y: np.ndarray, w_g: np.ndarray, w_gxe: np.ndarray,
                 device: torch.device, epochs: int = 80, batch_size: int = 256, lr: float = 2e-3) -> tuple[CompactGEPNet, float]:
    n_mat, n_env = y.shape
    mat_idx = np.repeat(np.arange(n_mat), n_env)
    env_idx = np.tile(np.arange(n_env), n_mat)
    X_all = torch.as_tensor(g_std[mat_idx], dtype=torch.float32)
    E_all = torch.as_tensor(env[env_idx], dtype=torch.float32)
    Y_all = torch.as_tensor(y.reshape(-1), dtype=torch.float32)
    I_all = torch.as_tensor(env_idx, dtype=torch.long)

    # 85/15 material split for early stopping monitoring
    perm_m = np.random.permutation(n_mat)
    n_val_m = max(30, int(0.15 * n_mat))
    val_m = set(perm_m[:n_val_m].tolist())
    val_mask = np.isin(mat_idx, list(val_m))
    tr_mask = ~val_mask

    tr_loader = DataLoader(TensorDataset(X_all[tr_mask], E_all[tr_mask], Y_all[tr_mask], I_all[tr_mask]),
                           batch_size=batch_size, shuffle=True)

    model = CompactGEPNet(g_std.shape[1], env.shape[1], w_g, w_gxe).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_pcc = -1.0
    best_state = None
    patience = 12
    bad = 0

    X_val = X_all[val_mask].to(device)
    E_val = E_all[val_mask].to(device)
    Y_val = Y_all[val_mask].cpu().numpy()
    I_val = env_idx[val_mask]

    for _ in range(epochs):
        model.train()
        for xb, eb, yb, ib in tr_loader:
            xb, eb, yb, ib = xb.to(device), eb.to(device), yb.to(device), ib.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, eb)
            loss = F.mse_loss(pred, yb) + 0.8 * within_env_pcc_loss(pred, yb, ib)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(X_val, E_val).cpu().numpy()
        pccs = []
        for e in range(n_env):
            m = I_val == e
            if np.std(vp[m]) > 1e-8 and np.std(Y_val[m]) > 1e-8:
                pccs.append(float(np.corrcoef(vp[m], Y_val[m])[0, 1]))
        macro_pcc = float(np.mean(pccs)) if pccs else 0.0
        if macro_pcc > best_pcc + 1e-4:
            best_pcc = macro_pcc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_pcc


def compute_material_ih(model: CompactGEPNet, g_std: np.ndarray, env: np.ndarray,
                        device: torch.device, n_quad: int = 25, batch_size: int = 128) -> np.ndarray:
    """Exact second-order PyTorch Integrated Hessians -> (n_materials, n_snps, n_features) mean |IH|."""
    model.eval()
    n_mat, n_snps = g_std.shape
    n_envs, n_feat = env.shape
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights

    mat_idx = np.repeat(np.arange(n_mat), n_envs)
    env_idx = np.tile(np.arange(n_envs), n_mat)
    n_total = len(mat_idx)

    env_ref = torch.as_tensor(env.mean(axis=0), dtype=torch.float32, device=device).unsqueeze(0)
    mat_abs_sum = np.zeros((n_mat, n_snps, n_feat), dtype=np.float64)

    with math_sdpa_context():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            m_ids = mat_idx[start:end]
            xb = torch.as_tensor(g_std[m_ids], dtype=torch.float32, device=device)
            eb = torch.as_tensor(env[env_idx[start:end]], dtype=torch.float32, device=device)
            delta_e = eb - env_ref
            bsz = xb.shape[0]
            ones = torch.ones(bsz, device=device)
            acc = torch.zeros((bsz, n_snps, n_feat), device=device)

            for q_val, gl_w in zip(nodes, weights):
                q = float(q_val)
                w_ih = float(gl_w) * q * (-math.log(q))
                xq = (q * xb).detach().requires_grad_(True)
                eq = (env_ref + q * delta_e).detach().requires_grad_(True)
                pred = model(xq, eq)
                grad_e = torch.autograd.grad(pred, eq, grad_outputs=ones, create_graph=True)[0]
                for f in range(n_feat):
                    comp = grad_e[:, f] * delta_e[:, f]
                    h_col = torch.autograd.grad(comp, xq, grad_outputs=ones, retain_graph=(f < n_feat - 1))[0]
                    acc[:, :, f] += w_ih * h_col

            ih_batch = (xb.unsqueeze(-1) * acc).abs().detach().cpu().numpy()
            np.add.at(mat_abs_sum, m_ids, ih_batch)

    return mat_abs_sum / float(n_envs)


def hss_ih_three_stage(mat_abs_ih: np.ndarray, raw_g: np.ndarray, env: np.ndarray, y: np.ndarray,
                       seed: int, boot_reps: int = 100, maxnull_reps: int = 999) -> np.ndarray:
    """Exact three-stage HSS-IH screening:
      1) Top 1% mean |IH| + 100x material bootstrap (>= 99/100)
      2) Strongest normalized linear/quadratic environment per SNP
      3) Selection-aware maximum-null calibration (999 within-env permutations, p < 0.002).
    """
    n_mat, n_snps, n_feat = mat_abs_ih.shape
    mean_ih = mat_abs_ih.mean(axis=0)  # (n_snps, n_feat)
    thresh = np.quantile(mean_ih, 0.99)
    top_mask = mean_ih >= thresh

    # 100x material-level bootstrap stability (>= 99/100)
    rng = np.random.default_rng(seed + 17)
    stable_counts = np.zeros_like(mean_ih, dtype=np.int32)
    for _ in range(boot_reps):
        idx = rng.integers(0, n_mat, size=n_mat)
        b_mean = mat_abs_ih[idx].mean(axis=0)
        b_thr = np.quantile(b_mean, 0.99)
        stable_counts += (b_mean >= b_thr)
    pass_s1 = top_mask & (stable_counts >= int(0.99 * boot_reps))
    cand_snps = np.flatnonzero(pass_s1.any(axis=1))
    if len(cand_snps) == 0:
        return np.empty((0, 2), dtype=np.int64)

    # Stage 2 & 3: strongest linear/quadratic environment per SNP + selection-aware max-null
    g_std = standardize(raw_g[:, cand_snps].astype(np.float64), axis=0)
    e_lin = env.astype(np.float64)
    e_sq = standardize(e_lin ** 2, axis=0)
    bases = (e_lin, e_sq)

    y_res = y.astype(np.float64) - y.astype(np.float64).mean(axis=0, keepdims=True)
    g_ss = np.sum(g_std ** 2, axis=0)
    y_ss = float(np.sum(y_res ** 2))
    dens = [np.sqrt(np.maximum(1e-12, g_ss[:, None] * np.sum(b ** 2, axis=0)[None, :] * y_ss)) for b in bases]

    def score_mat(res_arr):
        gs = g_std.T @ res_arr
        s0 = np.abs((gs @ bases[0]) / dens[0])
        s1 = np.abs((gs @ bases[1]) / dens[1])
        return np.maximum(s0, s1)

    obs_mat = score_mat(y_res)
    assigned_env = obs_mat.argmax(axis=1)
    obs_max = obs_mat.max(axis=1)

    exceed = np.zeros(len(cand_snps), dtype=np.int64)
    rng_p = np.random.default_rng(seed + 29)
    for _ in range(maxnull_reps):
        shuf = y_res.copy()
        for e in range(shuf.shape[1]):
            shuf[:, e] = shuf[rng_p.permutation(shuf.shape[0]), e]
        perm_max = score_mat(shuf).max(axis=1)
        exceed += (perm_max >= obs_max)
    p_vals = (1.0 + exceed) / (maxnull_reps + 1.0)
    keep = p_vals < 0.002
    return np.column_stack((cand_snps[keep], assigned_env[keep])).astype(np.int64)


def pair_set(arr: np.ndarray) -> set[tuple[int, int]]:
    return {tuple(int(v) for v in row) for row in arr}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n-quad", type=int, default=25)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Panel C End-to-End GEPNet Simulation | device={device} | repeats={args.repeats}", flush=True)

    rows = []
    for scenario in SCENARIOS:
        for rep in range(args.repeats):
            t0 = time.monotonic()
            data = simulate_dataset(scenario, rep)
            set_seed(data["seed"] + 3)
            w_g, w_gxe = compute_gwas_weights(data["g_std"], data["env"], data["y"])
            model, val_pcc = train_gepnet(data["g_std"], data["env"], data["y"], w_g, w_gxe,
                                          device=device, epochs=args.epochs)
            mat_ih = compute_material_ih(model, data["g_std"], data["env"], device=device, n_quad=args.n_quad)
            selected = hss_ih_three_stage(mat_ih, data["raw_g"], data["env"], data["y"], seed=data["seed"])

            sel_set = pair_set(selected)
            truth = pair_set(data["true_pairs"])
            decoys = pair_set(data["decoy_pairs"])
            true_snps = set(int(x) for x in data["true_snps"])

            n_sel = len(sel_set)
            n_true = len(sel_set & truth)
            n_decoy = len(sel_set & decoys)
            n_true_snp = len({s for s, _ in sel_set} & true_snps)

            row = {
                "scenario": scenario,
                "replicate": rep,
                "val_macro_pcc": round(val_pcc, 4),
                "n_selected": n_sel,
                "pair_recovery": (n_true / len(truth)) if truth else None,
                "snp_power": (n_true_snp / len(true_snps)) if true_snps else None,
                "macro_fdr": ((n_sel - n_true) / n_sel if n_sel else 0.0) if truth else None,
                "decoy_rate": (n_decoy / len(decoys)) if decoys else None,
                "null_any_selection": int(n_sel > 0) if scenario == "null" else None,
                "seconds": round(time.monotonic() - t0, 1),
            }
            rows.append(row)
            print(f"[{scenario:10s} rep={rep}] val_PCC={val_pcc:.3f} sel={n_sel:2d} "
                  f"power={row['pair_recovery']} fdr={row['macro_fdr']} decoy={row['decoy_rate']} "
                  f"({row['seconds']}s)", flush=True)

    rep_csv = out / "panel_c_replicate_metrics.csv"
    with rep_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    by_sc = collections.defaultdict(list)
    for r in rows:
        by_sc[r["scenario"]].append(r)

    print("\n=== Panel C End-to-End GEPNet Summary ===")
    for sc in SCENARIOS:
        grp = by_sc[sc]
        n = len(grp)
        s = {
            "scenario": sc,
            "n_replicates": n,
            "mean_val_macro_pcc": round(sum(x["val_macro_pcc"] for x in grp) / n, 4),
            "mean_selected": round(sum(x["n_selected"] for x in grp) / n, 2),
            "pair_recovery": round(sum(x["pair_recovery"] for x in grp) / n, 4) if sc != "null" else None,
            "macro_fdr": round(sum(x["macro_fdr"] for x in grp) / n, 4) if sc != "null" else None,
            "decoy_rate": round(sum(x["decoy_rate"] for x in grp) / n, 4) if sc == "correlated" else None,
            "null_any_selection_rate": round(sum(x["null_any_selection"] for x in grp) / n, 4) if sc == "null" else None,
        }
        summary.append(s)
        print(json.dumps(s))

    sum_csv = out / "panel_c_summary.csv"
    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nSaved: {sum_csv}", flush=True)


if __name__ == "__main__":
    main()
