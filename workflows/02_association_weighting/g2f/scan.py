"""Main-effect and joint interaction F tests for the fitted EMMAX null."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import f


@dataclass
class Moments:
    counts: np.ndarray
    q_sum: np.ndarray
    y_sum: np.ndarray
    e_sum: np.ndarray
    e_gram: np.ndarray
    qe: np.ndarray
    ey: np.ndarray
    rss: float
    n: int
    q_rank: int
    env_terms: int


def build_moments(material_rows, q_base, y_res, env_w):
    """Each whitened SNP is constant within a material, so collapse cross-products."""
    order = np.argsort(material_rows, kind="stable")
    counts = np.bincount(material_rows)
    n_materials = len(counts)
    if np.any(counts == 0):
        raise ValueError("Missing material index in aligned training rows")
    n, rank = q_base.shape
    q = env_w.shape[1]
    if q == 0:
        raise ValueError("The training partition needs at least two environments for G×E GWAS.")
    q_sum = np.empty((n_materials, rank))
    y_sum = np.empty(n_materials)
    e_sum = np.empty((n_materials, q))
    gram = np.empty((n_materials, q, q))
    qe = np.empty((n_materials, rank, q))
    ey = np.empty((n_materials, q))
    offsets = np.r_[0, np.cumsum(counts)]
    for m, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        rows = order[lo:hi]
        e, c, y = env_w[rows], q_base[rows], y_res[rows]
        e_sum[m], q_sum[m], y_sum[m] = e.sum(axis=0), c.sum(axis=0), y.sum()
        gram[m], qe[m], ey[m] = e.T @ e, c.T @ e, y @ e
    return Moments(
        counts, q_sum, y_sum, e_sum, gram.reshape(n_materials, -1),
        qe.reshape(n_materials, -1), ey, float(y_res @ y_res), n, rank, q,
    )


def scan_block(moments, whitened_dosage):
    """Residualized cross-products are equivalent to nested least squares."""
    m = moments
    g = whitened_dosage
    g2 = g ** 2
    qg = m.q_sum.T @ g
    yg = m.y_sum @ g
    raw_gg = m.counts @ g2
    gg = raw_gg - np.sum(qg * qg, axis=0)
    valid = np.isfinite(gg) & (gg > np.maximum(1e-12, np.finfo(float).eps * 32 * raw_gg))
    p_main, p_gxe = np.ones(g.shape[1]), np.ones(g.shape[1])
    interaction_rank = np.zeros(g.shape[1], dtype=np.int32)
    if not valid.any():
        return p_main, p_gxe, valid, interaction_rank
    df_main = m.n - m.q_rank - 1
    if df_main <= 0:
        raise ValueError("No residual degrees of freedom for the main-effect test.")
    improvement = yg[valid] ** 2 / gg[valid]
    main_rss = np.maximum(m.rss - improvement, 1e-12)
    p_main[valid] = f.sf(improvement / (main_rss / df_main), 1, df_main)

    g, g2, qg = g[:, valid], g2[:, valid], qg[:, valid]
    gg, yg = gg[valid], yg[valid]
    q, rank = m.env_terms, m.q_rank
    q_u = (g.T @ m.qe).reshape(len(gg), rank, q)
    raw_uu = (g2.T @ m.e_gram).reshape(len(gg), q, q)
    u_x = g2.T @ m.e_sum - np.einsum("krc,rk->kc", q_u, qg)
    u_y = g.T @ m.ey - u_x * (yg / gg)[:, None]
    residualized = raw_uu - np.swapaxes(q_u, 1, 2) @ q_u
    scaled = u_x / np.sqrt(gg)[:, None]
    residualized -= scaled[:, :, None] * scaled[:, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(residualized)
    # Use a Gram-scale round-off floor when projections cancel.
    raw_scale = np.maximum(np.max(np.diagonal(raw_uu, axis1=1, axis2=2), axis=1), 1.0)
    tolerance = 64 * np.finfo(float).eps * max(q, rank, 1) * raw_scale
    nonzero = eigenvalues > tolerance[:, None]
    rank_i = np.sum(nonzero, axis=1)
    interaction_rank[valid] = rank_i
    df_error = df_main - rank_i
    projected = np.einsum("kij,ki->kj", eigenvectors, u_y)
    ss = np.sum(np.divide(projected ** 2, eigenvalues, where=nonzero,
                          out=np.zeros_like(projected)), axis=1)
    ss = np.clip(ss, 0, main_rss)
    full_rss = np.maximum(main_rss - ss, 1e-12)
    usable = (rank_i > 0) & (df_error > 0)
    p = np.ones(len(gg))
    p[usable] = f.sf(
        (ss[usable] / rank_i[usable]) / (full_rss[usable] / df_error[usable]),
        rank_i[usable],
        df_error[usable],
    )
    p_gxe[valid] = p
    return p_main, p_gxe, valid, interaction_rank


def scan_block_standard(model, marker_indices):
    """Scan raw SNP and raw SNP-by-environment columns after one shared W.

    The tested model is built in record space as
    ``[Q, W(x), W(x * E_1), ..., W(x * E_q)]``.  Here ``W`` is the same
    symmetric record-space whitener fitted from the train-only null model.
    This preserves the intended nested F tests while avoiding the invalid
    operation ``W(x) * W(E)``.
    """
    g = model.whiten_marker_records(marker_indices)
    interaction = model.whiten_interaction_records(marker_indices)
    q_base = model.q_base
    y_res = model.y_res
    n, block = g.shape
    q_env = interaction.shape[2]
    q_rank = q_base.shape[1]

    qg_all = q_base.T @ g
    yg_all = y_res @ g
    raw_gg_all = np.einsum("nb,nb->b", g, g)
    gg_all = raw_gg_all - np.einsum("rb,rb->b", qg_all, qg_all)
    valid = np.isfinite(gg_all) & (gg_all > np.maximum(
        1e-12, np.finfo(float).eps * 32 * np.maximum(raw_gg_all, 1.0)
    ))
    p_main = np.ones(block, dtype=np.float64)
    p_gxe = np.ones(block, dtype=np.float64)
    interaction_rank = np.zeros(block, dtype=np.int32)
    if not valid.any():
        return p_main, p_gxe, valid, interaction_rank

    df_main = n - q_rank - 1
    if df_main <= 0:
        raise ValueError("No residual degrees of freedom for the main-effect test.")
    improvement = yg_all[valid] ** 2 / gg_all[valid]
    main_rss = np.maximum(model.y_res @ model.y_res - improvement, 1e-12)
    p_main[valid] = f.sf(improvement / (main_rss / df_main), 1, df_main)

    g = g[:, valid]
    qg = qg_all[:, valid].T
    yg = yg_all[valid]
    gg = gg_all[valid]
    interaction = interaction[:, valid, :]

    q_u = np.einsum("nr,nbq->brq", q_base, interaction)
    raw_uu = np.einsum("nbq,nbr->bqr", interaction, interaction)
    u_g = np.einsum("nbq,nb->bq", interaction, g)
    u_y = np.einsum("nbq,n->bq", interaction, y_res)
    centered = u_g - np.einsum("br,brq->bq", qg, q_u)
    residualized = raw_uu - np.einsum("brq,brs->bqs", q_u, q_u)
    residualized -= centered[:, :, None] * centered[:, None, :] / gg[:, None, None]
    y_interaction = u_y - centered * (yg / gg)[:, None]

    eigenvalues, eigenvectors = np.linalg.eigh(residualized)
    raw_scale = np.maximum(np.max(np.diagonal(raw_uu, axis1=1, axis2=2), axis=1), 1.0)
    tolerance = 64 * np.finfo(float).eps * max(q_env, q_rank, 1) * raw_scale
    nonzero = eigenvalues > tolerance[:, None]
    rank_i = np.sum(nonzero, axis=1).astype(np.int32)
    interaction_rank[valid] = rank_i
    df_error = df_main - rank_i
    projected = np.einsum("bij,bj->bi", eigenvectors, y_interaction)
    ss = np.sum(np.divide(
        projected ** 2, eigenvalues, where=nonzero, out=np.zeros_like(projected)
    ), axis=1)
    ss = np.clip(ss, 0.0, main_rss)
    full_rss = np.maximum(main_rss - ss, 1e-12)
    usable = (rank_i > 0) & (df_error > 0)
    p = np.ones(len(gg), dtype=np.float64)
    p[usable] = f.sf(
        (ss[usable] / rank_i[usable]) / (full_rss[usable] / df_error[usable]),
        rank_i[usable], df_error[usable],
    )
    p_gxe[valid] = p
    return p_main, p_gxe, valid, interaction_rank
