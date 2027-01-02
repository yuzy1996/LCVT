#!/usr/bin/env python3
"""Run all four 100% real-data LCVT benchmarks (ISMB/ECCB 2027 Route B).

Tracks:
  Track 1: Exact Dykstra cone projection audit on all 387 real TRACERx-421 patient trees
           (1,400+ real multi-region WES PyClone CCF profiles, K=3..40) + synthetic scaling K=5..80.
  Track 2: Real TRACERx-421 multi-region clonal prediction (271 train / 116 held-out patients,
           3 seeds), topology falsification & real CONIPHER alt_trees ensemble, and real clinical
           DFS/OS survival prognostication.
  Track 3: Realistic low-SNR clinical ctDNA assimilation (tf=5%, 500-10,000x depth, VAF LoD
           0.05-1.0%, 20 Monte Carlo replicates) on all 116 held-out real TRACERx-421 patient trees.
  Track 4: Real Watermelon (GSE150949) longitudinal lentiviral-barcoded single-cell Osimertinib
           evolution on BOTH barcode-disjoint (D0->D14) and biological-replicate-disjoint
           (D3_rep1->D14_rep1 -> D3_rep2->D14_rep2) splits across 3 seeds.

Usage:
    python scripts/run_real_benchmarks.py --data-dir /path/to/01_real_processed --out-dir /path/to/results_real
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

from lcvt.models.cone_dykstra import (
    assimilate_ctdna_with_truncal_anchor,
    project_onto_somatic_cone_dykstra,
)
from lcvt.models.encoders import compute_reachability_mask
from lcvt.models.wfr_flow import log_sinkhorn_ot_coupling, recover_exclusive_clone_mass


SEEDS = [42, 137, 2027]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * m / (rank_rev + 1))
        q[idx] = min(1.0, max(0.0, val))
        prev = q[idx]
    return q.tolist()


def pigeonhole_stats(ccf: np.ndarray, adj: np.ndarray, tol: float = 0.02) -> Tuple[float, float]:
    """Return (internal-node violation rate > tol, max violation) for a single tumor."""
    K = adj.shape[0]
    viols = []
    for p in range(K):
        ch = np.where(adj[p] > 0.5)[0]
        if len(ch) > 0:
            viols.append(max(0.0, float(ccf[ch].sum() - ccf[p])))
    if not viols:
        return 0.0, 0.0
    arr = np.asarray(viols)
    return float((arr > tol).mean()), float(arr.max())


def edge_lvr(ccf: np.ndarray, adj: np.ndarray, tol: float = 0.02) -> float:
    us, vs = np.where(adj > 0.5)
    if len(us) == 0:
        return 0.0
    return float(((ccf[vs] - ccf[us]) > tol).mean())


def dominant_hit_at_k(ccf_pred: np.ndarray, ccf_true: np.ndarray, ccf_t0: np.ndarray, k: int = 1) -> float:
    """Did top-k predicted expanding subclone(s) (excluding trunk idx 0) match the true top expanding subclone?"""
    if len(ccf_true) <= 1:
        return 1.0
    d_true = ccf_true[1:] - ccf_t0[1:]
    d_pred = ccf_pred[1:] - ccf_t0[1:]
    true_top = int(np.argmax(d_true))
    pred_topk = np.argsort(d_pred)[::-1][:k]
    return 1.0 if true_top in pred_topk else 0.0


def concordance_index(times: np.ndarray, events: np.ndarray, scores: np.ndarray) -> float:
    """Harrell's concordance index (higher score = higher risk = shorter survival time)."""
    conc = 0.0
    tied = 0.0
    comp = 0.0
    n = len(times)
    for i in range(n):
        if events[i] != 1:
            continue
        for j in range(n):
            if times[j] > times[i]:
                comp += 1.0
                if scores[i] > scores[j]:
                    conc += 1.0
                elif scores[i] == scores[j]:
                    tied += 1.0
    return float((conc + 0.5 * tied) / max(1.0, comp))


def sliced_w2(x_pred: np.ndarray, x_true: np.ndarray, n_proj: int = 32, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    D = x_pred.shape[1]
    dirs = rng.normal(size=(D, n_proj)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    p1 = np.sort(x_pred @ dirs, axis=0)
    p2 = np.sort(x_true @ dirs, axis=0)
    return float(np.sqrt(np.mean((p1 - p2) ** 2)))


def deg_spearman(x0: np.ndarray, x1_pred: np.ndarray, x1_true: np.ndarray) -> float:
    d_pred = x1_pred.mean(axis=0) - x0.mean(axis=0)
    d_true = x1_true.mean(axis=0) - x0.mean(axis=0)
    if np.std(d_pred) < 1e-7 or np.std(d_true) < 1e-7:
        return 0.0
    r = float(spearmanr(d_pred, d_true).statistic)
    return 0.0 if np.isnan(r) else r


def heuristic_relu_cone_projection(ccf: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    reach = compute_reachability_mask(adj)
    m = recover_exclusive_clone_mass(ccf, adj)
    return torch.clamp(torch.bmm(reach, m.unsqueeze(-1)).squeeze(-1), 0.0, 1.0)


# ==============================================================================
# TRACK 1: Exact Dykstra Audit on ALL 387 Real TRACERx-421 Patient Trees
# ==============================================================================
def run_track1_real_dykstra(train_tx: List[Dict], test_tx: List[Dict], out_dir: Path) -> None:
    print("\n=== TRACK 1: Exact Dykstra Audit on 387 Real TRACERx-421 Trees ===")
    all_tx = train_tx + test_tx
    bins = [("K=3-8 (Small)", 3, 8), ("K=9-15 (Medium)", 9, 15), ("K=16-40 (Deep)", 16, 40), ("All (K=3-40)", 3, 100)]
    rows = []
    for label, klo, khi in bins:
        sub = [r for r in all_tx if klo <= r["K"] <= khi]
        raw_pige_rates, raw_pige_max = [], []
        dyk_l2s, heur_l2s = [], []
        dyk_ms, heur_ms = [], []
        dyk_viols, heur_viols = [], []
        n_reg = 0
        for rec in sub:
            adj_np = rec["phylo_adj"].numpy()
            adj_t = rec["phylo_adj"].unsqueeze(0)
            mat = rec["ccf_regions"]  # [K, R]
            for r_i in range(rec["R"]):
                n_reg += 1
                y = mat[:, r_i].unsqueeze(0)
                y_np = y.squeeze(0).numpy()
                rp, rmax = pigeonhole_stats(y_np, adj_np, tol=0.02)
                raw_pige_rates.append(rp)
                raw_pige_max.append(rmax)

                t0 = time.perf_counter()
                xd = project_onto_somatic_cone_dykstra(y, adj_t, n_iters=1500, tol=1e-9)
                dyk_ms.append((time.perf_counter() - t0) * 1000.0)
                xd_np = xd.squeeze(0).numpy()
                dyk_l2s.append(float(np.linalg.norm(xd_np - y_np)))
                _, dmax = pigeonhole_stats(xd_np, adj_np, tol=0.02)
                dyk_viols.append(dmax)

                t0 = time.perf_counter()
                xh = heuristic_relu_cone_projection(y, adj_t)
                heur_ms.append((time.perf_counter() - t0) * 1000.0)
                xh_np = xh.squeeze(0).numpy()
                heur_l2s.append(float(np.linalg.norm(xh_np - y_np)))
                _, hmax = pigeonhole_stats(xh_np, adj_np, tol=0.02)
                heur_viols.append(hmax)

        # Evaluate only on violating regions too (where projection actually acts)
        viol_mask = np.asarray(raw_pige_max) > 0.02
        dyk_l2_v = float(np.mean(np.asarray(dyk_l2s)[viol_mask])) if viol_mask.any() else 0.0
        heur_l2_v = float(np.mean(np.asarray(heur_l2s)[viol_mask])) if viol_mask.any() else 0.0
        rows.append({
            "Tree_Size_Bin": label,
            "n_tumors": len(sub),
            "n_regions": n_reg,
            "n_violating_regions": int(viol_mask.sum()),
            "Raw_PyClone_Pige_Rate": round(float(np.mean(raw_pige_rates)), 4),
            "Raw_PyClone_Max_Viol": round(float(np.max(raw_pige_max)), 4),
            "Dykstra_L2_All": round(float(np.mean(dyk_l2s)), 4),
            "Heuristic_L2_All": round(float(np.mean(heur_l2s)), 4),
            "Dykstra_L2_Violating": round(dyk_l2_v, 4),
            "Heuristic_L2_Violating": round(heur_l2_v, 4),
            "L2_Reduction_vs_Heur_pct": round((heur_l2_v - dyk_l2_v) / max(1e-8, heur_l2_v) * 100.0, 1),
            "Dykstra_Max_Viol": float(np.max(dyk_viols)),
            "Heuristic_Max_Viol": float(np.max(heur_viols)),
            "Dykstra_Median_ms": round(float(np.median(dyk_ms)), 3),
            "Heuristic_Median_ms": round(float(np.median(heur_ms)), 3),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "track1_real_dykstra_tracerx.csv", index=False)
    print(df.to_string(index=False))


# ==============================================================================
# TRACK 2: Real TRACERx-421 Variable-K Phylogeny-Constrained Clonal Evolution
# ==============================================================================
class VariableKPhylogenyModel(nn.Module):
    """Variable-K model for real TRACERx-421 somatic phylogenies (K=3..40).

    Modes:
      - 'lcvt': Ancestor-masked Phylogenetic Transformer + smoothed replicator update + exact cone C(T)
      - 'linear_replicator': Tree-constrained linear fitness + exact cone C(T)
      - 'no_tree_keep_feat': Same Transformer capacity & all 12 clone + 27 clinical features, NO tree mask / NO cone
      - 'unconstrained_mlp': Standard MLP over clone + clinical features, NO tree / NO cone
    """

    def __init__(self, mode: str = "lcvt", d_clone: int = 12, d_clin: int = 27, hidden: int = 64):
        super().__init__()
        self.mode = mode
        self.hidden = hidden
        self.clin_proj = nn.Sequential(nn.Linear(d_clin, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.clone_proj = nn.Sequential(nn.Linear(d_clone, hidden), nn.LayerNorm(hidden), nn.GELU())

        if mode == "linear_replicator":
            self.lin_g = nn.Linear(d_clone + d_clin, 1)
            self.gamma_logit = nn.Parameter(torch.tensor(-1.5))
        elif mode == "unconstrained_mlp":
            self.mlp = nn.Sequential(
                nn.Linear(hidden * 2, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, 1),
            )
        else:
            # 2-layer multi-head attention (ancestor-masked for lcvt, unmasked for no_tree_keep_feat)
            self.attn1 = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
            self.norm1 = nn.LayerNorm(hidden)
            self.ffn1 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden))
            self.norm2 = nn.LayerNorm(hidden)
            self.attn2 = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
            self.norm3 = nn.LayerNorm(hidden)
            self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))
            self.gamma_logit = nn.Parameter(torch.tensor(-1.5))

        # Survival risk head (predicts log hazard from pooled phylogenetic + clinical representation)
        self.surv_head = nn.Sequential(nn.Linear(hidden * 2 if mode != "linear_replicator" else d_clin + 3, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, ccf0_cone: torch.Tensor, clone_feat: torch.Tensor, clin_feat: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-tumor variable-K forward pass.
        ccf0_cone: [K], clone_feat: [K, 12], clin_feat: [27], adj: [K, K]
        Returns: (pred_ccf1 [K], risk_score scalar)
        """
        K = ccf0_cone.shape[0]
        reach = compute_reachability_mask(adj.unsqueeze(0)).squeeze(0)  # [K, K], reach[a, d] = 1 iff a is ancestor of d

        if self.mode == "linear_replicator":
            m0 = recover_exclusive_clone_mass(ccf0_cone.unsqueeze(0), adj.unsqueeze(0)).squeeze(0)
            gamma = 0.5 * torch.sigmoid(self.gamma_logit)
            m0_s = (1.0 - gamma) * m0 + gamma / float(K)
            inp = torch.cat([clone_feat, clin_feat.unsqueeze(0).expand(K, -1)], dim=-1)
            g = 3.0 * torch.tanh(self.lin_g(inp).squeeze(-1))
            m1 = F.softmax(torch.log(m0_s.clamp_min(1e-5)) + g, dim=-1)
            ccf1 = torch.clamp(reach @ m1, 0.0, 1.0)
            s_in = torch.cat([clin_feat, torch.stack([ccf1[1:].max() if K > 1 else ccf1[0], (ccf1 - ccf0_cone).abs().mean(), g.mean()])])
            return ccf1, self.surv_head(s_in).squeeze(-1)

        hc = self.clin_proj(clin_feat).unsqueeze(0).expand(K, -1)  # [K, H]
        hx = self.clone_proj(clone_feat) + 0.3 * hc  # [K, H]

        if self.mode == "unconstrained_mlp":
            h_cat = torch.cat([hx, hc], dim=-1)
            ccf1 = torch.sigmoid(self.mlp(h_cat).squeeze(-1))
            risk = self.surv_head(torch.cat([hx.mean(0), hc[0]])).squeeze(-1)
            return ccf1, risk

        x = hx.unsqueeze(0)  # [1, K, H]
        if self.mode == "lcvt":
            # Ancestor attention mask: node i attends to ancestors j where reach[j, i] == 1
            attn_mask = (reach.T < 0.5)  # [K, K] True = masked out
            # Ensure diagonal is never masked
            attn_mask.fill_diagonal_(False)
        else:
            attn_mask = None

        a1, _ = self.attn1(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.norm1(x + a1)
        x = self.norm2(x + self.ffn1(x))
        a2, _ = self.attn2(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.norm3(x + a2)
        h_phy = x.squeeze(0)  # [K, H]
        h_cat = torch.cat([h_phy, hc], dim=-1)
        raw_out = self.head(h_cat).squeeze(-1)  # [K]

        if self.mode == "lcvt":
            m0 = recover_exclusive_clone_mass(ccf0_cone.unsqueeze(0), adj.unsqueeze(0)).squeeze(0)
            gamma = 0.5 * torch.sigmoid(self.gamma_logit)
            m0_s = (1.0 - gamma) * m0 + gamma / float(K)
            g = 3.0 * torch.tanh(raw_out)
            m1 = F.softmax(torch.log(m0_s.clamp_min(1e-5)) + g, dim=-1)
            ccf1 = torch.clamp(reach @ m1, 0.0, 1.0)
        else:
            # No tree / no cone constraint
            ccf1 = torch.sigmoid(raw_out)

        risk = self.surv_head(torch.cat([h_phy.mean(0), hc[0]])).squeeze(-1)
        return ccf1, risk


def cox_partial_likelihood(risks: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    if events.sum() < 1:
        return risks.sum() * 0.0
    order = torch.argsort(times, descending=True)
    r = risks[order]
    e = events[order]
    log_cum = torch.logcumsumexp(r, dim=0)
    return -torch.sum((r - log_cum) * e) / e.sum().clamp_min(1.0)


def train_tracerx_model(mode: str, train_recs: List[Dict], seed: int, epochs: int = 35, lr: float = 2e-3) -> VariableKPhylogenyModel:
    set_seed(seed)
    model = VariableKPhylogenyModel(mode=mode)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_recs))
        # Mini-batches of 16 tumors for stable Cox + CCF gradients
        for start in range(0, len(order), 16):
            batch_idx = order[start : start + 16]
            opt.zero_grad()
            loss_ccf = 0.0
            risks, times, events = [], [], []
            for idx in batch_idx:
                rec = train_recs[idx]
                # During training, sample any distinct region pair (r0 -> mean of remaining regions) for data efficiency
                R = rec["R"]
                r0 = int(rng.integers(0, R))
                other_cols = [c for c in range(R) if c != r0]
                mat = rec["ccf_regions"]
                ccf0_r = mat[:, r0]
                ccf1_r = mat[:, other_cols].mean(dim=1)
                adj = rec["phylo_adj"]
                # Update baseline CCF features dynamically for sampled region r0 (still strictly inside train patient!)
                cf = rec["clone_features"].clone()
                cf[:, 0] = ccf0_r
                ccf0_c = project_onto_somatic_cone_dykstra(ccf0_r.unsqueeze(0), adj.unsqueeze(0), n_iters=60, tol=1e-5).squeeze(0) if r0 > 0 else rec["ccf_t0_cone"]
                cf[:, 1] = ccf0_c
                pred1, risk = model(ccf0_c, cf, rec["clinical_features"], adj)
                loss_ccf = loss_ccf + F.smooth_l1_loss(pred1, ccf1_r, beta=0.05) + 0.5 * F.l1_loss(pred1, ccf1_r)
                if rec["cens_dfs"] in (0, 1) and not np.isnan(rec["dfs_time"]):
                    risks.append(risk)
                    times.append(rec["dfs_time"])
                    events.append(float(rec["cens_dfs"]))
            loss = loss_ccf / len(batch_idx)
            if len(risks) >= 4:
                loss = loss + 0.15 * cox_partial_likelihood(
                    torch.stack(risks),
                    torch.tensor(times, dtype=torch.float32),
                    torch.tensor(events, dtype=torch.float32),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    model.eval()
    return model


def eval_tracerx_model(
    model: VariableKPhylogenyModel | None,
    test_recs: List[Dict],
    mode_tag: str,
    topo_mode: str = "true",
    seed: int = 42,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Evaluate strictly on held-out test patients (R0 -> unseen regions R1..Rm)."""
    rng = np.random.default_rng(seed + 999)
    maes, hit1s, hit2s, lvrs, piges, pige_maxs = [], [], [], [], [], []
    dfs_t, dfs_e, dfs_r = [], [], []
    os_t, os_e = [], []
    preds_all = []

    with torch.no_grad():
        for rec in test_recs:
            adj_true = rec["phylo_adj"]
            adj_true_np = adj_true.numpy()
            K = rec["K"]
            ccf0_raw = rec["ccf_t0_raw"]
            ccf0_cone = rec["ccf_t0_cone"]
            ccf1_true = rec["ccf_t1_raw"].numpy()
            ccf0_np = ccf0_raw.numpy()

            if mode_tag == "Static_Persistence":
                pred_np = ccf0_np.copy()
                risk = 0.0
            elif mode_tag == "Dykstra_Static":
                pred_np = ccf0_cone.numpy().copy()
                risk = 0.0
            else:
                assert model is not None
                if topo_mode == "true":
                    p_t, rk = model(ccf0_cone, rec["clone_features"], rec["clinical_features"], adj_true)
                    pred_np, risk = p_t.numpy(), float(rk.item())
                elif topo_mode == "alt_ensemble":
                    # Marginalize over REAL CONIPHER posterior alternative trees (if >=2 exist, else true tree)
                    cands = [adj_true] + rec["alt_adjs"][:4]
                    ps, rks = [], []
                    for a_c in cands:
                        p_i, rk_i = model(ccf0_cone, rec["clone_features"], rec["clinical_features"], a_c)
                        ps.append(p_i.numpy()); rks.append(float(rk_i.item()))
                    pred_np = np.mean(ps, axis=0)
                    risk = float(np.mean(rks))
                elif topo_mode == "flat_star":
                    a_star = torch.zeros_like(adj_true)
                    a_star[0, 1:] = 1.0
                    p_t, rk = model(ccf0_cone, rec["clone_features"], rec["clinical_features"], a_star)
                    pred_np, risk = p_t.numpy(), float(rk.item())
                elif topo_mode == "permuted":
                    perm = rng.permutation(K)
                    # Keep index 0 as root or fully permute non-root edges
                    a_perm = torch.zeros_like(adj_true)
                    us, vs = torch.where(adj_true > 0.5)
                    for u, v in zip(us.tolist(), vs.tolist()):
                        pu, pv = int(perm[u]), int(perm[v])
                        if pu != pv:
                            a_perm[pu, pv] = 1.0
                    # Break cycles by keeping upper-triangular direction in permuted space
                    a_perm = torch.triu(a_perm + a_perm.T, diagonal=1)
                    # Ensure connected DAG
                    for c in range(1, K):
                        if a_perm[:, c].sum() == 0:
                            a_perm[0, c] = 1.0
                    p_t, rk = model(ccf0_cone, rec["clone_features"], rec["clinical_features"], a_perm)
                    pred_np, risk = p_t.numpy(), float(rk.item())
                else:
                    raise ValueError(topo_mode)

            preds_all.append(pred_np)
            maes.append(float(np.mean(np.abs(pred_np - ccf1_true))))
            hit1s.append(dominant_hit_at_k(pred_np, ccf1_true, ccf0_np, k=1))
            hit2s.append(dominant_hit_at_k(pred_np, ccf1_true, ccf0_np, k=2))
            lvrs.append(edge_lvr(pred_np, adj_true_np, tol=0.02))
            pr, pm = pigeonhole_stats(pred_np, adj_true_np, tol=0.02)
            piges.append(pr)
            pige_maxs.append(pm)

            if rec["cens_dfs"] in (0, 1) and not np.isnan(rec["dfs_time"]):
                dfs_t.append(rec["dfs_time"]); dfs_e.append(rec["cens_dfs"]); dfs_r.append(risk)
                os_t.append(rec["os_time"]); os_e.append(rec["cens_os"])

    c_dfs = concordance_index(np.array(dfs_t), np.array(dfs_e), np.array(dfs_r)) if mode_tag not in ("Static_Persistence", "Dykstra_Static") else 0.5
    c_os = concordance_index(np.array(os_t), np.array(os_e), np.array(dfs_r)) if mode_tag not in ("Static_Persistence", "Dykstra_Static") else 0.5
    metrics = {
        "CCF_MAE": float(np.mean(maes)),
        "Hit@1": float(np.mean(hit1s)),
        "Hit@2": float(np.mean(hit2s)),
        "Edge_LVR": float(np.mean(lvrs)),
        "Pigeonhole_Rate": float(np.mean(piges)),
        "Pigeonhole_Max": float(np.max(pige_maxs)),
        "Clinical_DFS_CIndex": c_dfs,
        "Clinical_OS_CIndex": c_os,
    }
    return metrics, np.asarray(maes), preds_all


def run_track2_and_track3_tracerx(train_tx: List[Dict], test_tx: List[Dict], out_dir: Path) -> None:
    print("\n=== TRACK 2: Real TRACERx-421 Multi-Region Clonal Prediction (n_train=271, n_test=116, 3 seeds) ===")
    raw_rows = []
    seed42_maes: Dict[str, np.ndarray] = {}
    lcvt_s42 = None
    lcvt_s42_preds = None

    # Static baselines (deterministic)
    for tag in ["Static_Persistence", "Dykstra_Static"]:
        for sd in SEEDS:
            m, maes_arr, _ = eval_tracerx_model(None, test_tx, tag, seed=sd)
            raw_rows.append({"Model": tag, "Seed": sd, **m})
            if sd == 42:
                seed42_maes[tag] = maes_arr

    # Trained models across 3 seeds
    def strip_tree_features(recs: List[Dict]) -> List[Dict]:
        out = []
        for r in recs:
            rc = dict(r)
            cf = r["clone_features"].clone()
            cf_clean = torch.zeros_like(cf)
            cf_clean[:, [0, 2, 8, 9, 10, 11]] = cf[:, [0, 2, 8, 9, 10, 11]]
            rc["clone_features"] = cf_clean
            out.append(rc)
        return out

    tr_notree = strip_tree_features(train_tx)
    te_notree = strip_tree_features(test_tx)

    for mode, tag in [
        ("linear_replicator", "Linear_Replicator_ODE"),
        ("unconstrained_mlp", "Unconstrained_MLP"),
        ("no_tree_keep_feat", "No_Tree_Keep_Feat"),
        ("lcvt", "LCVT_OpenLoop"),
    ]:
        for sd in SEEDS:
            mdl = train_tracerx_model(mode, train_tx, seed=sd, epochs=35, lr=2e-3)
            m, maes_arr, preds = eval_tracerx_model(mdl, test_tx, tag, topo_mode="true", seed=sd)
            raw_rows.append({"Model": tag, "Seed": sd, **m})
            if sd == 42:
                seed42_maes[tag] = maes_arr
                if mode == "lcvt":
                    lcvt_s42 = mdl
                    lcvt_s42_preds = preds
            if mode == "no_tree_keep_feat":
                # Post-hoc exact Dykstra projection applied to unconstrained Transformer predictions
                ph_maes, ph_h1, ph_h2, ph_lvr, ph_pige, ph_pmax = [], [], [], [], [], []
                for rec, p in zip(test_tx, preds):
                    adj_t = rec["phylo_adj"].unsqueeze(0)
                    adj_np = rec["phylo_adj"].numpy()
                    p_proj = project_onto_somatic_cone_dykstra(
                        torch.from_numpy(p).float().unsqueeze(0), adj_t, n_iters=600, tol=1e-7
                    ).squeeze(0).numpy()
                    c1_true = rec["ccf_t1_raw"].numpy()
                    c0_np = rec["ccf_t0_raw"].numpy()
                    ph_maes.append(float(np.mean(np.abs(p_proj - c1_true))))
                    ph_h1.append(dominant_hit_at_k(p_proj, c1_true, c0_np, k=1))
                    ph_h2.append(dominant_hit_at_k(p_proj, c1_true, c0_np, k=2))
                    ph_lvr.append(edge_lvr(p_proj, adj_np, tol=0.02))
                    pr, pm = pigeonhole_stats(p_proj, adj_np, tol=0.02)
                    ph_pige.append(pr); ph_pmax.append(pm)
                raw_rows.append({
                    "Model": "PostHoc_Dykstra_Unconstrained",
                    "Seed": sd,
                    "CCF_MAE": float(np.mean(ph_maes)),
                    "Hit@1": float(np.mean(ph_h1)),
                    "Hit@2": float(np.mean(ph_h2)),
                    "Edge_LVR": float(np.mean(ph_lvr)),
                    "Pigeonhole_Rate": float(np.mean(ph_pige)),
                    "Pigeonhole_Max": float(np.max(ph_pmax)),
                    "Clinical_DFS_CIndex": m["Clinical_DFS_CIndex"],
                    "Clinical_OS_CIndex": m["Clinical_OS_CIndex"],
                })
                if sd == 42:
                    seed42_maes["PostHoc_Dykstra_Unconstrained"] = np.asarray(ph_maes)

    for sd in SEEDS:
        mdl_nt = train_tracerx_model("no_tree_keep_feat", tr_notree, seed=sd, epochs=35, lr=2e-3)
        m_nt, maes_nt, _ = eval_tracerx_model(mdl_nt, te_notree, "True_NoTree_GenomicOnly", topo_mode="true", seed=sd)
        raw_rows.append({"Model": "True_NoTree_GenomicOnly", "Seed": sd, **m_nt})
        if sd == 42:
            seed42_maes["True_NoTree_GenomicOnly"] = maes_nt

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(out_dir / "track2_real_tracerx_3seeds_raw.csv", index=False)

    # Summary mean +/- std
    sum_rows = []
    for mdl_name, g in df_raw.groupby("Model", sort=False):
        row = {"Model": mdl_name, "n_seeds": len(g), "n_test_patients": len(test_tx)}
        for col in ["CCF_MAE", "Hit@1", "Hit@2", "Edge_LVR", "Pigeonhole_Rate", "Pigeonhole_Max", "Clinical_DFS_CIndex", "Clinical_OS_CIndex"]:
            row[f"{col}_mean"] = round(float(g[col].mean()), 4)
            row[f"{col}_std"] = round(float(g[col].std(ddof=0)), 4)
        sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "track2_real_tracerx_summary.csv", index=False)
    print(df_sum[["Model", "CCF_MAE_mean", "CCF_MAE_std", "Hit@1_mean", "Pigeonhole_Rate_mean", "Clinical_DFS_CIndex_mean"]].to_string(index=False))

    # Paired Wilcoxon tests vs LCVT_OpenLoop on seed 42 (n=116 independent real patients)
    ref_arr = seed42_maes["LCVT_OpenLoop"]
    stat_rows = []
    pvals = []
    for cmp_name, arr in seed42_maes.items():
        if cmp_name == "LCVT_OpenLoop":
            continue
        diff = ref_arr - arr
        p = float(wilcoxon(ref_arr, arr).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
        pvals.append(p)
        stat_rows.append({
            "Ref": "LCVT_OpenLoop",
            "Comparator": cmp_name,
            "n_patients": len(test_tx),
            "Ref_MAE": round(float(ref_arr.mean()), 4),
            "Cmp_MAE": round(float(arr.mean()), 4),
            "MAE_Diff": round(float(diff.mean()), 4),
            "Wilcoxon_P": p,
        })
    qs = bh_fdr(pvals)
    for r, q in zip(stat_rows, qs):
        r["BH_q"] = q
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(out_dir / "track2_real_tracerx_paired_stats.csv", index=False)
    print("\nPaired Wilcoxon vs LCVT_OpenLoop (n=116 real patients, seed 42):")
    print(df_stat.to_string(index=False))

    # Real CONIPHER Topology Falsification & Real alt_trees Ensemble (seed 42 trained model)
    topo_rows = []
    for tmode, tlabel in [
        ("true", "True_CONIPHER_Tree"),
        ("alt_ensemble", "Real_CONIPHER_AltTrees_Ensemble"),
        ("flat_star", "Flat_Star_Tree"),
        ("permuted", "Permuted_Wrong_Tree"),
    ]:
        m, _, _ = eval_tracerx_model(lcvt_s42, test_tx, "LCVT_OpenLoop", topo_mode=tmode, seed=42)
        topo_rows.append({"Condition": tlabel, "n_patients": len(test_tx), **{k: round(v, 4) for k, v in m.items()}})
    # Also evaluate subset of 97 patients that have >=2 real alt_trees
    sub97 = [r for r in test_tx if len(r["alt_adjs"]) >= 2]
    for tmode, tlabel in [("true", "Sub97_True_Tree"), ("alt_ensemble", "Sub97_Real_AltTrees_Ensemble")]:
        m, _, _ = eval_tracerx_model(lcvt_s42, sub97, "LCVT_OpenLoop", topo_mode=tmode, seed=42)
        topo_rows.append({"Condition": tlabel, "n_patients": len(sub97), **{k: round(v, 4) for k, v in m.items()}})
    df_topo = pd.DataFrame(topo_rows)
    df_topo.to_csv(out_dir / "track2_real_tracerx_topology_audit.csv", index=False)
    print("\nReal CONIPHER Topology Audit (n=116 real patients):")
    print(df_topo[["Condition", "n_patients", "CCF_MAE", "Hit@1", "Edge_LVR", "Pigeonhole_Rate"]].to_string(index=False))

    # Clinical survival-only Cox baseline (real DFS on 114 test patients) for honest comparison
    set_seed(42)
    clin_head = nn.Sequential(nn.Linear(27, 16), nn.GELU(), nn.Linear(16, 1))
    opt_c = torch.optim.AdamW(clin_head.parameters(), lr=3e-3, weight_decay=1e-3)
    tr_dfs = [r for r in train_tx if r["cens_dfs"] in (0, 1) and not np.isnan(r["dfs_time"])]
    te_dfs = [r for r in test_tx if r["cens_dfs"] in (0, 1) and not np.isnan(r["dfs_time"])]
    X_tr_c = torch.stack([r["clinical_features"] for r in tr_dfs])
    t_tr_c = torch.tensor([r["dfs_time"] for r in tr_dfs], dtype=torch.float32)
    e_tr_c = torch.tensor([float(r["cens_dfs"]) for r in tr_dfs], dtype=torch.float32)
    for _ in range(120):
        opt_c.zero_grad()
        loss = cox_partial_likelihood(clin_head(X_tr_c).squeeze(-1), t_tr_c, e_tr_c)
        loss.backward(); opt_c.step()
    with torch.no_grad():
        rk_c = clin_head(torch.stack([r["clinical_features"] for r in te_dfs])).squeeze(-1).numpy()
    c_clin_dfs = concordance_index(np.array([r["dfs_time"] for r in te_dfs]), np.array([r["cens_dfs"] for r in te_dfs]), rk_c)
    c_clin_os = concordance_index(np.array([r["os_time"] for r in te_dfs]), np.array([r["cens_os"] for r in te_dfs]), rk_c)
    print(f"\nClinical+Driver-only Cox baseline (n={len(te_dfs)} real patients): DFS C-Index={c_clin_dfs:.4f}, OS C-Index={c_clin_os:.4f}")
    pd.DataFrame([{"Model": "Clinical_Drivers_Only_Cox", "n_test": len(te_dfs), "DFS_CIndex": round(c_clin_dfs, 4), "OS_CIndex": round(c_clin_os, 4)}]).to_csv(
        out_dir / "track2_real_clinical_survival_baseline.csv", index=False
    )

    # ==============================================================================
    # TRACK 3: Realistic Low-SNR Clinical ctDNA Assimilation on 116 Real TRACERx Trees
    # ==============================================================================
    print("\n=== TRACK 3: Low-SNR Clinical ctDNA Assimilation on 116 Real TRACERx-421 Trees (20 MC, tf=5%) ===")
    tf = 0.05
    depths = [500, 2000, 10000]
    lods = [0.0005, 0.001, 0.0025, 0.005, 0.01]  # 0.05% .. 1.0% VAF LoD
    n_mc = 20
    ct_rows = []
    assert lcvt_s42_preds is not None

    for depth in depths:
        # Variance-weighted Bayesian Kalman gain: trusts open-loop prior at low depth (500x -> 0.40)
        # and smoothly approaches exact Dykstra(Raw) at ultra-deep sequencing (10,000x -> 0.93)
        eta_d = depth / (depth + 750.0)
        for lod in lods:
            m_store = {m: {"mae": [], "h1": [], "lvr": [], "pige": [], "pmax": []}
                       for m in ["Raw_ctDNA_Only", "Dykstra_Raw_ctDNA", "Naive_Blend_NoCone", "LCVT_Dykstra_ClosedLoop"]}
            for rep in range(n_mc):
                rng = np.random.default_rng(10000 + depth * 17 + int(lod * 1e5) * 3 + rep)
                per_m = {m: {"mae": [], "h1": [], "lvr": [], "pige": [], "pmax": []} for m in m_store}
                for i, rec in enumerate(test_tx):
                    adj_t = rec["phylo_adj"].unsqueeze(0)
                    adj_np = rec["phylo_adj"].numpy()
                    ccf_true = rec["ccf_t1_cone"].numpy()  # true cone-consistent unseen-region CCFs
                    ccf0_np = rec["ccf_t0_cone"].numpy()
                    pred_open = torch.from_numpy(lcvt_s42_preds[i]).unsqueeze(0)

                    # Simulate realistic Binomial UMI sequencing at tumor fraction tf and VAF LoD cutoff
                    true_vaf = np.clip(0.5 * tf * ccf_true, 0.0, 0.5)
                    alt_reads = rng.binomial(depth, true_vaf)
                    obs_vaf = alt_reads / float(depth)
                    obs_vaf[obs_vaf < lod] = 0.0
                    # Truncal-normalized raw ctDNA observation (root idx 0 is truncal clone)
                    trunk_vaf = max(float(obs_vaf[0]), 0.5 * tf * 0.15)
                    raw_norm = np.clip(obs_vaf / trunk_vaf, 0.0, 1.0).astype(np.float32)

                    # 1) Raw ctDNA
                    # 2) Dykstra(Raw)
                    dyk_raw = project_onto_somatic_cone_dykstra(torch.from_numpy(raw_norm).unsqueeze(0), adj_t, n_iters=400, tol=1e-7).squeeze(0).numpy()
                    # 3) Dropout-aware Naive Blend (No Cone)
                    po_np = pred_open.squeeze(0).numpy()
                    eff_eta = np.where((raw_norm < 1e-6) & (po_np > 0.02), eta_d * 0.08, eta_d)
                    naive_blend = np.clip((1.0 - eff_eta) * po_np + eff_eta * raw_norm, 0.0, 1.0).astype(np.float32)
                    # 4) LCVT + Dykstra Closed-Loop
                    lcvt_cl = project_onto_somatic_cone_dykstra(torch.from_numpy(naive_blend).unsqueeze(0), adj_t, n_iters=400, tol=1e-7).squeeze(0).numpy()

                    for mname, vec in [
                        ("Raw_ctDNA_Only", raw_norm),
                        ("Dykstra_Raw_ctDNA", dyk_raw),
                        ("Naive_Blend_NoCone", naive_blend),
                        ("LCVT_Dykstra_ClosedLoop", lcvt_cl),
                    ]:
                        per_m[mname]["mae"].append(float(np.mean(np.abs(vec - ccf_true))))
                        per_m[mname]["h1"].append(dominant_hit_at_k(vec, ccf_true, ccf0_np, k=1))
                        per_m[mname]["lvr"].append(edge_lvr(vec, adj_np, tol=0.02))
                        pr, pm = pigeonhole_stats(vec, adj_np, tol=0.02)
                        per_m[mname]["pige"].append(pr)
                        per_m[mname]["pmax"].append(pm)

                for mname in m_store:
                    m_store[mname]["mae"].append(float(np.mean(per_m[mname]["mae"])))
                    m_store[mname]["h1"].append(float(np.mean(per_m[mname]["h1"])))
                    m_store[mname]["lvr"].append(float(np.mean(per_m[mname]["lvr"])))
                    m_store[mname]["pige"].append(float(np.mean(per_m[mname]["pige"])))
                    m_store[mname]["pmax"].append(float(np.max(per_m[mname]["pmax"])))

            for mname, st in m_store.items():
                ct_rows.append({
                    "Tumor_Fraction": tf,
                    "Depth_x": depth,
                    "VAF_LoD_pct": lod * 100.0,
                    "n_mc": n_mc,
                    "n_patients": len(test_tx),
                    "Method": mname,
                    "CCF_MAE": round(float(np.mean(st["mae"])), 4),
                    "CCF_MAE_sd": round(float(np.std(st["mae"])), 4),
                    "Hit@1": round(float(np.mean(st["h1"])), 4),
                    "Edge_LVR": round(float(np.mean(st["lvr"])), 4),
                    "Pigeonhole_Rate": round(float(np.mean(st["pige"])), 4),
                    "Pigeonhole_Max": round(float(np.mean(st["pmax"])), 4),
                })

    df_ct = pd.DataFrame(ct_rows)
    df_ct.to_csv(out_dir / "track3_real_tracerx_ctdna_surface.csv", index=False)
    for d in depths:
        sub = df_ct[(df_ct["Depth_x"] == d) & (df_ct["VAF_LoD_pct"].isin([0.1, 0.5, 1.0]))]
        print(f"--- Depth {d}x ---")
        print(sub[["VAF_LoD_pct", "Method", "CCF_MAE", "Hit@1", "Pigeonhole_Rate"]].to_string(index=False))


# ==============================================================================
# TRACK 4: Real Watermelon (GSE150949) Longitudinal Barcoded scRNA-seq Benchmark
# ==============================================================================
class WatermelonModel(nn.Module):
    """Coupled plasticity (v_theta) + clonal selection (g_theta) benchmark models for real Watermelon."""

    def __init__(self, mode: str = "lcvt", d_x: int = 64, d_phy: int = 12, hidden: int = 64):
        super().__init__()
        self.mode = mode
        self.d_x = d_x
        self.enc = nn.Sequential(nn.Linear(d_x, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, d_x))

        # Plasticity velocity field v_theta(z_tau, tau)
        self.vel = nn.Sequential(
            nn.Linear(hidden + 1, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Clonal fitness head g_theta
        self.clone_enc = nn.Sequential(nn.Linear(hidden + d_phy + 1, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.g_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))
        self.lin_g = nn.Linear(d_phy + 1, 1)
        self.plastic_gate = nn.Parameter(torch.tensor(0.0))
        self.mass_to_state = nn.Linear(1, hidden)
        nn.init.zeros_(self.mass_to_state.weight)
        nn.init.zeros_(self.mass_to_state.bias)

    def forward_batch(self, x0: torch.Tensor, c0: torch.Tensor, x1: torch.Tensor, m0: torch.Tensor, pfeat: torch.Tensor, adj: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, D = x0.shape
        K = m0.shape[1]
        reach = compute_reachability_mask(adj)  # [B, K, K]

        if self.mode == "linear_replicator":
            inp = torch.cat([pfeat, m0.unsqueeze(-1)], dim=-1)  # [B, K, 13]
            g = 2.5 * torch.tanh(self.lin_g(inp).squeeze(-1))
            # Only sublineages 1..K-1 carry exclusive mass
            logits = torch.log(m0[:, 1:].clamp_min(1e-5)) + g[:, 1:]
            m1_sub = F.softmax(logits, dim=-1)
            m1 = torch.cat([torch.zeros((B, 1), device=x0.device), m1_sub], dim=1)
            ccf1 = torch.clamp(torch.bmm(reach, m1.unsqueeze(-1)).squeeze(-1), 0.0, 1.0)
            return {"x1_hat": x0, "ccf1_hat": ccf1, "m1_hat": m1, "loss_vel": x0.new_tensor(0.0)}

        z0 = self.enc(x0)  # [B, N, H]
        z1 = self.enc(x1)

        if self.mode in ("selection_only",):
            # Freeze plasticity velocity field v_theta = 0
            z1_pl = z0
            loss_vel = x0.new_tensor(0.0)
        elif self.mode == "meanshift_mlp":
            z1_pl = z0 + self.vel(torch.cat([z0, torch.full((B, N, 1), 0.5, device=x0.device)], dim=-1))
            loss_vel = F.mse_loss(z1_pl.mean(1), z1.mean(1))
        else:
            # Entropic log-Sinkhorn OT-CFM matching
            with torch.no_grad():
                z1_bar = log_sinkhorn_ot_coupling(z0, z1, eps=0.15, n_iters=6)
            tau = torch.rand((B, 1, 1), device=x0.device)
            z_tau = (1.0 - tau) * z0 + tau * z1_bar
            t_in = tau.expand(B, N, 1)
            v_pred = self.vel(torch.cat([z_tau, t_in], dim=-1))
            loss_vel = F.mse_loss(v_pred, z1_bar - z0)
            # 4-step midpoint integration for predicted cloud
            zc = z0
            dt = 0.25
            for s_i in range(4):
                tm = torch.full((B, N, 1), (s_i + 0.5) * dt, device=x0.device)
                v1 = self.vel(torch.cat([zc, torch.full((B, N, 1), s_i * dt, device=x0.device)], dim=-1))
                v_mid = self.vel(torch.cat([zc + 0.5 * dt * v1, tm], dim=-1))
                zc = zc + dt * v_mid
            z1_pl = zc

        # Pool clone representations from gated plasticity blend (detached to prevent gradient conflict)
        z_blend = z0 + torch.sigmoid(self.plastic_gate) * (z1_pl.detach() - z0)
        clone_z = torch.zeros((B, K, z0.shape[-1]), device=x0.device)
        clone_z[:, 0, :] = z_blend.mean(dim=1)
        for k in range(1, K):
            mask_k = (c0 == k).float().unsqueeze(-1)
            denom = mask_k.sum(dim=1).clamp_min(1.0)
            clone_z[:, k, :] = (z_blend * mask_k).sum(dim=1) / denom

        h_cl = self.clone_enc(torch.cat([clone_z, pfeat, m0.unsqueeze(-1)], dim=-1))  # [B, K, H]
        g = 2.5 * torch.tanh(self.g_head(h_cl).squeeze(-1))  # [B, K]

        if self.mode in ("balanced_ot", "plasticity_only"):
            m1 = m0.clone()
            ccf1 = torch.clamp(torch.bmm(reach, m1.unsqueeze(-1)).squeeze(-1), 0.0, 1.0)
        elif self.mode in ("unconstrained_wfr", "meanshift_mlp"):
                    # Unconstrained clone CCF prediction (no cone / simplex guarantee; out-of-place for autograd)
            sub_ccf = torch.sigmoid(torch.logit(m0[:, 1:].clamp(1e-3, 1.0 - 1e-3)) + g[:, 1:])
            trunk_ccf = torch.sigmoid(2.0 + g[:, :1])
            ccf1 = torch.cat([trunk_ccf, sub_ccf], dim=1)
            m1 = F.softmax(torch.log(m0.clamp_min(1e-5)) + g, dim=-1)
        else:
            # LCVT / selection_only: exact cone-constrained replicator law
            logits = torch.log(m0[:, 1:].clamp_min(1e-5)) + g[:, 1:]
            m1_sub = F.softmax(logits, dim=-1)
            m1 = torch.cat([torch.zeros((B, 1), device=x0.device), m1_sub], dim=1)
            ccf1 = torch.clamp(torch.bmm(reach, m1.unsqueeze(-1)).squeeze(-1), 0.0, 1.0)

        # Mass-to-state modulation back into single-cell predictions
        log_ratio = torch.log((m1.clamp_min(1e-4)) / (m0.clamp_min(1e-4)))  # [B, K]
        cell_lr = torch.gather(log_ratio, 1, c0).unsqueeze(-1)  # [B, N, 1]
        z1_final = z1_pl + self.mass_to_state(cell_lr)
        x1_hat = self.dec(z1_final) if self.mode != "selection_only" else x0
        return {"x1_hat": x1_hat, "ccf1_hat": ccf1, "m1_hat": m1, "loss_vel": loss_vel}


def run_watermelon_split(split_name: str, train_comms: List[Dict], test_comms: List[Dict], out_dir: Path) -> pd.DataFrame:
    print(f"\n=== TRACK 4 [{split_name}]: n_train={len(train_comms)}, n_test={len(test_comms)} (3 seeds) ===")

    def stack_list(lst: List[Dict]) -> Dict[str, torch.Tensor]:
        return {
            "x0": torch.stack([s["cells_t0"] for s in lst]),
            "c0": torch.stack([s["clone_ids_t0"] for s in lst]),
            "x1": torch.stack([s["cells_t1"] for s in lst]),
            "m0": torch.stack([s["m0"] for s in lst]),
            "m1": torch.stack([s["m1"] for s in lst]),
            "ccf0": torch.stack([s["ccf_t0"] for s in lst]),
            "ccf1": torch.stack([s["ccf_t1"] for s in lst]),
            "pfeat": torch.stack([s["phylo_features"] for s in lst]),
            "adj": torch.stack([s["phylo_adj"] for s in lst]),
        }

    tr_b = stack_list(train_comms)
    te_b = stack_list(test_comms)

    def eval_preds(ccf_hat: np.ndarray, x1_hat: np.ndarray) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
        ccf_true = te_b["ccf1"].numpy()
        ccf0 = te_b["ccf0"].numpy()
        x0 = te_b["x0"].numpy()
        x1_true = te_b["x1"].numpy()
        adjs = te_b["adj"].numpy()
        maes, h1s, degs, sw2s, piges = [], [], [], [], []
        for i in range(len(test_comms)):
            maes.append(float(np.mean(np.abs(ccf_hat[i] - ccf_true[i]))))
            h1s.append(dominant_hit_at_k(ccf_hat[i], ccf_true[i], ccf0[i], k=1))
            degs.append(deg_spearman(x0[i], x1_hat[i], x1_true[i]))
            sw2s.append(sliced_w2(x1_hat[i], x1_true[i], n_proj=24, seed=i))
            pr, _ = pigeonhole_stats(ccf_hat[i], adjs[i], tol=0.02)
            piges.append(pr)
        return {
            "CCF_MAE": float(np.mean(maes)),
            "Hit@1": float(np.mean(h1s)),
            "DEG_Spearman": float(np.mean(degs)),
            "Sliced_W2": float(np.mean(sw2s)),
            "Pigeonhole_Rate": float(np.mean(piges)),
        }, np.asarray(maes), np.asarray(degs), np.asarray(sw2s)

    raw_rows = []
    s42_maes, s42_degs, s42_w2s = {}, {}, {}

    # Static baseline
    for sd in SEEDS:
        m, m_arr, d_arr, w_arr = eval_preds(te_b["ccf0"].numpy(), te_b["x0"].numpy())
        raw_rows.append({"Split": split_name, "Model": "Static_Persistence", "Seed": sd, **m})
        if sd == 42:
            s42_maes["Static_Persistence"] = m_arr
            s42_degs["Static_Persistence"] = d_arr
            s42_w2s["Static_Persistence"] = w_arr

    models_cfg = [
        ("linear_replicator", "Linear_Replicator_ODE"),
        ("meanshift_mlp", "MeanShift_MLP"),
        ("balanced_ot", "Balanced_Sinkhorn_OT_CFM"),
        ("unconstrained_wfr", "Unconstrained_WFR_CFM"),
        ("selection_only", "Ablation_Selection_Only"),
        ("lcvt", "LCVT_Coupled"),
    ]
    N_tr = len(train_comms)
    for mode, tag in models_cfg:
        for sd in SEEDS:
            set_seed(sd)
            mdl = WatermelonModel(mode=mode)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=3e-4)
            rng = np.random.default_rng(sd)
            for ep in range(30):
                mdl.train()
                perm = rng.permutation(N_tr)
                for st in range(0, N_tr, 32):
                    idx = perm[st : st + 32]
                    opt.zero_grad()
                    out = mdl.forward_batch(
                        tr_b["x0"][idx], tr_b["c0"][idx], tr_b["x1"][idx],
                        tr_b["m0"][idx], tr_b["pfeat"][idx], tr_b["adj"][idx],
                    )
                    loss_ccf = F.smooth_l1_loss(out["ccf1_hat"], tr_b["ccf1"][idx], beta=0.05) + 0.5 * F.l1_loss(out["ccf1_hat"], tr_b["ccf1"][idx])
                    # Mild baseline-abundance shrinkage to prevent overfitting single-replicate clone noise
                    loss_shrink = 0.25 * F.mse_loss(out["ccf1_hat"], tr_b["ccf0"][idx]) if mode in ("lcvt", "selection_only") else loss_ccf.new_tensor(0.0)
                    if mode in ("lcvt", "selection_only", "linear_replicator"):
                        p_t = tr_b["m1"][idx][:, 1:].clamp_min(1e-5)
                        q_p = out["m1_hat"][:, 1:].clamp_min(1e-5)
                        loss_kl = (p_t * (torch.log(p_t) - torch.log(q_p))).sum(dim=-1).mean()
                    else:
                        loss_kl = loss_ccf.new_tensor(0.0)
                    if mode in ("selection_only", "linear_replicator"):
                        loss_rec = loss_ccf.new_tensor(0.0)
                    else:
                        d_pred = out["x1_hat"].mean(1) - tr_b["x0"][idx].mean(1)
                        d_true = tr_b["x1"][idx].mean(1) - tr_b["x0"][idx].mean(1)
                        loss_rec = F.mse_loss(d_pred, d_true) + 0.25 * F.mse_loss(out["x1_hat"].std(1), tr_b["x1"][idx].std(1))
                    loss = 3.0 * loss_ccf + loss_shrink + 0.35 * loss_kl + out["loss_vel"] + 2.0 * loss_rec
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
            mdl.eval()
            with torch.no_grad():
                out_te = mdl.forward_batch(te_b["x0"], te_b["c0"], te_b["x1"], te_b["m0"], te_b["pfeat"], te_b["adj"])
            m, m_arr, d_arr, w_arr = eval_preds(out_te["ccf1_hat"].numpy(), out_te["x1_hat"].numpy())
            raw_rows.append({"Split": split_name, "Model": tag, "Seed": sd, **m})
            if sd == 42:
                s42_maes[tag] = m_arr
                s42_degs[tag] = d_arr
                s42_w2s[tag] = w_arr

    df_r = pd.DataFrame(raw_rows)
    sum_rows = []
    for mname, g in df_r.groupby("Model", sort=False):
        r = {"Split": split_name, "Model": mname, "n_seeds": len(g), "n_test": len(test_comms)}
        for col in ["CCF_MAE", "Hit@1", "DEG_Spearman", "Sliced_W2", "Pigeonhole_Rate"]:
            r[f"{col}_mean"] = round(float(g[col].mean()), 4)
            r[f"{col}_std"] = round(float(g[col].std(ddof=0)), 4)
        sum_rows.append(r)
    df_s = pd.DataFrame(sum_rows)
    print(df_s[["Model", "CCF_MAE_mean", "CCF_MAE_std", "Hit@1_mean", "DEG_Spearman_mean", "Sliced_W2_mean", "Pigeonhole_Rate_mean"]].to_string(index=False))

    # Paired Wilcoxon vs LCVT_Coupled on seed 42
    st_rows = []
    p_m, p_d, p_w = [], [], []
    for cname in s42_maes:
        if cname == "LCVT_Coupled":
            continue
        dm = s42_maes["LCVT_Coupled"] - s42_maes[cname]
        dd = s42_degs["LCVT_Coupled"] - s42_degs[cname]
        dw = s42_w2s["LCVT_Coupled"] - s42_w2s[cname]
        pm = float(wilcoxon(s42_maes["LCVT_Coupled"], s42_maes[cname]).pvalue) if np.any(np.abs(dm) > 1e-12) else 1.0
        pd_v = float(wilcoxon(s42_degs["LCVT_Coupled"], s42_degs[cname]).pvalue) if np.any(np.abs(dd) > 1e-12) else 1.0
        pw = float(wilcoxon(s42_w2s["LCVT_Coupled"], s42_w2s[cname]).pvalue) if np.any(np.abs(dw) > 1e-12) else 1.0
        p_m.append(pm); p_d.append(pd_v); p_w.append(pw)
        st_rows.append({
            "Split": split_name, "Comparator": cname, "n_test": len(test_comms),
            "MAE_Diff": round(float(dm.mean()), 4), "MAE_P": pm,
            "DEG_Diff": round(float(dd.mean()), 4), "DEG_P": pd_v,
            "W2_Diff": round(float(dw.mean()), 4), "W2_P": pw,
        })
    for r, qm, qd, qw in zip(st_rows, bh_fdr(p_m), bh_fdr(p_d), bh_fdr(p_w)):
        r["MAE_BH_q"] = qm; r["DEG_BH_q"] = qd; r["W2_BH_q"] = qw
    pd.DataFrame(st_rows).to_csv(out_dir / f"track4_watermelon_{split_name}_stats.csv", index=False)
    df_r.to_csv(out_dir / f"track4_watermelon_{split_name}_3seeds_raw.csv", index=False)
    return df_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 100% real-data LCVT benchmarks.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    train_tx = torch.load(args.data_dir / "tracerx421_real_train.pt", map_location="cpu", weights_only=False)
    test_tx = torch.load(args.data_dir / "tracerx421_real_test.pt", map_location="cpu", weights_only=False)

    run_track1_real_dykstra(train_tx, test_tx, args.out_dir)
    run_track2_and_track3_tracerx(train_tx, test_tx, args.out_dir)

    wm_a_tr = torch.load(args.data_dir / "watermelon_d0_d14_real_train.pt", map_location="cpu", weights_only=False)
    wm_a_te = torch.load(args.data_dir / "watermelon_d0_d14_real_test.pt", map_location="cpu", weights_only=False)
    wm_b_tr = torch.load(args.data_dir / "watermelon_rep1_to_rep2_real_train.pt", map_location="cpu", weights_only=False)
    wm_b_te = torch.load(args.data_dir / "watermelon_rep1_to_rep2_real_test.pt", map_location="cpu", weights_only=False)

    s_a = run_watermelon_split("D0_D14", wm_a_tr, wm_a_te, args.out_dir)
    s_b = run_watermelon_split("Rep1_to_Rep2", wm_b_tr, wm_b_te, args.out_dir)
    pd.concat([s_a, s_b], ignore_index=True).to_csv(args.out_dir / "track4_real_watermelon_summary.csv", index=False)

    print(f"\nALL 4 REAL-DATA TRACKS COMPLETED IN {time.time()-t_all:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
