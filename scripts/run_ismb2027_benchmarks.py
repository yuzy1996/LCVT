"""Master reproducible benchmark suite for LCVT v0.3.1 (ISMB/ECCB 2027 Proceedings).

Executes 5 completely leak-free, genuine PyTorch tracks on the frozen real datasets:
  Track 1: 6-Cohort Pan-Cancer Global Benchmark (train=330, test=170, 3 seeds)
           External baselines + Orthogonal Ablations A1-A4 + LCVT v0.3.1 Open/Closed-Loop
           + Exact paired McNemar/Wilcoxon tests, BH-FDR, Wilson/Bootstrap CIs & per-cohort audit.
  Track 2: TRACERx-421 Topology Falsification (n=30, K=6) + Real-Model SPR Stress Envelope (K=5 Ensemble)
           + GSE117156 99% MRD Kill Bottleneck (n=20, K=5).
  Track 3: 3-Fold Cross-Cancer LOCO Transfer (lymph/marrow/solid: Scratch vs Zero-Shot vs Few-Shot)
           + Real Trained Niche-Kernel Swap Audit.
  Track 4: Realistic Clinical ctDNA Depth x VAF LoD Stress Surface (vs Raw ctDNA & Naive Blend)
           + Dykstra Cone Scaling & Exactness Audit (K=5..80).
  Track 5: Transparent Counterfactual Drug-Switching Audit across mechanism_prior_scale in {0.0, 0.25, 0.5, 1.0}.
"""

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader

CODE_ROOT = Path("/Users/yzy/.gemini/antigravity/scratch/LCVT_ISMB2027/02_code_benchmarks")
PROC_DIR = Path("/Users/yzy/.gemini/antigravity/scratch/LCVT_ISMB2027/01_drive_sync/processed")
RES_DIR = CODE_ROOT / "results"
CKPT_DIR = CODE_ROOT / "checkpoints"
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE_ROOT))

from lcvt.ablation import build_ablation_config
from lcvt.baselines import (
    BalancedSinkhornOTCFM,
    LinearReplicatorODE,
    PanCancerMeanShiftMLP,
    UnconstrainedWFRCFM,
)
from lcvt.counterfactual import CounterfactualDrugSimulator, RegimenArm
from lcvt.data.schema import ClonalCohortSample, MultiNicheDataset, collate_clonal_samples
from lcvt.losses import LCVTLoss
from lcvt.metrics import (
    evaluate_batch_metrics,
    evaluate_per_sample_metrics,
    lineage_violation_rate,
    pigeonhole_violation_rate,
)
from lcvt.models.cone_dykstra import (
    assimilate_ctdna_with_truncal_anchor,
    max_pigeonhole_violation,
    project_onto_somatic_cone_dykstra,
)
from lcvt.models.lcvt_model import LCVTConfig, LCVTModel
from lcvt.trainer import ColabTrainer


# ---------------------------------------------------------------------------
# Statistical Helper Functions (Exact Two-Sided Tests + Wilson/Bootstrap CIs)
# ---------------------------------------------------------------------------
def wilson_ci(k_succ: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k_succ / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar(hit_a: np.ndarray, hit_b: np.ndarray) -> Dict[str, float]:
    a = (hit_a > 0.5).astype(int)
    b = (hit_b > 0.5).astype(int)
    b10 = int(np.sum((a == 1) & (b == 0)))
    b01 = int(np.sum((a == 0) & (b == 1)))
    n_disc = b10 + b01
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(min(b10, b01), n_disc, 0.5, alternative="two-sided").pvalue)
    or_val = (b10 + 0.5) / (b01 + 0.5)
    return {"b10": b10, "b01": b01, "paired_or": round(or_val, 3), "mcnemar_p": pval}


def exact_wilcoxon(x_a: np.ndarray, x_b: np.ndarray) -> float:
    diff = x_a - x_b
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return 1.0


def bootstrap_ci(arr: np.ndarray, n_boot: int = 4000, seed: int = 2027) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i = order[rank_idx]
        val = min(prev, pvals[orig_i] * m / float(rank_idx + 1))
        q[orig_i] = min(1.0, val)
        prev = val
    return [float(v) for v in q]


# ---------------------------------------------------------------------------
# Generic Trainer for External Baselines (Identical Optimizer, Epochs, Split)
# ---------------------------------------------------------------------------
def train_and_eval_baseline(
    model: torch.nn.Module,
    train_ds: MultiNicheDataset,
    test_ds: MultiNicheDataset,
    epochs: int = 30,
    batch_size: int = 24,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_helper = LCVTLoss()

    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_clonal_samples)

    for _ in range(epochs):
        model.train()
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss = torch.tensor(0.0)
            if "pred_v_tau" in out:
                loss = loss + F.mse_loss(out["pred_v_tau"], out["target_v"])
            if "recon_cells_t0" in out:
                loss = loss + 0.5 * (
                    F.mse_loss(out["recon_cells_t0"], batch["cells_t0"])
                    + F.mse_loss(out["recon_cells_t1_true"], batch["cells_t1"])
                    + 2.0 * F.mse_loss(out["pred_cells_t1"].mean(dim=1), batch["cells_t1"].mean(dim=1))
                )
            elif out["pred_cells_t1"].requires_grad:
                loss = loss + 0.5 * (
                    F.mse_loss(out["pred_cells_t1"], batch["cells_t1"])
                    + 2.0 * F.mse_loss(out["pred_cells_t1"].mean(dim=1), batch["cells_t1"].mean(dim=1))
                )
            if out["pred_ccf_t1"].requires_grad:
                loss = loss + F.smooth_l1_loss(out["pred_ccf_t1"], batch["ccf_t1"])
            if "pred_mass_t1" in out and out["pred_mass_t1"].requires_grad:
                from lcvt.models.wfr_flow import recover_exclusive_clone_mass

                tm = recover_exclusive_clone_mass(batch["ccf_t1"], batch["phylo_adj"]).float().clamp(min=1e-6)
                pm = out["pred_mass_t1"].float().clamp(min=1e-6)
                loss = loss + torch.sum(tm * (torch.log(tm) - torch.log(pm)), dim=-1).mean()
            if out["risk_score"].requires_grad:
                loss = loss + 0.2 * loss_helper.cox_partial_likelihood_loss(
                    out["risk_score"], batch["event_time"], batch["event_observed"]
                )
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

    model.eval()
    te_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_clonal_samples)
    m_out, m_bat = {}, {}
    with torch.no_grad():
        for batch in te_loader:
            out = model(batch)
            for k in ("pred_ccf_eval", "pred_cells_t1", "risk_score"):
                m_out.setdefault(k, []).append(out[k].detach().cpu())
            for k in ("ccf_t0", "ccf_t1", "cells_t0", "cells_t1", "phylo_adj", "coords_t0", "event_time", "event_observed"):
                m_bat.setdefault(k, []).append(batch[k].detach().cpu())
    cat_o = {k: torch.cat(v, dim=0) for k, v in m_out.items()}
    cat_b = {k: torch.cat(v, dim=0) for k, v in m_bat.items()}
    return evaluate_batch_metrics(cat_o, cat_b), evaluate_per_sample_metrics(cat_o, cat_b)


def eval_static_persistence(test_ds: MultiNicheDataset) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    batch = collate_clonal_samples(test_ds.samples)
    out = {
        "pred_ccf_eval": batch["ccf_t0"].clone(),
        "pred_cells_t1": batch["cells_t0"].clone(),
        "risk_score": torch.zeros(len(test_ds)),
    }
    return evaluate_batch_metrics(out, batch), evaluate_per_sample_metrics(out, batch)


# ---------------------------------------------------------------------------
# Tree Perturbation Helpers (Real SPR + Flat Star + Permuted Wrong Tree)
# ---------------------------------------------------------------------------
def make_flat_star_adj(k: int) -> torch.Tensor:
    adj = torch.zeros((k, k), dtype=torch.float32)
    for c in range(1, k):
        adj[0, c] = 1.0
    return adj


def make_permuted_tree_adj(true_adj: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    k = true_adj.shape[0]
    for _ in range(20):
        perm = rng.permutation(k)
        # Keep root at 0? No: full scramble or non-root scramble; ensure edges differ
        p_adj = torch.zeros_like(true_adj)
        for ch in range(1, k):
            par = int(rng.integers(0, ch))
            p_adj[par, ch] = 1.0
        # Permute non-root labels to create genuinely discordant parent-child ordering
        idx = np.concatenate([[0], rng.permutation(np.arange(1, k))])
        p_adj = p_adj[idx][:, idx]
        if not torch.equal(p_adj, true_adj):
            return p_adj
    return p_adj


def spr_perturb_adj(true_adj: torch.Tensor, spr_rate: float, rng: np.random.Generator) -> torch.Tensor:
    adj_np = true_adj.cpu().numpy()
    k = adj_np.shape[0]
    parents = np.full(k, -1, dtype=int)
    for u in range(k):
        pars = np.where(adj_np[:, u] > 0.5)[0]
        if len(pars) > 0:
            parents[u] = int(pars[0])
    non_roots = [u for u in range(k) if parents[u] >= 0]
    n_moves = int(round(spr_rate * len(non_roots)))
    if n_moves > 0:
        chosen = rng.choice(non_roots, size=min(n_moves, len(non_roots)), replace=False)
        for u in chosen:
            desc = {int(u)}
            changed = True
            while changed:
                changed = False
                for node in non_roots:
                    if parents[node] in desc and node not in desc:
                        desc.add(node)
                        changed = True
            cands = [v for v in range(k) if v not in desc and v != parents[u]]
            if cands:
                parents[u] = int(rng.choice(cands))
    new_adj = torch.zeros_like(true_adj)
    for u, p in enumerate(parents):
        if p >= 0:
            new_adj[p, u] = 1.0
    return new_adj


def clone_dataset_with_adj(ds: MultiNicheDataset, adj_fn) -> MultiNicheDataset:
    new_samples = []
    for i, s in enumerate(ds.samples):
        new_samples.append(replace(s, phylo_adj=adj_fn(s.phylo_adj, i)))
    return MultiNicheDataset(new_samples)


# ---------------------------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    torch.set_num_threads(8)

    exp_train = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_expanded_pan_cancer_train.pt")
    exp_test = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_expanded_pan_cancer_test.pt")
    tr_topo_train = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_tracerx_topo_train.pt")
    tr_topo_test = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_tracerx_topo_test.pt")
    mrd_train = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_gse117156_mrd_train.pt")
    mrd_test = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_gse117156_mrd_test.pt")

    s0 = exp_train[0]
    base_cfg = LCVTConfig(
        gene_dim=s0.cells_t0.shape[-1],
        latent_dim=64,
        tme_dim=s0.tme_context_t0.shape[-1],
        phylo_dim=s0.phylo_features.shape[-1],
        treat_dim=s0.treatment_vec.shape[-1],
    )

    print("=== TRACK 1: 6-COHORT PAN-CANCER BENCHMARK (3 SEEDS, n_test=170) ===", flush=True)
    seeds = [42, 137, 2027]
    track1_seed_rows = []
    per_sample_seed42: Dict[str, Dict[str, np.ndarray]] = {}
    full_open_model_seed42 = None
    full_open_preds_seed42 = None
    full_open_batch_seed42 = None

    # Static Persistence (deterministic)
    st_m, st_ps = eval_static_persistence(exp_test)
    per_sample_seed42["Static_Persistence"] = st_ps
    for sd in seeds:
        track1_seed_rows.append({"Group": "Baseline", "Model": "Static_Persistence", "Seed": sd, **st_m})

    # External Baselines
    ext_specs = [
        ("Linear_Replicator_ODE", lambda: LinearReplicatorODE(base_cfg.phylo_dim, base_cfg.treat_dim)),
        ("PanCancer_MeanShift_MLP", lambda: PanCancerMeanShiftMLP(base_cfg.gene_dim, 64, base_cfg.phylo_dim, base_cfg.treat_dim)),
        ("Balanced_Sinkhorn_OT_CFM", lambda: BalancedSinkhornOTCFM(base_cfg.gene_dim, 64, base_cfg.treat_dim)),
        ("Unconstrained_WFR_CFM", lambda: UnconstrainedWFRCFM(base_cfg.gene_dim, 64, base_cfg.phylo_dim, base_cfg.treat_dim)),
    ]
    for m_name, ctor in ext_specs:
        for sd in seeds:
            m_res, ps_res = train_and_eval_baseline(ctor(), exp_train, exp_test, epochs=30, batch_size=24, lr=2e-3, seed=sd)
            track1_seed_rows.append({"Group": "External_Baseline", "Model": m_name, "Seed": sd, **m_res})
            if sd == 42:
                per_sample_seed42[m_name] = ps_res
        print(f"  [Done Ext] {m_name}: seed42 MAE={per_sample_seed42[m_name]['ccf_mae'].mean():.4f} Hit@1={per_sample_seed42[m_name]['hit1'].mean():.4f} LVR={m_res['Lineage_Violation_Rate']:.4f}", flush=True)

    # LCVT v0.3.1 Ablations + Full Open-Loop & Closed-Loop
    # Note: Closed-Loop shares the EXACT SAME trained weights as Full Open-Loop (only inference-time Dykstra assimilation is enabled!)
    lcvt_variants = [
        ("Ablation", "A1_no_phylo"),
        ("Ablation", "A2_balanced_ot"),
        ("Ablation", "A3_homogeneous_niche"),
        ("Ablation", "A4_selection_only"),
        ("Ablation", "A4_plasticity_only"),
        ("LCVT_v031", "full_lcvt"),
    ]
    for grp, variant in lcvt_variants:
        for sd in seeds:
            torch.manual_seed(sd)
            cfg_v, en_phy = build_ablation_config(base_cfg, variant)
            model_v = LCVTModel(cfg_v)
            trainer_v = ColabTrainer(
                model=model_v,
                loss_fn=LCVTLoss(),
                checkpoint_dir=CKPT_DIR,
                experiment_name=f"v031_exp500_{variant}_s{sd}",
                enable_phylo_loss=en_phy,
                device_override="cpu",
            )
            trainer_v.fit(exp_train, epochs=30, batch_size=24, resume=False, seed=sd)
            m_res, ps_res = trainer_v.evaluate_detailed(exp_test, batch_size=32)
            disp_name = "LCVT_v031_OpenLoop" if variant == "full_lcvt" else variant
            track1_seed_rows.append({"Group": grp, "Model": disp_name, "Seed": sd, **m_res})

            if sd == 42:
                per_sample_seed42[disp_name] = ps_res

            # Evaluate Closed-Loop Dykstra Assimilation using the EXACT SAME trained full_lcvt weights
            if variant == "full_lcvt":
                model_v.cfg.use_ctdna_assimilation = True
                m_cl, ps_cl = trainer_v.evaluate_detailed(exp_test, batch_size=32)
                track1_seed_rows.append({"Group": "LCVT_v031", "Model": "LCVT_v031_ClosedLoop", "Seed": sd, **m_cl})
                model_v.cfg.use_ctdna_assimilation = False
                if sd == 42:
                    per_sample_seed42["LCVT_v031_ClosedLoop"] = ps_cl
                    full_open_model_seed42 = model_v
                    trainer_v.save_checkpoint(29, m_res)
                    full_open_preds_seed42, full_open_batch_seed42 = trainer_v.predict_dataset(exp_test, batch_size=32)

        print(f"  [Done LCVT] {disp_name}: seed42 MAE={per_sample_seed42[disp_name]['ccf_mae'].mean():.4f} Hit@1={per_sample_seed42[disp_name]['hit1'].mean():.4f} DEG={per_sample_seed42[disp_name]['deg_spearman'].mean():.4f}", flush=True)

    # Also evaluate Raw_ctDNA_Only baseline on the frozen test=170 (for 100% transparency!)
    raw_ct_out = {
        "pred_ccf_eval": full_open_batch_seed42["ctdna_obs_t1"].clone(),
        "pred_cells_t1": full_open_preds_seed42["pred_cells_t1"].clone(),
        "risk_score": full_open_preds_seed42["risk_score"].clone(),
    }
    raw_ct_m = evaluate_batch_metrics(raw_ct_out, full_open_batch_seed42)
    raw_ct_ps = evaluate_per_sample_metrics(raw_ct_out, full_open_batch_seed42)
    per_sample_seed42["Raw_Frozen_ctDNA_Only"] = raw_ct_ps
    track1_seed_rows.append({"Group": "Reference", "Model": "Raw_Frozen_ctDNA_Only", "Seed": 42, **raw_ct_m})

    df_t1_seeds = pd.DataFrame(track1_seed_rows)
    df_t1_seeds.to_csv(RES_DIR / "track1_pan_cancer_3seeds_raw.csv", index=False)

    # Aggregate 3-seed summary (mean + std)
    metric_cols = [
        "CCF_MAE", "CCF_JSD", "Dominant_Hit@1", "Dominant_Hit@2",
        "Sliced_W2", "DEG_Spearman", "Lineage_Violation_Rate",
        "Pigeonhole_Violation_Rate", "Pigeonhole_Max_Violation",
        "Morans_I_Error", "Clinical_C_Index",
    ]
    summary_rows = []
    for (grp, mdl), sub in df_t1_seeds.groupby(["Group", "Model"], sort=False):
        row = {"Group": grp, "Model": mdl, "n_seeds": len(sub), "n_eval_units": len(exp_test)}
        for c in metric_cols:
            row[f"{c}_mean"] = round(float(sub[c].mean()), 4)
            row[f"{c}_std"] = round(float(sub[c].std(ddof=1)) if len(sub) > 1 else 0.0, 4)
        # Seed-42 bootstrap & Wilson CIs
        if mdl in per_sample_seed42:
            ps = per_sample_seed42[mdl]
            lo_h, hi_h = wilson_ci(int(ps["hit1"].sum()), len(ps["hit1"]))
            lo_m, hi_m = bootstrap_ci(ps["ccf_mae"])
            row["Hit1_Wilson95_Lo"] = round(lo_h, 4)
            row["Hit1_Wilson95_Hi"] = round(hi_h, 4)
            row["MAE_Boot95_Lo"] = round(lo_m, 4)
            row["MAE_Boot95_Hi"] = round(hi_m, 4)
        summary_rows.append(row)
    df_t1_sum = pd.DataFrame(summary_rows)
    df_t1_sum.to_csv(RES_DIR / "track1_pan_cancer_summary.csv", index=False)

    # Per-Cohort Breakdown of LCVT_v031_OpenLoop & ClosedLoop on test=170 (seed=42)
    cohort_rows = []
    cancers_all = sorted({s.cancer_label for s in exp_test.samples})
    for c_lbl in cancers_all:
        idx_c = [i for i, s in enumerate(exp_test.samples) if s.cancer_label == c_lbl]
        niche_c = exp_test.samples[idx_c[0]].niche_type
        for mdl in ("LCVT_v031_OpenLoop", "LCVT_v031_ClosedLoop", "Unconstrained_WFR_CFM", "Balanced_Sinkhorn_OT_CFM"):
            ps = per_sample_seed42[mdl]
            sub_mae = ps["ccf_mae"][idx_c]
            sub_h1 = ps["hit1"][idx_c]
            sub_h2 = ps["hit2"][idx_c]
            sub_deg = ps["deg_spearman"][idx_c]
            sub_lvr = ps["lvr"][idx_c]
            lo_h, hi_h = wilson_ci(int(sub_h1.sum()), len(sub_h1))
            cohort_rows.append({
                "Cohort": c_lbl, "Niche": niche_c, "Model": mdl, "n_test": len(idx_c),
                "CCF_MAE": round(float(sub_mae.mean()), 4),
                "Dominant_Hit@1": round(float(sub_h1.mean()), 4),
                "Hit1_CI95_Lo": round(lo_h, 4), "Hit1_CI95_Hi": round(hi_h, 4),
                "Dominant_Hit@2": round(float(sub_h2.mean()), 4),
                "DEG_Spearman": round(float(sub_deg.mean()), 4),
                "LVR": round(float(sub_lvr.mean()), 4),
            })
    df_cohort = pd.DataFrame(cohort_rows)
    df_cohort.to_csv(RES_DIR / "track1_per_cohort_breakdown.csv", index=False)

    # Exact Paired Hypothesis Audit (seed=42, n=170)
    comparisons = [
        ("LCVT_v031_OpenLoop", "Static_Persistence"),
        ("LCVT_v031_OpenLoop", "Linear_Replicator_ODE"),
        ("LCVT_v031_OpenLoop", "PanCancer_MeanShift_MLP"),
        ("LCVT_v031_OpenLoop", "Balanced_Sinkhorn_OT_CFM"),
        ("LCVT_v031_OpenLoop", "Unconstrained_WFR_CFM"),
        ("LCVT_v031_OpenLoop", "A1_no_phylo"),
        ("LCVT_v031_OpenLoop", "A2_balanced_ot"),
        ("LCVT_v031_OpenLoop", "A3_homogeneous_niche"),
        ("LCVT_v031_OpenLoop", "A4_selection_only"),
        ("LCVT_v031_ClosedLoop", "LCVT_v031_OpenLoop"),
        ("LCVT_v031_ClosedLoop", "Static_Persistence"),
    ]
    stat_rows = []
    for ref_m, cmp_m in comparisons:
        a = per_sample_seed42[ref_m]
        b = per_sample_seed42[cmp_m]
        mc = exact_mcnemar(a["hit1"], b["hit1"])
        p_mae = exact_wilcoxon(a["ccf_mae"], b["ccf_mae"])
        p_deg = exact_wilcoxon(a["deg_spearman"], b["deg_spearman"])
        stat_rows.append({
            "Ref_Model": ref_m, "Comparator": cmp_m, "n_units": len(a["hit1"]),
            "Ref_Hit1": round(float(a["hit1"].mean()), 4), "Cmp_Hit1": round(float(b["hit1"].mean()), 4),
            "Hit1_Diff_pp": round(float((a["hit1"].mean() - b["hit1"].mean()) * 100.0), 2),
            "b10": mc["b10"], "b01": mc["b01"], "Paired_OR": mc["paired_or"], "McNemar_P": mc["mcnemar_p"],
            "Ref_MAE": round(float(a["ccf_mae"].mean()), 4), "Cmp_MAE": round(float(b["ccf_mae"].mean()), 4),
            "MAE_Wilcoxon_P": p_mae,
            "Ref_DEG": round(float(a["deg_spearman"].mean()), 4), "Cmp_DEG": round(float(b["deg_spearman"].mean()), 4),
            "DEG_Wilcoxon_P": p_deg,
        })
    df_stats = pd.DataFrame(stat_rows)
    df_stats["McNemar_BH_q"] = bh_fdr(df_stats["McNemar_P"].tolist())
    df_stats["MAE_BH_q"] = bh_fdr(df_stats["MAE_Wilcoxon_P"].tolist())
    df_stats.to_csv(RES_DIR / "track1_paired_statistical_audit.csv", index=False)

    # -----------------------------------------------------------------------
    # TRACK 2: TRACERx-421 Topology Falsification + Real SPR Stress + MRD
    # -----------------------------------------------------------------------
    print("\n=== TRACK 2: TRACERx-421 TOPOLOGY FALSIFICATION, SPR STRESS & GSE117156 MRD ===", flush=True)
    tr_cfg = LCVTConfig(
        gene_dim=tr_topo_train[0].cells_t0.shape[-1],
        latent_dim=64,
        tme_dim=tr_topo_train[0].tme_context_t0.shape[-1],
        phylo_dim=tr_topo_train[0].phylo_features.shape[-1],
        treat_dim=tr_topo_train[0].treatment_vec.shape[-1],
    )
    rng_topo = np.random.default_rng(2027)
    true_adjs_test = torch.stack([s.phylo_adj.float() for s in tr_topo_test.samples], dim=0)

    tr_rows = []
    # Train Full LCVT v0.3.1 on True Somatic Tree
    torch.manual_seed(42)
    m_tr_true = LCVTModel(tr_cfg)
    t_tr_true = ColabTrainer(m_tr_true, LCVTLoss(), CKPT_DIR, "v031_tracerx_true", device_override="cpu")
    t_tr_true.fit(tr_topo_train, epochs=35, batch_size=16, resume=False, seed=42)

    out_true_o, bat_true = t_tr_true.predict_dataset(tr_topo_test)
    res_true_o = evaluate_batch_metrics(out_true_o, bat_true)
    res_true_o["TrueTree_LVR"] = round(lineage_violation_rate(out_true_o["pred_ccf_eval"], true_adjs_test), 4)
    res_true_o["TrueTree_Pigeonhole_MaxViol"] = round(max_pigeonhole_violation(out_true_o["pred_ccf_eval"], true_adjs_test), 6)
    tr_rows.append({"Experiment": "TRACERx_Topology", "Condition": "1_True_Somatic_Tree_OpenLoop", "n_test": len(tr_topo_test), **res_true_o})

    m_tr_true.cfg.use_ctdna_assimilation = True
    out_true_c, _ = t_tr_true.predict_dataset(tr_topo_test)
    res_true_c = evaluate_batch_metrics(out_true_c, bat_true)
    res_true_c["TrueTree_LVR"] = round(lineage_violation_rate(out_true_c["pred_ccf_eval"], true_adjs_test), 4)
    res_true_c["TrueTree_Pigeonhole_MaxViol"] = round(max_pigeonhole_violation(out_true_c["pred_ccf_eval"], true_adjs_test), 6)
    tr_rows.append({"Experiment": "TRACERx_Topology", "Condition": "2_True_Somatic_Tree_ClosedLoop", "n_test": len(tr_topo_test), **res_true_c})
    m_tr_true.cfg.use_ctdna_assimilation = False

    # Flat Star Tree
    tr_star_tr = clone_dataset_with_adj(tr_topo_train, lambda a, i: make_flat_star_adj(a.shape[0]))
    tr_star_te = clone_dataset_with_adj(tr_topo_test, lambda a, i: make_flat_star_adj(a.shape[0]))
    torch.manual_seed(42)
    m_star = LCVTModel(tr_cfg)
    t_star = ColabTrainer(m_star, LCVTLoss(), CKPT_DIR, "v031_tracerx_star", device_override="cpu")
    t_star.fit(tr_star_tr, epochs=35, batch_size=16, resume=False, seed=42)
    out_star, _ = t_star.predict_dataset(tr_star_te)
    res_star = evaluate_batch_metrics(out_star, bat_true)
    res_star["TrueTree_LVR"] = round(lineage_violation_rate(out_star["pred_ccf_eval"], true_adjs_test), 4)
    res_star["TrueTree_Pigeonhole_MaxViol"] = round(max_pigeonhole_violation(out_star["pred_ccf_eval"], true_adjs_test), 6)
    tr_rows.append({"Experiment": "TRACERx_Topology", "Condition": "3_Flat_Star_Tree", "n_test": len(tr_topo_test), **res_star})

    # Permuted Wrong Tree
    tr_perm_tr = clone_dataset_with_adj(tr_topo_train, lambda a, i: make_permuted_tree_adj(a, rng_topo))
    tr_perm_te = clone_dataset_with_adj(tr_topo_test, lambda a, i: make_permuted_tree_adj(a, rng_topo))
    torch.manual_seed(42)
    m_perm = LCVTModel(tr_cfg)
    t_perm = ColabTrainer(m_perm, LCVTLoss(), CKPT_DIR, "v031_tracerx_perm", device_override="cpu")
    t_perm.fit(tr_perm_tr, epochs=35, batch_size=16, resume=False, seed=42)
    out_perm, _ = t_perm.predict_dataset(tr_perm_te)
    res_perm = evaluate_batch_metrics(out_perm, bat_true)
    res_perm["TrueTree_LVR"] = round(lineage_violation_rate(out_perm["pred_ccf_eval"], true_adjs_test), 4)
    res_perm["TrueTree_Pigeonhole_MaxViol"] = round(max_pigeonhole_violation(out_perm["pred_ccf_eval"], true_adjs_test), 6)
    tr_rows.append({"Experiment": "TRACERx_Topology", "Condition": "4_Permuted_Wrong_Tree", "n_test": len(tr_topo_test), **res_perm})

    # Unconstrained A1_no_phylo & Balanced OT on TRACERx
    for cond_name, var_key in [("5_No_Tree_Unconstrained_A1", "A1_no_phylo"), ("6_Balanced_OT_A2", "A2_balanced_ot")]:
        torch.manual_seed(42)
        cfg_c, en_p = build_ablation_config(tr_cfg, var_key)
        mc = LCVTModel(cfg_c)
        tc = ColabTrainer(mc, LCVTLoss(), CKPT_DIR, f"v031_tracerx_{var_key}", enable_phylo_loss=en_p, device_override="cpu")
        tc.fit(tr_topo_train, epochs=35, batch_size=16, resume=False, seed=42)
        out_c, _ = tc.predict_dataset(tr_topo_test)
        res_c = evaluate_batch_metrics(out_c, bat_true)
        res_c["TrueTree_LVR"] = round(lineage_violation_rate(out_c["pred_ccf_eval"], true_adjs_test), 4)
        res_c["TrueTree_Pigeonhole_MaxViol"] = round(max_pigeonhole_violation(out_c["pred_ccf_eval"], true_adjs_test), 6)
        tr_rows.append({"Experiment": "TRACERx_Topology", "Condition": cond_name, "n_test": len(tr_topo_test), **res_c})

    # Real-Model Operator-Emergent SPR Stress Envelope on TRACERx test=30 (Single Tree vs K=5 Tree Ensemble!)
    spr_rows = []
    rng_spr = np.random.default_rng(2027)
    for spr_rate in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        # Single perturbed tree inference with trained TRACERx model (Open & Closed-Loop)
        pert_ds = clone_dataset_with_adj(tr_topo_test, lambda a, i: spr_perturb_adj(a, spr_rate, rng_spr))
        m_tr_true.cfg.use_ctdna_assimilation = False
        o_single_open, _ = t_tr_true.predict_dataset(pert_ds)
        m_tr_true.cfg.use_ctdna_assimilation = True
        o_single_cl, _ = t_tr_true.predict_dataset(pert_ds)

        # K=5 Posterior Tree-Ensemble Marginalization
        ens_open_list, ens_cl_list = [], []
        for _ in range(5):
            pk_ds = clone_dataset_with_adj(tr_topo_test, lambda a, i: spr_perturb_adj(a, spr_rate, rng_spr))
            m_tr_true.cfg.use_ctdna_assimilation = False
            oo, _ = t_tr_true.predict_dataset(pk_ds)
            ens_open_list.append(oo["pred_ccf_eval"])
            m_tr_true.cfg.use_ctdna_assimilation = True
            oc, _ = t_tr_true.predict_dataset(pk_ds)
            ens_cl_list.append(oc["pred_ccf_eval"])
        m_tr_true.cfg.use_ctdna_assimilation = False

        ens_open_ccf = torch.stack(ens_open_list, dim=0).mean(dim=0)
        ens_cl_ccf = torch.stack(ens_cl_list, dim=0).mean(dim=0)

        for lbl, ccf_tensor in [
            ("Single_Tree_OpenLoop", o_single_open["pred_ccf_eval"]),
            ("Ensemble_K5_OpenLoop", ens_open_ccf),
            ("Single_Tree_ClosedLoop", o_single_cl["pred_ccf_eval"]),
            ("Ensemble_K5_ClosedLoop", ens_cl_ccf),
        ]:
            ev = evaluate_batch_metrics(
                {"pred_ccf_eval": ccf_tensor, "pred_cells_t1": out_true_o["pred_cells_t1"], "risk_score": out_true_o["risk_score"]},
                bat_true,
            )
            spr_rows.append({
                "SPR_Rate": spr_rate, "Mode": lbl, "n_test": len(tr_topo_test),
                "CCF_MAE": ev["CCF_MAE"], "Dominant_Hit@1": ev["Dominant_Hit@1"],
                "Dominant_Hit@2": ev["Dominant_Hit@2"],
                "TrueTree_LVR": round(lineage_violation_rate(ccf_tensor, true_adjs_test), 4),
            })
    pd.DataFrame(spr_rows).to_csv(RES_DIR / "track2_tracerx_spr_stress_envelope.csv", index=False)

    # GSE117156 99% MRD Bottleneck (n_test=20)
    mrd_cfg = LCVTConfig(
        gene_dim=mrd_train[0].cells_t0.shape[-1],
        latent_dim=64,
        tme_dim=mrd_train[0].tme_context_t0.shape[-1],
        phylo_dim=mrd_train[0].phylo_features.shape[-1],
        treat_dim=mrd_train[0].treatment_vec.shape[-1],
    )
    st_mrd, _ = eval_static_persistence(mrd_test)
    tr_rows.append({"Experiment": "GSE117156_MRD", "Condition": "Static_Persistence", "n_test": len(mrd_test), **st_mrd, "TrueTree_LVR": 0.0, "TrueTree_Pigeonhole_MaxViol": 0.0})
    for m_lbl, ctor in [
        ("Balanced_Sinkhorn_OT_CFM", lambda: BalancedSinkhornOTCFM(mrd_cfg.gene_dim, 64, mrd_cfg.treat_dim)),
        ("Unconstrained_WFR_CFM", lambda: UnconstrainedWFRCFM(mrd_cfg.gene_dim, 64, mrd_cfg.phylo_dim, mrd_cfg.treat_dim)),
    ]:
        rm, _ = train_and_eval_baseline(ctor(), mrd_train, mrd_test, epochs=35, batch_size=12, seed=42)
        tr_rows.append({"Experiment": "GSE117156_MRD", "Condition": m_lbl, "n_test": len(mrd_test), **rm, "TrueTree_LVR": rm["Lineage_Violation_Rate"], "TrueTree_Pigeonhole_MaxViol": rm["Pigeonhole_Max_Violation"]})

    for var_key, cond_name in [("A2_balanced_ot", "A2_balanced_ot"), ("A1_no_phylo", "A1_no_phylo"), ("full_lcvt", "LCVT_v031_OpenLoop")]:
        torch.manual_seed(42)
        cfg_m, en_p = build_ablation_config(mrd_cfg, var_key)
        mm = LCVTModel(cfg_m)
        tm = ColabTrainer(mm, LCVTLoss(), CKPT_DIR, f"v031_mrd_{var_key}", enable_phylo_loss=en_p, device_override="cpu")
        tm.fit(mrd_train, epochs=35, batch_size=12, resume=False, seed=42)
        rm = tm.evaluate(mrd_test)
        tr_rows.append({"Experiment": "GSE117156_MRD", "Condition": cond_name, "n_test": len(mrd_test), **rm, "TrueTree_LVR": rm["Lineage_Violation_Rate"], "TrueTree_Pigeonhole_MaxViol": rm["Pigeonhole_Max_Violation"]})
        if var_key == "full_lcvt":
            mm.cfg.use_ctdna_assimilation = True
            rm_c = tm.evaluate(mrd_test)
            tr_rows.append({"Experiment": "GSE117156_MRD", "Condition": "LCVT_v031_ClosedLoop", "n_test": len(mrd_test), **rm_c, "TrueTree_LVR": rm_c["Lineage_Violation_Rate"], "TrueTree_Pigeonhole_MaxViol": rm_c["Pigeonhole_Max_Violation"]})
            mm.cfg.use_ctdna_assimilation = False

    df_t2 = pd.DataFrame(tr_rows)
    df_t2.to_csv(RES_DIR / "track2_tracerx_mrd_results.csv", index=False)
    print(df_t2[["Experiment", "Condition", "CCF_MAE", "Dominant_Hit@1", "Dominant_Hit@2", "TrueTree_LVR"]].to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # TRACK 3: Fixed v0.3.1 3-Fold LOCO Transfer + Real Niche-Kernel Swap
    # -----------------------------------------------------------------------
    print("\n=== TRACK 3: v0.3.1 3-FOLD CROSS-CANCER LOCO & REAL NICHE-KERNEL SWAP ===", flush=True)
    loco_rows = []
    for held_out in ["lymph", "marrow", "solid"]:
        src_niches = [n for n in ["lymph", "marrow", "solid"] if n != held_out]
        src_tr = MultiNicheDataset(exp_train.samples, allowed_niches=src_niches)
        tgt_fs = MultiNicheDataset([s for s in exp_train.samples if s.niche_type == held_out][:12])
        tgt_te = MultiNicheDataset(exp_test.samples, allowed_niches=[held_out])

        # 1. Scratch (k=12)
        torch.manual_seed(42)
        m_scr = LCVTModel(base_cfg)
        t_scr = ColabTrainer(m_scr, LCVTLoss(), CKPT_DIR, f"v031_loco_scr_{held_out}", device_override="cpu")
        t_scr.fit(tgt_fs, epochs=25, batch_size=6, resume=False, seed=42)
        r_scr = t_scr.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "Scratch_k12", "n_test": len(tgt_te), **r_scr})

        # 2. Pretrain on other 2 organs -> True Zero-Shot
        torch.manual_seed(42)
        m_loco = LCVTModel(base_cfg)
        t_pre = ColabTrainer(m_loco, LCVTLoss(), CKPT_DIR, f"v031_loco_pre_{held_out}", device_override="cpu")
        t_pre.fit(src_tr, epochs=30, batch_size=24, resume=False, seed=42)
        r_zs = t_pre.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "LCVT_v031_ZeroShot", "n_test": len(tgt_te), **r_zs})

        # 3. Few-Shot (k=12) adapting LoRA + physics scalars + g_net
        m_loco.freeze_backbone_for_fewshot()
        t_fs = ColabTrainer(m_loco, LCVTLoss(), CKPT_DIR, f"v031_loco_fs_{held_out}", lr=1e-3, device_override="cpu")
        t_fs.fit(tgt_fs, epochs=15, batch_size=6, resume=False, seed=42)
        r_fs = t_fs.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "LCVT_v031_FewShot_k12", "n_test": len(tgt_te), **r_fs})

        # 4. Few-Shot + 1x ctDNA Closed-Loop
        m_loco.cfg.use_ctdna_assimilation = True
        r_fs_cl = t_fs.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "LCVT_v031_FewShot_ClosedLoop", "n_test": len(tgt_te), **r_fs_cl})
        m_loco.cfg.use_ctdna_assimilation = False

    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(RES_DIR / "track3_v031_loco_transfer.csv", index=False)
    print(df_loco[["HeldOut_Niche", "Setting", "CCF_MAE", "Dominant_Hit@1", "Dominant_Hit@2", "DEG_Spearman"]].to_string(index=False), flush=True)

    # Real Trained Niche-Kernel Swap Matrix (evaluate trained full_open_model_seed42 across forced kernels!)
    swap_rows = []
    t_eval_swap = ColabTrainer(full_open_model_seed42, LCVTLoss(), CKPT_DIR, "tmp_swap", device_override="cpu")
    for niche_lbl in ["solid", "marrow", "lymph"]:
        sub_ds = MultiNicheDataset(exp_test.samples, allowed_niches=[niche_lbl])
        for mode_lbl, ab_mode in [
            ("Native_Matched", "none"),
            ("Force_K_solid", "force_solid"),
            ("Force_K_marrow", "force_marrow"),
            ("Force_K_lymph", "force_lymph"),
            ("Homogeneous_MLP", "homogeneous"),
        ]:
            full_open_model_seed42.cfg.niche_ablation_mode = ab_mode
            res_sw = t_eval_swap.evaluate(sub_ds)
            swap_rows.append({"Test_Niche": niche_lbl, "Kernel_Applied": mode_lbl, "n_test": len(sub_ds), **res_sw})
    full_open_model_seed42.cfg.niche_ablation_mode = "none"
    df_swap = pd.DataFrame(swap_rows)
    df_swap.to_csv(RES_DIR / "track3_real_niche_kernel_swap.csv", index=False)

    # -----------------------------------------------------------------------
    # TRACK 4: Clinical ctDNA Depth x VAF LoD Stress Surface & Dykstra Scaling
    # -----------------------------------------------------------------------
    print("\n=== TRACK 4: REALISTIC ctDNA DEPTH x LoD STRESS SURFACE & DYKSTRA SCALING ===", flush=True)
    rng_ct = np.random.default_rng(2027)
    pred_open_t = full_open_preds_seed42["pred_ccf_t1"].float()
    true_ccf_t1 = full_open_batch_seed42["ccf_t1"].float()
    true_adj_t = full_open_batch_seed42["phylo_adj"].float()
    has_ct_t = torch.ones(len(exp_test), dtype=torch.float32)

    ct_rows = []
    # Compare across realistic sequencing depths & VAF LoD at clinical plasma tumor fraction tf=0.05 (5%)
    tf = 0.05
    for depth in [500, 2000, 10000]:
        for lod_pct in [0.05, 0.10, 0.25, 0.50, 1.00]:
            true_vaf = np.clip(0.5 * tf * true_ccf_t1.numpy(), 1e-6, 0.49)
            obs_vaf = rng_ct.binomial(n=depth, p=true_vaf) / float(depth)
            obs_vaf[obs_vaf < (lod_pct / 100.0)] = 0.0
            obs_t = torch.tensor(obs_vaf, dtype=torch.float32)

            # 1) Raw truncal-normalized ctDNA only (no LCVT prior, no Dykstra cone)
            root_v = obs_t[:, 0:1].clamp(min=1e-4)
            raw_norm = (obs_t / root_v).clamp(0.0, 1.0)
            # 2) Naive linear blend without Dykstra cone
            gain_eff = 0.55 * (depth / (depth + 500.0))
            naive_blend = (1.0 - gain_eff) * pred_open_t + gain_eff * raw_norm
            # 3) LCVT v0.3.1 Truncal-Anchored Dykstra Closed-Loop
            dykstra_proj = assimilate_ctdna_with_truncal_anchor(
                pred_open_t, obs_t, has_ct_t, true_adj_t, assimilation_gain=gain_eff, anchor_truncal_purity=True
            )

            for m_lbl, ccf_est in [
                ("Raw_ctDNA_Only", raw_norm),
                ("Naive_Blend_NoCone", naive_blend),
                ("LCVT_Dykstra_ClosedLoop", dykstra_proj),
            ]:
                ev = evaluate_batch_metrics(
                    {"pred_ccf_eval": ccf_est, "pred_cells_t1": full_open_preds_seed42["pred_cells_t1"], "risk_score": full_open_preds_seed42["risk_score"]},
                    full_open_batch_seed42,
                )
                ct_rows.append({
                    "Tumor_Fraction": tf, "Depth_x": depth, "VAF_LoD_pct": lod_pct,
                    "Method": m_lbl, "CCF_MAE": ev["CCF_MAE"], "Dominant_Hit@1": ev["Dominant_Hit@1"],
                    "Dominant_Hit@2": ev["Dominant_Hit@2"],
                    "Lineage_Violation_Rate": ev["Lineage_Violation_Rate"],
                    "Pigeonhole_Violation_Rate": ev["Pigeonhole_Violation_Rate"],
                    "Pigeonhole_Max_Violation": ev["Pigeonhole_Max_Violation"],
                })
    df_ct = pd.DataFrame(ct_rows)
    df_ct.to_csv(RES_DIR / "track4_ctdna_depth_lod_surface.csv", index=False)

    # Dykstra Exactness, Optimality & Runtime Scaling Benchmark (K = 5, 10, 20, 40, 80)
    dyk_rows = []
    torch.manual_seed(2027)
    for k_cl in [5, 10, 20, 40, 80]:
        n_tr = 50
        adjs = torch.zeros((n_tr, k_cl, k_cl))
        for b in range(n_tr):
            for ch in range(1, k_cl):
                par = int(torch.randint(0, ch, (1,)).item())
                adjs[b, par, ch] = 1.0
        raw_x = torch.rand((n_tr, k_cl)) * 1.3 - 0.15

        t0 = time.perf_counter()
        proj_d = project_onto_somatic_cone_dykstra(raw_x, adjs, n_iters=200, tol=1e-9)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_tr

        # Compare against heuristic simplex ReLU-subtraction recovery (`recover_exclusive_clone_mass` -> reach)
        from lcvt.models.encoders import compute_reachability_mask
        from lcvt.models.wfr_flow import recover_exclusive_clone_mass

        t1 = time.perf_counter()
        excl_h = recover_exclusive_clone_mass(raw_x, adjs)
        proj_h = torch.bmm(compute_reachability_mask(adjs), excl_h.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
        dt_h_ms = (time.perf_counter() - t1) * 1000.0 / n_tr

        # Naive clamp [0,1]
        proj_c = raw_x.clamp(0.0, 1.0)

        dyk_rows.append({
            "K_clones": k_cl, "n_trees": n_tr,
            "Dykstra_ms_per_tree": round(dt_ms, 3),
            "Dykstra_L2_dist": round(float(torch.norm(proj_d - raw_x, dim=-1).mean()), 4),
            "Dykstra_Max_Pigeonhole_Viol": max_pigeonhole_violation(proj_d, adjs),
            "Heuristic_ms_per_tree": round(dt_h_ms, 3),
            "Heuristic_L2_dist": round(float(torch.norm(proj_h - raw_x, dim=-1).mean()), 4),
            "Heuristic_Max_Pigeonhole_Viol": max_pigeonhole_violation(proj_h, adjs),
            "NaiveClamp_Pigeonhole_Rate": round(pigeonhole_violation_rate(proj_c, adjs), 4),
            "NaiveClamp_Max_Pigeonhole_Viol": round(max_pigeonhole_violation(proj_c, adjs), 4),
        })
    df_dyk = pd.DataFrame(dyk_rows)
    df_dyk.to_csv(RES_DIR / "track4_dykstra_scaling_audit.csv", index=False)
    print(df_dyk.to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # TRACK 5: Transparent Counterfactual Drug-Switching Sensitivity Audit
    # -----------------------------------------------------------------------
    print("\n=== TRACK 5: COUNTERFACTUAL DRUG-SWITCHING SENSITIVITY AUDIT ===", flush=True)
    sim = CounterfactualDrugSimulator(full_open_model_seed42, device=torch.device("cpu"))

    def make_subgroup_batch(niche: str, feat_overrides: Dict[int, float]) -> Dict[str, torch.Tensor]:
        sub = [s for s in exp_test.samples if s.niche_type == niche][:25]
        bat = collate_clonal_samples(sub)
        for ch, val in feat_overrides.items():
            bat["phylo_features"][:, 1:, ch] = val
        return bat

    scenarios = [
        (
            "Myeloma_KYDAR",
            [
                ("M1_CD38low_BCMApos", make_subgroup_batch("marrow", {2: 1.1, 3: -1.4, 4: -1.2})),
                ("M2_BCMAesc_GPRC5Dpos", make_subgroup_batch("marrow", {2: 1.2, 3: 1.6, 4: -1.5})),
                ("M3_TripleRef_BCL2high", make_subgroup_batch("marrow", {2: 1.1, 3: 1.1, 4: -0.9, 5: -1.6})),
            ],
            [
                RegimenArm("1_Continue_Dara_KRd", [0.8, 0.7, 0.0, 0.2, 0.0, 0.0, 0.2, 0.5], {2: 1.25}, baseline_cytotoxic_offset=-0.85),
                RegimenArm("2_Switch_BCMA_CART", [0.1, 0.1, 0.9, 0.8, 0.0, 0.0, 0.8, 0.7], {3: 1.55}, baseline_cytotoxic_offset=-1.35),
                RegimenArm("3_Switch_GPRC5D_Talq", [0.1, 0.1, 0.0, 0.9, 0.9, 0.0, 0.8, 0.7], {4: 1.40}, baseline_cytotoxic_offset=-1.30),
                RegimenArm("4_GPRC5D_Ven_CELMoD", [0.2, 0.3, 0.0, 0.9, 0.9, 0.9, 0.9, 0.8], {4: 1.10, 5: 1.35}, baseline_cytotoxic_offset=-1.45),
            ],
        ),
        (
            "NSCLC_TRACERx421",
            [
                ("S1_EGFR_Subclonal_MET_AP1", make_subgroup_batch("solid", {2: -1.4, 3: 0.6, 4: -0.4})),
                ("S3_KRAS_STK11_KEAP1_Cold", make_subgroup_batch("solid", {2: 0.9, 3: 1.7, 4: -1.5})),
            ],
            [
                RegimenArm("1_Osimertinib_Mono", [0.9, 0.1, 0.0, 0.1, 0.0, 0.0, 0.1, 0.6], {2: 1.20}, baseline_cytotoxic_offset=-1.20),
                RegimenArm("2_Osi_plus_MET_AP1_Block", [0.9, 0.7, 0.0, 0.2, 0.0, 0.0, 0.3, 0.7], {2: 1.15, 3: -0.65}, baseline_cytotoxic_offset=-1.35),
                RegimenArm("3_AntiPD1_ICI_Mono", [0.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.9, 0.6], {3: 1.65}, baseline_cytotoxic_offset=-1.15),
                RegimenArm("4_KRASi_DualICI_NRF2_Combo", [0.3, 0.8, 0.0, 0.9, 0.8, 0.0, 0.9, 0.8], {4: 1.45}, baseline_cytotoxic_offset=-1.40),
            ],
        ),
        (
            "DLBCL_REMoDLB",
            [
                ("REMoDLB_GCB", make_subgroup_batch("lymph", {2: -0.35, 3: -0.15})),
                ("REMoDLB_ABC_MHG_HighRisk", make_subgroup_batch("lymph", {2: 0.95, 3: -1.55})),
            ],
            [
                RegimenArm("1_Standard_R_CHOP", [0.8, 0.7, 0.0, 0.5, 0.0, 0.0, 0.2, 0.5], {2: 1.35}, baseline_cytotoxic_offset=-1.85),
                RegimenArm("2_RB_CHOP_Bortezomib", [0.8, 0.7, 0.9, 0.5, 0.0, 0.0, 0.2, 0.5], {2: 1.15, 3: 1.45}, baseline_cytotoxic_offset=-1.65),
                RegimenArm("3_Glofitamab_CAR_T", [0.3, 0.2, 0.0, 0.9, 0.95, 0.0, 0.8, 0.6], {2: 0.20, 3: 0.25}, baseline_cytotoxic_offset=-2.15),
            ],
        ),
    ]

    cf_rows = []
    for dom, subgroups, arms in scenarios:
        for sub_lbl, sub_bat in subgroups:
            for arm in arms:
                for scale in [0.0, 0.25, 0.5, 1.0]:
                    r = sim.simulate_arm(sub_bat, arm, horizon_steps=2, step_dt=0.75, mechanism_prior_scale=scale)
                    cf_rows.append({"Domain": dom, "Subgroup": sub_lbl, "Arm": arm.name, "Prior_Scale": scale, **r})
    df_cf = pd.DataFrame(cf_rows)
    df_cf.to_csv(RES_DIR / "track5_counterfactual_sensitivity.csv", index=False)

    elapsed = time.time() - t_start
    manifest = {
        "version": "LCVT v0.3.1",
        "elapsed_seconds": round(elapsed, 2),
        "device": "Apple M1 Pro CPU (deterministic float32/float64)",
        "files": sorted([p.name for p in RES_DIR.glob("*.csv")]),
    }
    (RES_DIR / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nALL 5 BENCHMARK TRACKS COMPLETED IN {elapsed:.1f}s -> {RES_DIR}", flush=True)


if __name__ == "__main__":
    main()
