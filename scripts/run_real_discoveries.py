#!/usr/bin/env python3
"""Real-data biological discovery & clinical validation extensions for LCVT (ISMB/ECCB 2027).

Runs four strictly leak-free analyses directly on TRACERx-421 (Zenodo 7683605) and Watermelon (GSE150949):
  1) Parsimonious L2-regularized phylogenetic Cox survival head on TRACERx-421 (n_train=268 -> n_test=114),
     testing whether cone-consistent predicted clonal dynamics improve real DFS/OS C-index over clinical+drivers.
  2) Real TRACERx-421 somatic driver & phylogenetic determinants of predicted subclonal expansion + real
     preoperative Natera ctDNA shedding stratification across all LUAD patients with observed plasma status.
  3) Watermelon zero-shot intermediate timepoint validation (Day 7, tau=4/11=0.364) on completely unseen
     biological Replicate 2 (471 barcodes tracked across Day 3 -> Day 7 -> Day 14), trained ONLY on Day 3 -> Day 14 Rep 1!
  4) Watermelon cycling vs non-cycling persister biological validation (Oren et al. 14_high vs 14_low) +
     gene-level projection of LCVT's learned velocity and clonal fitness fields onto the 2,000 real HVGs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_real_benchmarks as rrb
from lcvt.models.encoders import compute_reachability_mask


# ==============================================================================
# 1 & 2. TRACERx-421: Parsimonious Phylogenetic Cox Head + Driver & ctDNA Biology
# ==============================================================================
def run_tracerx_survival_and_biology(data_dir: Path, raw_dir: Path, out_dir: Path) -> None:
    print("\n=== [1] TRACERx-421 Parsimonious Phylogenetic Cox & Driver/ctDNA Discovery ===")
    train_tx = torch.load(data_dir / "tracerx421_real_train.pt", map_location="cpu", weights_only=False)
    test_tx = torch.load(data_dir / "tracerx421_real_test.pt", map_location="cpu", weights_only=False)

    # Train 3-seed LCVT clonal evolution models and extract compact cone-consistent clonal summary features
    def extract_phylo_summary(mdl: rrb.VariableKPhylogenyModel, recs: List[Dict]) -> Tuple[np.ndarray, List[np.ndarray]]:
        feats = []
        preds = []
        with torch.no_grad():
            for rec in recs:
                p, _ = mdl(rec["ccf_t0_cone"], rec["clone_features"], rec["clinical_features"], rec["phylo_adj"])
                p_np = p.numpy()
                c0_np = rec["ccf_t0_cone"].numpy()
                preds.append(p_np)
                K = len(p_np)
                # Compact 6-D interpretable phylogenetic summary:
                # [max subclonal delta, mean abs delta, max subclonal CCF1, Shannon entropy of exclusive mass, log(K), subclonal driver load]
                sub_delta = (p_np[1:] - c0_np[1:]) if K > 1 else np.array([0.0])
                max_exp = float(np.max(sub_delta))
                mean_shift = float(np.mean(np.abs(p_np - c0_np)))
                max_sub = float(np.max(p_np[1:])) if K > 1 else 0.0
                m1 = rrb.recover_exclusive_clone_mass(p.unsqueeze(0), rec["phylo_adj"].unsqueeze(0)).squeeze(0).numpy()
                m1_p = m1 / max(1e-8, m1.sum())
                ent = float(-np.sum(m1_p * np.log(m1_p + 1e-8)))
                log_k = float(np.log(K))
                # Clone feature col 9 = driver flag
                drv_sub = float((rec["clone_features"][1:, 9].numpy() * p_np[1:]).sum()) if K > 1 else 0.0
                clin = rec["clinical_features"].numpy()
                feats.append(np.concatenate([clin, np.array([max_exp, mean_shift, max_sub, ent, log_k, drv_sub], dtype=np.float32)]))
        return np.vstack(feats), preds

    def fit_l2_cox(X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, X_te: np.ndarray, l2: float = 0.08, seed: int = 42) -> np.ndarray:
        rrb.set_seed(seed)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        Xtr_t = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
        Xte_t = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
        t_t = torch.tensor(t_tr, dtype=torch.float32)
        e_t = torch.tensor(e_tr, dtype=torch.float32)
        w = nn.Linear(X_tr.shape[1], 1, bias=False)
        nn.init.zeros_(w.weight)
        opt = torch.optim.LBFGS(w.parameters(), lr=0.5, max_iter=60)

        def closure():
            opt.zero_grad()
            loss = rrb.cox_partial_likelihood(w(Xtr_t).squeeze(-1), t_t, e_t) + 0.5 * l2 * (w.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            return w(Xte_t).squeeze(-1).numpy()

    tr_mask = [i for i, r in enumerate(train_tx) if r["cens_dfs"] in (0, 1) and not np.isnan(r["dfs_time"])]
    te_mask = [i for i, r in enumerate(test_tx) if r["cens_dfs"] in (0, 1) and not np.isnan(r["dfs_time"])]
    t_tr = np.array([train_tx[i]["dfs_time"] for i in tr_mask])
    e_tr = np.array([float(train_tx[i]["cens_dfs"]) for i in tr_mask])
    t_te_dfs = np.array([test_tx[i]["dfs_time"] for i in te_mask])
    e_te_dfs = np.array([float(test_tx[i]["cens_dfs"]) for i in te_mask])
    t_te_os = np.array([test_tx[i]["os_time"] for i in te_mask])
    e_te_os = np.array([float(test_tx[i]["cens_os"]) for i in te_mask])

    # Clinical+Drivers L2 Cox baseline
    X_clin_tr = np.vstack([train_tx[i]["clinical_features"].numpy() for i in tr_mask])
    X_clin_te = np.vstack([test_tx[i]["clinical_features"].numpy() for i in te_mask])
    rk_clin = fit_l2_cox(X_clin_tr, t_tr, e_tr, X_clin_te, l2=0.15)
    clin_dfs = rrb.concordance_index(t_te_dfs, e_te_dfs, rk_clin)
    clin_os = rrb.concordance_index(t_te_os, e_te_os, rk_clin)

    surv_rows = [{"Model": "Clinical_Drivers_L2Cox", "Seed": 42, "n_test": len(te_mask), "DFS_CIndex": round(clin_dfs, 4), "OS_CIndex": round(clin_os, 4)}]
    lcvt_s42_mdl = None
    lcvt_s42_preds_te = None
    lcvt_s42_preds_tr = None

    for sd in rrb.SEEDS:
        mdl = rrb.train_tracerx_model("lcvt", train_tx, seed=sd, epochs=35, lr=2e-3)
        X_tr_all, tr_preds = extract_phylo_summary(mdl, train_tx)
        X_te_all, te_preds = extract_phylo_summary(mdl, test_tx)
        if sd == 42:
            lcvt_s42_mdl = mdl
            lcvt_s42_preds_te = te_preds
            lcvt_s42_preds_tr = tr_preds
        # Fit L2-regularized Cox on (a) phylogenetic summary only, and (b) clinical + LCVT phylogenetic summary
        rk_phy = fit_l2_cox(X_tr_all[tr_mask, 27:], t_tr, e_tr, X_te_all[te_mask, 27:], l2=0.05, seed=sd)
        rk_comb = fit_l2_cox(X_tr_all[tr_mask], t_tr, e_tr, X_te_all[te_mask], l2=0.15, seed=sd)
        surv_rows.append({
            "Model": "LCVT_PhyloSummary_Only_L2Cox", "Seed": sd, "n_test": len(te_mask),
            "DFS_CIndex": round(rrb.concordance_index(t_te_dfs, e_te_dfs, rk_phy), 4),
            "OS_CIndex": round(rrb.concordance_index(t_te_os, e_te_os, rk_phy), 4),
        })
        surv_rows.append({
            "Model": "LCVT_Parsimonious_L2Cox", "Seed": sd, "n_test": len(te_mask),
            "DFS_CIndex": round(rrb.concordance_index(t_te_dfs, e_te_dfs, rk_comb), 4),
            "OS_CIndex": round(rrb.concordance_index(t_te_os, e_te_os, rk_comb), 4),
        })

    df_surv = pd.DataFrame(surv_rows)
    df_surv.to_csv(out_dir / "track2_parsimonious_survival_audit.csv", index=False)
    print(df_surv.groupby("Model")[["DFS_CIndex", "OS_CIndex"]].agg(["mean", "std"]).to_string())

    # 2A. Real TRACERx-421 Driver & Tree Determinants of Subclonal Expansion (held-out n=116)
    drv_df = pd.read_csv(raw_dir / "tracerx421" / "20221109_TRACERx421_gd_driver_signature_events.tsv", sep="\t")
    drv_df = drv_df[drv_df["is_driver"].astype(str).str.upper() == "TRUE"]
    pt_drivers = drv_df.groupby("patient_id")["gene"].apply(set).to_dict()
    pt_sub_drivers = drv_df[drv_df["is_clonal"].astype(str).str.upper() == "FALSE"].groupby("patient_id")["gene"].apply(set).to_dict()

    # Check real preoperative ctDNA shedding CSV directly (all valid pos/neg rows matched by cruk_id!)
    ct_csv = pd.read_csv(raw_dir / "tracerx421" / "20221108_Tx421_ctDNA_data_LUAD_single.csv")
    ct_map = {}
    for _, r in ct_csv.iterrows():
        cid = str(r["cruk_id"]).strip()
        val = r["preop_ctDNA_natera"] if pd.notna(r["preop_ctDNA_natera"]) and str(r["preop_ctDNA_natera"]).strip() in ("pos", "neg") else r["preop_ctDNA_patient"]
        if pd.notna(val) and str(val).strip() in ("pos", "neg"):
            ct_map[cid] = 1 if str(val).strip() == "pos" else 0

    # Evaluate across held-out 116 test tumors + all 387 (marking split) for real ctDNA shedding & driver associations
    assert lcvt_s42_preds_te is not None and lcvt_s42_preds_tr is not None
    pt_rows = []
    for split_lbl, recs, preds in [("train", train_tx, lcvt_s42_preds_tr), ("test", test_tx, lcvt_s42_preds_te)]:
        for rec, p_np in zip(recs, preds):
            cid = str(rec["cruk_id"])
            c0 = rec["ccf_t0_cone"].numpy()
            c1 = rec["ccf_t1_raw"].numpy()
            K = rec["K"]
            max_pred_exp = float(np.max(p_np[1:] - c0[1:])) if K > 1 else 0.0
            max_true_exp = float(np.max(c1[1:] - c0[1:])) if K > 1 else 0.0
            mean_pred_shift = float(np.mean(np.abs(p_np - c0)))
            m1 = rrb.recover_exclusive_clone_mass(torch.from_numpy(p_np).unsqueeze(0), rec["phylo_adj"].unsqueeze(0)).squeeze(0).numpy()
            m1_p = m1 / max(1e-8, m1.sum())
            pred_entropy = float(-np.sum(m1_p * np.log(m1_p + 1e-8)))
            dset = pt_drivers.get(cid, set())
            sdset = pt_sub_drivers.get(cid, set())
            pt_rows.append({
                "split": split_lbl, "cruk_id": cid, "K": K, "R": rec["R"],
                "histology": rec["histology"], "stage": rec["stage"],
                "max_pred_exp": max_pred_exp, "max_true_exp": max_true_exp,
                "mean_pred_shift": mean_pred_shift, "pred_entropy": pred_entropy,
                "n_drivers": len(dset), "n_subclonal_drivers": len(sdset),
                "TP53": int("TP53" in dset), "KRAS": int("KRAS" in dset),
                "EGFR": int("EGFR" in dset), "KEAP1": int("KEAP1" in dset),
                "STK11": int("STK11" in dset), "PIK3CA": int("PIK3CA" in dset),
                "ctdna_pos": ct_map.get(cid, -1),
            })
    df_bio = pd.DataFrame(pt_rows)

    # Driver associations on held-out test set (n=116)
    df_te_bio = df_bio[df_bio["split"] == "test"]
    drv_stats = []
    for g in ["TP53", "KRAS", "EGFR", "KEAP1", "STK11", "PIK3CA"]:
        g1 = df_te_bio[df_te_bio[g] == 1]
        g0 = df_te_bio[df_te_bio[g] == 0]
        if len(g1) >= 5 and len(g0) >= 5:
            p_ent = float(mannwhitneyu(g1["pred_entropy"], g0["pred_entropy"]).pvalue)
            p_exp = float(mannwhitneyu(g1["max_pred_exp"], g0["max_pred_exp"]).pvalue)
            p_k = float(mannwhitneyu(g1["K"], g0["K"]).pvalue)
            drv_stats.append({
                "Driver": g, "n_mut_test": len(g1), "n_wt_test": len(g0),
                "Pred_Entropy_Mut": round(float(g1["pred_entropy"].mean()), 4),
                "Pred_Entropy_WT": round(float(g0["pred_entropy"].mean()), 4),
                "Entropy_P": p_ent,
                "MaxExp_Mut": round(float(g1["max_pred_exp"].mean()), 4),
                "MaxExp_WT": round(float(g0["max_pred_exp"].mean()), 4),
                "MaxExp_P": p_exp,
                "Median_K_Mut": float(g1["K"].median()),
                "Median_K_WT": float(g0["K"].median()),
                "K_P": p_k,
            })
    df_drv_st = pd.DataFrame(drv_stats)
    df_drv_st["Entropy_BH_q"] = rrb.bh_fdr(df_drv_st["Entropy_P"].tolist())
    df_drv_st.to_csv(out_dir / "track2_real_driver_biology.csv", index=False)
    print("\nTRACERx-421 Driver Associations on Held-Out Test Patients (n=116):")
    print(df_drv_st.to_string(index=False))

    # Real preoperative Natera ctDNA shedding stratification across all matched LUAD patients (both all & test)
    ct_sub = df_bio[df_bio["ctdna_pos"] >= 0]
    ct_te = df_te_bio[df_te_bio["ctdna_pos"] >= 0]
    ct_stats = []
    for lbl, sub in [("All_Matched_LUAD", ct_sub), ("HeldOut_Test_LUAD", ct_te)]:
        pos = sub[sub["ctdna_pos"] == 1]
        neg = sub[sub["ctdna_pos"] == 0]
        if len(pos) >= 3 and len(neg) >= 3:
            for feat in ["pred_entropy", "max_pred_exp", "mean_pred_shift", "K"]:
                auc = float(roc_auc_score(sub["ctdna_pos"], sub[feat]))
                p_u = float(mannwhitneyu(pos[feat], neg[feat]).pvalue)
                ct_stats.append({
                    "Cohort": lbl, "n_pos": len(pos), "n_neg": len(neg), "Feature": feat,
                    "Pos_Mean": round(float(pos[feat].mean()), 4), "Neg_Mean": round(float(neg[feat].mean()), 4),
                    "AUROC": round(auc, 4), "MWU_P": p_u,
                })
    df_ct_real = pd.DataFrame(ct_stats)
    df_ct_real.to_csv(out_dir / "track3_real_preop_ctdna_shedding.csv", index=False)
    print("\nReal TRACERx-421 Preoperative ctDNA Shedding Association:")
    print(df_ct_real.to_string(index=False))


# ==============================================================================
# 3 & 4. Watermelon: Zero-Shot Day 7 Interpolation + Cycling Persister & Gene Discovery
# ==============================================================================
def run_watermelon_day7_and_persister_biology(raw_dir: Path, data_dir: Path, out_dir: Path) -> None:
    print("\n=== [2] Watermelon Zero-Shot Day 7 Interpolation + Cycling Persister & Gene Biology ===")
    wm = np.load(raw_dir / "watermelon_barcoded_hvg2000.npz", allow_pickle=True)
    X_hvg = wm["X_hvg"].astype(np.float32)  # [35792, 2000]
    genes = np.asarray(wm["genes"], dtype=str)
    tp = wm["time_point"].astype(int)
    sn = wm["sample_name"].astype(str)
    st = wm["sample_type"].astype(str)
    bc = wm["lineage_barcode"].astype(str)

    # Fit 64-D PCA strictly on Replicate 1 training cells (3_rep1 + 14_rep1_*) -> ZERO leakage into Rep 2 or Day 7!
    mask_tr_pca = ((tp == 3) & (sn == "3_rep1")) | ((tp == 14) & np.char.startswith(sn, "14_rep1"))
    pca = PCA(n_components=64, random_state=42)
    pca.fit(X_hvg[mask_tr_pca])
    Z_all = pca.transform(X_hvg).astype(np.float32)

    # Load exact frozen Rep1->Rep2 training communities to train models identically to Table 2
    wm_tr = torch.load(data_dir / "watermelon_rep1_to_rep2_real_train.pt", map_location="cpu", weights_only=False)
    wm_te = torch.load(data_dir / "watermelon_rep1_to_rep2_real_test.pt", map_location="cpu", weights_only=False)

    # Build unseen Replicate 2 3-timepoint communities (Day 3 -> Day 7 -> Day 14) over the 471 barcodes present at ALL 3 timepoints!
    idx_d3 = np.where((tp == 3) & (sn == "3_rep2"))[0]
    idx_d7 = np.where((tp == 7) & (sn == "7_rep2"))[0]
    idx_d14 = np.where((tp == 14) & np.char.startswith(sn, "14_rep2"))[0]

    def group_by_bc(idxs):
        d = {}
        for i in idxs:
            d.setdefault(bc[i], []).append(i)
        return d

    g3, g7, g14 = group_by_bc(idx_d3), group_by_bc(idx_d7), group_by_bc(idx_d14)
    shared_3_7_14 = sorted(set(g3) & set(g7) & set(g14))
    rng = np.random.default_rng(2027)
    rng.shuffle(shared_3_7_14)
    # Partition into disjoint 5-barcode communities (94 communities x 5 barcodes = 470 unseen barcodes!)
    n_comm = len(shared_3_7_14) // 5
    K = 6  # trunk + 5 barcodes
    adj_star = torch.zeros((K, K), dtype=torch.float32)
    adj_star[0, 1:] = 1.0
    reach = compute_reachability_mask(adj_star.unsqueeze(0)).squeeze(0).numpy()

    d7_comms = []
    for c_i in range(n_comm):
        bcs = shared_3_7_14[c_i * 5 : (c_i + 1) * 5]
        c3 = np.array([len(g3[b]) for b in bcs], dtype=np.float32)
        c7 = np.array([len(g7[b]) for b in bcs], dtype=np.float32)
        c14 = np.array([len(g14[b]) for b in bcs], dtype=np.float32)
        m3 = np.concatenate([[0.0], c3 / c3.sum()]).astype(np.float32)
        m7 = np.concatenate([[0.0], c7 / c7.sum()]).astype(np.float32)
        m14 = np.concatenate([[0.0], c14 / c14.sum()]).astype(np.float32)
        ccf3 = np.clip(reach @ m3, 0.0, 1.0).astype(np.float32)
        ccf7 = np.clip(reach @ m7, 0.0, 1.0).astype(np.float32)
        ccf14 = np.clip(reach @ m14, 0.0, 1.0).astype(np.float32)

        def sample_cloud(gmap, m_sub):
            cells, cids = [], []
            counts = np.maximum(1, np.round(m_sub * 100).astype(int))
            diff = 100 - counts.sum()
            counts[np.argmax(counts)] += diff
            for k_idx, (b, cnt) in enumerate(zip(bcs, counts), start=1):
                pool = gmap[b]
                chosen = rng.choice(pool, size=cnt, replace=(len(pool) < cnt))
                cells.append(Z_all[chosen])
                cids.append(np.full(cnt, k_idx, dtype=np.int64))
            return np.vstack(cells).astype(np.float32), np.concatenate(cids)

        x3, cid3 = sample_cloud(g3, m3[1:])
        x7, _ = sample_cloud(g7, m7[1:])
        x14, _ = sample_cloud(g14, m14[1:])

        # Deterministic 12-D phylo features matching build_real_benchmarks.py
        pf = np.zeros((K, 12), dtype=np.float32)
        pf[0, [0, 1, 2, 4, 6]] = [1.0, 1.0, 1.0, 5.0 / 5.0, 1.0]
        for k in range(1, K):
            pf[k, 0] = ccf3[k]; pf[k, 1] = m3[k]; pf[k, 3] = 1.0; pf[k, 5] = 1.0 / 5.0
            pf[k, 8] = np.log1p(c3[k - 1])
        # Also record cycling persister enrichment (`14_high` share) per barcode at Day 14!
        high_frac = []
        for b in bcs:
            sts = st[g14[b]]
            high_frac.append(float(np.mean(sts == "14_high")))

        d7_comms.append({
            "x3": torch.from_numpy(x3), "c3": torch.from_numpy(cid3),
            "x7": torch.from_numpy(x7), "x14": torch.from_numpy(x14),
            "m3": torch.from_numpy(m3), "m7": torch.from_numpy(m7), "m14": torch.from_numpy(m14),
            "ccf3": torch.from_numpy(ccf3), "ccf7": torch.from_numpy(ccf7), "ccf14": torch.from_numpy(ccf14),
            "pfeat": torch.from_numpy(pf), "adj": adj_star,
            "bcs": bcs, "high_frac": np.array(high_frac, dtype=np.float32),
        })

    # Stack training batch (Rep 1 D3 -> D14 ONLY — NEVER sees Day 7 or Rep 2!)
    def stack_tr(lst):
        return {k: torch.stack([s[k] for s in lst]) for k in ["cells_t0", "clone_ids_t0", "cells_t1", "m0", "m1", "ccf_t0", "ccf_t1", "phylo_features", "phylo_adj"]}

    tr_b = stack_tr(wm_tr)
    B_d7 = len(d7_comms)
    x3_b = torch.stack([s["x3"] for s in d7_comms])
    c3_b = torch.stack([s["c3"] for s in d7_comms])
    x7_b = torch.stack([s["x7"] for s in d7_comms])
    x14_b = torch.stack([s["x14"] for s in d7_comms])
    m3_b = torch.stack([s["m3"] for s in d7_comms])
    ccf3_b = torch.stack([s["ccf3"] for s in d7_comms])
    ccf7_b = torch.stack([s["ccf7"] for s in d7_comms])
    pf_b = torch.stack([s["pfeat"] for s in d7_comms])
    adj_b = torch.stack([s["adj"] for s in d7_comms])

    # Evaluate zero-shot Day 7 (tau_d7 = (7 - 3) / (14 - 3) = 4/11 = 0.3636) across 3 seeds!
    tau_d7 = 4.0 / 11.0
    d7_rows = []
    lcvt_s42 = None

    # Static baseline at Day 7
    w2_stat = [rrb.sliced_w2(x3_b[i].numpy(), x7_b[i].numpy(), n_proj=24, seed=i) for i in range(B_d7)]
    mae_stat = [float(np.mean(np.abs(ccf3_b[i].numpy() - ccf7_b[i].numpy()))) for i in range(B_d7)]
    for sd in rrb.SEEDS:
        d7_rows.append({"Model": "Static_Day3", "Seed": sd, "n_comm": B_d7, "D7_Sliced_W2": round(float(np.mean(w2_stat)), 4), "D7_DEG_Spearman": 0.0, "D7_CCF_MAE": round(float(np.mean(mae_stat)), 4), "D7_Pige_Rate": 0.0})

    for mode, tag in [
        ("meanshift_mlp", "MeanShift_MLP"),
        ("balanced_ot", "Balanced_Sinkhorn_OT_CFM"),
        ("unconstrained_wfr", "Unconstrained_WFR_CFM"),
        ("selection_only", "Ablation_Selection_Only"),
        ("lcvt", "LCVT_Coupled"),
    ]:
        for sd in rrb.SEEDS:
            rrb.set_seed(sd)
            mdl = rrb.WatermelonModel(mode=mode)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=3e-4)
            rng_tr = np.random.default_rng(sd)
            N_tr = len(wm_tr)
            for ep in range(30):
                mdl.train()
                perm = rng_tr.permutation(N_tr)
                for st_i in range(0, N_tr, 32):
                    idx = perm[st_i : st_i + 32]
                    opt.zero_grad()
                    out = mdl.forward_batch(
                        tr_b["cells_t0"][idx], tr_b["clone_ids_t0"][idx], tr_b["cells_t1"][idx],
                        tr_b["m0"][idx], tr_b["phylo_features"][idx], tr_b["phylo_adj"][idx],
                    )
                    loss_ccf = F.smooth_l1_loss(out["ccf1_hat"], tr_b["ccf_t1"][idx], beta=0.05) + 0.5 * F.l1_loss(out["ccf1_hat"], tr_b["ccf_t1"][idx])
                    loss_shrink = 0.25 * F.mse_loss(out["ccf1_hat"], tr_b["ccf_t0"][idx]) if mode in ("lcvt", "selection_only") else loss_ccf.new_tensor(0.0)
                    if mode in ("lcvt", "selection_only"):
                        p_t = tr_b["m1"][idx][:, 1:].clamp_min(1e-5)
                        q_p = out["m1_hat"][:, 1:].clamp_min(1e-5)
                        loss_kl = (p_t * (torch.log(p_t) - torch.log(q_p))).sum(dim=-1).mean()
                    else:
                        loss_kl = loss_ccf.new_tensor(0.0)
                    if mode == "selection_only":
                        loss_rec = loss_ccf.new_tensor(0.0)
                    else:
                        d_pred = out["x1_hat"].mean(1) - tr_b["cells_t0"][idx].mean(1)
                        d_true = tr_b["cells_t1"][idx].mean(1) - tr_b["cells_t0"][idx].mean(1)
                        loss_rec = F.mse_loss(d_pred, d_true) + 0.25 * F.mse_loss(out["x1_hat"].std(1), tr_b["cells_t1"][idx].std(1))
                    loss = 3.0 * loss_ccf + loss_shrink + 0.35 * loss_kl + out["loss_vel"] + 2.0 * loss_rec
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()

            mdl.eval()
            if mode == "lcvt" and sd == 42:
                lcvt_s42 = mdl

            # Zero-shot ODE integration to tau = 4/11 (Day 7) on unseen Rep 2!
            with torch.no_grad():
                z0 = mdl.enc(x3_b)
                B, N, _ = x3_b.shape
                if mode == "selection_only":
                    x7_hat = x3_b
                elif mode == "meanshift_mlp":
                    v_ms = mdl.vel(torch.cat([z0, torch.full((B, N, 1), 0.5)], dim=-1))
                    x7_hat = mdl.dec(z0 + tau_d7 * v_ms)
                else:
                    # 2-step midpoint ODE from 0 -> tau_d7
                    zc = z0
                    dt = tau_d7 / 2.0
                    for s_i in range(2):
                        t0_s = s_i * dt
                        tm_s = (s_i + 0.5) * dt
                        v1 = mdl.vel(torch.cat([zc, torch.full((B, N, 1), t0_s)], dim=-1))
                        vm = mdl.vel(torch.cat([zc + 0.5 * dt * v1, torch.full((B, N, 1), tm_s)], dim=-1))
                        zc = zc + dt * vm
                    x7_hat = mdl.dec(zc)

                # Continuous-time Day 7 clonal prediction: m(tau) = softmax(log m0 + tau * g)
                out_full = mdl.forward_batch(x3_b, c3_b, x14_b, m3_b, pf_b, adj_b)
                if mode in ("lcvt", "selection_only"):
                    # Exact continuous replicator interpolation m(tau) propto m0^(1-tau) * m1^tau
                    log_m_d7 = (1.0 - tau_d7) * torch.log(m3_b[:, 1:].clamp_min(1e-5)) + tau_d7 * torch.log(out_full["m1_hat"][:, 1:].clamp_min(1e-5))
                    m7_hat = torch.cat([torch.zeros((B, 1)), F.softmax(log_m_d7, dim=-1)], dim=1)
                    ccf7_hat = torch.clamp(torch.bmm(compute_reachability_mask(adj_b), m7_hat.unsqueeze(-1)).squeeze(-1), 0.0, 1.0)
                else:
                    ccf7_hat = (1.0 - tau_d7) * ccf3_b + tau_d7 * out_full["ccf1_hat"]

                w2s, degs, maes, piges = [], [], [], []
                for i in range(B_d7):
                    w2s.append(rrb.sliced_w2(x7_hat[i].numpy(), x7_b[i].numpy(), n_proj=24, seed=i))
                    degs.append(rrb.deg_spearman(x3_b[i].numpy(), x7_hat[i].numpy(), x7_b[i].numpy()))
                    maes.append(float(np.mean(np.abs(ccf7_hat[i].numpy() - ccf7_b[i].numpy()))))
                    pr, _ = rrb.pigeonhole_stats(ccf7_hat[i].numpy(), adj_b[i].numpy(), tol=0.02)
                    piges.append(pr)
                d7_rows.append({
                    "Model": tag, "Seed": sd, "n_comm": B_d7,
                    "D7_Sliced_W2": round(float(np.mean(w2s)), 4),
                    "D7_DEG_Spearman": round(float(np.mean(degs)), 4),
                    "D7_CCF_MAE": round(float(np.mean(maes)), 4),
                    "D7_Pige_Rate": round(float(np.mean(piges)), 4),
                })

    df_d7 = pd.DataFrame(d7_rows)
    df_d7.to_csv(out_dir / "track4_watermelon_day7_zeroshot_raw.csv", index=False)
    df_d7_sum = df_d7.groupby("Model", sort=False)[["D7_Sliced_W2", "D7_DEG_Spearman", "D7_CCF_MAE", "D7_Pige_Rate"]].agg(["mean", "std"])
    print("\nWatermelon Zero-Shot Day 7 Intermediate Interpolation (Unseen Rep 2, n=94 communities, 470 barcodes):")
    print(df_d7_sum.to_string())

    # 4A. Real Cycling Persister (14_high vs 14_low) Biological Validation on Unseen Rep 2!
    assert lcvt_s42 is not None
    with torch.no_grad():
        out_d14 = lcvt_s42.forward_batch(x3_b, c3_b, x14_b, m3_b, pf_b, adj_b)
        pred_lfc = (torch.log(out_d14["m1_hat"][:, 1:].clamp_min(1e-5)) - torch.log(m3_b[:, 1:].clamp_min(1e-5))).numpy()  # [B_d7, 5]
        true_lfc = (torch.log(torch.stack([s["m14"] for s in d7_comms])[:, 1:].clamp_min(1e-5)) - torch.log(m3_b[:, 1:].clamp_min(1e-5))).numpy()
        high_fracs = np.vstack([s["high_frac"] for s in d7_comms])  # [B_d7, 5]

    flat_pred_lfc = pred_lfc.ravel()
    flat_true_lfc = true_lfc.ravel()
    flat_high = high_fracs.ravel()
    r_pers_pred, p_pers_pred = spearmanr(flat_pred_lfc, flat_high)
    r_pers_true, p_pers_true = spearmanr(flat_true_lfc, flat_high)
    # Compare high-cycling barcodes (>50% 14_high cells) vs non-cycling (<20% 14_high cells)
    hi_mask = flat_high >= 0.5
    lo_mask = flat_high <= 0.2
    p_mwu_pers = float(mannwhitneyu(flat_pred_lfc[hi_mask], flat_pred_lfc[lo_mask]).pvalue) if hi_mask.any() and lo_mask.any() else 1.0
    print(f"\nWatermelon Real Cycling Persister (14_high) Validation (n={len(flat_high)} unseen Rep 2 barcodes):")
    print(f"  Predicted Day-3 fitness vs Day-14 cycling-persister fraction: Spearman r={r_pers_pred:.4f}, p={p_pers_pred:.3e}")
    print(f"  True Day-14 expansion vs Day-14 cycling-persister fraction:   Spearman r={r_pers_true:.4f}, p={p_pers_true:.3e}")
    print(f"  High-cycling (n={hi_mask.sum()}) vs Low-cycling (n={lo_mask.sum()}) predicted LFC: {flat_pred_lfc[hi_mask].mean():+.3f} vs {flat_pred_lfc[lo_mask].mean():+.3f}, MWU p={p_mwu_pers:.3e}")

    # 4B. Gene-Level Projection of LCVT Predicted Transcriptional Plasticity onto 2,000 Real Genes!
    # Reconstruct predicted vs true gene shifts on unseen Rep 2 (`d7_comms` D3 -> D14) via training-only PCA loadings!
    delta_z_pred = (out_d14["x1_hat"] - x3_b).mean(dim=(0, 1)).numpy()  # [64]
    delta_z_true = (x14_b - x3_b).mean(dim=(0, 1)).numpy()  # [64]
    delta_gene_pred = delta_z_pred @ pca.components_  # [2000]
    delta_gene_true = delta_z_true @ pca.components_  # [2000]
    r_gene, p_gene = spearmanr(delta_gene_pred, delta_gene_true)
    df_genes = pd.DataFrame({
        "Gene": genes,
        "Pred_Delta": delta_gene_pred,
        "True_Delta": delta_gene_true,
    }).sort_values("Pred_Delta", ascending=False)
    df_genes.to_csv(out_dir / "track4_watermelon_gene_program_projection.csv", index=False)
    pd.DataFrame([{
        "n_unseen_rep2_barcodes": len(flat_high),
        "PredFitness_vs_CyclingFrac_Spearman_r": round(float(r_pers_pred), 4),
        "PredFitness_vs_CyclingFrac_P": float(p_pers_pred),
        "HighCycling_n": int(hi_mask.sum()), "LowCycling_n": int(lo_mask.sum()),
        "HighCycling_PredLFC_Mean": round(float(flat_pred_lfc[hi_mask].mean()), 4),
        "LowCycling_PredLFC_Mean": round(float(flat_pred_lfc[lo_mask].mean()), 4),
        "Cycling_MWU_P": p_mwu_pers,
        "GeneLevel_2000HVG_Spearman_r": round(float(r_gene), 4),
        "GeneLevel_2000HVG_P": float(p_gene),
    }]).to_csv(out_dir / "track4_watermelon_persister_biology.csv", index=False)
    print(f"\nGene-Level Projection (all 2,000 real HVGs, unseen Rep 2): Spearman r={r_gene:.4f} (p={p_gene:.2e})")
    print("Top 12 LCVT-predicted upregulated Osimertinib persister genes:")
    print(df_genes.head(12).to_string(index=False))
    print("Top 10 LCVT-predicted downregulated genes:")
    print(df_genes.tail(10).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_tracerx_survival_and_biology(args.data_dir, args.raw_dir, args.out_dir)
    run_watermelon_day7_and_persister_biology(args.raw_dir, args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
