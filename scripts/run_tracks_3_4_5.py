"""Run Tracks 3, 4, and 5 reusing the saved Track 1 LCVT v0.3.1 seed-42 checkpoint."""

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

CODE_ROOT = Path("/Users/yzy/.gemini/antigravity/scratch/LCVT_ISMB2027/02_code_benchmarks")
PROC_DIR = Path("/Users/yzy/.gemini/antigravity/scratch/LCVT_ISMB2027/01_drive_sync/processed")
RES_DIR = CODE_ROOT / "results"
CKPT_DIR = CODE_ROOT / "checkpoints"
sys.path.insert(0, str(CODE_ROOT))

from lcvt.counterfactual import CounterfactualDrugSimulator, RegimenArm
from lcvt.data.schema import MultiNicheDataset, collate_clonal_samples
from lcvt.losses import LCVTLoss
from lcvt.metrics import evaluate_batch_metrics, pigeonhole_violation_rate
from lcvt.models.cone_dykstra import (
    assimilate_ctdna_with_truncal_anchor,
    max_pigeonhole_violation,
    project_onto_somatic_cone_dykstra,
)
from lcvt.models.encoders import compute_reachability_mask
from lcvt.models.lcvt_model import LCVTConfig, LCVTModel
from lcvt.models.wfr_flow import recover_exclusive_clone_mass
from lcvt.trainer import ColabTrainer


def main() -> None:
    t_start = time.time()
    torch.set_num_threads(8)

    exp_train = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_expanded_pan_cancer_train.pt")
    exp_test = MultiNicheDataset.load_pt(PROC_DIR / "lcvt_expanded_pan_cancer_test.pt")

    s0 = exp_train[0]
    base_cfg = LCVTConfig(
        gene_dim=s0.cells_t0.shape[-1],
        latent_dim=64,
        tme_dim=s0.tme_context_t0.shape[-1],
        phylo_dim=s0.phylo_features.shape[-1],
        treat_dim=s0.treatment_vec.shape[-1],
    )

    ckpt = torch.load(CKPT_DIR / "v031_exp500_full_lcvt_s42_latest.pt", map_location="cpu", weights_only=False)
    full_open_model = LCVTModel(base_cfg)
    full_open_model.load_state_dict(ckpt["model_state"])
    full_open_model.eval()
    t_eval = ColabTrainer(full_open_model, LCVTLoss(), CKPT_DIR, "tmp_eval", device_override="cpu")
    full_open_preds, full_open_batch = t_eval.predict_dataset(exp_test, batch_size=32)

    # -----------------------------------------------------------------------
    # TRACK 3: v0.3.1 3-Fold LOCO Transfer + Real Niche-Kernel Swap
    # -----------------------------------------------------------------------
    print("=== TRACK 3: v0.3.1 3-FOLD CROSS-CANCER LOCO & REAL NICHE-KERNEL SWAP ===", flush=True)
    loco_rows = []
    for held_out in ["lymph", "marrow", "solid"]:
        src_niches = [n for n in ["lymph", "marrow", "solid"] if n != held_out]
        src_tr = MultiNicheDataset(exp_train.samples, allowed_niches=src_niches)
        tgt_fs = MultiNicheDataset([s for s in exp_train.samples if s.niche_type == held_out][:12])
        tgt_te = MultiNicheDataset(exp_test.samples, allowed_niches=[held_out])

        torch.manual_seed(42)
        m_scr = LCVTModel(base_cfg)
        t_scr = ColabTrainer(m_scr, LCVTLoss(), CKPT_DIR, f"v031_loco_scr_{held_out}", device_override="cpu")
        t_scr.fit(tgt_fs, epochs=25, batch_size=6, resume=False, seed=42)
        r_scr = t_scr.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "Scratch_k12", "n_test": len(tgt_te), **r_scr})

        torch.manual_seed(42)
        m_loco = LCVTModel(base_cfg)
        t_pre = ColabTrainer(m_loco, LCVTLoss(), CKPT_DIR, f"v031_loco_pre_{held_out}", device_override="cpu")
        t_pre.fit(src_tr, epochs=30, batch_size=24, resume=False, seed=42)
        r_zs = t_pre.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "LCVT_v031_ZeroShot", "n_test": len(tgt_te), **r_zs})

        m_loco.freeze_backbone_for_fewshot()
        t_fs = ColabTrainer(m_loco, LCVTLoss(), CKPT_DIR, f"v031_loco_fs_{held_out}", lr=1e-3, device_override="cpu")
        t_fs.fit(tgt_fs, epochs=15, batch_size=6, resume=False, seed=42)
        r_fs = t_fs.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "LCVT_v031_FewShot_k12", "n_test": len(tgt_te), **r_fs})

        m_loco.cfg.use_ctdna_assimilation = True
        r_fs_cl = t_fs.evaluate(tgt_te)
        loco_rows.append({"Track": "v031_LOCO", "HeldOut_Niche": held_out, "Setting": "LCVT_v031_FewShot_ClosedLoop", "n_test": len(tgt_te), **r_fs_cl})
        m_loco.cfg.use_ctdna_assimilation = False

    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(RES_DIR / "track3_v031_loco_transfer.csv", index=False)
    print(df_loco[["HeldOut_Niche", "Setting", "CCF_MAE", "Dominant_Hit@1", "Dominant_Hit@2", "DEG_Spearman"]].to_string(index=False), flush=True)

    # Real Trained Niche-Kernel Swap Matrix
    swap_rows = []
    for niche_lbl in ["solid", "marrow", "lymph"]:
        sub_ds = MultiNicheDataset(exp_test.samples, allowed_niches=[niche_lbl])
        for mode_lbl, ab_mode in [
            ("Native_Matched", "none"),
            ("Force_K_solid", "force_solid"),
            ("Force_K_marrow", "force_marrow"),
            ("Force_K_lymph", "force_lymph"),
            ("Homogeneous_MLP", "homogeneous"),
        ]:
            full_open_model.cfg.niche_ablation_mode = ab_mode
            res_sw = t_eval.evaluate(sub_ds)
            swap_rows.append({"Test_Niche": niche_lbl, "Kernel_Applied": mode_lbl, "n_test": len(sub_ds), **res_sw})
    full_open_model.cfg.niche_ablation_mode = "none"
    df_swap = pd.DataFrame(swap_rows)
    df_swap.to_csv(RES_DIR / "track3_real_niche_kernel_swap.csv", index=False)
    print("\n--- REAL NICHE KERNEL SWAP ---", flush=True)
    print(df_swap[["Test_Niche", "Kernel_Applied", "CCF_MAE", "Dominant_Hit@1", "DEG_Spearman"]].to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # TRACK 4: Clinical ctDNA Depth x VAF LoD Stress Surface & Dykstra Scaling
    # -----------------------------------------------------------------------
    print("\n=== TRACK 4: REALISTIC ctDNA DEPTH x LoD STRESS SURFACE & DYKSTRA SCALING ===", flush=True)
    rng_ct = np.random.default_rng(2027)
    pred_open_t = full_open_preds["pred_ccf_t1"].float()
    true_ccf_t1 = full_open_batch["ccf_t1"].float()
    true_adj_t = full_open_batch["phylo_adj"].float()
    has_ct_t = torch.ones(len(exp_test), dtype=torch.float32)

    ct_rows = []
    for tf in [0.05]:
        for depth in [500, 2000, 10000]:
            for lod_pct in [0.05, 0.10, 0.25, 0.50, 1.00]:
                true_vaf = np.clip(0.5 * tf * true_ccf_t1.numpy(), 1e-6, 0.49)
                obs_vaf = rng_ct.binomial(n=depth, p=true_vaf) / float(depth)
                obs_vaf[obs_vaf < (lod_pct / 100.0)] = 0.0
                obs_t = torch.tensor(obs_vaf, dtype=torch.float32)

                root_v = obs_t[:, 0:1].clamp(min=1e-4)
                raw_norm = (obs_t / root_v).clamp(0.0, 1.0)
                gain_eff = 0.55 * (depth / (depth + 500.0))
                naive_blend = (1.0 - gain_eff) * pred_open_t + gain_eff * raw_norm
                dykstra_proj = assimilate_ctdna_with_truncal_anchor(
                    pred_open_t, obs_t, has_ct_t, true_adj_t, assimilation_gain=gain_eff, anchor_truncal_purity=True
                )

                for m_lbl, ccf_est in [
                    ("Raw_ctDNA_Only", raw_norm),
                    ("Naive_Blend_NoCone", naive_blend),
                    ("LCVT_Dykstra_ClosedLoop", dykstra_proj),
                ]:
                    ev = evaluate_batch_metrics(
                        {"pred_ccf_eval": ccf_est, "pred_cells_t1": full_open_preds["pred_cells_t1"], "risk_score": full_open_preds["risk_score"]},
                        full_open_batch,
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
    print(df_ct[df_ct["VAF_LoD_pct"].isin([0.10, 0.50, 1.00])][["Depth_x", "VAF_LoD_pct", "Method", "CCF_MAE", "Dominant_Hit@1", "Pigeonhole_Violation_Rate"]].to_string(index=False), flush=True)

    # Dykstra Scaling & Optimality Benchmark (K=5..80)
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

        t1 = time.perf_counter()
        excl_h = recover_exclusive_clone_mass(raw_x, adjs)
        proj_h = torch.bmm(compute_reachability_mask(adjs), excl_h.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
        dt_h_ms = (time.perf_counter() - t1) * 1000.0 / n_tr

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
    print("\n--- DYKSTRA SCALING AUDIT ---", flush=True)
    print(df_dyk.to_string(index=False), flush=True)

    # -----------------------------------------------------------------------
    # TRACK 5: Transparent Counterfactual Drug-Switching Sensitivity Audit
    # -----------------------------------------------------------------------
    print("\n=== TRACK 5: COUNTERFACTUAL DRUG-SWITCHING SENSITIVITY AUDIT ===", flush=True)
    sim = CounterfactualDrugSimulator(full_open_model, device=torch.device("cpu"))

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
    print(df_cf[df_cf["Prior_Scale"].isin([0.0, 1.0])][["Domain", "Subgroup", "Arm", "Prior_Scale", "Relative_Tumor_Burden", "Predicted_Relapse_Risk"]].to_string(index=False), flush=True)

    elapsed = time.time() - t_start
    manifest = {
        "version": "LCVT v0.3.1",
        "tracks345_elapsed_s": round(elapsed, 2),
        "files": sorted([p.name for p in RES_DIR.glob("*.csv")]),
    }
    (RES_DIR / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nTRACKS 3-5 COMPLETED IN {elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
