"""Forensic provenance & integrity inspection of all 6 frozen LCVT .pt datasets."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/Users/yzy/.gemini/antigravity/scratch/LCVT_ISMB2027/02_code_benchmarks")
from lcvt.data.schema import MultiNicheDataset

PROC = Path("/Users/yzy/.gemini/antigravity/scratch/LCVT_ISMB2027/01_drive_sync/processed")

pairs = [
    ("Expanded_6Cohort_PanCancer", "lcvt_expanded_pan_cancer_train.pt", "lcvt_expanded_pan_cancer_test.pt"),
    ("TRACERx_Topology", "lcvt_tracerx_topo_train.pt", "lcvt_tracerx_topo_test.pt"),
    ("GSE117156_MRD_Bottleneck", "lcvt_gse117156_mrd_train.pt", "lcvt_gse117156_mrd_test.pt"),
]

for label, tr_name, te_name in pairs:
    print("=" * 80)
    print(f"DATASET: {label}")
    tr = MultiNicheDataset.load_pt(PROC / tr_name)
    te = MultiNicheDataset.load_pt(PROC / te_name)
    tr_ids = {s.sample_id for s in tr.samples}
    te_ids = {s.sample_id for s in te.samples}
    overlap = tr_ids & te_ids
    print(f"  n_train={len(tr)}, n_test={len(te)}, sample_id_overlap={len(overlap)}")
    print(f"  Train cancers: {dict(Counter(s.cancer_label for s in tr.samples))}")
    print(f"  Test  cancers: {dict(Counter(s.cancer_label for s in te.samples))}")
    print(f"  Test  niches:  {dict(Counter(s.niche_type for s in te.samples))}")
    print(f"  Sample IDs (first 5 test): {[s.sample_id for s in te.samples[:5]]}")

    s0 = te.samples[0]
    print(
        f"  Shapes: cells_t0={tuple(s0.cells_t0.shape)}, ccf_t0={tuple(s0.ccf_t0.shape)}, "
        f"phylo_adj={tuple(s0.phylo_adj.shape)}, phylo_feat={tuple(s0.phylo_features.shape)}, "
        f"tme={tuple(s0.tme_context_t0.shape)}, treat={tuple(s0.treatment_vec.shape)}"
    )

    # Check ctDNA observation noise vs true ccf_t1 & baseline ccf_t0
    ct_diffs_t1 = [float((s.ctdna_obs_t1.float() - s.ccf_t1.float()).abs().mean()) for s in te.samples]
    ct_diffs_t0 = [float((s.ctdna_obs_t1.float() - s.ccf_t0.float()).abs().mean()) for s in te.samples]
    ccf_shifts = [float((s.ccf_t1.float() - s.ccf_t0.float()).abs().mean()) for s in te.samples]
    has_ct = sum(int(s.has_ctdna) for s in te.samples)
    ev_obs = sum(int(s.event_observed) for s in te.samples)
    edge_counts = [int((s.phylo_adj > 0.5).sum().item()) for s in te.samples]
    uniq_trees = len({tuple(s.phylo_adj.flatten().tolist()) for s in te.samples})
    print(f"  has_ctdna={has_ct}/{len(te)} | event_observed={ev_obs}/{len(te)} | uniq_trees={uniq_trees} | edges={set(edge_counts)}")
    print(
        f"  |ccf_t1 - ccf_t0| MAE={np.mean(ccf_shifts):.4f} | "
        f"|ctdna_obs - ccf_t1| MAE={np.mean(ct_diffs_t1):.4f} (std={np.std(ct_diffs_t1):.4f}, min={np.min(ct_diffs_t1):.4f}, max={np.max(ct_diffs_t1):.4f}) | "
        f"|ctdna_obs - ccf_t0| MAE={np.mean(ct_diffs_t0):.4f}"
    )

    # Check per-cohort sample_id prefixes & unique cells/patients
    by_cohort = {}
    for split_name, ds in [("train", tr), ("test", te)]:
        for s in ds.samples:
            by_cohort.setdefault(s.cancer_label, {"train": [], "test": []})[split_name].append(s.sample_id)
    for c_lbl, d in sorted(by_cohort.items()):
        print(f"    Cohort {c_lbl}: tr={len(d['train'])} (ex: {d['train'][:2]}), te={len(d['test'])} (ex: {d['test'][:2]})")
