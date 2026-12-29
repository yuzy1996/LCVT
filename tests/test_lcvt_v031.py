"""Comprehensive unit & mathematical verification suite for LCVT v0.3.1."""

import numpy as np
import torch

from lcvt.ablation import build_ablation_config
from lcvt.baselines import (
    BalancedSinkhornOTCFM,
    LinearReplicatorODE,
    PanCancerMeanShiftMLP,
    UnconstrainedWFRCFM,
)
from lcvt.counterfactual import CounterfactualDrugSimulator, RegimenArm
from lcvt.data.schema import ClonalCohortSample, collate_clonal_samples
from lcvt.losses import LCVTLoss
from lcvt.metrics import evaluate_batch_metrics
from lcvt.models.cone_dykstra import (
    assimilate_ctdna_with_truncal_anchor,
    max_pigeonhole_violation,
    project_onto_somatic_cone_dykstra,
)
from lcvt.models.encoders import compute_reachability_mask, transitive_reduction_dag
from lcvt.models.lcvt_model import LCVTConfig, LCVTModel
from lcvt.models.wfr_flow import recover_exclusive_clone_mass


def _make_sample(n_cells: int, niche: str, seed: int = 0) -> ClonalCohortSample:
    g = torch.Generator().manual_seed(seed)
    return ClonalCohortSample(
        cells_t0=torch.randn((n_cells, 64), generator=g),
        clone_ids_t0=torch.randint(0, 5, (n_cells,), generator=g),
        coords_t0=torch.randn((n_cells, 2), generator=g),
        tme_context_t0=torch.randn((n_cells, 16), generator=g),
        cells_t1=torch.randn((n_cells, 64), generator=g),
        ccf_t0=torch.tensor([1.0, 0.50, 0.30, 0.15, 0.05]),
        ccf_t1=torch.tensor([1.0, 0.60, 0.25, 0.20, 0.10]),
        phylo_adj=torch.tensor(
            [
                [0.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        phylo_features=torch.randn((5, 12), generator=g),
        treatment_vec=torch.rand((8,), generator=g),
        delta_t=0.8,
        ctdna_obs_t1=torch.tensor([1.0, 0.58, 0.24, 0.19, 0.11]),
        has_ctdna=True,
        event_time=14.0,
        event_observed=1,
        niche_type=niche,
        cancer_label="TEST",
        sample_id=f"s_{niche}_{n_cells}",
    )


def test_dykstra_200_trees_exact_feasibility() -> None:
    torch.manual_seed(2026)
    n_trees, k = 200, 10
    adjs = torch.zeros((n_trees, k, k))
    for b in range(n_trees):
        for child in range(1, k):
            par = int(torch.randint(0, child, (1,)).item())
            adjs[b, par, child] = 1.0
    raw_noisy = torch.rand((n_trees, k)) * 1.4 - 0.2
    proj = project_onto_somatic_cone_dykstra(raw_noisy, adjs, n_iters=200, tol=1e-9)
    viol = max_pigeonhole_violation(proj, adjs)
    assert viol < 1e-6, f"Pigeonhole cone violation {viol} >= 1e-6"
    assert float(proj.min()) >= -1e-7 and float(proj.max()) <= 1.0 + 1e-7


def test_transitive_shortcut_dag_immunity() -> None:
    adj_shortcut = torch.tensor([[[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]])
    adj_red = transitive_reduction_dag(adj_shortcut)
    assert float(adj_red[0, 0, 2]) == 0.0 and float(adj_red[0, 0, 1]) == 1.0
    true_m = torch.tensor([[0.25, 0.35, 0.40]])
    reach = compute_reachability_mask(adj_shortcut)
    ccf = torch.bmm(reach, true_m.unsqueeze(-1)).squeeze(-1)
    rec_m = recover_exclusive_clone_mass(ccf, adj_shortcut)
    assert torch.allclose(rec_m, true_m, atol=1e-4)


def test_truncal_vaf_purity_anchoring() -> None:
    adj = torch.tensor([[[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    pred = torch.tensor([[1.0, 0.40, 0.30]])
    # Plasma VAFs with 10% tumor fraction (root VAF = 0.05)
    raw_vaf = torch.tensor([[0.05, 0.035, 0.025]])
    has_ct = torch.tensor([1.0])
    out = assimilate_ctdna_with_truncal_anchor(pred, raw_vaf, has_ct, adj, assimilation_gain=0.5)
    assert max_pigeonhole_violation(out, adj) < 1e-6
    assert float(out[0, 0]) >= float(out[0, 1] + out[0, 2]) - 1e-6


def test_variable_cell_batching_and_all_ablations() -> None:
    batch = collate_clonal_samples(
        [_make_sample(112, "solid", 1), _make_sample(96, "marrow", 2), _make_sample(64, "lymph", 3)],
        pad_to_max=True,
    )
    assert batch["cells_t0"].shape == (3, 112, 64)
    assert batch["cell_mask"].shape == (3, 112)

    base_cfg = LCVTConfig()
    loss_fn = LCVTLoss()
    for variant in [
        "full_lcvt",
        "full_lcvt_assimilated",
        "A1_no_phylo",
        "A2_balanced_ot",
        "A3_homogeneous_niche",
        "A3_swap_solid_to_marrow",
        "A4_selection_only",
        "A4_plasticity_only",
    ]:
        cfg_v, en_phy = build_ablation_config(base_cfg, variant)
        model = LCVTModel(cfg_v)
        out = model(batch)
        losses = loss_fn(out, batch, enable_phylo_loss=en_phy)
        losses["loss_total"].backward()
        model.eval()
        with torch.no_grad():
            eval_out = model(batch)
            m = evaluate_batch_metrics(eval_out, batch)
            if variant != "A1_no_phylo":
                assert m["Pigeonhole_Max_Violation"] < 1e-5, f"{variant} violated cone: {m}"


def test_external_baselines_and_counterfactuals() -> None:
    batch = collate_clonal_samples(
        [_make_sample(64, "solid", 10), _make_sample(64, "marrow", 11), _make_sample(64, "lymph", 12)]
    )
    for model in [
        PanCancerMeanShiftMLP(),
        BalancedSinkhornOTCFM(),
        UnconstrainedWFRCFM(),
        LinearReplicatorODE(),
    ]:
        out = model(batch)
        loss = out["pred_ccf_t1"].sum() + out["pred_cells_t1"].sum() + out["risk_score"].sum()
        if loss.requires_grad:
            loss.backward()
        m = evaluate_batch_metrics(out, batch)
        assert np.isfinite(m["CCF_MAE"])

    lcvt_m = LCVTModel(LCVTConfig())
    sim = CounterfactualDrugSimulator(lcvt_m, torch.device("cpu"))
    arm = RegimenArm("Test_Arm", [0.5] * 8, {0: -1.0}, baseline_cytotoxic_offset=-1.2)
    r_hyb = sim.simulate_arm(batch, arm, mechanism_prior_scale=1.0)
    r_neu = sim.simulate_arm(batch, arm, mechanism_prior_scale=0.0)
    assert r_hyb["Relative_Tumor_Burden"] > 0 and r_neu["Relative_Tumor_Burden"] > 0


def test_trainer_mixed_cell_multibatch_evaluation(tmp_path) -> None:
    from lcvt.data.schema import MultiNicheDataset
    from lcvt.trainer import ColabTrainer

    ds = MultiNicheDataset(
        [_make_sample(112, "marrow", i) for i in range(4)]
        + [_make_sample(96, "marrow", i + 10) for i in range(4)]
    )
    trainer = ColabTrainer(LCVTModel(LCVTConfig()), LCVTLoss(), tmp_path, "test_mixed", device_override="cpu")
    metrics = trainer.evaluate(ds, batch_size=3)
    assert np.isfinite(metrics["CCF_MAE"]) and metrics["Pigeonhole_Max_Violation"] < 1e-5
