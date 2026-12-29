"""Four-dimensional evaluation metric suite for LCVT v0.3.1 (summary + per-unit arrays for exact tests)."""

from typing import Dict

import numpy as np
import torch

from lcvt.models.cone_dykstra import max_pigeonhole_violation
from lcvt.models.encoders import transitive_reduction_dag


def spearmanr_fast(a: np.ndarray, b: np.ndarray) -> float:
    oa, ob = np.argsort(a), np.argsort(b)
    ra, rb = np.empty_like(oa, dtype=float), np.empty_like(ob, dtype=float)
    ra[oa] = np.arange(len(a))
    rb[ob] = np.arange(len(b))
    c = np.corrcoef(ra, rb)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


def sliced_wasserstein_2_per_sample(
    x: torch.Tensor, y: torch.Tensor, n_projections: int = 64
) -> np.ndarray:
    """Per-sample Sliced 2-Wasserstein distance between point clouds `[B, N, D]`."""
    _, _, dim = x.shape
    gen = torch.Generator(device=x.device).manual_seed(1234)
    dirs = torch.randn((dim, n_projections), generator=gen, device=x.device, dtype=x.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)

    proj_x, _ = torch.sort(torch.matmul(x, dirs), dim=1)
    proj_y, _ = torch.sort(torch.matmul(y, dirs), dim=1)
    w2 = torch.sqrt(torch.mean((proj_x - proj_y).pow(2), dim=(1, 2)).clamp(min=1e-12))
    return w2.detach().cpu().numpy()


def sliced_wasserstein_2(x: torch.Tensor, y: torch.Tensor, n_projections: int = 64) -> float:
    return float(sliced_wasserstein_2_per_sample(x, y, n_projections=n_projections).mean())


def jensen_shannon_divergence_per_sample(p: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    p_n = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    q_n = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    m = 0.5 * (p_n + q_n).clamp(min=1e-8)
    kl_pm = torch.sum(p_n * (torch.log(p_n.clamp(min=1e-8)) - torch.log(m)), dim=-1)
    kl_qm = torch.sum(q_n * (torch.log(q_n.clamp(min=1e-8)) - torch.log(m)), dim=-1)
    return (0.5 * (kl_pm + kl_qm)).detach().cpu().numpy()


def jensen_shannon_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    return float(jensen_shannon_divergence_per_sample(p, q).mean())


def lineage_violation_rate(ccf_pred: torch.Tensor, phylo_adj: torch.Tensor, tol: float = 0.02) -> float:
    """Fraction of directed phylogenetic edges `(parent -> child)` where `CCF_child > CCF_parent + tol`."""
    edges = phylo_adj > 0.5
    total_edges = float(edges.sum().item())
    if total_edges == 0:
        return 0.0
    diff = ccf_pred.unsqueeze(1) - ccf_pred.unsqueeze(2)
    violated = (diff > tol) & edges
    return float(violated.sum().item()) / total_edges


def pigeonhole_violation_rate(ccf_pred: torch.Tensor, phylo_adj: torch.Tensor, tol: float = 0.02) -> float:
    """Fraction of internal nodes v where sum_{u in direct_children(v)} CCF_u > CCF_v + tol."""
    adj_dir = transitive_reduction_dag(phylo_adj.float())
    has_ch = adj_dir.sum(dim=-1) > 0.5
    total_internal = float(has_ch.sum().item())
    if total_internal == 0:
        return 0.0
    child_sums = torch.bmm(adj_dir, ccf_pred.float().unsqueeze(-1)).squeeze(-1)
    violated = ((child_sums - ccf_pred.float()) > tol) & has_ch
    return float(violated.sum().item()) / total_internal


def spatial_morans_i_error(
    pred_cells: torch.Tensor,
    true_cells: torch.Tensor,
    coords: torch.Tensor,
    sigma: float = 1.5,
) -> float:
    dist_sq = torch.cdist(coords, coords, p=2.0).pow(2)
    w = torch.exp(-dist_sq / (2.0 * sigma * sigma))
    eye = torch.eye(w.shape[1], device=w.device, dtype=w.dtype).unsqueeze(0)
    w = w * (1.0 - eye)
    w_sum = w.sum(dim=(1, 2)).clamp(min=1e-6)

    def _moran(vals: torch.Tensor) -> torch.Tensor:
        centered = vals - vals.mean(dim=1, keepdim=True)
        num = vals.shape[1] * torch.sum(w * centered.unsqueeze(2) * centered.unsqueeze(1), dim=(1, 2))
        den = w_sum * torch.sum(centered.pow(2), dim=1).clamp(min=1e-6)
        return num / den

    m_pred = _moran(pred_cells.mean(dim=-1))
    m_true = _moran(true_cells.mean(dim=-1))
    return float(torch.abs(m_pred - m_true).mean().item())


def harrell_c_index(risk_scores: np.ndarray, event_times: np.ndarray, events: np.ndarray) -> float:
    concordant = 0.0
    permissible = 0.0
    n = len(event_times)
    for i in range(n):
        if events[i] == 0:
            continue
        for j in range(n):
            if event_times[i] < event_times[j]:
                permissible += 1.0
                if risk_scores[i] > risk_scores[j]:
                    concordant += 1.0
                elif np.isclose(risk_scores[i], risk_scores[j]):
                    concordant += 0.5
    return float(concordant / permissible) if permissible > 0 else 0.5


@torch.no_grad()
def evaluate_per_sample_metrics(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
) -> Dict[str, np.ndarray]:
    """Return per-evaluation-unit metric vectors for exact paired Wilcoxon / McNemar tests."""
    pred_ccf = outputs["pred_ccf_eval"].float()
    true_ccf = batch["ccf_t1"].float()
    ccf_t0 = batch["ccf_t0"].float()
    adj = batch["phylo_adj"].float()

    ccf_mae_vec = torch.abs(pred_ccf - true_ccf).mean(dim=-1).cpu().numpy()
    ccf_jsd_vec = jensen_shannon_divergence_per_sample(pred_ccf, true_ccf)

    start_idx = 1 if true_ccf.shape[1] > 1 else 0
    true_gain = (true_ccf - ccf_t0)[:, start_idx:]
    pred_gain = (pred_ccf - ccf_t0)[:, start_idx:]
    true_top1 = torch.argmax(true_gain, dim=-1)
    pred_top1 = torch.argmax(pred_gain, dim=-1)
    hit1_vec = (true_top1 == pred_top1).float().cpu().numpy()

    k_top = min(2, pred_gain.shape[1])
    pred_topk = torch.topk(pred_gain, k=k_top, dim=-1).indices
    hit2_vec = (pred_topk == true_top1.unsqueeze(-1)).any(dim=-1).float().cpu().numpy()

    sw2_vec = sliced_wasserstein_2_per_sample(outputs["pred_cells_t1"].float(), batch["cells_t1"].float())
    true_deg = (batch["cells_t1"].float().mean(dim=1) - batch["cells_t0"].float().mean(dim=1)).cpu().numpy()
    pred_deg = (outputs["pred_cells_t1"].float().mean(dim=1) - batch["cells_t0"].float().mean(dim=1)).cpu().numpy()
    deg_vec = np.zeros(true_deg.shape[0], dtype=float)
    for i in range(true_deg.shape[0]):
        if np.std(true_deg[i]) > 1e-7 and np.std(pred_deg[i]) > 1e-7:
            deg_vec[i] = spearmanr_fast(true_deg[i], pred_deg[i])

    # Per-sample edge LVR and pigeonhole max violation
    bsz = pred_ccf.shape[0]
    lvr_vec = np.zeros(bsz, dtype=float)
    pig_vec = np.zeros(bsz, dtype=float)
    for i in range(bsz):
        lvr_vec[i] = lineage_violation_rate(pred_ccf[i : i + 1], adj[i : i + 1])
        pig_vec[i] = max_pigeonhole_violation(pred_ccf[i : i + 1], adj[i : i + 1])

    return {
        "ccf_mae": ccf_mae_vec,
        "ccf_jsd": ccf_jsd_vec,
        "hit1": hit1_vec,
        "hit2": hit2_vec,
        "sw2": sw2_vec,
        "deg_spearman": deg_vec,
        "lvr": lvr_vec,
        "pigeonhole_max_viol": pig_vec,
    }


@torch.no_grad()
def evaluate_batch_metrics(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """Compute all 4 metric pillars + pigeonhole cone violation across a test split."""
    per_s = evaluate_per_sample_metrics(outputs, batch)
    pred_ccf = outputs["pred_ccf_eval"].float()
    adj = batch["phylo_adj"].float()

    lvr = lineage_violation_rate(pred_ccf, adj)
    pig_rate = pigeonhole_violation_rate(pred_ccf, adj)
    pig_max = max_pigeonhole_violation(pred_ccf, adj)
    moran_err = spatial_morans_i_error(
        outputs["pred_cells_t1"].float(), batch["cells_t1"].float(), batch["coords_t0"].float()
    )
    c_idx = harrell_c_index(
        outputs["risk_score"].float().cpu().numpy(),
        batch["event_time"].float().cpu().numpy(),
        batch["event_observed"].float().cpu().numpy(),
    )

    return {
        "CCF_MAE": round(float(per_s["ccf_mae"].mean()), 4),
        "CCF_JSD": round(float(per_s["ccf_jsd"].mean()), 4),
        "Dominant_Hit@1": round(float(per_s["hit1"].mean()), 4),
        "Dominant_Hit@2": round(float(per_s["hit2"].mean()), 4),
        "Sliced_W2": round(float(per_s["sw2"].mean()), 4),
        "DEG_Spearman": round(float(per_s["deg_spearman"].mean()), 4),
        "Lineage_Violation_Rate": round(lvr, 4),
        "Pigeonhole_Violation_Rate": round(pig_rate, 4),
        "Pigeonhole_Max_Violation": round(pig_max, 6),
        "Morans_I_Error": round(moran_err, 4),
        "Clinical_C_Index": round(c_idx, 4),
    }
