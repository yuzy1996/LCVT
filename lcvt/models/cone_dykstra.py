"""Exact Dykstra Euclidean Orthogonal Projection & Truncal ctDNA Purity Anchor (v0.3.2)."""

import torch
from lcvt.models.encoders import transitive_reduction_dag


@torch.no_grad()
def max_pigeonhole_violation(ccf: torch.Tensor, phylo_adj: torch.Tensor) -> float:
    """Compute maximum sum-of-direct-children pigeonhole violation max_{b,v}(sum_{u in ch(v)} x_u - x_v)_+."""
    adj_dir = transitive_reduction_dag(phylo_adj.float())
    child_sums = torch.bmm(adj_dir, ccf.float().unsqueeze(-1)).squeeze(-1)
    has_ch = adj_dir.sum(dim=-1) > 0.5
    if not bool(has_ch.any()):
        return 0.0
    viol = torch.clamp((child_sums - ccf.float())[has_ch], min=0.0)
    return float(viol.max().item())


def _reverse_topological_parents(adj_np) -> list:
    """Return internal parent nodes in strict reverse topological order (deepest internal nodes first)."""
    k = adj_np.shape[0]
    depth = [0] * k
    # Longest path from root (BFS/relaxation on finite DAG)
    for _ in range(k):
        changed = False
        for p in range(k):
            for c in range(k):
                if adj_np[p, c] > 0.5 and depth[c] < depth[p] + 1:
                    depth[c] = depth[p] + 1
                    changed = True
        if not changed:
            break
    parents = [v for v in range(k) if adj_np[v].sum() > 0.5]
    parents.sort(key=lambda v: depth[v], reverse=True)
    return parents


@torch.no_grad()
def project_onto_somatic_cone_dykstra(
    ccf_raw: torch.Tensor,
    phylo_adj: torch.Tensor,
    n_iters: int = 1500,
    tol: float = 1e-9,
) -> torch.Tensor:
    """Exact Euclidean orthogonal projection onto the Somatic Lineage Feasibility Cone C(T):
      min_x ||x - ccf_raw||_2^2
      s.t. 0 <= x_k <= 1  and  x_v >= sum_{u: direct_adj[v,u] == 1} x_u.

    Runs in float64 using precomputed NumPy/CPU-free index tuples and strict reverse
    topological ordering with dual convergence termination (<1e-9 in float64).
    """
    bsz, k_clones = ccf_raw.shape
    adj_dir = transitive_reduction_dag(phylo_adj.float())
    out = torch.empty_like(ccf_raw)
    dev = ccf_raw.device

    for b in range(bsz):
        adj = adj_dir[b]
        if float(adj.abs().sum()) == 0.0:
            out[b] = torch.clamp(ccf_raw[b], 0.0, 1.0)
            continue

        adj_np = adj.detach().cpu().numpy()
        ordered_parents = _reverse_topological_parents(adj_np)
        x = ccf_raw[b].double().clone()

        # Precompute index tensors once outside iteration loop (5-10x faster for K=40..80)
        parent_specs = []
        for v in ordered_parents:
            ch_list = [int(u) for u in range(k_clones) if adj_np[v, u] > 0.5]
            idx_g = torch.tensor([v] + ch_list, dtype=torch.long, device=dev)
            inc_h = torch.zeros(len(ch_list) + 1, dtype=torch.float64, device=dev)
            inv_deg = 1.0 / float(len(ch_list) + 1)
            parent_specs.append((v, idx_g, inc_h, inv_deg))

        inc_box = torch.zeros_like(x)

        for it in range(n_iters):
            x_prev = x.clone()
            for v, idx_g, inc_h, inv_deg in parent_specs:
                y_sub = x[idx_g] + inc_h
                viol = y_sub[1:].sum() - y_sub[0]
                if viol > 0.0:
                    step = viol * inv_deg
                    proj_sub = y_sub.clone()
                    proj_sub[0] = proj_sub[0] + step
                    proj_sub[1:] = proj_sub[1:] - step
                    inc_h.copy_(y_sub - proj_sub)
                    x[idx_g] = proj_sub
                else:
                    inc_h.zero_()
                    x[idx_g] = y_sub

            y_box = x + inc_box
            x = torch.clamp(y_box, 0.0, 1.0)
            inc_box = y_box - x

            if (it & 3) == 3 or it < 12:
                step_diff = float(torch.max(torch.abs(x - x_prev)))
                if step_diff < tol:
                    max_v = 0.0
                    for v, idx_g, _, _ in parent_specs:
                        v_val = float(x[idx_g[1:]].sum() - x[idx_g[0]])
                        if v_val > max_v:
                            max_v = v_val
                    if max_v < tol:
                        break

        out[b] = x.to(ccf_raw.dtype)
    return out


@torch.no_grad()
def assimilate_ctdna_with_truncal_anchor(
    pred_ccf_t1: torch.Tensor,
    ctdna_vaf_or_ccf_t1: torch.Tensor,
    has_ctdna: torch.Tensor,
    phylo_adj: torch.Tensor,
    assimilation_gain: float = 0.45,
    anchor_truncal_purity: bool = True,
    dropout_aware: bool = False,
) -> torch.Tensor:
    """Closed-loop 1x liquid-biopsy assimilation with truncal purity anchor & exact Dykstra projection."""
    obs = ctdna_vaf_or_ccf_t1.clone().float()
    adj_dir = transitive_reduction_dag(phylo_adj.float())
    in_deg = adj_dir.sum(dim=1)  # [B, K]
    root_idx = torch.argmin(in_deg, dim=-1, keepdim=True)  # [B, 1]

    if anchor_truncal_purity:
        root_val = torch.gather(obs, 1, root_idx).clamp(min=1e-3)
        needs_norm = (root_val < 0.85) & (obs.max(dim=-1, keepdim=True).values > 1e-5)
        obs = torch.where(needs_norm, (obs / root_val).clamp(0.0, 1.0), obs)

    mask = has_ctdna.view(-1, 1).float()
    gain = torch.full_like(obs, float(assimilation_gain)) * mask
    if dropout_aware:
        # When an observed non-root VAF drops out completely (0.0 under finite LoD),
        # downweight observation trust to avoid erasing real low-frequency subclones.
        is_dropout = obs <= 1e-6
        gain = torch.where(is_dropout, gain * 0.15, gain)

    blended = (1.0 - gain) * pred_ccf_t1.float() + gain * obs
    return project_onto_somatic_cone_dykstra(blended, phylo_adj).to(pred_ccf_t1.dtype)
