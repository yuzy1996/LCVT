"""Strict real-data preprocessing utilities for LCVT.

This module intentionally refuses to fabricate clone assignments, phylogenetic edges,
random phylogenetic features, or placeholder survival endpoints. If required ground-truth
fields are absent from an input AnnData pair, a `ValueError` is raised immediately.

For full end-to-end reproduction of the TRACERx-421 (Zenodo 7683605) and Watermelon
(GSE150949) benchmarks reported in the ISMB/ECCB 2027 manuscript, run:
    python scripts/build_real_benchmarks.py --raw-dir <RAW_DIR> --out-dir <OUT_DIR>
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from lcvt.data.schema import ClonalCohortSample, MultiNicheDataset
from lcvt.models.encoders import compute_reachability_mask


def edges_to_adjacency(k_clones: int, edges: List[Tuple[int, int]]) -> torch.Tensor:
    """Convert observed `(parent_idx, child_idx)` edges (e.g., CONIPHER / Numbat / MEDICC2) into `[K, K]`."""
    if k_clones < 2:
        raise ValueError(f"A rooted somatic phylogeny requires k_clones >= 2, got {k_clones}.")
    if not edges:
        raise ValueError("Explicit observed phylogenetic edges are required; synthetic fallback trees are disallowed.")
    adj = torch.zeros((k_clones, k_clones), dtype=torch.float32)
    for p, c in edges:
        if not (0 <= p < k_clones and 0 <= c < k_clones) or p == c:
            raise ValueError(f"Invalid phylogenetic edge ({p}, {c}) for k_clones={k_clones}.")
        adj[p, c] = 1.0
    return adj


def compute_deterministic_tree_features(
    adj: torch.Tensor,
    ccf0: np.ndarray,
    mass0: np.ndarray,
) -> torch.Tensor:
    """Compute deterministic 12-D topological and abundance descriptors strictly from observed tree and CCFs."""
    k_clones = adj.shape[0]
    adj_np = adj.numpy()
    reach = compute_reachability_mask(adj.unsqueeze(0)).squeeze(0).numpy()
    feats = np.zeros((k_clones, 12), dtype=np.float32)
    for k in range(k_clones):
        in_deg = float(adj_np[:, k].sum())
        out_deg = float(adj_np[k, :].sum())
        n_anc = float(reach[:, k].sum() - 1.0)
        n_desc = float(reach[k, :].sum() - 1.0)
        is_root = 1.0 if in_deg == 0.0 else 0.0
        is_leaf = 1.0 if out_deg == 0.0 else 0.0
        feats[k, 0] = float(ccf0[k])
        feats[k, 1] = float(mass0[k])
        feats[k, 2] = is_root
        feats[k, 3] = is_leaf
        feats[k, 4] = n_anc / max(1.0, float(k_clones - 1))
        feats[k, 5] = n_desc / max(1.0, float(k_clones - 1))
        feats[k, 6] = out_deg / max(1.0, float(k_clones - 1))
        feats[k, 7] = np.log1p(n_desc)
    return torch.from_numpy(feats)


def convert_anndata_pair_to_sample(
    adata_t0: object,
    adata_t1: object,
    niche_type: str,
    cancer_label: str,
    sample_id: str,
    phylo_edges: List[Tuple[int, int]],
    k_clones: int,
    clone_col: str = "clone_id",
    coord_obsm_key: str = "spatial",
    embed_obsm_key: Optional[str] = None,
    n_cells_subsample: int = 256,
    max_genes: int = 64,
    treatment_vec: Optional[List[float]] = None,
    delta_t: float = 1.0,
    ctdna_obs_t1: Optional[np.ndarray] = None,
    event_time: Optional[float] = None,
    event_observed: Optional[int] = None,
    seed: int = 42,
) -> ClonalCohortSample:
    """Convert a strictly labeled paired AnnData cohort (`t0`, `t1`) into a `ClonalCohortSample`.

    Raises `ValueError` if `clone_col` is missing in `adata_t0.obs` or `adata_t1.obs`, or if
    `phylo_edges` is empty. Never fabricates random clone IDs, random phylogenetic features,
    or placeholder survival outcomes.
    """
    obs0 = adata_t0.obs  # type: ignore[attr-defined]
    obs1 = adata_t1.obs  # type: ignore[attr-defined]
    if clone_col not in obs0.columns or clone_col not in obs1.columns:
        raise ValueError(
            f"Missing observed clone column '{clone_col}' in AnnData.obs; "
            "random clone assignment is disabled."
        )

    adj = edges_to_adjacency(k_clones, phylo_edges)
    rng = np.random.default_rng(seed)

    def _extract_matrix(ad: object) -> np.ndarray:
        if embed_obsm_key and embed_obsm_key in ad.obsm:  # type: ignore[attr-defined]
            mat = np.asarray(ad.obsm[embed_obsm_key], dtype=np.float32)  # type: ignore[attr-defined]
        else:
            x = ad.X  # type: ignore[attr-defined]
            if hasattr(x, "toarray"):
                x = x.toarray()
            mat = np.asarray(x, dtype=np.float32)
        if mat.shape[1] > max_genes:
            mat = mat[:, :max_genes]
        elif mat.shape[1] < max_genes:
            pad = np.zeros((mat.shape[0], max_genes - mat.shape[1]), dtype=np.float32)
            mat = np.concatenate([mat, pad], axis=1)
        return mat

    x0_full = _extract_matrix(adata_t0)
    x1_full = _extract_matrix(adata_t1)

    idx0 = rng.choice(x0_full.shape[0], size=n_cells_subsample, replace=(x0_full.shape[0] < n_cells_subsample))
    idx1 = rng.choice(x1_full.shape[0], size=n_cells_subsample, replace=(x1_full.shape[0] < n_cells_subsample))

    c0_all = np.asarray(obs0[clone_col].to_numpy(), dtype=np.int64)
    c1_all = np.asarray(obs1[clone_col].to_numpy(), dtype=np.int64)
    if c0_all.min() < 0 or c0_all.max() >= k_clones or c1_all.min() < 0 or c1_all.max() >= k_clones:
        raise ValueError(f"Observed clone indices must lie in [0, {k_clones - 1}].")

    obsm0 = adata_t0.obsm  # type: ignore[attr-defined]
    if coord_obsm_key in obsm0:
        coords0 = np.asarray(obsm0[coord_obsm_key], dtype=np.float32)[idx0, :2]
    elif "X_umap" in obsm0:
        coords0 = np.asarray(obsm0["X_umap"], dtype=np.float32)[idx0, :2]
    else:
        coords0 = np.zeros((n_cells_subsample, 2), dtype=np.float32)

    mass0 = np.bincount(c0_all, minlength=k_clones).astype(np.float32)
    mass0 = mass0 / max(1.0, float(mass0.sum()))
    mass1 = np.bincount(c1_all, minlength=k_clones).astype(np.float32)
    mass1 = mass1 / max(1.0, float(mass1.sum()))

    reach = compute_reachability_mask(adj.unsqueeze(0)).squeeze(0).numpy()
    ccf0 = np.clip(reach @ mass0, 0.0, 1.0)
    ccf1 = np.clip(reach @ mass1, 0.0, 1.0)

    phylo_feat = compute_deterministic_tree_features(adj, ccf0, mass0)
    t_vec = torch.tensor(treatment_vec if treatment_vec is not None else [1.0] + [0.0] * 7, dtype=torch.float32)
    tme_ctx = torch.zeros((n_cells_subsample, 16), dtype=torch.float32)

    has_ctdna = ctdna_obs_t1 is not None
    ctdna_tensor = torch.from_numpy(np.asarray(ctdna_obs_t1, dtype=np.float32)) if has_ctdna else torch.zeros(k_clones, dtype=torch.float32)

    return ClonalCohortSample(
        cells_t0=torch.from_numpy(x0_full[idx0]),
        clone_ids_t0=torch.from_numpy(c0_all[idx0]).long(),
        coords_t0=torch.from_numpy(coords0),
        tme_context_t0=tme_ctx,
        cells_t1=torch.from_numpy(x1_full[idx1]),
        ccf_t0=torch.from_numpy(ccf0),
        ccf_t1=torch.from_numpy(ccf1),
        phylo_adj=adj,
        phylo_features=phylo_feat,
        treatment_vec=t_vec,
        delta_t=delta_t,
        ctdna_obs_t1=ctdna_tensor,
        has_ctdna=has_ctdna,
        event_time=float(event_time) if event_time is not None else float("nan"),
        event_observed=int(event_observed) if event_observed is not None else -1,
        niche_type=niche_type,
        cancer_label=cancer_label,
        sample_id=sample_id,
    )


def save_real_cohort_bundle(samples: List[ClonalCohortSample], output_pt: Path) -> MultiNicheDataset:
    """Persist validated real cohort samples to disk."""
    ds = MultiNicheDataset(samples)
    ds.save_pt(output_pt)
    return ds
