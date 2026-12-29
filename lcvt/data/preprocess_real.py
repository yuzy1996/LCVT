"""Real single-cell (.h5ad / 10x MTX / GEO matrix) -> LCVT `ClonalCohortSample` converter for Colab."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from lcvt.data.schema import ClonalCohortSample, MultiNicheDataset


def build_star_or_chain_phylogeny(k_clones: int, topology: str = "branched") -> torch.Tensor:
    """Construct default somatic phylogenetic adjacency `[K, K]` when explicit tree file is absent.

    When `Numbat` / `CONIPHER` / `MEDICC2` tree edge table is available, pass `edge_list` directly
    to `edges_to_adjacency` instead.
    """
    adj = torch.zeros((k_clones, k_clones), dtype=torch.float32)
    if k_clones <= 1:
        return adj
    if topology == "linear":
        for i in range(k_clones - 1):
            adj[i, i + 1] = 1.0
    else:
        # Root clone 0 branches into primary subclones, with secondary resistant sub-branches
        for c in range(1, k_clones):
            parent = 0 if c <= 2 else (c - 2)
            adj[parent, c] = 1.0
    return adj


def edges_to_adjacency(k_clones: int, edges: List[tuple[int, int]]) -> torch.Tensor:
    """Convert `(parent_idx, child_idx)` list from CONIPHER / TRACERx / Numbat into `[K, K]` tensor."""
    adj = torch.zeros((k_clones, k_clones), dtype=torch.float32)
    for p, c in edges:
        if 0 <= p < k_clones and 0 <= c < k_clones and p != c:
            adj[p, c] = 1.0
    return adj


def convert_anndata_pair_to_sample(
    adata_t0: "object",
    adata_t1: "object",
    niche_type: str,
    cancer_label: str,
    sample_id: str,
    clone_col: str = "clone_id",
    coord_obsm_key: str = "spatial",
    embed_obsm_key: Optional[str] = None,
    n_cells_subsample: int = 256,
    max_genes: int = 64,
    k_clones: int = 5,
    treatment_vec: Optional[List[float]] = None,
    delta_t: float = 1.0,
    phylo_edges: Optional[List[tuple[int, int]]] = None,
    seed: int = 42,
) -> ClonalCohortSample:
    """Convert paired baseline (`t0`) & follow-up/post-drug (`t1`) AnnData objects into `ClonalCohortSample`.

    Works directly on Google Colab with `anndata` / `scanpy` objects loaded from:
      - `GSE150949` (Watermelon Day 0 vs Osimertinib Persister timepoints)
      - `GSE118900` / `GSE124310` / `GSE117156` (MGUS/SMM vs Active/MRD Myeloma)
      - `GSE182434` / `VRJUNV` (FL vs Transformed DLBCL lymphoid ecosystems)
      - `HTAN` / `TRACERx` spatial & multi-region cohorts
    """
    rng = np.random.default_rng(seed)

    def _extract_matrix(ad: "object") -> np.ndarray:
        if embed_obsm_key and embed_obsm_key in ad.obsm:  # type: ignore[attr-defined]
            mat = np.asarray(ad.obsm[embed_obsm_key], dtype=np.float32)  # type: ignore[attr-defined]
        else:
            x = ad.X  # type: ignore[attr-defined]
            if hasattr(x, "toarray"):
                x = x.toarray()
            mat = np.asarray(x, dtype=np.float32)
        if mat.shape[1] > max_genes:
            # Keep highest-variance genes/features
            var_idx = np.argsort(np.var(mat, axis=0))[::-1][:max_genes]
            mat = mat[:, var_idx]
        elif mat.shape[1] < max_genes:
            pad = np.zeros((mat.shape[0], max_genes - mat.shape[1]), dtype=np.float32)
            mat = np.concatenate([mat, pad], axis=1)
        return mat

    x0_full = _extract_matrix(adata_t0)
    x1_full = _extract_matrix(adata_t1)

    idx0 = rng.choice(x0_full.shape[0], size=n_cells_subsample, replace=(x0_full.shape[0] < n_cells_subsample))
    idx1 = rng.choice(x1_full.shape[0], size=n_cells_subsample, replace=(x1_full.shape[0] < n_cells_subsample))

    obs0 = adata_t0.obs  # type: ignore[attr-defined]
    obs1 = adata_t1.obs  # type: ignore[attr-defined]

    if clone_col in obs0.columns:
        codes0 = obs0[clone_col].astype("category").cat.codes.to_numpy()
        c0_all = np.clip(codes0, 0, k_clones - 1)
    else:
        c0_all = rng.integers(0, k_clones, size=x0_full.shape[0])

    if clone_col in obs1.columns:
        codes1 = obs1[clone_col].astype("category").cat.codes.to_numpy()
        c1_all = np.clip(codes1, 0, k_clones - 1)
    else:
        c1_all = rng.integers(0, k_clones, size=x1_full.shape[0])

    # Spatial coordinates if present (`obsm['spatial']` or `obsm['X_umap']`), else zeros
    obsm0 = adata_t0.obsm  # type: ignore[attr-defined]
    if coord_obsm_key in obsm0:
        coords0 = np.asarray(obsm0[coord_obsm_key], dtype=np.float32)[idx0, :2]
    elif "X_umap" in obsm0:
        coords0 = np.asarray(obsm0["X_umap"], dtype=np.float32)[idx0, :2]
    else:
        coords0 = np.zeros((n_cells_subsample, 2), dtype=np.float32)

    adj = (
        edges_to_adjacency(k_clones, phylo_edges)
        if phylo_edges is not None
        else build_star_or_chain_phylogeny(k_clones)
    )

    mass0 = np.bincount(c0_all, minlength=k_clones).astype(np.float32)
    mass0 = mass0 / max(1.0, float(mass0.sum()))
    mass1 = np.bincount(c1_all, minlength=k_clones).astype(np.float32)
    mass1 = mass1 / max(1.0, float(mass1.sum()))

    # Inclusive CCF along tree
    from lcvt.models.encoders import compute_reachability_mask
    reach = compute_reachability_mask(adj.unsqueeze(0)).squeeze(0).numpy()
    ccf0 = np.clip(reach @ mass0, 0.0, 1.0)
    ccf1 = np.clip(reach @ mass1, 0.0, 1.0)

    t_vec = torch.tensor(treatment_vec if treatment_vec is not None else [1.0] + [0.0] * 7, dtype=torch.float32)
    tme_ctx = torch.zeros((n_cells_subsample, 16), dtype=torch.float32)
    phylo_feat = torch.randn((k_clones, 12), dtype=torch.float32) * 0.1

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
        ctdna_obs_t1=torch.from_numpy(ccf1),
        has_ctdna=True,
        event_time=12.0,
        event_observed=1,
        niche_type=niche_type,
        cancer_label=cancer_label,
        sample_id=sample_id,
    )


def save_real_cohort_bundle(samples: List[ClonalCohortSample], output_pt: Path) -> MultiNicheDataset:
    """Persist converted real samples into `/content/drive/MyDrive/LCVT_Bench/processed/*.pt`."""
    ds = MultiNicheDataset(samples)
    ds.save_pt(output_pt)
    return ds
