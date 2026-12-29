"""scverse / AnnData (.h5ad) Native Interface for LCVT v0.3.1."""

from typing import Optional
import numpy as np
import torch


class LCVTAnnDataBridge:
    """3-line AnnData interface wrapping LCVTModel."""

    NICHE_MAP = {"solid": 0, "marrow": 1, "lymph": 2}

    def __init__(self, model: torch.nn.Module, device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def predict(
        self,
        adata,
        ctdna_obs: Optional[np.ndarray] = None,
        niche: str = "solid",
        treatment_vec: Optional[np.ndarray] = None,
        delta_t: float = 1.0,
    ) -> dict:
        x_mat = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        n_cells = x_mat.shape[0]
        phylo_adj = np.asarray(adata.uns["phylo_adj"], dtype=np.float32)
        k_clones = phylo_adj.shape[0]
        ccf_t0 = np.asarray(adata.uns.get("ccf_t0", np.ones(k_clones) / k_clones), dtype=np.float32)
        clone_ids = (
            np.asarray(adata.obs["clone_id"], dtype=np.int64)
            if "clone_id" in adata.obs
            else np.zeros(n_cells, dtype=np.int64)
        )
        coords = (
            np.asarray(adata.obsm["spatial"], dtype=np.float32)
            if "spatial" in adata.obsm
            else np.zeros((n_cells, 2), dtype=np.float32)
        )
        tme_dim = getattr(self.model.cfg, "tme_dim", 16)
        phy_dim = getattr(self.model.cfg, "phylo_dim", 12)
        trt_dim = getattr(self.model.cfg, "treat_dim", 8)
        tme_ctx = (
            np.asarray(adata.obsm["tme_context"], dtype=np.float32)
            if "tme_context" in adata.obsm
            else np.zeros((n_cells, tme_dim), dtype=np.float32)
        )
        phy_feat = (
            np.asarray(adata.uns["phylo_features"], dtype=np.float32)
            if "phylo_features" in adata.uns
            else np.eye(k_clones, phy_dim, dtype=np.float32)
        )
        trt = (
            np.asarray(treatment_vec, dtype=np.float32)
            if treatment_vec is not None
            else np.ones(trt_dim, dtype=np.float32) * 0.5
        )
        has_ct = ctdna_obs is not None
        ct_vec = np.asarray(ctdna_obs, dtype=np.float32) if has_ct else np.zeros(k_clones, dtype=np.float32)

        def to_t(arr, dt=torch.float32):
            return torch.tensor(arr, dtype=dt, device=self.device).unsqueeze(0)

        batch = {
            "cells_t0": to_t(x_mat[:, : self.model.cfg.gene_dim]),
            "cells_t1": to_t(x_mat[:, : self.model.cfg.gene_dim]),
            "clone_ids_t0": to_t(clone_ids, torch.long),
            "coords_t0": to_t(coords),
            "tme_context_t0": to_t(tme_ctx),
            "ccf_t0": to_t(ccf_t0),
            "ccf_t1": to_t(ccf_t0),
            "phylo_adj": to_t(phylo_adj),
            "phylo_features": to_t(phy_feat),
            "treatment_vec": to_t(trt),
            "delta_t": torch.tensor([delta_t], dtype=torch.float32, device=self.device),
            "ctdna_obs_t1": to_t(ct_vec),
            "has_ctdna": torch.tensor([float(has_ct)], dtype=torch.float32, device=self.device),
            "niche_id": torch.tensor([self.NICHE_MAP[niche]], dtype=torch.long, device=self.device),
        }
        return self.model(batch)
