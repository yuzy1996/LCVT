"""Unified PyTorch data schema (v0.3) supporting lossless variable-cell padding & cell_mask."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset


NICHE_TO_ID: Dict[str, int] = {
    "solid": 0,
    "marrow": 1,
    "lymph": 2,
}
ID_TO_NICHE: Dict[int, str] = {v: k for k, v in NICHE_TO_ID.items()}


@dataclass
class ClonalCohortSample:
    cells_t0: torch.Tensor
    clone_ids_t0: torch.Tensor
    coords_t0: torch.Tensor
    tme_context_t0: torch.Tensor
    cells_t1: torch.Tensor
    ccf_t0: torch.Tensor
    ccf_t1: torch.Tensor
    phylo_adj: torch.Tensor
    phylo_features: torch.Tensor
    treatment_vec: torch.Tensor
    delta_t: float
    ctdna_obs_t1: torch.Tensor
    has_ctdna: bool
    event_time: float
    event_observed: int
    niche_type: str
    cancer_label: str
    sample_id: str


class MultiNicheDataset(Dataset):
    def __init__(
        self,
        samples: List[ClonalCohortSample],
        allowed_niches: Optional[List[str]] = None,
        allowed_cancers: Optional[List[str]] = None,
    ) -> None:
        if allowed_niches is not None:
            samples = [s for s in samples if s.niche_type in allowed_niches]
        if allowed_cancers is not None:
            samples = [s for s in samples if s.cancer_label in allowed_cancers]
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> ClonalCohortSample:
        return self.samples[idx]

    def save_pt(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.samples, path)

    @classmethod
    def load_pt(
        cls,
        path: Path,
        allowed_niches: Optional[List[str]] = None,
        allowed_cancers: Optional[List[str]] = None,
    ) -> "MultiNicheDataset":
        samples = torch.load(path, map_location="cpu", weights_only=False)
        return cls(samples=samples, allowed_niches=allowed_niches, allowed_cancers=allowed_cancers)


def collate_clonal_samples(batch: List[ClonalCohortSample], pad_to_max: bool = True) -> Dict[str, torch.Tensor]:
    """Collate single-cell & clonal tensors without cell loss via `cell_mask: [B, N_max]`."""
    lengths = [s.cells_t0.shape[0] for s in batch]
    if not pad_to_max or len(set(lengths)) == 1:
        n_tgt = min(lengths)
        return {
            "cells_t0": torch.stack([s.cells_t0[:n_tgt].float() for s in batch], dim=0),
            "clone_ids_t0": torch.stack([s.clone_ids_t0[:n_tgt].long() for s in batch], dim=0),
            "coords_t0": torch.stack([s.coords_t0[:n_tgt].float() for s in batch], dim=0),
            "tme_context_t0": torch.stack([s.tme_context_t0[:n_tgt].float() for s in batch], dim=0),
            "cells_t1": torch.stack([s.cells_t1[:n_tgt].float() for s in batch], dim=0),
            "cell_mask": torch.ones((len(batch), n_tgt), dtype=torch.float32),
            "ccf_t0": torch.stack([s.ccf_t0.float() for s in batch], dim=0),
            "ccf_t1": torch.stack([s.ccf_t1.float() for s in batch], dim=0),
            "phylo_adj": torch.stack([s.phylo_adj.float() for s in batch], dim=0),
            "phylo_features": torch.stack([s.phylo_features.float() for s in batch], dim=0),
            "treatment_vec": torch.stack([s.treatment_vec.float() for s in batch], dim=0),
            "delta_t": torch.tensor([s.delta_t for s in batch], dtype=torch.float32),
            "ctdna_obs_t1": torch.stack([s.ctdna_obs_t1.float() for s in batch], dim=0),
            "has_ctdna": torch.tensor([float(s.has_ctdna) for s in batch], dtype=torch.float32),
            "event_time": torch.tensor([s.event_time for s in batch], dtype=torch.float32),
            "event_observed": torch.tensor([s.event_observed for s in batch], dtype=torch.float32),
            "niche_id": torch.tensor([NICHE_TO_ID[s.niche_type] for s in batch], dtype=torch.long),
        }

    max_n = max(lengths)
    bsz = len(batch)
    g_dim = batch[0].cells_t0.shape[-1]
    tme_dim = batch[0].tme_context_t0.shape[-1]

    cells_t0 = torch.zeros((bsz, max_n, g_dim), dtype=torch.float32)
    cells_t1 = torch.zeros((bsz, max_n, g_dim), dtype=torch.float32)
    clone_ids_t0 = torch.zeros((bsz, max_n), dtype=torch.long)
    coords_t0 = torch.zeros((bsz, max_n, 2), dtype=torch.float32)
    tme_ctx = torch.zeros((bsz, max_n, tme_dim), dtype=torch.float32)
    cell_mask = torch.zeros((bsz, max_n), dtype=torch.float32)

    for i, s in enumerate(batch):
        n_i = s.cells_t0.shape[0]
        n1_i = min(max_n, s.cells_t1.shape[0])
        cells_t0[i, :n_i] = s.cells_t0.float()
        cells_t1[i, :n1_i] = s.cells_t1[:n1_i].float()
        if n1_i < max_n:
            # Pad t1 slots by cyclic resampling so sliced-W2 point clouds have uniform cardinality
            rep_idx = torch.arange(max_n - n1_i) % n1_i
            cells_t1[i, n1_i:] = s.cells_t1[rep_idx].float()
        clone_ids_t0[i, :n_i] = s.clone_ids_t0.long()
        coords_t0[i, :n_i] = s.coords_t0.float()
        tme_ctx[i, :n_i] = s.tme_context_t0.float()
        cell_mask[i, :n_i] = 1.0

    return {
        "cells_t0": cells_t0,
        "clone_ids_t0": clone_ids_t0,
        "coords_t0": coords_t0,
        "tme_context_t0": tme_ctx,
        "cells_t1": cells_t1,
        "cell_mask": cell_mask,
        "ccf_t0": torch.stack([s.ccf_t0.float() for s in batch], dim=0),
        "ccf_t1": torch.stack([s.ccf_t1.float() for s in batch], dim=0),
        "phylo_adj": torch.stack([s.phylo_adj.float() for s in batch], dim=0),
        "phylo_features": torch.stack([s.phylo_features.float() for s in batch], dim=0),
        "treatment_vec": torch.stack([s.treatment_vec.float() for s in batch], dim=0),
        "delta_t": torch.tensor([s.delta_t for s in batch], dtype=torch.float32),
        "ctdna_obs_t1": torch.stack([s.ctdna_obs_t1.float() for s in batch], dim=0),
        "has_ctdna": torch.tensor([float(s.has_ctdna) for s in batch], dtype=torch.float32),
        "event_time": torch.tensor([s.event_time for s in batch], dtype=torch.float32),
        "event_observed": torch.tensor([s.event_observed for s in batch], dtype=torch.float32),
        "niche_id": torch.tensor([NICHE_TO_ID[s.niche_type] for s in batch], dtype=torch.long),
    }
