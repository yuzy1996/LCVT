"""End-to-end LCVT Model (v0.3) supporting cell_mask, coupled WFR flow, and Zero-Shot/Few-Shot transfer."""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from lcvt.models.encoders import PhylogeneticDAGEncoder, TreatmentEncoder, VirtualCellAdapter
from lcvt.models.niche_kernels import PluggableNicheRouter
from lcvt.models.wfr_flow import LineageConstrainedWFRFlow


@dataclass
class LCVTConfig:
    """Hyperparameters and ablation switches for LCVT."""

    gene_dim: int = 64
    latent_dim: int = 64
    tme_dim: int = 16
    phylo_dim: int = 12
    treat_dim: int = 8
    lora_rank: int = 8
    phylo_heads: int = 4
    phylo_layers: int = 2
    ode_steps: int = 4

    # Ablation switches (A1 - A6)
    use_phylo_prior: bool = True
    keep_phylo_features_without_tree: bool = False
    balanced_ot: bool = False
    niche_ablation_mode: str = "none"
    freeze_plasticity: bool = False
    freeze_selection: bool = False
    use_ctdna_assimilation: bool = False
    assimilation_gain: float = 0.45


class LCVTModel(nn.Module):
    """Lineage-Constrained Virtual Tumor (LCVT v0.3) cross-cancer multi-scale model."""

    def __init__(self, cfg: LCVTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.cell_adapter = VirtualCellAdapter(
            gene_dim=cfg.gene_dim,
            latent_dim=cfg.latent_dim,
            lora_rank=cfg.lora_rank,
        )
        self.phylo_encoder = PhylogeneticDAGEncoder(
            phylo_dim=cfg.phylo_dim,
            latent_dim=cfg.latent_dim,
            n_heads=cfg.phylo_heads,
            n_layers=cfg.phylo_layers,
        )
        self.treat_encoder = TreatmentEncoder(treat_dim=cfg.treat_dim, latent_dim=cfg.latent_dim)
        self.niche_router = PluggableNicheRouter(latent_dim=cfg.latent_dim, tme_dim=cfg.tme_dim)
        self.wfr_flow = LineageConstrainedWFRFlow(latent_dim=cfg.latent_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cell_mask = batch.get("cell_mask", None)
        z_0 = self.cell_adapter.encode(batch["cells_t0"])
        z_1_true = self.cell_adapter.encode(batch["cells_t1"])

        if self.cfg.use_phylo_prior:
            f_phylo = self.phylo_encoder(batch["phylo_features"], batch["phylo_adj"])
        elif self.cfg.keep_phylo_features_without_tree:
            # Isolate tree topology removal while retaining clone-level genomic features
            f_phylo = self.phylo_encoder(batch["phylo_features"], torch.zeros_like(batch["phylo_adj"]))
        else:
            f_phylo = torch.zeros(
                (batch["phylo_features"].shape[0], batch["phylo_features"].shape[1], self.cfg.latent_dim),
                device=z_0.device,
                dtype=z_0.dtype,
            )

        u_t = self.treat_encoder(batch["treatment_vec"], batch["delta_t"])
        niche_ctx = self.niche_router(
            z=z_0,
            coords=batch["coords_t0"],
            tme_ctx=batch["tme_context_t0"],
            niche_id=batch["niche_id"],
            ablation_mode=self.cfg.niche_ablation_mode,
            cell_mask=cell_mask,
        )

        effective_adj = (
            batch["phylo_adj"] if self.cfg.use_phylo_prior else torch.zeros_like(batch["phylo_adj"])
        )

        flow_out = self.wfr_flow.forward_flow_matching(
            z_0=z_0,
            z_1=z_1_true.detach(),
            niche_ctx=niche_ctx,
            clone_ids_t0=batch["clone_ids_t0"],
            ccf_t0=batch["ccf_t0"],
            phylo_adj=effective_adj,
            f_phylo=f_phylo,
            u_t=u_t,
            delta_t=batch["delta_t"],
            balanced_ot=self.cfg.balanced_ot,
            freeze_plasticity=self.cfg.freeze_plasticity,
            freeze_selection=self.cfg.freeze_selection,
            ode_steps=self.cfg.ode_steps,
            cell_mask=cell_mask,
        )

        pred_cells_t1 = self.cell_adapter.decode(flow_out["pred_z1"])
        recon_cells_t0 = self.cell_adapter.decode(z_0)
        recon_cells_t1_true = self.cell_adapter.decode(z_1_true)

        pred_ccf_eval = flow_out["pred_ccf_t1"]
        if self.cfg.use_ctdna_assimilation and not self.training:
            pred_ccf_eval = self.wfr_flow.assimilate_longitudinal_ctdna(
                pred_ccf_t1=pred_ccf_eval,
                ctdna_obs_t1=batch["ctdna_obs_t1"],
                has_ctdna=batch["has_ctdna"],
                phylo_adj=effective_adj,
                assimilation_gain=self.cfg.assimilation_gain,
            )

        flow_out.update(
            {
                "z_0": z_0,
                "z_1_true": z_1_true,
                "recon_cells_t0": recon_cells_t0,
                "recon_cells_t1_true": recon_cells_t1_true,
                "pred_cells_t1": pred_cells_t1,
                "pred_ccf_eval": pred_ccf_eval,
            }
        )
        return flow_out

    def freeze_backbone_for_fewshot(self) -> None:
        """Stage 3 cross-cancer few-shot transfer: freeze shared pan-cancer backbone, adapt LoRA + physics scalars."""
        for name, param in self.named_parameters():
            is_shared_proj = "shared_local_proj" in name or "shared_global_proj" in name
            keep_trainable = (
                ("niche_router" in name and not is_shared_proj)
                or "lora_" in name
                or "niche_lora" in name
                or "obs_head" in name
                or "g_net" in name
            )
            param.requires_grad = keep_trainable
