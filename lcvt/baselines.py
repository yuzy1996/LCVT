"""Genuine, leak-free external baseline models trained identically on the 6-cohort LCVT benchmark."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcvt.models.encoders import compute_reachability_mask
from lcvt.models.wfr_flow import log_sinkhorn_ot_coupling, recover_exclusive_clone_mass


class PanCancerMeanShiftMLP(nn.Module):
    """Population-level perturbation MLP (no phylogeny DAG, no OT coupling, no niche physics).

    Predicts mean transcriptomic shift + unconstrained clonal CCF readout + Cox risk head.
    """

    def __init__(self, gene_dim: int = 64, latent_dim: int = 64, phylo_dim: int = 12, treat_dim: int = 8) -> None:
        super().__init__()
        self.cell_shift = nn.Sequential(
            nn.Linear(gene_dim + treat_dim + 1, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, gene_dim),
        )
        self.ccf_head = nn.Sequential(
            nn.Linear(gene_dim + phylo_dim + treat_dim + 2, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )
        self.risk_head = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cells_t0 = batch["cells_t0"]
        bsz, n_cells, _ = cells_t0.shape
        k_clones = batch["ccf_t0"].shape[1]
        t_feat = torch.cat([batch["treatment_vec"], batch["delta_t"].unsqueeze(-1)], dim=-1)

        # Population-averaged shift applied to each cell
        t_cell = t_feat.unsqueeze(1).expand(bsz, n_cells, -1)
        pred_cells_t1 = cells_t0 + self.cell_shift(torch.cat([cells_t0, t_cell], dim=-1))

        # Unconstrained clone CCF prediction (NO somatic cone, NO phylogeny DAG)
        mean_x = cells_t0.mean(dim=1, keepdim=True).expand(bsz, k_clones, -1)
        t_k = t_feat.unsqueeze(1).expand(bsz, k_clones, -1)
        ccf_in = torch.cat([mean_x, batch["phylo_features"], t_k, batch["ccf_t0"].unsqueeze(-1)], dim=-1)
        delta_ccf = torch.tanh(self.ccf_head(ccf_in).squeeze(-1)) * 0.6
        pred_ccf_t1 = torch.clamp(batch["ccf_t0"] + delta_ccf, 0.0, 1.0)

        diff = pred_ccf_t1 - batch["ccf_t0"]
        risk_in = torch.stack([diff.max(dim=-1).values, diff.mean(dim=-1), pred_ccf_t1.std(dim=-1)], dim=-1)
        risk_score = self.risk_head(risk_in).squeeze(-1)

        return {
            "pred_cells_t1": pred_cells_t1,
            "pred_ccf_t1": pred_ccf_t1,
            "pred_ccf_eval": pred_ccf_t1,
            "risk_score": risk_score,
        }


class BalancedSinkhornOTCFM(nn.Module):
    """Balanced Entropic Sinkhorn OT-CFM baseline (CellOT / OT-CFM paradigm: mass-conserving g_theta = 0)."""

    def __init__(self, gene_dim: int = 64, latent_dim: int = 64, treat_dim: int = 8, ode_steps: int = 4) -> None:
        super().__init__()
        self.ode_steps = ode_steps
        self.enc = nn.Sequential(nn.Linear(gene_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, gene_dim))
        self.v_net = nn.Sequential(
            nn.Linear(latent_dim + treat_dim + 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.risk_head = nn.Sequential(nn.Linear(latent_dim, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        z0 = self.enc(batch["cells_t0"])
        z1_true = self.enc(batch["cells_t1"])
        bsz, n_cells, _ = z0.shape
        dt = batch["delta_t"].clamp(min=1e-3)
        t_feat = torch.cat([batch["treatment_vec"], dt.unsqueeze(-1)], dim=-1)
        t_exp = t_feat.unsqueeze(1).expand(bsz, n_cells, -1)

        z1_ot = log_sinkhorn_ot_coupling(z0, z1_true.detach())
        tau = torch.rand((bsz, 1, 1), device=z0.device, dtype=z0.dtype)
        z_tau = (1.0 - tau) * z0 + tau * z1_ot
        target_v = (z1_ot - z0) / dt.view(bsz, 1, 1)
        pred_v_tau = self.v_net(torch.cat([z_tau, t_exp, tau.expand(bsz, n_cells, 1)], dim=-1))

        z_curr = z0
        h = 1.0 / float(self.ode_steps)
        for s in range(self.ode_steps):
            tau_s = torch.full((bsz, n_cells, 1), (s + 0.5) * h, device=z0.device, dtype=z0.dtype)
            z_curr = z_curr + (h * dt.view(bsz, 1, 1)) * self.v_net(torch.cat([z_curr, t_exp, tau_s], dim=-1))

        pred_cells_t1 = self.dec(z_curr)
        # Balanced transport preserves clonal masses (g_theta = 0 -> CCF_t1 = CCF_t0)
        pred_ccf_t1 = batch["ccf_t0"].clone()
        risk_score = self.risk_head((z_curr - z0).mean(dim=1)).squeeze(-1)
        return {
            "pred_v_tau": pred_v_tau,
            "target_v": target_v,
            "recon_cells_t0": self.dec(z0),
            "recon_cells_t1_true": self.dec(z1_true),
            "pred_cells_t1": pred_cells_t1,
            "pred_ccf_t1": pred_ccf_t1,
            "pred_ccf_eval": pred_ccf_t1,
            "risk_score": risk_score,
        }


class UnconstrainedWFRCFM(nn.Module):
    """Unconstrained Unbalanced WFR-CFM (DeepRUOTv2 / MUST-FM paradigm: v_theta + unconstrained g_theta, NO somatic cone)."""

    def __init__(
        self, gene_dim: int = 64, latent_dim: int = 64, phylo_dim: int = 12, treat_dim: int = 8, ode_steps: int = 4
    ) -> None:
        super().__init__()
        self.ode_steps = ode_steps
        self.enc = nn.Sequential(nn.Linear(gene_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, gene_dim))
        self.v_net = nn.Sequential(
            nn.Linear(latent_dim + treat_dim + 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        # Unconstrained per-clone growth rate head (no phylogenetic DAG attention, no niche kernels, no cone projection)
        self.g_net = nn.Sequential(
            nn.Linear(latent_dim + phylo_dim + treat_dim + 1, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )
        self.risk_head = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        z0 = self.enc(batch["cells_t0"])
        z1_true = self.enc(batch["cells_t1"])
        bsz, n_cells, _ = z0.shape
        k_clones = batch["ccf_t0"].shape[1]
        dt = batch["delta_t"].clamp(min=1e-3)
        t_feat = torch.cat([batch["treatment_vec"], dt.unsqueeze(-1)], dim=-1)
        t_exp = t_feat.unsqueeze(1).expand(bsz, n_cells, -1)

        z1_ot = log_sinkhorn_ot_coupling(z0, z1_true.detach())
        tau = torch.rand((bsz, 1, 1), device=z0.device, dtype=z0.dtype)
        z_tau = (1.0 - tau) * z0 + tau * z1_ot
        target_v = (z1_ot - z0) / dt.view(bsz, 1, 1)
        pred_v_tau = self.v_net(torch.cat([z_tau, t_exp, tau.expand(bsz, n_cells, 1)], dim=-1))

        z_curr = z0
        h = 1.0 / float(self.ode_steps)
        for s in range(self.ode_steps):
            tau_s = torch.full((bsz, n_cells, 1), (s + 0.5) * h, device=z0.device, dtype=z0.dtype)
            z_curr = z_curr + (h * dt.view(bsz, 1, 1)) * self.v_net(torch.cat([z_curr, t_exp, tau_s], dim=-1))

        # Pool cells per clone -> unconstrained exponential birth-death directly on CCF without cone!
        oh = F.one_hot(batch["clone_ids_t0"].clamp(0, k_clones - 1), num_classes=k_clones).float()
        oh_t = oh.transpose(1, 2)
        clone_z = torch.bmm(oh_t, z_curr.detach()) / oh_t.sum(dim=-1, keepdim=True).clamp(min=1.0)
        t_k = t_feat.unsqueeze(1).expand(bsz, k_clones, -1)
        g_raw = torch.tanh(self.g_net(torch.cat([clone_z, batch["phylo_features"], t_k], dim=-1)).squeeze(-1)) * 2.5

        # Independent exponential CCF update (violates somatic nesting C(T)!)
        pred_ccf_t1 = torch.clamp(batch["ccf_t0"] * torch.exp(dt.unsqueeze(-1) * g_raw), 0.0, 1.0)
        pred_cells_t1 = self.dec(z_curr)

        diff = pred_ccf_t1 - batch["ccf_t0"]
        p_n = pred_ccf_t1 / pred_ccf_t1.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        ent = -torch.sum(p_n * torch.log(p_n.clamp(min=1e-6)), dim=-1, keepdim=True)
        risk_in = torch.cat([diff.max(dim=-1, keepdim=True).values, g_raw.mean(dim=-1, keepdim=True), g_raw.max(dim=-1, keepdim=True).values, ent], dim=-1)
        risk_score = self.risk_head(risk_in).squeeze(-1)

        return {
            "pred_v_tau": pred_v_tau,
            "target_v": target_v,
            "recon_cells_t0": self.dec(z0),
            "recon_cells_t1_true": self.dec(z1_true),
            "pred_cells_t1": pred_cells_t1,
            "pred_ccf_t1": pred_ccf_t1,
            "pred_ccf_eval": pred_ccf_t1,
            "risk_score": risk_score,
        }


class LinearReplicatorODE(nn.Module):
    """Classical Darwinian Replicator ODE on somatic tree (linear clone fitness, no neural plasticity v_theta or niche kernels)."""

    def __init__(self, phylo_dim: int = 12, treat_dim: int = 8) -> None:
        super().__init__()
        self.fitness_lin = nn.Linear(phylo_dim + treat_dim + 1, 1)
        self.risk_lin = nn.Linear(2, 1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        bsz, k_clones = batch["ccf_t0"].shape
        dt = batch["delta_t"].clamp(min=1e-3)
        t_feat = torch.cat([batch["treatment_vec"], dt.unsqueeze(-1)], dim=-1)
        t_k = t_feat.unsqueeze(1).expand(bsz, k_clones, -1)
        f_k = torch.tanh(self.fitness_lin(torch.cat([batch["phylo_features"], t_k], dim=-1)).squeeze(-1)) * 2.5

        mass_t0 = recover_exclusive_clone_mass(batch["ccf_t0"], batch["phylo_adj"]).float()
        pred_mass_t1 = torch.softmax(torch.log(mass_t0.clamp(min=1e-6)) + dt.unsqueeze(-1) * f_k, dim=-1)
        reach = compute_reachability_mask(batch["phylo_adj"].float())
        pred_ccf_t1 = torch.bmm(reach, pred_mass_t1.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)

        diff = pred_ccf_t1 - batch["ccf_t0"]
        risk_score = self.risk_lin(torch.stack([diff.max(dim=-1).values, f_k.max(dim=-1).values], dim=-1)).squeeze(-1)
        return {
            "pred_cells_t1": batch["cells_t0"].clone(),
            "pred_mass_t1": pred_mass_t1,
            "pred_ccf_t1": pred_ccf_t1,
            "pred_ccf_eval": pred_ccf_t1,
            "risk_score": risk_score,
        }
