"""Lineage-Constrained Unbalanced WFR Flow Engine (v0.3.1): Sinkhorn + Gated v_theta <-> g_theta + Dykstra Cone."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcvt.models.cone_dykstra import assimilate_ctdna_with_truncal_anchor
from lcvt.models.encoders import compute_reachability_mask, transitive_reduction_dag


def log_sinkhorn_ot_coupling(
    z_0: torch.Tensor,
    z_1: torch.Tensor,
    eps: float = 0.12,
    n_iters: int = 8,
) -> torch.Tensor:
    """Entropic Optimal Transport barycentric coupling `P @ z_1` in fp32."""
    cost = torch.cdist(z_0.detach().float(), z_1.detach().float(), p=2.0).pow(2)
    scale = cost.mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    log_k = -cost / (eps * scale)

    u = torch.zeros_like(log_k[:, :, 0])
    v = torch.zeros_like(log_k[:, 0, :])
    n_f = float(z_0.shape[1])
    log_marginal = -torch.log(torch.tensor(n_f, device=z_0.device, dtype=torch.float32))

    for _ in range(n_iters):
        u = log_marginal - torch.logsumexp(log_k + v.unsqueeze(1), dim=2)
        v = log_marginal - torch.logsumexp(log_k + u.unsqueeze(2), dim=1)

    log_plan = log_k + u.unsqueeze(2) + v.unsqueeze(1)
    row_weights = torch.softmax(log_plan, dim=-1).to(z_1.dtype)
    return torch.bmm(row_weights, z_1)


class PlasticityVelocityNet(nn.Module):
    """v_theta(z_t, niche_ctx, u_t, tau): Continuous phenotypic plasticity velocity field."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 3 + 1, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(
        self,
        z_t: torch.Tensor,
        niche_ctx: torch.Tensor,
        u_t: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        u_exp = u_t.unsqueeze(1).expand_as(z_t)
        tau_exp = tau.expand(z_t.shape[0], z_t.shape[1], 1)
        return self.net(torch.cat([z_t, niche_ctx, u_exp, tau_exp], dim=-1))


class ClonalGrowthSourceNet(nn.Module):
    """g_theta (v0.3.1): Parameter-matched fitness head with gated plasticity trajectory coupling."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.plast_couple_logit = nn.Parameter(torch.tensor(-0.5))
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 4, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )

    def forward(
        self,
        z_t0: torch.Tensor,
        z_plastic: torch.Tensor,
        niche_ctx: torch.Tensor,
        clone_ids: torch.Tensor,
        f_phylo: torch.Tensor,
        u_t: torch.Tensor,
        cell_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        k_clones = f_phylo.shape[1]
        one_hot = F.one_hot(clone_ids.clamp(min=0, max=k_clones - 1), num_classes=k_clones).to(z_t0.dtype)
        if cell_mask is not None:
            one_hot = one_hot * cell_mask.unsqueeze(-1).to(z_t0.dtype)
        oh_t = one_hot.transpose(1, 2)
        counts = oh_t.sum(dim=-1, keepdim=True).clamp(min=1.0)

        alpha_p = torch.sigmoid(self.plast_couple_logit).to(z_t0.dtype)
        z_evolved = z_t0 + alpha_p * (z_plastic - z_t0)

        clone_z = torch.bmm(oh_t, z_evolved) / counts
        clone_niche = torch.bmm(oh_t, niche_ctx) / counts
        u_exp = u_t.unsqueeze(1).expand_as(f_phylo)

        feat = torch.cat([clone_z, clone_niche, f_phylo, u_exp], dim=-1)
        g_raw = self.net(feat).squeeze(-1)
        return torch.tanh(g_raw) * 2.5


class ObservationalProjectionHead(nn.Module):
    """Projects latent clonal evolution to plasma ctDNA / marrow MRD and Cox clinical hazard."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.shedding_logit = nn.Sequential(
            nn.Linear(latent_dim + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def compute_clinical_risk(
        self,
        pred_ccf_t1: torch.Tensor,
        ccf_t0: torch.Tensor,
        g_clone: torch.Tensor,
    ) -> torch.Tensor:
        delta_ccf = pred_ccf_t1 - ccf_t0
        max_outgrowth, _ = delta_ccf.max(dim=-1, keepdim=True)
        mean_growth = g_clone.mean(dim=-1, keepdim=True)
        max_growth, _ = g_clone.max(dim=-1, keepdim=True)
        p_norm = pred_ccf_t1 / pred_ccf_t1.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        clonal_entropy = -torch.sum(p_norm * torch.log(p_norm.clamp(min=1e-6)), dim=-1, keepdim=True)
        return self.risk_head(
            torch.cat([max_outgrowth, mean_growth, max_growth, clonal_entropy], dim=-1)
        ).squeeze(-1)

    def forward(
        self,
        pred_ccf_t1: torch.Tensor,
        ccf_t0: torch.Tensor,
        g_clone: torch.Tensor,
        f_phylo: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        shed_in = torch.cat([f_phylo, pred_ccf_t1.unsqueeze(-1), g_clone.unsqueeze(-1)], dim=-1)
        shed_scale = torch.sigmoid(self.shedding_logit(shed_in).squeeze(-1)) * 0.4 + 0.8
        pred_ctdna = torch.clamp(pred_ccf_t1 * shed_scale, 0.0, 1.0)
        risk_score = self.compute_clinical_risk(pred_ccf_t1, ccf_t0, g_clone)
        return {"pred_ctdna_t1": pred_ctdna, "risk_score": risk_score}


def recover_exclusive_clone_mass(ccf: torch.Tensor, phylo_adj: torch.Tensor) -> torch.Tensor:
    """Invert tree/DAG-inclusive CCF to nonnegative simplex mass with transitive-shortcut immunity."""
    ccf_f = ccf.float()
    has_edges = phylo_adj.float().abs().sum(dim=(1, 2)) > 0.5
    if not bool(has_edges.any()):
        excl = F.relu(ccf_f)
        return (excl / excl.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(ccf.dtype)

    adj_reduced = transitive_reduction_dag(phylo_adj.float())
    reach = compute_reachability_mask(adj_reduced)
    bsz, k_clones, _ = reach.shape
    eye = torch.eye(k_clones, device=ccf.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
    solved = torch.linalg.solve(reach + 1e-5 * eye, ccf_f.unsqueeze(-1)).squeeze(-1)
    excl = F.relu(solved)
    total = excl.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return (excl / total).to(ccf.dtype)


class LineageConstrainedWFRFlow(nn.Module):
    """Couples phenotypic velocity field v_theta and lineage-constrained birth-death source g_theta."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.v_net = PlasticityVelocityNet(latent_dim)
        self.g_net = ClonalGrowthSourceNet(latent_dim)
        self.obs_head = ObservationalProjectionHead(latent_dim)
        self.mass_to_z_gate = nn.Linear(1, latent_dim, bias=False)
        nn.init.zeros_(self.mass_to_z_gate.weight)

    def forward_flow_matching(
        self,
        z_0: torch.Tensor,
        z_1: torch.Tensor,
        niche_ctx: torch.Tensor,
        clone_ids_t0: torch.Tensor,
        ccf_t0: torch.Tensor,
        phylo_adj: torch.Tensor,
        f_phylo: torch.Tensor,
        u_t: torch.Tensor,
        delta_t: torch.Tensor,
        balanced_ot: bool = False,
        freeze_plasticity: bool = False,
        freeze_selection: bool = False,
        ode_steps: int = 4,
        cell_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = z_0.shape[0]
        dt = delta_t.clamp(min=1e-3)

        z_1_coupled = log_sinkhorn_ot_coupling(z_0, z_1)
        tau = torch.rand((bsz, 1, 1), device=z_0.device, dtype=z_0.dtype)
        z_tau = (1.0 - tau) * z_0 + tau * z_1_coupled
        target_v = (z_1_coupled - z_0) / dt.view(bsz, 1, 1)

        if freeze_plasticity:
            pred_v_tau = torch.zeros_like(z_0)
            z_1_rollout = z_0
        else:
            pred_v_tau = self.v_net(z_tau, niche_ctx, u_t, tau)
            z_curr = z_0
            step_h = 1.0 / float(max(1, ode_steps))
            for s in range(max(1, ode_steps)):
                tau_s = torch.full((bsz, 1, 1), (s + 0.5) * step_h, device=z_0.device, dtype=z_0.dtype)
                v_step = self.v_net(z_curr, niche_ctx, u_t, tau_s)
                z_curr = z_curr + (step_h * dt.view(bsz, 1, 1)) * v_step
            z_1_rollout = z_curr

        if balanced_ot or freeze_selection:
            g_clone = torch.zeros_like(ccf_t0)
        else:
            g_clone = self.g_net(
                z_t0=z_0,
                z_plastic=z_1_rollout.detach(),
                niche_ctx=niche_ctx,
                clone_ids=clone_ids_t0,
                f_phylo=f_phylo,
                u_t=u_t,
                cell_mask=cell_mask,
            )

        mass_t0 = recover_exclusive_clone_mass(ccf_t0, phylo_adj).float()
        log_mass_t1 = torch.log(mass_t0.clamp(min=1e-6)) + dt.float().unsqueeze(-1) * g_clone.float()
        pred_mass_t1 = torch.softmax(log_mass_t1, dim=-1)

        reach = compute_reachability_mask(phylo_adj.float())
        pred_ccf_t1 = torch.bmm(reach, pred_mass_t1.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
        pred_mass_t1_cast = pred_mass_t1.to(z_0.dtype)
        pred_ccf_t1_cast = pred_ccf_t1.to(z_0.dtype)

        k_clones = ccf_t0.shape[1]
        safe_cids = clone_ids_t0.clamp(min=0, max=k_clones - 1)
        cell_log_ratio = torch.gather(
            torch.log((pred_mass_t1.detach() / mass_t0.clamp(min=1e-4)).clamp(min=0.1, max=10.0)),
            dim=1,
            index=safe_cids,
        ).unsqueeze(-1).to(z_0.dtype)
        z_1_coupled_out = z_1_rollout + self.mass_to_z_gate(cell_log_ratio)

        obs_out = self.obs_head(pred_ccf_t1_cast, ccf_t0, g_clone, f_phylo)
        return {
            "pred_v_tau": pred_v_tau,
            "target_v": target_v,
            "pred_z1": z_1_coupled_out,
            "g_clone": g_clone,
            "pred_mass_t1": pred_mass_t1_cast,
            "pred_ccf_t1": pred_ccf_t1_cast,
            "pred_ctdna_t1": obs_out["pred_ctdna_t1"],
            "risk_score": obs_out["risk_score"],
        }

    @staticmethod
    def assimilate_longitudinal_ctdna(
        pred_ccf_t1: torch.Tensor,
        ctdna_obs_t1: torch.Tensor,
        has_ctdna: torch.Tensor,
        phylo_adj: torch.Tensor,
        assimilation_gain: float = 0.45,
        anchor_truncal_purity: bool = True,
    ) -> torch.Tensor:
        return assimilate_ctdna_with_truncal_anchor(
            pred_ccf_t1=pred_ccf_t1,
            ctdna_vaf_or_ccf_t1=ctdna_obs_t1,
            has_ctdna=has_ctdna,
            phylo_adj=phylo_adj,
            assimilation_gain=assimilation_gain,
            anchor_truncal_purity=anchor_truncal_purity,
        )
