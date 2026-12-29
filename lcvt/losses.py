"""Composite physical and biological loss functions for LCVT."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcvt.models.wfr_flow import recover_exclusive_clone_mass


class LCVTLoss(nn.Module):
    """Computes L_WFR-FM + lambda_phylo * L_phylo + lambda_obs * L_ctDNA + lambda_surv * L_cox."""

    def __init__(
        self,
        lambda_phylo: float = 2.0,
        lambda_obs: float = 0.5,
        lambda_surv: float = 0.2,
        lambda_recon: float = 0.5,
    ) -> None:
        super().__init__()
        self.lambda_phylo = lambda_phylo
        self.lambda_obs = lambda_obs
        self.lambda_surv = lambda_surv
        self.lambda_recon = lambda_recon

    @staticmethod
    def cox_partial_likelihood_loss(
        risk_score: torch.Tensor,
        event_time: torch.Tensor,
        event_observed: torch.Tensor,
    ) -> torch.Tensor:
        """Numerically stable Breslow partial likelihood loss for right-censored progression."""
        risk_f = risk_score.float()
        obs_f = event_observed.float()
        if obs_f.sum() < 1.0:
            return risk_f.sum() * 0.0
        order = torch.argsort(event_time.float(), descending=True)
        risk_sorted = risk_f[order]
        obs_sorted = obs_f[order]

        max_r = risk_sorted.max().detach()
        exp_r = torch.exp(risk_sorted - max_r)
        cum_exp = torch.cumsum(exp_r, dim=0).clamp(min=1e-8)
        log_risk_set = torch.log(cum_exp) + max_r

        neg_ll = -torch.sum((risk_sorted - log_risk_set) * obs_sorted) / obs_sorted.sum().clamp(min=1.0)
        return neg_ll

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        enable_phylo_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        # 1. Unbalanced WFR Flow Matching: phenotypic velocity + clonal mass KL + cell reconstruction
        loss_velocity = F.mse_loss(outputs["pred_v_tau"], outputs["target_v"])

        true_mass_t1 = recover_exclusive_clone_mass(batch["ccf_t1"], batch["phylo_adj"]).float().clamp(min=1e-6)
        pred_mass_t1 = outputs["pred_mass_t1"].float().clamp(min=1e-6)
        loss_mass_kl = torch.sum(true_mass_t1 * (torch.log(true_mass_t1) - torch.log(pred_mass_t1)), dim=-1).mean()
        loss_ccf = F.smooth_l1_loss(outputs["pred_ccf_t1"].float(), batch["ccf_t1"].float())

        loss_recon = (
            F.mse_loss(outputs["recon_cells_t0"], batch["cells_t0"])
            + F.mse_loss(outputs["recon_cells_t1_true"], batch["cells_t1"]) + 2.0 * F.mse_loss(outputs["pred_cells_t1"].mean(dim=1), batch["cells_t1"].mean(dim=1))
        )
        loss_wfr = loss_velocity + loss_mass_kl + loss_ccf + self.lambda_recon * loss_recon

        # 2. Phylogenetic Ancestral Precedence Regularizer: max(0, CCF_child - CCF_parent)^2
        if enable_phylo_loss:
            ccf_pred = outputs["pred_ccf_t1"]  # [B, K]
            diff = ccf_pred.unsqueeze(1) - ccf_pred.unsqueeze(2)  # diff[b, p, c] = CCF_c - CCF_p
            violation = F.relu(diff) * batch["phylo_adj"]
            loss_phylo = violation.pow(2).sum(dim=(1, 2)).mean()
        else:
            loss_phylo = loss_wfr * 0.0

        # 3. Non-invasive Plasma ctDNA / Marrow MRD Projection Loss
        has_obs = batch["has_ctdna"].view(-1, 1)
        if has_obs.sum() > 0:
            per_sample_obs = F.smooth_l1_loss(
                outputs["pred_ctdna_t1"], batch["ctdna_obs_t1"], reduction="none"
            ).mean(dim=-1, keepdim=True)
            loss_obs = (per_sample_obs * has_obs).sum() / has_obs.sum().clamp(min=1.0)
        else:
            loss_obs = loss_wfr * 0.0

        # 4. Clinical Progression Risk Loss
        loss_surv = self.cox_partial_likelihood_loss(
            outputs["risk_score"], batch["event_time"], batch["event_observed"]
        )

        total = (
            loss_wfr
            + self.lambda_phylo * loss_phylo
            + self.lambda_obs * loss_obs
            + self.lambda_surv * loss_surv
        )
        return {
            "loss_total": total,
            "loss_wfr": loss_wfr.detach(),
            "loss_phylo": loss_phylo.detach(),
            "loss_obs": loss_obs.detach(),
            "loss_surv": loss_surv.detach(),
        }
