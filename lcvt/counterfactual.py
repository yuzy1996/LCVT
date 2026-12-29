"""Calibrated Digital-Twin Drug-Switching Simulator (v0.3.2): Clean Neural vs Hybrid PK/PD Decoupling."""

from dataclasses import dataclass
from typing import Dict, List
import torch
from lcvt.models.encoders import compute_reachability_mask
from lcvt.models.lcvt_model import LCVTModel
from lcvt.models.wfr_flow import recover_exclusive_clone_mass


@dataclass(frozen=True)
class RegimenArm:
    name: str
    regimen_vec: List[float]
    biomarker_channel_weights: Dict[int, float]
    baseline_cytotoxic_offset: float = 0.0
    description: str = ""


class CounterfactualDrugSimulator:
    """Hybrid neural-mechanistic in-silico drug-switching simulator.

    At `mechanism_prior_scale == 0.0`, BOTH `baseline_cytotoxic_offset` AND
    `biomarker_channel_weights` are strictly zeroed so rollouts reflect pure
    neural `TreatmentEncoder` extrapolation without manual arm offsets.
    """

    def __init__(self, model: LCVTModel, device: torch.device) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def simulate_arm(
        self,
        batch: Dict[str, torch.Tensor],
        arm: RegimenArm,
        horizon_steps: int = 2,
        step_dt: float = 0.75,
        mechanism_prior_scale: float = 1.0,
    ) -> Dict[str, float]:
        b_dev = {k: v.to(self.device) for k, v in batch.items()}
        bsz, k_clones = b_dev["ccf_t0"].shape
        reg_t = torch.tensor(arm.regimen_vec, dtype=torch.float32, device=self.device).unsqueeze(0).expand(bsz, -1)
        dt_t = torch.full((bsz,), step_dt, dtype=torch.float32, device=self.device)

        curr_cells = b_dev["cells_t0"]
        curr_ccf = b_dev["ccf_t0"]
        init_ccf = curr_ccf.clone()
        phylo_adj = b_dev["phylo_adj"]
        phylo_feat = b_dev["phylo_features"]
        reach = compute_reachability_mask(phylo_adj.float())
        burden = torch.ones((bsz,), dtype=torch.float32, device=self.device)
        last_net_rate = torch.zeros_like(curr_ccf)

        for _ in range(horizon_steps):
            step_batch = dict(b_dev)
            step_batch["cells_t0"] = curr_cells
            step_batch["cells_t1"] = curr_cells
            step_batch["ccf_t0"] = curr_ccf
            step_batch["treatment_vec"] = reg_t
            step_batch["delta_t"] = dt_t

            out = self.model(step_batch)
            g_net_rate = out["g_clone"].float()

            # Scale BOTH baseline cytotoxic offset and biomarker target weights by mechanism_prior_scale
            # so mechanism_prior_scale == 0.0 is strictly pure neural TreatmentEncoder extrapolation!
            mech_kill = torch.full_like(g_net_rate, mechanism_prior_scale * arm.baseline_cytotoxic_offset)
            if mechanism_prior_scale > 0.0:
                for ch_idx, coeff in arm.biomarker_channel_weights.items():
                    if 0 <= ch_idx < phylo_feat.shape[-1]:
                        mech_kill = mech_kill + (mechanism_prior_scale * coeff) * phylo_feat[:, :, ch_idx].float()

            net_rate = g_net_rate + mech_kill
            last_net_rate = net_rate
            excl_mass = recover_exclusive_clone_mass(curr_ccf, phylo_adj).float()
            unnorm_mass = excl_mass * torch.exp(step_dt * net_rate)
            mass_ratio = unnorm_mass.sum(dim=-1).clamp(min=1e-4, max=20.0)
            burden = burden * mass_ratio

            new_mass = unnorm_mass / unnorm_mass.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            curr_ccf = torch.bmm(reach, new_mass.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
            curr_cells = out["pred_cells_t1"]

        final_mass = recover_exclusive_clone_mass(curr_ccf, phylo_adj).float()
        max_sub = final_mass[:, 1:].max(dim=-1).values if k_clones > 1 else final_mass[:, 0]
        entropy = -torch.sum(final_mass * torch.log(final_mass.clamp(min=1e-6)), dim=-1)

        # Uncentered trained Cox risk_head (capped to [-3, 3] for numerical stability) + log burden
        cox_hazard = self.model.wfr_flow.obs_head.compute_clinical_risk(
            curr_ccf.float(), init_ccf.float(), last_net_rate
        ).float().clamp(-3.0, 3.0)
        relapse_prob = torch.sigmoid(0.35 * cox_hazard + 1.5 * torch.log(burden.clamp(min=1e-3)) + 1.0 * (max_sub - 0.45))

        q25, q75 = torch.quantile(burden, torch.tensor([0.25, 0.75], device=self.device))
        return {
            "Relative_Tumor_Burden": round(float(burden.mean().item()), 4),
            "Burden_IQR_Low": round(float(q25.item()), 4),
            "Burden_IQR_High": round(float(q75.item()), 4),
            "Deep_Response_Rate(Burden<0.5)": round(float((burden < 0.5).float().mean().item()), 4),
            "Max_Resistant_Subclone_Share": round(float(max_sub.mean().item()), 4),
            "PostSwitch_Clonal_Entropy": round(float(entropy.mean().item()), 4),
            "Predicted_Relapse_Risk": round(float(relapse_prob.mean().item()), 4),
        }
