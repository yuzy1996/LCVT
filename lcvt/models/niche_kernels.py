"""Pluggable Ecological Niche Kernels (v0.3.1): Shared Pan-Cancer Projection + Sparse Physical Topology."""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class NicheLoRADelta(nn.Module):
    """Zero-initialized low-rank niche residual adapter for Few-Shot adaptation without Zero-Shot noise."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 4) -> None:
        super().__init__()
        self.lora_down = nn.Linear(in_dim, rank, bias=False)
        self.lora_up = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_up(self.lora_down(x))


class SolidSpatialBarrierKernel(nn.Module):
    """K_solid: Distance-decayed spatial graph diffusion + contact-inhibition carrying capacity."""

    def __init__(self, latent_dim: int, tme_dim: int, sigma_init: float = 1.2) -> None:
        super().__init__()
        self.log_sigma = nn.Parameter(torch.tensor(sigma_init).log())
        self.log_crowding = nn.Parameter(torch.tensor(0.5).log())
        self.niche_lora = NicheLoRADelta(latent_dim + tme_dim, latent_dim, rank=4)

    def forward(
        self,
        h_local: torch.Tensor,
        raw_inp: torch.Tensor,
        coords: torch.Tensor,
        cell_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        msg = h_local + self.niche_lora(raw_inp)
        dist_sq = torch.cdist(coords.float(), coords.float(), p=2.0).pow(2)
        sigma_sq = torch.exp(self.log_sigma.float() * 2.0).clamp(min=1e-3)
        weights = torch.exp(-dist_sq / (2.0 * sigma_sq))

        if cell_mask is not None:
            m2d = (cell_mask.unsqueeze(1) * cell_mask.unsqueeze(2)).float()
            weights = weights * m2d
            denom_n = cell_mask.float().sum(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            local_density = weights.sum(dim=-1, keepdim=True) / denom_n
        else:
            local_density = weights.mean(dim=-1, keepdim=True)

        crowding_gain = torch.exp(self.log_crowding.float())
        saturation = (1.0 / (1.0 + crowding_gain * local_density)).to(msg.dtype)
        norm_weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)).to(msg.dtype)
        return torch.bmm(norm_weights, msg) * saturation


class MarrowMetaPopulationKernel(nn.Module):
    """K_marrow: Focal bone-marrow stromal niche interaction + global circulating pool."""

    def __init__(self, latent_dim: int, tme_dim: int) -> None:
        super().__init__()
        self.mix_logit = nn.Parameter(torch.tensor(0.2))
        self.niche_lora = NicheLoRADelta(latent_dim + tme_dim, latent_dim, rank=4)

    def forward(
        self,
        h_local: torch.Tensor,
        h_global: torch.Tensor,
        raw_inp: torch.Tensor,
    ) -> torch.Tensor:
        loc = h_local + self.niche_lora(raw_inp)
        gate = torch.sigmoid(self.mix_logit).to(loc.dtype)
        return gate * loc + (1.0 - gate) * h_global


class LymphoidDualCompartmentKernel(nn.Module):
    """K_lymph: Germinal-center follicular neighborhood kernel + inter-lesion circulation."""

    def __init__(self, latent_dim: int, tme_dim: int, sigma_init: float = 1.8) -> None:
        super().__init__()
        self.log_sigma = nn.Parameter(torch.tensor(sigma_init).log())
        self.compartment_alpha = nn.Parameter(torch.tensor(0.6))
        self.niche_lora = NicheLoRADelta(latent_dim + tme_dim, latent_dim, rank=4)

    def forward(
        self,
        h_local: torch.Tensor,
        h_global: torch.Tensor,
        raw_inp: torch.Tensor,
        coords: torch.Tensor,
        cell_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        follicle_msg = h_local + self.niche_lora(raw_inp)
        dist_sq = torch.cdist(coords.float(), coords.float(), p=2.0).pow(2)
        sigma_sq = torch.exp(self.log_sigma.float() * 2.0).clamp(min=1e-3)
        logits = -dist_sq / (2.0 * sigma_sq)
        if cell_mask is not None:
            invalid_col = (cell_mask < 0.5).unsqueeze(1)
            logits = logits.masked_fill(invalid_col, -1e4)
        w_gc = torch.softmax(logits, dim=-1).to(follicle_msg.dtype)

        gc_niche = torch.bmm(w_gc, follicle_msg)
        alpha = torch.sigmoid(self.compartment_alpha).to(follicle_msg.dtype)
        return alpha * gc_niche + (1.0 - alpha) * h_global


class PluggableNicheRouter(nn.Module):
    """Shared-representation + sparse physical topology router for K_solid (0), K_marrow (1), K_lymph (2)."""

    def __init__(self, latent_dim: int, tme_dim: int) -> None:
        super().__init__()
        self.shared_local_proj = nn.Linear(latent_dim + tme_dim, latent_dim)
        self.shared_global_proj = nn.Linear(latent_dim, latent_dim)
        self.out_norm = nn.LayerNorm(latent_dim)

        self.k_solid = SolidSpatialBarrierKernel(latent_dim, tme_dim)
        self.k_marrow = MarrowMetaPopulationKernel(latent_dim, tme_dim)
        self.k_lymph = LymphoidDualCompartmentKernel(latent_dim, tme_dim)

    @staticmethod
    def _masked_mean(z: torch.Tensor, cell_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if cell_mask is None:
            return z.mean(dim=1, keepdim=True)
        w = cell_mask.unsqueeze(-1).to(z.dtype)
        return (z * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp(min=1.0)

    def forward(
        self,
        z: torch.Tensor,
        coords: torch.Tensor,
        tme_ctx: torch.Tensor,
        niche_id: torch.Tensor,
        ablation_mode: str = "none",
        cell_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raw_inp = torch.cat([z, tme_ctx], dim=-1)
        h_local = self.shared_local_proj(raw_inp)

        if ablation_mode == "homogeneous":
            return self.out_norm(F.gelu(h_local))

        z_mean = self._masked_mean(z, cell_mask)
        h_global = self.shared_global_proj(z_mean).expand_as(h_local)

        routed_ids = niche_id.clone()
        if ablation_mode == "swap_solid_to_marrow":
            routed_ids = torch.where(routed_ids == 0, torch.ones_like(routed_ids), routed_ids)
        elif ablation_mode == "swap_solid_to_lymph":
            routed_ids = torch.where(routed_ids == 0, torch.full_like(routed_ids, 2), routed_ids)
        elif ablation_mode == "swap_heme_to_solid":
            routed_ids = torch.zeros_like(routed_ids)
        elif ablation_mode == "force_solid":
            routed_ids = torch.zeros_like(routed_ids)
        elif ablation_mode == "force_marrow":
            routed_ids = torch.ones_like(routed_ids)
        elif ablation_mode == "force_lymph":
            routed_ids = torch.full_like(routed_ids, 2)

        out = torch.empty_like(h_local)
        idx_solid = torch.nonzero(routed_ids == 0, as_tuple=True)[0]
        idx_marrow = torch.nonzero(routed_ids == 1, as_tuple=True)[0]
        idx_lymph = torch.nonzero(routed_ids == 2, as_tuple=True)[0]

        if idx_solid.numel() > 0:
            cm_s = cell_mask[idx_solid] if cell_mask is not None else None
            out[idx_solid] = self.k_solid(h_local[idx_solid], raw_inp[idx_solid], coords[idx_solid], cm_s)
        if idx_marrow.numel() > 0:
            out[idx_marrow] = self.k_marrow(h_local[idx_marrow], h_global[idx_marrow], raw_inp[idx_marrow])
        if idx_lymph.numel() > 0:
            cm_l = cell_mask[idx_lymph] if cell_mask is not None else None
            out[idx_lymph] = self.k_lymph(
                h_local[idx_lymph], h_global[idx_lymph], raw_inp[idx_lymph], coords[idx_lymph], cm_l
            )

        return self.out_norm(out)
