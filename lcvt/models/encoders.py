"""Dual-scale encoders (v0.3): Virtual Cell LoRA Adapter, DAG Transitive Reduction, and Regimen Encoder."""

import torch
import torch.nn as nn


def compute_reachability_mask(phylo_adj: torch.Tensor) -> torch.Tensor:
    """Compute transitive ancestor-or-self binary mask from adjacency `[B, K, K]`.

    Returns `inclusive_mask: [B, K, K]` where `mask[b, p, c] == 1` iff clone `p`
    is clone `c` or an ancestor of clone `c`.
    """
    bsz, k_clones, _ = phylo_adj.shape
    eye = torch.eye(k_clones, device=phylo_adj.device, dtype=phylo_adj.dtype).unsqueeze(0).expand(bsz, -1, -1)
    clean_adj = (phylo_adj > 0.5).to(phylo_adj.dtype) * (1.0 - eye)
    reach = torch.clamp(eye + clean_adj, max=1.0)
    n_iters = max(1, (k_clones - 1).bit_length())
    for _ in range(n_iters):
        reach = torch.clamp(torch.bmm(reach, reach), max=1.0)
    return reach


def transitive_reduction_dag(phylo_adj: torch.Tensor) -> torch.Tensor:
    """Strip redundant multi-hop shortcut edges from a somatic phylogenetic DAG `[B, K, K]`.

    Ensures `adj_direct[b, p, c] == 1` iff `p -> c` is an immediate parent-child edge
    with no intermediate clone `m` (`p ->+ m ->+ c`), preventing double-subtraction
    in exclusive clonal mass recovery on multi-region TRACERx graphs.
    """
    bsz, k_clones, _ = phylo_adj.shape
    eye = torch.eye(k_clones, device=phylo_adj.device, dtype=phylo_adj.dtype).unsqueeze(0).expand(bsz, -1, -1)
    adj_bin = (phylo_adj > 0.5).to(phylo_adj.dtype) * (1.0 - eye)
    reach = compute_reachability_mask(adj_bin)
    strict_reach = torch.clamp(reach - eye, min=0.0)
    # Path of length >= 2 exists iff (strict_reach @ strict_reach)[p, c] > 0
    indirect = (torch.bmm(strict_reach.float(), strict_reach.float()) > 0.5).to(phylo_adj.dtype)
    return adj_bin * (1.0 - indirect)


class VirtualCellAdapter(nn.Module):
    """Maps HVG expression or pretrained scFM embeddings (`scGPT` / `Geneformer`) to phenotype latent `z`."""

    def __init__(self, gene_dim: int, latent_dim: int, lora_rank: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.base_proj = nn.Linear(gene_dim, latent_dim)
        self.lora_down = nn.Linear(gene_dim, lora_rank, bias=False)
        self.lora_up = nn.Linear(lora_rank, latent_dim, bias=False)
        nn.init.zeros_(self.lora_up.weight)

        self.norm = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, gene_dim),
        )

    def encode(self, cells: torch.Tensor) -> torch.Tensor:
        """Encode `[B, N, G]` -> `[B, N, D]`."""
        h = self.norm(self.base_proj(cells) + self.lora_up(self.lora_down(cells)))
        return h + self.mlp(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode `[B, N, D]` -> `[B, N, G]`."""
        return self.decoder(z)


class PhylogeneticDAGEncoder(nn.Module):
    """Ancestor-masked Transformer over somatic phylogenetic trees `[B, K, K]`."""

    def __init__(self, phylo_dim: int, latent_dim: int, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.in_proj = nn.Linear(phylo_dim, latent_dim)
        self.layers = nn.ModuleList(
            [
                nn.MultiheadAttention(embed_dim=latent_dim, num_heads=n_heads, dropout=0.1, batch_first=True)
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(n_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(latent_dim, latent_dim * 2),
                    nn.GELU(),
                    nn.Linear(latent_dim * 2, latent_dim),
                )
                for _ in range(n_layers)
            ]
        )
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(n_layers)])
        self.n_heads = n_heads

    def forward(self, phylo_features: torch.Tensor, phylo_adj: torch.Tensor) -> torch.Tensor:
        bsz, k_clones, _ = phylo_features.shape
        h = self.in_proj(phylo_features)

        reach = compute_reachability_mask(phylo_adj)
        anc_allowed = reach.transpose(1, 2) > 0.5
        attn_disallow = (~anc_allowed).unsqueeze(1).expand(bsz, self.n_heads, k_clones, k_clones)
        attn_disallow = attn_disallow.reshape(bsz * self.n_heads, k_clones, k_clones)

        for attn, norm1, ffn, norm2 in zip(self.layers, self.norms, self.ffns, self.ffn_norms):
            attn_out, _ = attn(h, h, h, attn_mask=attn_disallow, need_weights=False)
            h = norm1(h + attn_out)
            h = norm2(h + ffn(h))
        return h


class TreatmentEncoder(nn.Module):
    """Encodes drug/immunotherapy regimen vector and normalized exposure interval."""

    def __init__(self, treat_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(treat_dim + 1, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, treatment_vec: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([treatment_vec, delta_t.unsqueeze(-1)], dim=-1)
        return self.net(inp)
