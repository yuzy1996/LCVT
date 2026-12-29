"""Synthetic multi-niche benchmark generator mirroring solid barriers vs hematologic niches."""

from typing import List, Tuple

import torch

from lcvt.data.schema import ClonalCohortSample, MultiNicheDataset


def _make_tree_adjacency(k_clones: int, generator: torch.Generator) -> torch.Tensor:
    """Create a valid rooted phylogenetic tree adjacency (ancestor -> descendant)."""
    adj = torch.zeros((k_clones, k_clones), dtype=torch.float32)
    for child in range(1, k_clones):
        parent = int(torch.randint(0, child, (1,), generator=generator).item())
        adj[parent, child] = 1.0
    return adj


def _transitive_closure(adj: torch.Tensor) -> torch.Tensor:
    """Compute reachability matrix so parent CCF >= sum/individual descendant CCF constraints hold."""
    k = adj.shape[0]
    reach = adj.clone()
    for m in range(k):
        for i in range(k):
            for j in range(k):
                if reach[i, m] > 0 and reach[m, j] > 0:
                    reach[i, j] = 1.0
    return reach


def generate_synthetic_benchmark(
    n_samples_per_niche: int = 24,
    n_cells: int = 128,
    gene_dim: int = 64,
    k_clones: int = 5,
    tme_dim: int = 16,
    phylo_dim: int = 12,
    treat_dim: int = 8,
    seed: int = 42,
) -> Tuple[MultiNicheDataset, MultiNicheDataset]:
    """Generate realistic multi-niche train & test cohorts with distinct ecological physics.

    - Solid ('NSCLC'): strong spatial clustering + contact inhibition dampens clonal sweep speed.
    - Marrow ('MM'): diffuse patchy niche + rapid resistant subclone outgrowth under therapy.
    - Lymph ('DLBCL'): dual-compartment follicular cluster + high ctDNA concordance.
    """
    gen = torch.Generator().manual_seed(seed)
    niche_configs = [
        ("solid", "NSCLC", 0.35),   # Spatial barrier dampens sweep
        ("marrow", "MM", 0.85),     # Meta-population rapid marrow sweep
        ("lymph", "DLBCL", 0.65),   # Dual-compartment moderate-high sweep
    ]

    all_train: List[ClonalCohortSample] = []
    all_test: List[ClonalCohortSample] = []

    for niche_type, cancer_label, sweep_gain in niche_configs:
        total = n_samples_per_niche * 2
        for idx in range(total):
            adj = _make_tree_adjacency(k_clones, gen)
            reach = _transitive_closure(adj)

            phylo_feat = torch.randn((k_clones, phylo_dim), generator=gen)
            treat_vec = torch.rand((treat_dim,), generator=gen)
            delta_t = float(0.5 + torch.rand((1,), generator=gen).item())

            # Baseline subclone composition (monotone along tree)
            raw_mass_t0 = torch.softmax(torch.randn((k_clones,), generator=gen), dim=0)
            clone_ids = torch.multinomial(raw_mass_t0, num_samples=n_cells, replacement=True, generator=gen)

            # Spatial / ecological coordinates
            clone_centers = torch.randn((k_clones, 2), generator=gen) * (2.5 if niche_type == "solid" else 0.7)
            coords_t0 = clone_centers[clone_ids] + 0.35 * torch.randn((n_cells, 2), generator=gen)
            tme_t0 = torch.randn((n_cells, tme_dim), generator=gen)

            # Baseline cell states conditioned on clone + microenvironment
            clone_signatures = torch.randn((k_clones, gene_dim), generator=gen) * 0.8
            cells_t0 = clone_signatures[clone_ids] + 0.25 * torch.randn((n_cells, gene_dim), generator=gen)

            # Niche-modulated clonal growth rate under treatment
            intrinsic_fitness = phylo_feat[:, :4].mean(dim=-1) + 0.6 * treat_vec[:k_clones].mean()
            log_growth = sweep_gain * delta_t * intrinsic_fitness
            raw_mass_t1 = torch.softmax( torch.log(raw_mass_t0 + 1e-6) + log_growth, dim=0 )

            # Tree-inclusive CCF (a parent mutation is carried by itself + all descendants)
            eye = torch.eye(k_clones)
            inclusive = torch.clamp(eye + reach, max=1.0)
            ccf_t0 = torch.matmul(inclusive, raw_mass_t0)
            ccf_t1 = torch.matmul(inclusive, raw_mass_t1)

            # Phenotypic plasticity shift (persister program under drug pressure)
            plasticity_shift = 0.4 * delta_t * torch.tanh(cells_t0[:, :gene_dim] * 0.2 + treat_vec[0])
            clone_ids_t1 = torch.multinomial(raw_mass_t1, num_samples=n_cells, replacement=True, generator=gen)
            cells_t1 = clone_signatures[clone_ids_t1] + plasticity_shift + 0.2 * torch.randn((n_cells, gene_dim), generator=gen)

            # Plasma ctDNA / MRD observation (higher fidelity in lymph/marrow, noisier in solid)
            shedding_noise = 0.03 if niche_type in ("lymph", "marrow") else 0.08
            ctdna_obs = torch.clamp(ccf_t1 + shedding_noise * torch.randn((k_clones,), generator=gen), 0.0, 1.0)

            # Clinical time-to-progression inversely linked to max resistant outgrowth
            max_outgrowth = float((raw_mass_t1 - raw_mass_t0).max().item())
            event_time = max(1.5, 24.0 * (1.0 - 1.4 * max_outgrowth) + float(torch.randn((1,), generator=gen).item()))
            event_observed = 1 if max_outgrowth > 0.08 else 0

            sample = ClonalCohortSample(
                cells_t0=cells_t0,
                clone_ids_t0=clone_ids,
                coords_t0=coords_t0,
                tme_context_t0=tme_t0,
                cells_t1=cells_t1,
                ccf_t0=ccf_t0,
                ccf_t1=ccf_t1,
                phylo_adj=adj,
                phylo_features=phylo_feat,
                treatment_vec=treat_vec,
                delta_t=delta_t,
                ctdna_obs_t1=ctdna_obs,
                has_ctdna=True,
                event_time=event_time,
                event_observed=event_observed,
                niche_type=niche_type,
                cancer_label=cancer_label,
                sample_id=f"{cancer_label}_{idx:03d}",
            )
            if idx < n_samples_per_niche:
                all_train.append(sample)
            else:
                all_test.append(sample)

    return MultiNicheDataset(all_train), MultiNicheDataset(all_test)
