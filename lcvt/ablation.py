"""Declarative configuration builder for the 6 orthogonal LCVT ablation studies (A1-A6)."""

from dataclasses import replace
from typing import Dict, Tuple

from lcvt.models.lcvt_model import LCVTConfig


ABLATION_SUITE: Dict[str, str] = {
    "full_lcvt": "Full LCVT (Phylogeny + Unbalanced WFR + Pluggable Niche Kernels + Open-Loop)",
    "full_lcvt_assimilated": "Full LCVT + Closed-Loop Longitudinal ctDNA/MRD Assimilation (A6 Closed-Loop)",
    "A1_no_phylo": "Ablation A1a: w/o Phylogenetic Tree & Clone Features",
    "A1b_no_tree_keep_feat": "Ablation A1b: w/o Tree Topology/Cone (Retaining Clone Genomic Features)",
    "A2_balanced_ot": "Ablation A2: Balanced Flow Matching / Plasticity Only (g_theta = 0)",
    "A3_homogeneous_niche": "Ablation A3a: Homogeneous Niche-Agnostic MLP Kernel",
    "A3_swap_solid_to_marrow": "Ablation A3b: Force Well-Mixed Marrow Kernel onto Solid Spatial Tumors",
    "A4_selection_only": "Ablation A4a: Darwinian Selection Only (freeze plasticity v_theta = 0)",
    "A4_plasticity_only": "Ablation A4b: Phenotypic Plasticity Only (freeze selection g_theta = 0)",
    "A5_single_cancer_scratch": "Ablation A5: Single-Cancer Scratch Training (w/o Cross-Cancer Pretraining)",
    "A6_open_loop_vs_closed": "Ablation A6: Open-Loop Baseline Extrapolation (w/o ctDNA Assimilation)",
}


def build_ablation_config(base_cfg: LCVTConfig, variant: str) -> Tuple[LCVTConfig, bool]:
    """Return `(modified_LCVTConfig, enable_phylo_loss)` for a named ablation variant."""
    if variant not in ABLATION_SUITE:
        raise KeyError(f"Unknown ablation '{variant}'. Valid keys: {list(ABLATION_SUITE.keys())}")

    if variant == "full_lcvt" or variant == "A6_open_loop_vs_closed" or variant == "A5_single_cancer_scratch":
        return replace(base_cfg, use_ctdna_assimilation=False), True
    if variant == "full_lcvt_assimilated":
        return replace(base_cfg, use_ctdna_assimilation=True), True
    if variant == "A1_no_phylo":
        return replace(base_cfg, use_phylo_prior=False, keep_phylo_features_without_tree=False), False
    if variant == "A1b_no_tree_keep_feat":
        return replace(base_cfg, use_phylo_prior=False, keep_phylo_features_without_tree=True), False
    if variant == "A2_balanced_ot":
        return replace(base_cfg, balanced_ot=True), True
    if variant == "A3_homogeneous_niche":
        return replace(base_cfg, niche_ablation_mode="homogeneous"), True
    if variant == "A3_swap_solid_to_marrow":
        return replace(base_cfg, niche_ablation_mode="swap_solid_to_marrow"), True
    if variant == "A4_selection_only":
        return replace(base_cfg, freeze_plasticity=True), True
    if variant == "A4_plasticity_only":
        return replace(base_cfg, freeze_selection=True), True

    return base_cfg, True
