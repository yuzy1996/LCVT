"""Verified Open-Access Dataset Catalog for LCVT across Lymphoma, Myeloma, and Solid Tumors."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and automated download specification for a public cohort."""

    key: str
    tier: str  # "tier_a_lymphoma" | "tier_b_myeloma" | "tier_c_solid" | "tier_d_ground_truth"
    niche_type: str  # "lymph" | "marrow" | "solid"
    source_type: str  # "geo" | "zenodo" | "heidata" | "portal_manual"
    accession: str
    title: str
    modalities: List[str]
    open_access: bool = True
    include_matrix: bool = False
    file_Filter_regex: Optional[str] = None
    notes: str = ""
    extra_urls: List[str] = field(default_factory=list)


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    # ---------------- Tier D: Lineage-Traced Ground Truth (Recommended MVP First Download) ----------------
    "watermelon_pc9": DatasetSpec(
        key="watermelon_pc9",
        tier="tier_d_ground_truth",
        niche_type="solid",
        source_type="geo",
        accession="GSE150949",
        title="Watermelon clonal lineage + proliferation + scRNA-seq under osimertinib (Oren et al., Nature 2021)",
        modalities=["scRNA-seq", "lineage_barcode", "proliferation_reporter", "drug_perturbation"],
        open_access=True,
        notes="Gold-standard ground truth to disentangle Darwinian clonal selection (g_theta) vs plasticity (v_theta).",
    ),
    # ---------------- Tier A: Lymphoma (Circulating-Lymphoid Dual-Compartment Niche) ----------------
    "dlbcl_fl_ecotyper": DatasetSpec(
        key="dlbcl_fl_ecotyper",
        tier="tier_a_lymphoma",
        niche_type="lymph",
        source_type="geo",
        accession="GSE182434",
        title="Steen et al. DLBCL & Follicular Lymphoma (incl. transformed FL) scRNA-seq EcoTyper Atlas",
        modalities=["scRNA-seq", "B_and_TME_paired"],
        open_access=True,
        include_matrix=True,
        notes="Companion series GSE182436 also available; captures malignant B states + follicular immune niches.",
    ),
    "dlbcl_fl_ecotyper_companion": DatasetSpec(
        key="dlbcl_fl_ecotyper_companion",
        tier="tier_a_lymphoma",
        niche_type="lymph",
        source_type="geo",
        accession="GSE182436",
        title="Steen et al. DLBCL & FL EcoTyper Companion Single-Cell Cohort",
        modalities=["scRNA-seq"],
        open_access=True,
        include_matrix=True,
    ),
    "dlbcl_roider_heidata": DatasetSpec(
        key="dlbcl_roider_heidata",
        tier="tier_a_lymphoma",
        niche_type="lymph",
        source_type="heidata",
        accession="doi:10.11588/data/VRJUNV",
        title="Roider et al. DLBCL and Reactive Lymph Node Single-Cell Transcriptomes (heiDATA VRJUNV)",
        modalities=["scRNA-seq", "microenvironment"],
        open_access=True,
        notes="Used jointly with GSE182434 as cross-center lymphoid reference.",
    ),
    "dlbcl_chapuy_clusters": DatasetSpec(
        key="dlbcl_chapuy_clusters",
        tier="tier_a_lymphoma",
        niche_type="lymph",
        source_type="geo",
        accession="GSE98588",
        title="Chapuy et al. Genetically Defined DLBCL Subsets (C1-C5 Clusters) Expression & CNA",
        modalities=["bulk_expression", "genetic_subtypes", "clinical_survival"],
        open_access=True,
        include_matrix=True,
    ),
    "dlbcl_remodlb_trial": DatasetSpec(
        key="dlbcl_remodlb_trial",
        tier="tier_a_lymphoma",
        niche_type="lymph",
        source_type="geo",
        accession="GSE117556",
        title="REMoDL-B Clinical Trial DLBCL Cohort for Survival & Subtype Outcome Calibration",
        modalities=["bulk_expression", "clinical_trial_outcomes"],
        open_access=True,
        include_matrix=True,
    ),
    # ---------------- Tier B: Multiple Myeloma (Bone Marrow Meta-Population Niche) ----------------
    "mm_mgus_smm_progression": DatasetSpec(
        key="mm_mgus_smm_progression",
        tier="tier_b_myeloma",
        niche_type="marrow",
        source_type="geo",
        accession="GSE118900",
        title="Molecular Signatures of MGUS -> SMM -> High-Risk Multiple Myeloma Progression via scRNA-seq",
        modalities=["scRNA-seq", "progression_stages"],
        open_access=True,
        include_matrix=True,
    ),
    "mm_immune_evolution": DatasetSpec(
        key="mm_immune_evolution",
        tier="tier_b_myeloma",
        niche_type="marrow",
        source_type="geo",
        accession="GSE124310",
        title="Zavidij et al. (Nature Cancer 2020) Bone Marrow Immune Microenvironment across MGUS, SMM, and MM",
        modalities=["scRNA-seq", "bone_marrow_immune_niche"],
        open_access=True,
        include_matrix=True,
    ),
    "mm_mrd_heterogeneity": DatasetSpec(
        key="mm_mrd_heterogeneity",
        tier="tier_b_myeloma",
        niche_type="marrow",
        source_type="geo",
        accession="GSE117156",
        title="Ledergor et al. (Nature Medicine 2018) Newly Diagnosed, Asymptomatic, and Post-Therapy MRD Myeloma scRNA-seq",
        modalities=["scRNA-seq", "post_treatment_MRD"],
        open_access=True,
        include_matrix=True,
        notes="Critical cohort for bottleneck/MRD unbalanced optimal transport validation (Ablation A2).",
    ),
    # ---------------- Tier C: Solid Tumors (Spatial Barrier & Multi-Region Evolution Niche) ----------------
    "tracerx_nsclc_evolution": DatasetSpec(
        key="tracerx_nsclc_evolution",
        tier="tier_c_solid",
        niche_type="solid",
        source_type="zenodo",
        accession="7603386",
        title="TRACERx Genomic-Transcriptomic Evolution in Lung Cancer & Metastasis (Processed Trees & CCF Matrices)",
        modalities=["phylogenetic_trees", "CCF_matrices", "multi_region_RNA", "copy_number"],
        open_access=True,
        notes="Updated Zenodo release 10932811 also supported; raw BAMs controlled under EGA EGAS00001002247.",
        extra_urls=["https://zenodo.org/records/10932811"],
    ),
    "tracerx_nsclc_v2": DatasetSpec(
        key="tracerx_nsclc_v2",
        tier="tier_c_solid",
        niche_type="solid",
        source_type="zenodo",
        accession="10932811",
        title="TRACERx Lung Evolution Updated Processed Data & Analysis Package",
        modalities=["phylogenetic_trees", "CCF_matrices", "transcriptomics"],
        open_access=True,
    ),
}


def list_datasets(tier: Optional[str] = None, niche_type: Optional[str] = None) -> List[DatasetSpec]:
    """Return filtered dataset specifications."""
    specs = list(DATASET_REGISTRY.values())
    if tier is not None:
        specs = [s for s in specs if s.tier == tier]
    if niche_type is not None:
        specs = [s for s in specs if s.niche_type == niche_type]
    return specs
