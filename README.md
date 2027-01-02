# LCVT — Lineage-Constrained Virtual Tumor

Official PyTorch implementation, mathematical unit tests, and real-data benchmark pipeline accompanying the ISMB/ECCB 2027 Proceedings (*Bioinformatics*) manuscript:

> **Lineage-constrained modeling of tumor evolution under therapeutic selection**  
> Zhangyi Yu (ORCID: `0009-0009-6697-2279`, `yzyyu66@gmail.com`) and Shuye Liu (`liushuye@whu.edu.cn`), Wuhan University.

## Core Modules

- `lcvt/models/cone_dykstra.py`: Exact Euclidean orthogonal Dykstra projection onto the rooted somatic phylogenetic cone $\mathcal{C}(T)$ (`project_onto_somatic_cone_dykstra`), strict reverse-topological ordering, and closed-loop ctDNA assimilation (`assimilate_ctdna_with_truncal_anchor`).
- `lcvt/models/encoders.py`: Repeated-squaring DAG reachability (`compute_reachability_mask`), exact transitive reduction (`transitive_reduction_dag`), ancestor-masked phylogenetic Transformer, and covariate encoders.
- `lcvt/models/wfr_flow.py`: Entropic log-Sinkhorn minibatch optimal-transport conditional flow matching ($v_\theta$) coupled to cone-constrained discrete replicator clonal dynamics ($g_\theta$).
- `lcvt/baselines.py`: External PyTorch baselines (`LinearReplicatorODE`, `PanCancerMeanShiftMLP`, `BalancedSinkhornOTCFM`, `UnconstrainedWFRCFM`).
- `lcvt/anndata_api.py`: Optional `scverse`/`AnnData` (`.h5ad`) inference bridge (`LCVTAnnDataBridge`).

## Installation & Unit Tests

```bash
git clone https://github.com/yuzy1996/LCVT.git
cd LCVT
pip install -e ".[test]"
pytest -v tests/test_lcvt_v031.py
```

## Reproducing Real-Data Benchmarks

All benchmark CSV tables reported in the manuscript and Supplementary Information are locked in `results_real/*.csv` and reproduced from primary public data:

1. Download **TRACERx-421** phylogenetic trees and clinical tables from Zenodo (`10.5281/zenodo.7683605`) and **Watermelon** barcoded PC9 scRNA-seq from NCBI GEO (`GSE150949`) into a local directory `<RAW_DIR>`.
2. Build strictly donor-, barcode-, and biological-replicate-disjoint benchmark splits:
   ```bash
   python scripts/build_real_benchmarks.py --raw-dir <RAW_DIR> --out-dir <PROC_DIR>
   ```
3. Run all four real-data benchmark tracks (Track 1: 387-tumor / 1,396-region Dykstra audit; Track 2: 116 held-out TRACERx-421 patients, topology falsification, real CONIPHER `alt_trees` ensemble, and real DFS/OS survival; Track 3: low-SNR clinical ctDNA assimilation; Track 4: Watermelon `Rep1->Rep2` and `D0->D14` longitudinal barcoded scRNA-seq):
   ```bash
   python scripts/run_real_benchmarks.py --data-dir <PROC_DIR> --out-dir results_real
   python scripts/run_real_discoveries.py --raw-dir <RAW_DIR> --data-dir <PROC_DIR> --out-dir results_real
   ```

> **Strict real-data policy:** `lcvt/data/preprocess_real.py` raises `ValueError` if observed clone labels or phylogenetic edges are missing; no synthetic clone fallback or placeholder survival labels are permitted in real-cohort preprocessing.

## License

MIT License (see `LICENSE`).
