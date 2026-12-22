# Marker Density and Marker Selection Jointly Shape Allele Retention in Conservation Donor Selection for Chinese Indigenous Pigs

Analysis and plotting code accompanying the manuscript:

> **Marker Density and Marker Selection Jointly Shape Allele Retention in Conservation Donor Selection for Chinese Indigenous Pigs**

---

## 1. Public Input Data (Not Redistributed Here)

All analyses use two publicly archived pig SNP genotype collections:

1. **Primary cohort (28 Chinese indigenous pig breeds + 282 commercial reference pigs; PorcineSNP60):**  
   Yang et al. (2017, 2018), *Dryad Digital Repository*: https://doi.org/10.5061/dryad.30tk6
2. **External validation cohort (4 South China populations: BS, DA, SB, TC; PorcineSNP60 / GGP Porcine intersection):**  
   Diao et al. (2019), *figshare*: https://doi.org/10.6084/m9.figshare.7588235.v1

All primary and sensitivity summary tables (`Table S1`–`Table S9`) are provided directly in the manuscript's Supplementary Materials (`Supplementary_Tables.xlsx`). Complete per-fold, per-replicate, and per-individual diagnostic outputs can be reproduced deterministically from the two public archives using the scripts in this repository.

---

## 2. Repository Structure

```text
pig-conservation-donor-selection/
├── README.md
├── LICENSE
├── requirements.txt
├── SHA256SUMS.txt
├── config/
│   └── design.json                         # Three-fold chromosome split & frozen parameters
└── scripts/
    ├── core/                               # QC, three-fold holdout donor selection (R0/R1/R2/R2_tieR1),
    │                                       # exact optimality checks, commercial IBS, high-MAF panels, unit tests
    ├── extended/                           # Standardized 15-candidate pools, high-MAF interaction tests,
    │                                       # carrier loss composition, 840 breed-replicate deficit spread
    └── figures_and_tables/                 # Figure rendering (Figures 1-5, S1-S6) &
                                            # consolidated Supplementary_Tables.xlsx builder
```

---

## 3. Environment and Reproducibility

- **Primary pipeline:** Python 3.13.9, NumPy 2.4.6, pandas 3.0.5, SciPy 1.18.0, Matplotlib 3.11.2, Pillow 13.0.0, openpyxl.
- **Extended checks (`v4_analysis.py`):** Python 3.12.2, NumPy 2.5.3, pandas 2.2.2.
- **Deterministic seeds:** Random marker panels, R2 tie-breaking streams, and bootstrap resamples use deterministic SHA-256 or NumPy PCG64 seeds derived from root seeds `20261202` and `20261221` (see `config/design.json`).

Install dependencies:

```bash
pip install -r requirements.txt
```

### Running from Public Archives

Download the Dryad (`10.5061/dryad.30tk6`) and figshare (`10.6084/m9.figshare.7588235.v1`) archives into a local directory (default `./inputs`, or point `PIG_DATA_ROOT` / `PIG_OUT_DIR` / `PIG_SUP_DIR` environment variables to your local folders), then run:

1. `scripts/core/test_gate1.py` — unit tests for exact random expectation, Nei $H_e$, and optimization invariants.
2. `scripts/core/run_formal.py` -> `scripts/core/summarize_formal.py` -> `scripts/core/commercial_ibs.py` -> `scripts/core/run_maf_panel_sensitivity.py` -> `scripts/core/build_breed_table.py`.
3. `scripts/extended/fixed15.py` -> `scripts/extended/supplement.py` -> `scripts/extended/v4_analysis.py`.
4. `scripts/figures_and_tables/plot_figures.py`, `figure4_v4.py`, `plot_s5_s6.py`, and `build_supplementary_tables.py`.

---

## 4. Integrity Verification

Checksums for all code and configuration files are recorded in `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt
```

## 5. License

Released under the MIT License (see `LICENSE`).
