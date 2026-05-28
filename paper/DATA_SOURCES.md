# Data Sources

## Simulations

The simulation experiments in this repository are based on stepping-stone
demographies generated with `msprime`.

Current scenario metadata included in the repository:

- `metadata/scenarios/stepping_stone_5x5.tsv`

Current main simulation settings reflected in the paper:

- `5 x 5` grid of demes
- `25` demes total
- `50` diploid individuals sampled per deme
- `1250` diploid individuals total
- sequence length `30 Mb`
- recombination rate `1e-8` per bp
- mutation rate `1.25e-8` per bp
- scenarios:
  - `split100`
  - `split200`
  - `split500`
  - `multiepoch`

Simulation generation and preprocessing are handled by:

- `scripts/simulate/generate_truth_from_scenario.py`
- `scripts/simulate/preprocess_truth_to_varset.py`

The paper-scale simulation command lines are collected in the main README under
`Paper Reproduction Tasks`.

## Real Data

The empirical analyses in this repository use phased 1000 Genomes Project Phase
3 data and precomputed Relate outputs.

### A. Relate-derived inputs for eGRM and TSPK

For the real-data `eGRM` and `TSPK` analyses, this repository assumes a
whole-chromosome Relate result is available upstream and then extracts the
target windows from that result.

In the paper workflow, the corresponding real-data Relate results were obtained
from the following Dropbox release:

- `https://www.dropbox.com/scl/fo/4tp6uu0u419e34k15p4j5/h?rlkey=1nu5wd3f9v8n72sbaybx97aeg&e=1&dl=0`

The release path in this repository works from those downloaded Relate outputs
and prepares window-level `.trees` files via:

- `scripts/realdata/prepare_relate_window.py`

This step performs:

- subregion extraction with `RelateExtract`
- `.mut` SNP-index reindexing
- `.anc` tree-position reindexing with overflow-row dropping
- conversion to `.trees` with `RelateFileFormats`

Current real-data window metadata included in the repository:

- `metadata/windows/chr5_windows_4x5mb.tsv`
- `metadata/windows/chr1_windows_4x5mb.tsv`

### B. Genotype inputs for GRM and GRM_LD

For the real-data `GRM` and `GRM_LD` analyses, the source genotype data are the
1000 Genomes Project Phase 3 chromosome BCF files.

The download URLs used in the legacy workflow are recorded in:

- `scripts/step1_download_treeseq_source_chr5.sh`

The release repository includes the corresponding in-repo downloader:

- `scripts/realdata/download_1kgp_phase3_sources.sh`

Key upstream sources include:

- chromosome BCF:
  - `https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/bcf_files/ALL.chr5.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf`
  - `https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/bcf_files/ALL.chr1.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf`
- sample panel:
  - `https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel`
- sample metadata PED:
  - `https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/working/20130606_sample_info/20130606_g1k.ped`

In the legacy project, the real-data GRM/GRM_LD computation was driven by:

- `Compute_matrix/run_1kgp_chr5_grm_4sets.sh`
- `Final_code/3.28/run_grm_grmld_7windows_pca_si_knn.sh`

In the release repository, the corresponding window-level entry point is:

- `scripts/realdata/run_plink_grm_window.py`

To fetch the BCF-side inputs for a specific chromosome inside the release
repository:

- `CHR=5 bash scripts/realdata/download_1kgp_phase3_sources.sh`
- `CHR=1 bash scripts/realdata/download_1kgp_phase3_sources.sh`

### C. Label metadata

The repository currently includes a lightweight label file:

- `metadata/labels/1kgp_phase3_superpopulation.tsv`

This file is convenience metadata for evaluation and is derived from the 1000G
sample panel rather than being a large primary dataset.

The underlying panel source is:

- `https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel`

Related legacy utilities include:

- `scripts/check_1kgp_phase3_chr5_samples.py`
- `scripts/realdata/prepare_label_map.py`

The older project also generated order-matched label files such as
`label_map_ordered.tsv` downstream after validating matrix sample order against
the GRM outputs. Those ordered label maps are downstream derived files, not the
canonical primary data source.

## Included Lightweight Metadata

Included directly in this repository:

- window definitions
- scenario definitions
- lightweight label metadata
- code and workflow wrappers

## Not Stored in Git

Not intended to be committed as regular git-tracked files:

- large `.trees` files
- `.anc/.mut` files
- raw BCFs
- large matrix `.npz` files
- large intermediate results

These larger assets should be downloaded separately or distributed through a
release archive, Zenodo, OSF, or a comparable data host.

## Release Notes

Large release assets, if distributed separately from git, should be linked from
the final repository release page or archival record referenced in the README.
