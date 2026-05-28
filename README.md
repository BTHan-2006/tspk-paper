# TSPK: Time-Sliced Partition Kernel

Code repository for the paper:

Time-resolved genealogical kernels reveal population
structure

Authors:

Boting Han and Xinyue Wang


## Overview

This repository contains the code used to compute and evaluate the
Time-Sliced Partition Kernel (`TSPK`) from dated tree sequences, together with
the baseline matrix workflows used in the paper:

- `TSPK`
- `eGRM`
- `GRM`
- `GRM_LD`

The repository is organized around the main computational workflows needed for
the paper:

- simulation-based experiments
- real-data window analyses
- matrix evaluation with `PCA`, `SI`, and `KNN`

This repository includes the main code paths, metadata files, wrapper scripts,
and a minimal end-to-end smoke test. The workflows have been syntax-checked
and smoke-tested in the existing environment. 

## What Is Included

- reusable source code under `src/`
- runnable wrappers under `scripts/`
- window, label, and scenario metadata under `metadata/`
- a minimal simulation example under `examples/tiny_simulation/`
- a smoke test under `tests/smoke/`

## Repository Layout

```text
tspk-paper/
  README.md
  LICENSE
  environment.yml
  examples/
  metadata/
  paper/
  scripts/
  src/
  tests/
```

Main directories:

- `src/`: reusable Python modules for `TSPK`, `eGRM`, `GRM`, evaluation, and ARG utilities
- `scripts/reproduce_main/`: main matrix-construction and evaluation entry points
- `scripts/realdata/`: wrappers for real-data window analyses
- `scripts/simulate/`: wrappers for simulation workflows
- `scripts/reproduce_supp/`: supplementary reproduction scripts
- `metadata/windows/`: predefined genomic windows
- `metadata/labels/`: label files used in evaluation
- `metadata/scenarios/`: simulation scenario definitions
- `paper/`: paper-related notes such as data sources
- `examples/`: minimal runnable examples
- `tests/`: smoke tests

## Environment Setup

Create the conda environment from this repository:

```bash
conda env create -f environment.yml
conda activate tspk-paper
```




## External Software

Some workflows require external command-line tools that are not bundled in
`environment.yml`.

Expected external tools include:

- `plink2` (`2.0.0-a.6.9`)
- `bcftools` (`1.19`)
- `egrm` (`0.1`)
- `Relate`, `RelateExtract`, and `RelateFileFormats`
  - used here as a local development build from a Relate source checkout dated
    `2025-09`
  - the executables used in this project were built on `2025-09-10`
  - the executables do not expose a semantic version string via `--help`, so no
    stable release number is reported in this README

The release scripts expect the Relate-family tools to be available on `PATH`
or passed explicitly by absolute path.

Official sources:

- `egrm` source repository: `https://github.com/Ephraim-usc/egrm`
- documentation: `https://myersgroup.github.io/relate/`
- source repository: `https://github.com/MyersGroup/relate`

## Main Entry Points

Core modules:

- `src/tspk/`
- `src/egrm/`
- `src/grm/`
- `src/metrics/`
- `src/arg_utils/`

Main wrappers:

- `scripts/reproduce_main/compute_tspk_from_trees.py`
- `scripts/reproduce_main/compute_egrm_from_trees.py`
- `scripts/reproduce_main/convert_plink_grm_to_npz.py`
- `scripts/reproduce_main/evaluate_kernel_npz.py`
- `scripts/reproduce_main/reindex_relate_outputs.py`

Real-data wrappers:

- `scripts/realdata/download_1kgp_phase3_sources.sh`
- `scripts/realdata/prepare_label_map.py`
- `scripts/realdata/prepare_relate_window.py`
- `scripts/realdata/compute_tspk_window.py`
- `scripts/realdata/compute_egrm_window.py`
- `scripts/realdata/run_plink_grm_window.py`
- `scripts/realdata/evaluate_windows_from_tsv.py`
- `scripts/realdata/run_chr5_4windows_pipeline.py`
- `scripts/realdata/run_chr1_4windows_pipeline.py`

Simulation wrappers:

- `scripts/simulate/generate_truth_from_scenario.py`
- `scripts/simulate/preprocess_truth_to_varset.py`
- `scripts/simulate/prepare_truth_labels.py`
- `scripts/simulate/run_grm_from_truth.py`
- `scripts/simulate/run_relate_from_truth.py`
- `scripts/simulate/run_simulation_pipeline.py`
- `scripts/simulate/evaluate_simulation_run.py`
- `scripts/simulate/run_simulation_eval_batch.py`

Supplementary wrappers:

- `scripts/reproduce_supp/run_freq_weight_ablation_batch.py`
- `scripts/reproduce_supp/evaluate_freq_weight_ablation.py`
- `scripts/reproduce_supp/run_tau_ratio_sweep_batch.py`
- `scripts/reproduce_supp/evaluate_tau_ratio_sweep.py`
- `scripts/reproduce_supp/run_tsinfer_tsdate_compare_batch.py`
- `scripts/reproduce_supp/evaluate_tsinfer_tsdate_compare.py`
- `scripts/reproduce_supp/run_chr5_subwindow_tspk_sweep.py`
- `scripts/reproduce_supp/run_properties_bridge_seed_batch.py`
- `scripts/reproduce_supp/merge_properties_bridge_results.py`

## Included Metadata

Included metadata files:

- `metadata/windows/chr5_windows_4x5mb.tsv`
- `metadata/windows/chr1_windows_4x5mb.tsv`
- `metadata/labels/1kgp_phase3_superpopulation.tsv`
- `metadata/scenarios/stepping_stone_5x5.tsv`

## Quick Start

### 1. Run the minimal smoke test

```bash
bash tests/smoke/run_tiny_pipeline_smoke.sh
```

This smoke test runs a compact end-to-end workflow covering:

- truth tree-sequence generation
- observed-variant preprocessing
- `GRM`
- `GRM_LD`
- `eGRM`
- `TSPK`
- `PCA`, `SI`, and `KNN` evaluation

The packaged smoke workflow has been run successfully in exsiting environment.

### 2. Compute TSPK from one tree sequence

```bash
python scripts/reproduce_main/compute_tspk_from_trees.py \
  --tree path/to/window.trees \
  --out_npz results/K_tspk.npz \
  --B 32 \
  --tmax inf \
  --tmax_mode fixed \
  --tau_ratio 0.25 \
  --sample_mode pair
```

### 3. Compute eGRM from one tree sequence

```bash
python scripts/reproduce_main/compute_egrm_from_trees.py \
  --tree path/to/window.trees \
  --out_dir results/egrm \
  --prefix window_name \
  --times inf \
  --diploid_mode pair
```

### 4. Convert PLINK output to repository `.npz` format

```bash
python scripts/reproduce_main/convert_plink_grm_to_npz.py \
  --plink_prefix path/to/plink_out_prefix \
  --out_npz results/K_grm_chr5_sub_1_5000000.npz
```

### 5. Evaluate one matrix

```bash
python scripts/reproduce_main/evaluate_kernel_npz.py \
  --matrix_npz results/K_tspk.npz \
  --label_tsv metadata/labels/1kgp_phase3_superpopulation.tsv \
  --label_col superpopulation \
  --out_json results/K_tspk.metrics.json \
  --dim_main 10 \
  --si_k 30 \
  --knn_k 30
```

## Reproducing Main Analyses

### Real-data analyses

This repository contains wrappers for window-based real-data analyses.

For chromosome 5, the main pipeline entry point is:

- `scripts/realdata/run_chr5_4windows_pipeline.py`

For chromosome 1, the matching entry point is:

- `scripts/realdata/run_chr1_4windows_pipeline.py`

When starting from a whole-chromosome Relate result, the repository prepares
window-level `.trees` files via:

- `scripts/realdata/prepare_relate_window.py`

When preparing evaluation labels from the 1000G sample panel, the release path
can build a lightweight label TSV via:

- `scripts/realdata/prepare_label_map.py`

The `chr5` windows used in this release are:

- `1-5 Mb`
- `12-17 Mb`
- `88-93 Mb`
- `164-169 Mb`

The matrix families included in this release are:

- `GRM`
- `GRM_LD`
- `eGRM`
- `TSPK`

In the real-data analyses, these names correspond to the paper terminology as
follows:

- `GRM`: the genotype-based GRM baseline
- `GRM_LD`: the LD-pruned GRM baseline
- `eGRM`: the genealogy-based expected GRM baseline
- `TSPK`: the Time-Sliced Partition Kernel introduced in this paper

Example command for chromosome 5:

```bash
python scripts/realdata/run_chr5_4windows_pipeline.py \
  --out_root Results/chr5_release \
  --bcf path/to/ALL.chr5.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf \
  --prepare_relate_windows \
  --relate_prefix path/to/1000GP_Phase3_mask_prene_chr5 \
  --methods grm grm_ld egrm tspk
```

Example command for chromosome 1:

```bash
python scripts/realdata/run_chr1_4windows_pipeline.py \
  --out_root Results/chr1_release \
  --bcf path/to/ALL.chr1.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf \
  --prepare_relate_windows \
  --relate_prefix path/to/1000GP_Phase3_mask_prene_chr1 \
  --methods grm grm_ld egrm tspk
```

The `path/to/...` fragments above are placeholders. Replace them with local
paths to your downloaded BCF files and unpacked whole-chromosome Relate
prefixes before running.

### Simulation analyses

This repository contains wrappers for the main stepping-stone simulation
workflow.

Main simulation entry points:

- `scripts/simulate/generate_truth_from_scenario.py`
- `scripts/simulate/preprocess_truth_to_varset.py`
- `scripts/simulate/prepare_truth_labels.py`
- `scripts/simulate/run_grm_from_truth.py`
- `scripts/simulate/run_relate_from_truth.py`
- `scripts/simulate/run_simulation_pipeline.py`
- `scripts/simulate/evaluate_simulation_run.py`
- `scripts/simulate/run_simulation_eval_batch.py`

Included scenario metadata:

- `metadata/scenarios/stepping_stone_5x5.tsv`

Code names used in the simulation pipeline are aligned with the paper as
follows:

- `GRM_all`: the oracle GRM computed from all segregating sites in simulation
- `GRM_obs`: the GRM computed from the sampled observed markers after the
  preprocessing step
- `egrm_times` / `alim`: eGRM horizon cutoffs; finite values correspond to
  time-restricted eGRM and `inf` corresponds to full-horizon eGRM
- `tspk_tmax_list` / `tmax`: TSPK horizon cutoffs; finite values correspond to
  time-restricted TSPK and `inf` corresponds to full-horizon TSPK
- `tau_ratio`: the sensitivity-analysis parameter corresponding to
  \(k = \tau / t_{max}\) in the manuscript

The simulation pipeline supports:

- oracle GRM (`GRM_all` in code)
- observed-marker GRM (`GRM_obs` in code)
- optional internal subsets (`GRM_common`, `GRM_rare`, and `GRM_obs_ldpruned`)
- `eGRM` over multiple horizon cutoffs (`alim` / `egrm_times`)
- `TSPK` over multiple horizon cutoffs (`tmax` / `tspk_tmax_list`)

Example command for one simulation run:

```bash
python scripts/simulate/run_simulation_pipeline.py \
  --scenario split100 \
  --seed 2011 \
  --out_root Results/Sim_SS5x5_release
```

Example command to evaluate one finished run:

```bash
python scripts/simulate/evaluate_simulation_run.py \
  --base_dir Results/Sim_SS5x5_release/split100/seed2011
```

Example command to evaluate the standard four scenarios across five seeds:

```bash
python scripts/simulate/run_simulation_eval_batch.py \
  --out_root Results/Sim_SS5x5_release
```

## Paper Reproduction Tasks

The paper workflows are organized below as seven task groups.

### 1. Main simulation results

Run the four stepping-stone scenarios across the paper seeds and evaluate
oracle GRM (`GRM_all`), observed-marker GRM (`GRM_obs`), `eGRM` across
multiple horizon cutoffs (`alim`), and `TSPK` across multiple horizon cutoffs
(`tmax`):

```bash
for sc in split100 split200 split500 multiepoch; do
  for seed in 2011 2012 2013 2014 2015; do
    python scripts/simulate/run_simulation_pipeline.py \
      --scenario "${sc}" \
      --seed "${seed}" \
      --out_root Results/Sim_SS5x5_release \
      --egrm_times 50 100 200 1000 inf \
      --tspk_tmax_list 50 100 200 1000 inf
  done
done
```

```bash
python scripts/simulate/run_simulation_eval_batch.py \
  --out_root Results/Sim_SS5x5_release \
  --egrm_times 50 100 200 1000 inf \
  --tspk_tmax_list 50 100 200 1000 inf
```

### 2. Main real-data window analyses

Download the genotype sources used for `GRM` and `GRM_LD`:

```bash
CHR=5 bash scripts/realdata/download_1kgp_phase3_sources.sh
CHR=1 bash scripts/realdata/download_1kgp_phase3_sources.sh
```

Prepare the lightweight label file from the 1000G panel:

```bash
python scripts/realdata/prepare_label_map.py \
  --panel data/raw/1kgp_phase3_treeseq_source/release_20130502/metadata/integrated_call_samples_v3.20130502.ALL.panel \
  --bcf data/raw/1kgp_phase3_treeseq_source/release_20130502/bcf/ALL.chr5.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf \
  --out_tsv metadata/labels/1kgp_phase3_superpopulation.tsv
```

Then download and unpack the precomputed whole-chromosome Relate results from:

- `https://www.dropbox.com/scl/fo/4tp6uu0u419e34k15p4j5/h?rlkey=1nu5wd3f9v8n72sbaybx97aeg&e=1&dl=0`

Assuming the unpacked Relate prefixes are available locally, run:

```bash
python scripts/realdata/run_chr5_4windows_pipeline.py \
  --out_root Results/chr5_release \
  --bcf data/raw/1kgp_phase3_treeseq_source/release_20130502/bcf/ALL.chr5.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf \
  --prepare_relate_windows \
  --relate_prefix path/to/1000GP_Phase3_mask_prene_chr5 \
  --methods grm grm_ld egrm tspk
```

```bash
python scripts/realdata/run_chr1_4windows_pipeline.py \
  --out_root Results/chr1_release \
  --bcf data/raw/1kgp_phase3_treeseq_source/release_20130502/bcf/ALL.chr1.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf \
  --prepare_relate_windows \
  --relate_prefix path/to/1000GP_Phase3_mask_prene_chr1 \
  --methods grm grm_ld egrm tspk
```

### 3. Frequency-weight ablation

```bash
python scripts/reproduce_supp/run_freq_weight_ablation_batch.py \
  --main_root Results/Sim_SS5x5_release
```

```bash
python scripts/reproduce_supp/evaluate_freq_weight_ablation.py \
  --main_root Results/Sim_SS5x5_release \
  --abl_root Results/Supp_freq_weight
```

### 4. Tau-ratio sweep

Here `tau_ratio` corresponds to the manuscript parameter
\(k = \tau / t_{max}\).

```bash
python scripts/reproduce_supp/run_tau_ratio_sweep_batch.py \
  --main_root Results/Sim_SS5x5_release \
  --tau_ratio_list 0.1 0.25 0.5 1 2 4
```

```bash
python scripts/reproduce_supp/evaluate_tau_ratio_sweep.py \
  --main_root Results/Sim_SS5x5_release \
  --tau_root Results/Supp_tau_ratio \
  --tau_ratio_list 0.1 0.25 0.5 1 2 4
```

### 5. Relate versus tsinfer+tsdate

```bash
python scripts/reproduce_supp/run_tsinfer_tsdate_compare_batch.py \
  --main_root Results/Sim_SS5x5_release
```

```bash
python scripts/reproduce_supp/evaluate_tsinfer_tsdate_compare.py \
  --main_root Results/Sim_SS5x5_release \
  --cmp_root Results/Supp_tsinfer_tsdate_compare
```

### 6. chr5 1-5 Mb per-0.5 Mb SI sweep

```bash
python scripts/reproduce_supp/run_chr5_subwindow_tspk_sweep.py \
  --out_root Results/Supp_chr5_subwindows \
  --prepare_relate_windows \
  --relate_prefix path/to/1000GP_Phase3_mask_prene_chr5
```

### 7. Properties experiment

```bash
python scripts/reproduce_supp/run_properties_bridge_seed_batch.py \
  --main_root Results/Sim_SS5x5_release \
  --out_root Results/Supp_properties_bridge \
  --scenario split100
```

```bash
python scripts/reproduce_supp/merge_properties_bridge_results.py \
  --out_root Results/Supp_properties_bridge
```

## Input Data and Data Access

This repository includes metadata files and processing scripts, but large input
data, inferred ARG outputs, and large result matrices are not intended to be
stored directly in git.

See:

- `paper/DATA_SOURCES.md`

## Output Conventions

Matrix outputs are typically written as compressed `.npz` files.

Filename conventions and output keys are described in the corresponding
wrapper scripts.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE).


## Contact

For repository questions, please contact the corresponding author listed in the
paper.
