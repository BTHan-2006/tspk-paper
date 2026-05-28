#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-arg-ts}"
ENV_PREFIX="$(conda run -n "${CONDA_ENV}" python -c 'import sys; print(sys.prefix)')"
PY_BIN="${PY_BIN:-${ENV_PREFIX}/bin/python}"
PLINK2_BIN="${PLINK2_BIN:-${ENV_PREFIX}/bin/plink2}"

OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/examples/tiny_simulation/output}"
SEED="${SEED:-20260521}"
PRESEED="${PRESEED:-20260522}"
SCENARIO="${SCENARIO:-split100}"

mkdir -p "${OUT_ROOT}"

TRUTH_TREES="${OUT_ROOT}/${SCENARIO}/seed${SEED}/data/truth/${SCENARIO}_seed${SEED}.trees"
VARSET_NPZ="${OUT_ROOT}/${SCENARIO}/seed${SEED}/data/varset/${SCENARIO}_seed${SEED}_r0.5_minmac1_preseed${PRESEED}.npz"
GRM_DIR="${OUT_ROOT}/${SCENARIO}/seed${SEED}/matrix/grm"
EGRM_DIR="${OUT_ROOT}/${SCENARIO}/seed${SEED}/matrix/egrm_truth"
TSPK_DIR="${OUT_ROOT}/${SCENARIO}/seed${SEED}/matrix/tspk_truth"
LABEL_TSV="${OUT_ROOT}/${SCENARIO}/seed${SEED}/labels/truth_labels.tsv"
EVAL_DIR="${OUT_ROOT}/${SCENARIO}/seed${SEED}/eval"

echo "[INFO] repo=${REPO_ROOT}"
echo "[INFO] env=${CONDA_ENV}"
echo "[INFO] out_root=${OUT_ROOT}"

"${PY_BIN}" "${REPO_ROOT}/scripts/simulate/generate_truth_from_scenario.py" \
  --scenario "${SCENARIO}" \
  --seed "${SEED}" \
  --out_root "${OUT_ROOT}" \
  --nrow 2 \
  --ncol 2 \
  --n_dip 13 \
  --seq_len 1000000 \
  --overwrite

"${PY_BIN}" "${REPO_ROOT}/scripts/simulate/preprocess_truth_to_varset.py" \
  --tree "${TRUTH_TREES}" \
  --out_npz "${VARSET_NPZ}" \
  --ratio 0.5 \
  --min_mac 1 \
  --seed "${PRESEED}" \
  --overwrite

"${PY_BIN}" "${REPO_ROOT}/scripts/simulate/run_grm_from_truth.py" \
  --tree "${TRUTH_TREES}" \
  --varset "${VARSET_NPZ}" \
  --base_dir "${OUT_ROOT}/${SCENARIO}/seed${SEED}" \
  --plink2_bin "${PLINK2_BIN}" \
  --subsets all01 obss \
  --ld_prune \
  --overwrite

"${PY_BIN}" "${REPO_ROOT}/scripts/reproduce_main/compute_egrm_from_trees.py" \
  --tree "${TRUTH_TREES}" \
  --out_dir "${EGRM_DIR}" \
  --prefix "tiny_truth" \
  --times inf \
  --diploid_mode individuals

"${PY_BIN}" "${REPO_ROOT}/scripts/reproduce_main/compute_tspk_from_trees.py" \
  --tree "${TRUTH_TREES}" \
  --out_npz "${TSPK_DIR}/K_tspk_truth.npz" \
  --B 8 \
  --tmax inf \
  --tmax_mode fixed \
  --tau_ratio 0.25 \
  --sample_mode auto \
  --ridge 1e-4

"${PY_BIN}" "${REPO_ROOT}/examples/tiny_simulation/make_label_tsv_from_truth.py" \
  --tree "${TRUTH_TREES}" \
  --out_tsv "${LABEL_TSV}"

mkdir -p "${EVAL_DIR}"

"${PY_BIN}" "${REPO_ROOT}/scripts/reproduce_main/evaluate_kernel_npz.py" \
  --matrix_npz "${GRM_DIR}/K_grm_obs.npz" \
  --label_tsv "${LABEL_TSV}" \
  --label_col population \
  --out_json "${EVAL_DIR}/grm.metrics.json" \
  --dim_main 4 \
  --si_k 3 \
  --knn_k 3 \
  --max_pcs 6

"${PY_BIN}" "${REPO_ROOT}/scripts/reproduce_main/evaluate_kernel_npz.py" \
  --matrix_npz "${GRM_DIR}/K_grm_obs_ldpruned.npz" \
  --label_tsv "${LABEL_TSV}" \
  --label_col population \
  --out_json "${EVAL_DIR}/grm_ld.metrics.json" \
  --dim_main 4 \
  --si_k 3 \
  --knn_k 3 \
  --max_pcs 6

"${PY_BIN}" "${REPO_ROOT}/scripts/reproduce_main/evaluate_kernel_npz.py" \
  --matrix_npz "${EGRM_DIR}/tiny_truth.egrm.full.npz" \
  --label_tsv "${LABEL_TSV}" \
  --label_col population \
  --out_json "${EVAL_DIR}/egrm.metrics.json" \
  --dim_main 4 \
  --si_k 3 \
  --knn_k 3 \
  --max_pcs 6 \
  --assume_label_order

"${PY_BIN}" "${REPO_ROOT}/scripts/reproduce_main/evaluate_kernel_npz.py" \
  --matrix_npz "${TSPK_DIR}/K_tspk_truth.npz" \
  --label_tsv "${LABEL_TSV}" \
  --label_col population \
  --out_json "${EVAL_DIR}/tspk.metrics.json" \
  --dim_main 4 \
  --si_k 3 \
  --knn_k 3 \
  --max_pcs 6 \
  --assume_label_order

echo "[DONE] tiny smoke pipeline finished"
