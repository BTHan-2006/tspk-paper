#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/examples/tiny_simulation/output_smoke}"

OUT_ROOT="${OUT_ROOT}" bash "${REPO_ROOT}/examples/tiny_simulation/run_tiny_pipeline.sh"

test -s "${OUT_ROOT}/split100/seed20260521/matrix/grm/K_grm_all.npz"
test -s "${OUT_ROOT}/split100/seed20260521/matrix/grm/K_grm_obs.npz"
test -s "${OUT_ROOT}/split100/seed20260521/matrix/grm/K_grm_obs_ldpruned.npz"
test -s "${OUT_ROOT}/split100/seed20260521/matrix/egrm_truth/tiny_truth.egrm.full.npz"
test -s "${OUT_ROOT}/split100/seed20260521/matrix/tspk_truth/K_tspk_truth.npz"
test -s "${OUT_ROOT}/split100/seed20260521/eval/grm.metrics.json"
test -s "${OUT_ROOT}/split100/seed20260521/eval/grm_ld.metrics.json"
test -s "${OUT_ROOT}/split100/seed20260521/eval/egrm.metrics.json"
test -s "${OUT_ROOT}/split100/seed20260521/eval/tspk.metrics.json"

echo "[DONE] smoke test outputs found"
