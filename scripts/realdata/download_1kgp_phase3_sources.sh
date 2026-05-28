#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CHR="${CHR:-5}"

DATA_ROOT="${ROOT}/data/raw/1kgp_phase3_treeseq_source/release_20130502"
GENO_DIR="${DATA_ROOT}/bcf"
META_DIR="${DATA_ROOT}/metadata"
REF_DIR="${DATA_ROOT}/ancestral"
MANIFEST_DIR="${DATA_ROOT}/manifests"

TS="$(date '+%Y-%m-%d_%H%M%S')"
RUN_DIR="${ROOT}/logs/chr${CHR}_${TS}"
mkdir -p "${GENO_DIR}" "${META_DIR}" "${REF_DIR}" "${MANIFEST_DIR}" "${RUN_DIR}"

exec > >(tee -a "${RUN_DIR}/download_1kgp_phase3_sources.log") 2>&1

BCF_BASE="https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/bcf_files"
REL_BASE="https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502"
PED_URL="https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/working/20130606_sample_info/20130606_g1k.ped"
PANEL_URL="${REL_BASE}/integrated_call_samples_v3.20130502.ALL.panel"
ANC_URL="https://ftp.ensembl.org/pub/release-75/fasta/ancestral_alleles/homo_sapiens_ancestor_GRCh37_e71.tar.bz2"
README_URL="https://raw.githubusercontent.com/mcveanlab/treeseq-inference/master/human-data/README.md"
MAKEFILE_URL="https://raw.githubusercontent.com/mcveanlab/treeseq-inference/master/human-data/Makefile"

BCF_FN="ALL.chr${CHR}.phase3_shapeit2_mvncall_integrated_v5.20130502.genotypes.bcf"

download() {
  local url="$1"
  local out="$2"
  mkdir -p "$(dirname "${out}")"
  if [[ -s "${out}" ]]; then
    echo "[SKIP] ${out}"
    return 0
  fi
  echo "[GET] ${url}"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 8 --retry-delay 5 -C - -o "${out}" "${url}"
  else
    wget -c -O "${out}" "${url}"
  fi
}

echo "[1/3] download sources for chr${CHR}"
download "${BCF_BASE}/${BCF_FN}" "${GENO_DIR}/${BCF_FN}"
download "${BCF_BASE}/${BCF_FN}.csi" "${GENO_DIR}/${BCF_FN}.csi"
download "${PED_URL}" "${META_DIR}/20130606_g1k.ped"
download "${PANEL_URL}" "${META_DIR}/integrated_call_samples_v3.20130502.ALL.panel"
download "${ANC_URL}" "${REF_DIR}/homo_sapiens_ancestor_GRCh37_e71.tar.bz2"
download "${README_URL}" "${META_DIR}/treeseq_human-data_README.md"
download "${MAKEFILE_URL}" "${META_DIR}/treeseq_human-data_Makefile"

echo "[2/3] quick validation"
VAR_N="NA"
if command -v bcftools >/dev/null 2>&1; then
  bcftools view -h "${GENO_DIR}/${BCF_FN}" >/dev/null
  VAR_N="$(bcftools index -n "${GENO_DIR}/${BCF_FN}" || echo NA)"
fi

echo "[3/3] write manifest"
MANIFEST_TSV="${MANIFEST_DIR}/data_manifest.chr${CHR}.treeseq_source.tsv"
SUMMARY_TXT="${MANIFEST_DIR}/download_summary.chr${CHR}.txt"

entries=(
  "${BCF_BASE}/${BCF_FN}|${GENO_DIR}/${BCF_FN}"
  "${BCF_BASE}/${BCF_FN}.csi|${GENO_DIR}/${BCF_FN}.csi"
  "${PED_URL}|${META_DIR}/20130606_g1k.ped"
  "${PANEL_URL}|${META_DIR}/integrated_call_samples_v3.20130502.ALL.panel"
  "${ANC_URL}|${REF_DIR}/homo_sapiens_ancestor_GRCh37_e71.tar.bz2"
  "${README_URL}|${META_DIR}/treeseq_human-data_README.md"
  "${MAKEFILE_URL}|${META_DIR}/treeseq_human-data_Makefile"
)

{
  echo -e "path\tsize_bytes\tmd5\tmtime_utc\tsource_url"
  for x in "${entries[@]}"; do
    url="${x%%|*}"
    f="${x#*|}"
    sz="$(stat -c '%s' "${f}")"
    md5="$(md5sum "${f}" | awk '{print $1}')"
    mt="$(date -u -d "@$(stat -c '%Y' "${f}")" '+%Y-%m-%dT%H:%M:%SZ')"
    printf "%s\t%s\t%s\t%s\t%s\n" "${f}" "${sz}" "${md5}" "${mt}" "${url}"
  done
} > "${MANIFEST_TSV}"

{
  echo "chr=${CHR}"
  echo "variant_count_from_bcf_index=${VAR_N}"
  echo "manifest=${MANIFEST_TSV}"
  echo "run_log=${RUN_DIR}/download_1kgp_phase3_sources.log"
} | tee "${SUMMARY_TXT}"

echo "[DONE] chr${CHR} sources downloaded"
