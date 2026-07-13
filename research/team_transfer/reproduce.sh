#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
TECTONIC=${TECTONIC:-tectonic}
TMP_ROOT=${TMPDIR:-/private/tmp}
MPL_CACHE="${TMP_ROOT%/}/decoderswap-mpl-cache"
XDG_CACHE="${TMP_ROOT%/}/decoderswap-xdg-cache"

PYTHONPATH=. "${PYTHON}" -m pytest -o addopts='' -p no:rerunfailures \
  research/team_transfer/test_benchmark.py -q

PYTHONPATH=. "${PYTHON}" -m research.team_transfer.run_experiments \
  --device cpu \
  --no-task-one-hot \
  --methods set_transformer pma_2 pma_4 pma_8 transport_set \
  --seeds 11 23 37 41 53 \
  --output research/team_transfer/results/raw_results_v5_auditable_noonehot.json

env HOME="${TMP_ROOT}" \
  MPLBACKEND=Agg \
  MPLCONFIGDIR="${MPL_CACHE}" \
  XDG_CACHE_HOME="${XDG_CACHE}" \
  PYTHONPATH=. \
  "${PYTHON}" -m research.team_transfer.analyze_v2

(
  cd paper
  env HOME="${TMP_ROOT}" "${TECTONIC}" -C main.tex --keep-logs
)
