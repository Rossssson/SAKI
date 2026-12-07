#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

config="${1:-configs/zero_shot/cfg_voc21.py}"
if [[ $# -gt 0 ]]; then shift; fi
options=(--config "${config}")
if [[ -n "${CHECKPOINT:-}" ]]; then options+=(--checkpoint "${CHECKPOINT}"); fi
if [[ -n "${DATA_ROOT:-}" ]]; then options+=(--data-root "${DATA_ROOT}"); fi
"${PYTHON_BIN:-python}" -m evaluation.eval "${options[@]}" "$@"
