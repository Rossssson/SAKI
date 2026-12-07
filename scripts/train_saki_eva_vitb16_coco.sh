#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${script_dir}/train_saki.sh" configs/saki_eva_vitb16_coco.json "$@"
