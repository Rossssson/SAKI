#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

config="${1:-configs/saki_eva_vitb16_coco.json}"
if [[ $# -gt 0 ]]; then shift; fi
data_root="${DATA_ROOT:-data/coco}"
options=(
  --config "${config}"
  --train-data "${data_root}/annotations/instances_train2017.json"
  --train-image-root "${data_root}/train2017"
  --val-data "${data_root}/annotations/panoptic_val2017.json"
  --val-image-root "${data_root}/val2017"
  --val-segm-root "${data_root}/annotations/panoptic_val2017"
)
if [[ -n "${CLIP_CHECKPOINT:-}" ]]; then
  options+=(--cache-dir "${CLIP_CHECKPOINT}")
fi
if [[ -n "${VFM_REPO:-}" ]]; then
  options+=(--vfm-repo "${VFM_REPO}")
fi
if [[ -n "${VFM_CHECKPOINT:-}" ]]; then
  options+=(--vfm-checkpoint "${VFM_CHECKPOINT}")
fi
torchrun \
  --nnodes "${NNODES:-1}" \
  --node_rank "${NODE_RANK:-0}" \
  --nproc_per_node "${NPROC_PER_NODE:-4}" \
  --master_addr "${MASTER_ADDR:-127.0.0.1}" \
  --master_port "${MASTER_PORT:-29500}" \
  -m training.main "${options[@]}" "$@"
