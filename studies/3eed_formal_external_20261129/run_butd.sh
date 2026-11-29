#!/usr/bin/env bash
set -euo pipefail

study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=$(cd -- "$study/../../.." && pwd)
python=${THREE_EED_PYTHON:-"$work/.venv/bin/python"}
parent="$work/runs/3eed-formal-external-20261129"
run="$parent/butd-local-port"
mkdir -p "$run"
exec 9>"$parent/matched-gpu.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True

for source in waymo drone quad union; do
    if [[ ! -f "$run/training/$source/port.json" ]]; then
        "$python" -u "$study/butd_port.py" train --source "$source" 2>&1 | tee -a "$run/train-$source.log"
    fi
    if [[ ! -f "$run/predictions/$source/quad.seal.json" ]]; then
        "$python" -u "$study/butd_port.py" predict --source "$source" 2>&1 | tee -a "$run/predict-$source.log"
    fi
done
"$python" -u "$study/butd_port.py" score
