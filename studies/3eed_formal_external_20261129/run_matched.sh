#!/usr/bin/env bash
set -euo pipefail

study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$study/../.." && pwd)
work=$(cd -- "$repo/.." && pwd)
python=${THREE_EED_PYTHON:-"$work/.venv/bin/python"}
run="$work/runs/3eed-formal-external-20261129"
mkdir -p "$run"
exec 9>"$run/matched-gpu.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True

if [[ ! -f "$run/latency.json" ]]; then
    "$python" -u "$study/latency.py"
fi
for source in waymo drone quad; do
    if [[ ! -f "$run/training/$source/complete.json" ]]; then
        "$python" -u "$study/train_native.py" "$source" 2>&1 | tee -a "$run/train-$source.log"
    fi
    if [[ ! -f "$run/predictions/$source/quad.seal.json" ]]; then
        "$python" -u "$study/native.py" "$source" 2>&1 | tee -a "$run/predict-$source.log"
    fi
done
"$python" -u "$study/score.py" --sources released_union waymo drone quad --given-class-span
"$python" -u "$study/report.py"
