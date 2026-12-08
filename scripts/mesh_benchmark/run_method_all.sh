#!/usr/bin/env bash
# Train + extract + evaluate one method on all NeRF Synthetic scenes, sequentially.
#   scripts/mesh_benchmark/run_method_all.sh <method> [scene ...]
# Skips scenes that already have metrics.json. Waits while any other GPU
# training of this benchmark is running (one GPU job at a time).
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
method="$1"; shift
scenes=("$@")
[[ ${#scenes[@]} -eq 0 ]] && scenes=(chair drums ficus hotdog lego materials mic ship)
DIR=$MESH_BENCH_SCRIPTS
PY=$FLARE_PYTHON
for scene in "${scenes[@]}"; do
    run=$MESH_BENCH_ROOT/runs/$method/$scene
    if [[ -f $run/metrics.json ]]; then echo "[$method/$scene] done already"; continue; fi
    echo "[$method/$scene] start $(date '+%F %T')"
    if [[ ! -f $run/mesh.ply ]]; then
        if ! "$DIR/methods/$method.sh" "$scene"; then
            echo "[$method/$scene] FAILED (train/extract) $(date '+%F %T')"; continue
        fi
    fi
    if "$PY" "$DIR/evaluate_mesh.py" --mesh "$run/mesh.ply" --scene "$scene" \
            --output "$run/metrics.json" > "$run/evaluate.log" 2>&1; then
        "$PY" -c "import json;d=json.load(open('$run/metrics.json'));print('[$method/$scene] CD %.3e F@0.01 %.3f NC %.3f' % (d['chamfer'], d['fscore@0.01'], d['normal_consistency']))"
    else
        echo "[$method/$scene] FAILED (evaluate)"
    fi
    echo "[$method/$scene] end $(date '+%F %T')"
done
