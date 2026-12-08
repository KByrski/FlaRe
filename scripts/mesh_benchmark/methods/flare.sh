#!/usr/bin/env bash
# FlaRe on one NeRF Synthetic scene: geometry-aware training (2DGS depth
# distortion + normal consistency), TSDF mesh from the LAST checkpoint (no
# test-set checkpoint selection), timings.
#   scripts/mesh_benchmark/methods/flare.sh <scene>
# Env: CONFIG (default mesh_nerf_synthetic), VOXEL/SDF_TRUNC/DEPTH_TRUNC
# (TSDF, shared with the other TSDF-based methods), SKIP_TRAIN=1 + MODEL=<dir>
# to only extract from an existing run. DEPTH_MODE (median|expected, default median),
# RUN_NAME (run directory under runs/, default flare).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../env.sh"
scene="$1"
REPO=$FLARE_REPO
CONFIG="${CONFIG:-mesh_nerf_synthetic}"
VOXEL="${VOXEL:-0.004}"
SDF_TRUNC="${SDF_TRUNC:-0.016}"
DEPTH_TRUNC="${DEPTH_TRUNC:-6.0}"
DEPTH_MODE="${DEPTH_MODE:-median}"
SCENE_PATH="$NERF_SYNTHETIC/$scene"
RUN="$MESH_BENCH_ROOT/runs/${RUN_NAME:-flare}/$scene"
mkdir -p "$RUN"

set +u
source $CONDA_SH
conda activate flare
set -u
cd "$REPO"

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
    max_id=0
    for path in output/*; do
        name="${path##*/}"
        [[ "$name" =~ ^[0-9]+$ ]] && (( name > max_id )) && max_id=$name
    done
    MODEL="$REPO/output/$((max_id + 1))"
    echo "$MODEL" > "$RUN/model_path.txt"
    start=$(date +%s.%N)
    python source/train.py --config "$CONFIG" --source_path "$SCENE_PATH" \
        > "$RUN/train.log" 2>&1
    train_seconds=$(echo "$(date +%s.%N) - $start" | bc)
else
    MODEL="${MODEL:?set MODEL when SKIP_TRAIN=1}"
    echo "$MODEL" > "$RUN/model_path.txt"
    train_seconds=-1
fi
[[ -f "$MODEL/checkpoints/last.checkpoint" ]] || { echo "missing $MODEL/checkpoints/last.checkpoint"; exit 1; }

start=$(date +%s.%N)
python source/extract_mesh.py \
    --scene_path "$SCENE_PATH" \
    --checkpoint "$MODEL/checkpoints/last.checkpoint" \
    --output_dir "$RUN/mesh" \
    --renderer flare --depth_mode "$DEPTH_MODE" --resolution 1 \
    --bg_color_R 1 --bg_color_G 1 --bg_color_B 1 \
    --voxel_size "$VOXEL" --sdf_trunc "$SDF_TRUNC" --depth_trunc "$DEPTH_TRUNC" \
    > "$RUN/extract.log" 2>&1
extract_seconds=$(echo "$(date +%s.%N) - $start" | bc)
# Evaluated mesh: raw TSDF fusion (no connected-component filtering; the benchmark's
# visual-hull culling is the only post-processing, as for all methods).
ln -sfn mesh/flare_fuse.ply "$RUN/mesh.ply"

# Test-set PSNR/SSIM/LPIPS/FPS of the LAST checkpoint (no test-set checkpoint selection);
# train.py's own final evaluation renders the best checkpoint without metrics.
nvs_json="$MODEL/stats/evaluation_last.json"
if [[ "${NVS_METRICS:-1}" == "1" && ! -f "$nvs_json" ]]; then
    python source/evaluate.py --scene_path "$SCENE_PATH" --model_path "$MODEL" --resolution 1 \
        --bg_color_R 1 --bg_color_G 1 --bg_color_B 1 --checkpoint_role last \
        --output_name evaluation_last.json > "$RUN/nvs_eval.log" 2>&1 || echo "WARNING: NVS evaluation failed (see $RUN/nvs_eval.log)"
fi
read -r nvs_psnr nvs_ssim nvs_lpips nvs_fps < <(python - "$nvs_json" <<'EOF2'
import json, sys
try:
    d = json.load(open(sys.argv[1]))["FlaRe"]
    print(d.get("psnr", "null"), d.get("ssim", "null"), d.get("lpips_vgg", d.get("lpips", "null")), d.get("fps", "null"))
except Exception:
    print("null null null null")
EOF2
)
final_psnr=$(tail -1 "$MODEL/stats/PSNR_test_FlaRe.txt" | cut -d: -f2 | tr -d ' ')
final_iter=$(tail -1 "$MODEL/stats/PSNR_test_FlaRe.txt" | cut -d: -f1)
training_time=$(python - "$MODEL" <<'EOF'
import sys, torch
sys.path.insert(0, "source")
from checkpoint_io import load_model_checkpoint
model = load_model_checkpoint(f"{sys.argv[1]}/checkpoints/last.checkpoint", torch.device("cpu"))
print(float(model["training_time_seconds"]))
EOF
)
cat > "$RUN/timing.json" <<EOF
{"method": "${RUN_NAME:-flare}", "scene": "$scene", "depth_mode": "$DEPTH_MODE", "model_path": "$MODEL",
 "train_wall_seconds": $train_seconds, "train_seconds_logged": $training_time,
 "extract_seconds": $extract_seconds,
 "test_psnr_last": $final_psnr, "test_psnr_iteration": $final_iter,
 "test_psnr": $nvs_psnr, "test_ssim": $nvs_ssim, "test_lpips": $nvs_lpips, "test_fps": $nvs_fps,
 "test_metrics_checkpoint": "last"}
EOF
cat "$RUN/timing.json"
