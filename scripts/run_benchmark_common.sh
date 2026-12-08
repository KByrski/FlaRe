#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

require_executable() {
    local executable="$1"
    if ! command -v "$executable" >/dev/null 2>&1; then
        echo "Python executable not found or not executable: $executable" >&2
        exit 1
    fi
}

next_output_id() {
    local max_id=0
    local path name numeric_id

    shopt -s nullglob
    for path in "$REPO_DIR"/output/*; do
        [[ -d "$path" ]] || continue
        name="${path##*/}"
        [[ "$name" =~ ^[0-9]+$ ]] || continue
        numeric_id=$((10#$name))
        if (( numeric_id > max_id )); then
            max_id="$numeric_id"
        fi
    done
    shopt -u nullglob

    printf '%d\n' "$((max_id + 1))"
}

# Downsampled image directory used by the compared methods (3DGS: images_4
# outdoors, images_2 indoors).
mipnerf360_images() {
    case "$1" in
        bicycle|garden|stump|flowers|treehill) echo images_4 ;;
        room|counter|kitchen|bonsai) echo images_2 ;;
        *)
            echo "Unknown Mip-NeRF360 scene: $1" >&2
            return 1
            ;;
    esac
}

# run_scene PYTHON BENCHMARK SCENE_NAME SCENE_PATH RESOLUTION [IMAGES [TRAIN_ARGS...]]
#
# IMAGES is the COLMAP image directory inside the scene (default: images).
# Training and evaluation both read it, so a pre-downsampled directory such as
# images_4 together with RESOLUTION 1 uses those files without resizing.
# TRAIN_ARGS are passed to train.py only; evaluate.py reads the settings it
# needs from the checkpoint.
run_scene() {
    local python_bin="$1"
    local benchmark="$2"
    local scene_name="$3"
    local scene_path="$4"
    local resolution="$5"
    local images="${6:-images}"
    local train_args=("${@:7}")
    local output_id model_path lock_fd train_pid

    if [[ ! -d "$scene_path" ]]; then
        echo "Scene directory not found: $scene_path" >&2
        exit 1
    fi
    if [[ -d "$scene_path/sparse" && ! -d "$scene_path/$images" ]]; then
        echo "Image directory not found: $scene_path/$images" >&2
        exit 1
    fi

    # train.py allocates output/<largest id + 1> itself. Hold a lock from
    # reading that id until train.py has created the directory, so launchers
    # running concurrently (for example one per GPU) never share a run id.
    mkdir -p "$REPO_DIR/output"
    exec {lock_fd}>"$REPO_DIR/output/.run_id.lock"
    flock "$lock_fd"

    output_id="$(next_output_id)"
    model_path="$REPO_DIR/output/$output_id"

    echo
    echo "[$benchmark] Training $scene_name from $images at resolution $resolution"
    echo "Dataset: $scene_path"
    echo "Model:   $model_path"
    if (( ${#train_args[@]} > 0 )); then
        echo "Args:    ${train_args[*]}"
    fi

    (
        cd "$REPO_DIR"
        exec "$python_bin" source/train.py \
            --source_path "$scene_path" \
            --images "$images" \
            --resolution "$resolution" \
            "${train_args[@]}"
    ) {lock_fd}>&- &
    train_pid=$!

    while [[ ! -d "$model_path" ]] && kill -0 "$train_pid" 2>/dev/null; do
        sleep 1
    done
    flock -u "$lock_fd"
    exec {lock_fd}>&-

    wait "$train_pid"

    if [[ ! -f "$model_path/checkpoints/best.checkpoint" ]]; then
        echo "Best checkpoint was not created: $model_path/checkpoints/best.checkpoint" >&2
        exit 1
    fi

    echo "[$benchmark] Evaluating the best FlaRe test-PSNR checkpoint for $scene_name"
    (
        cd "$REPO_DIR"
        # evaluate.py resolves best.checkpoint through checkpoint_metadata.json
        # and computes the complete PSNR/SSIM/LPIPS evaluation.
        "$python_bin" source/evaluate.py \
            --scene_path "$scene_path" \
            --model_path "$model_path" \
            --images "$images" \
            --resolution "$resolution"
    )
}
