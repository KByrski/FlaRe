#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/run_benchmark_common.sh"

PYTHON_BIN="${PYTHON_BIN:-/path/to/python}"
MIPNERF360_ROOT="${MIPNERF360_ROOT:-/path/to/mipnerf360}"
# The seven scenes of the benchmark; flowers and treehill can be added to the list.
# Pass a subset to split the benchmark across GPUs with CUDA_VISIBLE_DEVICES.
MIPNERF360_SCENES="${MIPNERF360_SCENES:-bicycle garden stump room counter kitchen bonsai}"

require_executable "$PYTHON_BIN"

# Train and evaluate on the downsampled images shipped with the dataset, as the
# compared methods do (3DGS: images_4 outdoors, images_2 indoors). Resolution 1
# reads these files as they are; --resolution 2/4 would instead resize the
# full-resolution photos with PIL, which gives different ground-truth images.
for scene in $MIPNERF360_SCENES; do
    images="$(mipnerf360_images "$scene")"
    run_scene "$PYTHON_BIN" "Mip-NeRF360" "$scene" \
        "$MIPNERF360_ROOT/$scene" 1 "$images"
done
