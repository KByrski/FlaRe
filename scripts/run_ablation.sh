#!/usr/bin/env bash

# Ablation of the local radiance function on Mip-NeRF360 scenes. Every variant
# is the FlaRe baseline with one component removed, trained and evaluated with
# the novel-view-synthesis protocol (images_4 / images_2 at resolution 1). The full model is
# the run_mipnerf360.sh result for the same scene.
#
# Split the work across GPUs with CUDA_VISIBLE_DEVICES and ABLATION_SCENES or
# ABLATION_VARIANTS, as for run_mipnerf360.sh. ABLATION_EXTRA_ARGS is appended
# to every training command; the restricted rows of the ablation table use
# ABLATION_VARIANTS="full no_uv" with
# ABLATION_EXTRA_ARGS="--max_Gaussians_per_model <10% of the full model>".

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/run_benchmark_common.sh"

PYTHON_BIN="${PYTHON_BIN:-/path/to/python}"
MIPNERF360_ROOT="${MIPNERF360_ROOT:-/path/to/mipnerf360}"
ABLATION_SCENES="${ABLATION_SCENES:-garden bonsai}"
ABLATION_VARIANTS="${ABLATION_VARIANTS:-no_decoder no_descriptor no_uv no_view gaussian_kernel}"

variant_args() {
    case "$1" in
        # The unchanged model (for runs with ABLATION_EXTRA_ARGS).
        full)
            echo "" ;;
        # c = c_const: the decoder multiplier stays neutral for the whole run.
        no_decoder)
            echo "--radiance_color_transition_start_iter 1000000 --radiance_color_transition_end_iter 1000001" ;;
        # z_i = 0 for every primitive: one decoder of (u, v, d) shared by all.
        no_descriptor)
            echo "--initial_conditioning_std 0 --lr_conditioning 0 --lr_conditioning_final 0" ;;
        # No local coordinates: the color is constant across a primitive.
        no_uv)
            echo "--no-uv_encoding_enabled" ;;
        # No viewing direction: view-independent color.
        no_view)
            echo "--view_encoding_max_level -1" ;;
        # Gaussian instead of generalized Gaussian kernel (kappa held at ~1).
        gaussian_kernel)
            echo "--initial_k 1.0001 --lr_k 0 --lr_k_final 0" ;;
        *)
            echo "Unknown ablation variant: $1" >&2
            return 1
            ;;
    esac
}

require_executable "$PYTHON_BIN"
for variant in $ABLATION_VARIANTS; do
    variant_args "$variant" >/dev/null
done
for scene in $ABLATION_SCENES; do
    mipnerf360_images "$scene" >/dev/null
done

for variant in $ABLATION_VARIANTS; do
    read -r -a args <<< "$(variant_args "$variant") ${ABLATION_EXTRA_ARGS:-}"
    for scene in $ABLATION_SCENES; do
        run_scene "$PYTHON_BIN" "Ablation $variant" "$scene" \
            "$MIPNERF360_ROOT/$scene" 1 "$(mipnerf360_images "$scene")" \
            "${args[@]}"
    done
done
