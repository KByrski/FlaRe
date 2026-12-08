#!/usr/bin/env bash
# FlaRe base models for the style benchmark: the NVS configuration of the paper with the LUT (u, v) gradient
# reaching the geometry (style_* presets; NeRF Synthetic also random background, no exposure).
# Stylization starts from best.checkpoint.
# One job per GPU. FlaRe launches are staggered because train.py allocates output/<id> from a shared directory.
#   scripts/style_benchmark/train_bases.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$STYLE_BENCH_ROOT/logs" "$STYLE_BENCH_ROOT/bases"
cd "$FLARE_REPO"

next_id() { local m=0; for p in output/*; do n=${p##*/}; [[ $n =~ ^[0-9]+$ ]] && (( n > m )) && m=$n; done; echo $((m + 1)); }

flare_train() {  # gpu scene source_path config [extra args...]
    local gpu=$1 scene=$2 src=$3 cfg=$4; shift 4
    local id; id=$(next_id)
    echo "[flare/$scene] GPU $gpu -> output/$id ($(date +%T))"
    echo "$FLARE_REPO/output/$id" > "$STYLE_BENCH_ROOT/bases/flare_$scene.model_path"
    CUDA_VISIBLE_DEVICES=$gpu flare_py source/train.py --config "$cfg" --source_path "$src" "$@" \
        > "$STYLE_BENCH_ROOT/logs/base_flare_$scene.log" 2>&1 &
    until [[ -d output/$id ]]; do sleep 2; done
    sleep 5
}

flare_train 0 garden "$MIPNERF360/garden" style_mipnerf360 --resolution 4
flare_train 1 bonsai "$MIPNERF360/bonsai" style_mipnerf360 --resolution 2
(   # GPU 2: lego then hotdog (sequential, so ids are allocated one at a time)
    for scene in lego hotdog; do
        id=$(next_id); echo "$FLARE_REPO/output/$id" > "$STYLE_BENCH_ROOT/bases/flare_$scene.model_path"
        echo "[flare/$scene] GPU 2 -> output/$id ($(date +%T))"
        CUDA_VISIBLE_DEVICES=2 flare_py source/train.py --config style_nerf_synthetic \
            --source_path "$NERF_SYNTHETIC/$scene" > "$STYLE_BENCH_ROOT/logs/base_flare_$scene.log" 2>&1
        echo "[flare/$scene] done ($(date +%T))"
    done
) &
# 3DGS bases for the CLIPGaussian reproduction: scripts/style_benchmark/train_3dgs_bases.sh
wait
echo "[bases] all done $(date +%T)"
