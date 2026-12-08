# Paths used by the mesh-benchmark scripts; sourced by every shell script here.
# Override any of them in the environment before running, e.g.
#   MESH_BENCH_ROOT=/data/mesh_benchmark NERF_SYNTHETIC=/data/nerf_synthetic scripts/mesh_benchmark/run_method_all.sh flare
_mb_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MESH_BENCH_SCRIPTS="$_mb_dir"
export FLARE_REPO="${FLARE_REPO:-$(cd "$_mb_dir/../.." && pwd)}"
# Working root: GT meshes (gt/, see export_gt_blender.py) and runs (runs/<method>/<scene>/).
export MESH_BENCH_ROOT="${MESH_BENCH_ROOT:-$HOME/mesh_benchmark}"
export NERF_SYNTHETIC="${NERF_SYNTHETIC:-$HOME/Datasets/nerf_synthetic}"
export CONDA_SH="${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
export FLARE_PYTHON="${FLARE_PYTHON:-$HOME/anaconda3/envs/flare/bin/python}"
