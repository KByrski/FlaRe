# Paths for the style benchmark; override any of them in the environment.
_sb_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export STYLE_BENCH_SCRIPTS="$_sb_dir"
export FLARE_REPO="${FLARE_REPO:-$(cd "$_sb_dir/../.." && pwd)}"
export STYLE_BENCH_ROOT="${STYLE_BENCH_ROOT:-$HOME/style_benchmark}"
export NERF_SYNTHETIC="${NERF_SYNTHETIC:-$HOME/Datasets/nerf_synthetic}"
export MIPNERF360="${MIPNERF360:-$HOME/Datasets/360_v2}"
# FlaRe runs from a clone of the `flare` env with gsplat 1.5.3 added (gsplat densification); `flare` itself stays untouched.
export FLARE_ENV="${FLARE_ENV:-$HOME/.conda/envs/flare-style}"
export FLARE_PYTHON="${FLARE_PYTHON:-$FLARE_ENV/bin/python}"
# gsplat JIT-compiles its CUDA backend on first use (cached in ~/.cache/torch_extensions) against the env's CUDA 13 toolkit.
flare_py() {
    env CUDA_HOME="$FLARE_ENV" CPATH="$FLARE_ENV/targets/x86_64-linux/include" \
        LIBRARY_PATH="$FLARE_ENV/targets/x86_64-linux/lib" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}" \
        "$FLARE_PYTHON" "$@"
}
# Clean graphdeco gaussian-splatting @54c035f where the CLIPGaussian install script puts it (3D/models/gs); env gs provides its CUDA extensions
export GS_REPO="${GS_REPO:-$STYLE_BENCH_ROOT/repos/CLIPGaussian/3D/models/gs}"
export GS_PYTHON="${GS_PYTHON:-$HOME/.conda/envs/gs/bin/python}"
export CLIPGAUSSIAN_REPO="${CLIPGAUSSIAN_REPO:-$STYLE_BENCH_ROOT/repos/CLIPGaussian}"
