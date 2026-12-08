<!-- PUBLIC-HEADER-START -->
<div align="center">

<img src="assets/flare_logo.gif" width="55%" alt="FlaRe"/>

# Floating Radiance Networks

**Explicit ray-traceable geometry with continuous local neural radiance fields**

<p>
<a href="https://scholar.google.com/citations?user=ef2YKtsAAAAJ&hl=pl&oi=sra">Krzysztof Byrski<sup>1</sup></a>,
<a href="https://github.com/rtobiasz">Rafał Tobiasz<sup>1,3</sup></a>,
<a href="https://grzegorzwilczynski.com">Grzegorz Wilczyński<sup>1,3</sup></a>,
<a href="https://github.com/MikolajZielinski">Mikołaj Zieliński<sup>2</sup></a>,
Dawid Baran,<br>
<a href="https://scholar.google.com/citations?user=3XvUbbMAAAAJ&hl=en">Dominik Belter<sup>2</sup></a>,
<a href="https://scholar.google.pl/citations?user=zSKYziUAAAAJ&hl=pl">Jacek Tabor<sup>1</sup></a>,
<a href="https://scholar.google.com/citations?user=0kp0MbgAAAAJ&hl=en">Przemysław Spurek<sup>1,3</sup></a>
</p>

<p>
<a href="https://en.uj.edu.pl/en"><sup>1</sup>Jagiellonian University</a> &nbsp;
<a href="https://put.poznan.pl/en"><sup>2</sup>Poznań University of Technology</a> &nbsp;
<a href="https://www.ideas.edu.pl/en/"><sup>3</sup>IDEAS Research Institute</a>
</p>

<p>
  <a href="https://arxiv.org/abs/2608.05920"><img src="https://img.shields.io/badge/arXiv-2608.05920-b31b1b.svg" alt="arXiv"></a>
  <a href="https://kbyrski.github.io/FlaRe"><img src="https://img.shields.io/badge/🌐-Project%20Page-blue" alt="Project Page"></a>
</p>

</div>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="FlaRe: novel-view synthesis, normals, depth, embeddings, mesh, geometry editing, stylization and ray tracing"/>
</p>

<!-- PUBLIC-HEADER-END -->

## Overview

FlaRe represents a scene with floating planar generalized Gaussian primitives.
Each primitive stores an explicit color and opacity and a compact descriptor
`z_i` of a local radiance field. A lightweight auto-decoder shared by the scene
maps the descriptor, the LUT-encoded local surface coordinates `(u, v)` and the
viewing direction to a bounded multiplicative color modulation. The explicit
representation is directly ray-queryable through OptiX, so the same scene
supports neural rendering, mesh extraction, geometric editing, stylization and
recursive ray tracing without conversion to another representation.

<p align="center">
  <img src="assets/method.jpg" width="100%" alt="FlaRe overview"/>
</p>

Rays intersect primitive proxies to obtain local coordinates `(u, v)`. Their
LUT encoding, the encoded viewing direction and the per-primitive descriptor
enter a shared MLP, which predicts a modulation of the primitive's base color.
Opacity is computed with the generalized Gaussian kernel, and samples are
composited front to back.

## Repository layout

```text
.
├── build.sh                         # CUDA/OptiX renderer build
├── build_viewer.sh                  # Optional ray-tracing viewer build (VIEWER.md)
├── environment.yml / requirements.txt
├── scripts/
│   ├── run_mipnerf360.sh            # Novel-view synthesis benchmarks
│   ├── run_tandt.sh
│   ├── run_deep_blending.sh
│   ├── run_ablation.sh              # Ablation of the local radiance function
│   ├── encoding_2d_benchmark.py     # Controlled 2D LUT-Encoding experiment
│   ├── calculate_model_size.py      # Inference-model size of a checkpoint
│   ├── mesh_benchmark/              # Mesh evaluation on NeRF Synthetic
│   ├── style_benchmark/             # Stylization benchmark (CLIPGaussian protocol)
│   └── smoke_test_*.py              # Renderer and CPU smoke tests
└── source/
    ├── train.py                     # Training
    ├── evaluate.py                  # PSNR / SSIM / LPIPS / FPS evaluation
    ├── extract_mesh.py              # Depth rendering and TSDF fusion
    ├── export_edit_ply.py           # Primitive export for editing
    ├── render_edit_animation.py     # Rendering of edited primitives
    ├── render_style.py              # Image/text-guided stylization
    ├── viewer.py                    # Optional ray-tracing viewer
    ├── arguments/                   # Options (defaults = paper NVS setting) and presets
    ├── scene/                       # Scene loading and FlaRe parameters
    ├── renderer/                    # CUDA/OptiX training and inference renderer
    └── viewer_renderer/             # CUDA/OptiX ray tracer of the viewer
```

## Installation

The reference environment uses Linux x86-64, Python 3.11.6, PyTorch 2.7.1 with
CUDA 12.8, the CUDA Toolkit 12.8.1, NVIDIA OptiX SDK 8.0.0, a C++17 compiler
(tested with GCC 13.3.0) and an NVIDIA GPU supported by OptiX (an RTX GPU is
recommended for hardware-accelerated ray tracing).

```bash
conda env create -f environment.yml
conda activate flare
CUDA_HOME="$CONDA_PREFIX" TORCH_CUDA_ARCH_LIST=8.9 \
    pip install --no-build-isolation ./source/submodules/simple-knn
```

Densification uses an auxiliary [gsplat](https://github.com/nerfstudio-project/gsplat)
rasterization pass. gsplat compiles its CUDA kernels on first use, which can
take several minutes; set `MAX_JOBS` to bound the number of compiler processes.

Download **NVIDIA OptiX SDK 8.0.0** from the
[OptiX legacy downloads](https://developer.nvidia.com/designworks/optix/downloads/legacy)
and build the renderer:

```bash
export OPTIX_DIRECTORY=/path/to/NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64
CUDA_DIRECTORY="$CONDA_PREFIX" CUDA_ARCH=89 ./build.sh
python scripts/smoke_test_renderer.py
```

`CUDA_ARCH` and `TORCH_CUDA_ARCH_LIST` select the GPU architecture: for
example `86` / `8.6` for an RTX 3090 and `89` / `8.9` for an RTX 4090. The
build writes `source/renderer/output/PYOPTIXFLARERENDERER.so` and
`shaders.cu.ptx` (OptiX IR, loaded as opaque binary data).

## Data

Training accepts a COLMAP scene (`sparse/` and `images/`) or a Blender-format
scene (`transforms_train.json`). The paper uses
[Mip-NeRF 360](https://jonbarron.info/mipnerf360/), the Tanks and Temples and
Deep Blending scenes distributed with
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip),
and NeRF Synthetic.

## Training

```bash
python source/train.py --source_path /path/to/scene --images images_4
```

The defaults in [`source/arguments/__init__.py`](source/arguments/__init__.py)
are the configuration used for novel-view synthesis in the paper:

- 30k iterations; batches of `width x height` rays drawn at random from all
  training cameras; test PSNR every 1000 iterations;
- 48-dimensional descriptors; view encoding with frequencies π and 2π;
- the color modulation is blended from one to the decoder prediction between
  iterations 500 and 2000, and the shared LUT and decoder are frozen after
  iteration 3000 (the descriptors and primitives keep training);
- gradients through the LUT's input coordinates `(u, v)` do not reach the
  geometry (`--uv_geometry_gradient` enables them);
- per-camera exposure compensation, a random gray background with probability
  0.5, depth distortion `1e-4` and the scale regularizer `L_s`;
- densification every 100 iterations from 500 to 20k, with candidates selected
  by the screen-space positional gradient of an auxiliary gsplat pass; small
  candidates are cloned and large ones split along their longer axis, low
  opacity primitives are pruned, and `--max_Gaussians_per_model` caps the
  primitive count (3M by default).

Every option can be overridden on the command line (`--help` lists them).
Presets in [`source/arguments/configs/`](source/arguments/configs) list only
the options that differ from the defaults and are selected with `--config`:

| Preset | Used for |
|---|---|
| `mesh_nerf_synthetic` | Mesh extraction on NeRF Synthetic |
| `mesh_mipnerf360` | Mesh extraction on real scenes (Garden) |
| `style_nerf_synthetic` | Base models of the stylization benchmark (NeRF Synthetic) |
| `style_mipnerf360` | Base models of the stylization benchmark (Mip-NeRF 360) |

Command-line flags take precedence over the preset. Each run is written to the
next free directory `output/<run-id>/` (`checkpoints/`, `renders/`, `stats/`).
Training keeps a rolling `last.checkpoint` and the `best.checkpoint` by test
PSNR, and stops early after three evaluations without improvement
(`--early_stopping_patience 0` disables it). At the end the test views of the
best checkpoint are rendered.

## Evaluation

```bash
python source/evaluate.py \
    --scene_path /path/to/scene \
    --model_path output/<run-id> \
    --images images_4
```

`evaluate.py` renders the test views of `best.checkpoint`
(`--checkpoint_role last` selects the last one) and writes PSNR, SSIM, LPIPS
and FPS to `output/<run-id>/stats/evaluation.json`. Measure FPS on an otherwise
idle GPU.

## Reproducing the paper

### Novel-view synthesis

The launchers train each scene with the default configuration and evaluate it.
Mip-NeRF 360 uses the downsampled images shipped with the dataset, as the
compared methods do (`images_4` outdoors, `images_2` indoors, read at
`--resolution 1`):

```bash
PYTHON_BIN=$(which python) MIPNERF360_ROOT=/path/to/360_v2 ./scripts/run_mipnerf360.sh
PYTHON_BIN=$(which python) TANDT_ROOT=/path/to/tandt ./scripts/run_tandt.sh
PYTHON_BIN=$(which python) DEEP_BLENDING_ROOT=/path/to/db ./scripts/run_deep_blending.sh
```

`MIPNERF360_SCENES` selects a subset of scenes, which also splits the
benchmark across GPUs with `CUDA_VISIBLE_DEVICES`. The launchers can run
concurrently in one checkout; do not start `source/train.py` by hand while they
run, because it allocates its run ID from the shared `output/` directory.

### Ablation and primitive reduction

`scripts/run_ablation.sh` trains Garden and Bonsai with one component of the
local radiance function removed. The full model is the `run_mipnerf360.sh`
result of the same scene.

| Variant | Removes | Flags |
|---|---|---|
| `no_decoder` | the decoder (`c = c_const`) | color blend never starts |
| `no_descriptor` | the descriptors (`z_i = 0`) | `--initial_conditioning_std 0 --lr_conditioning 0 --lr_conditioning_final 0` |
| `no_uv` | the local coordinates `(u, v)` | `--no-uv_encoding_enabled` |
| `no_view` | the viewing direction | `--view_encoding_max_level -1` |
| `gaussian_kernel` | the generalized kernel (`κ ≈ 1`) | `--initial_k 1.0001 --lr_k 0 --lr_k_final 0` |

```bash
PYTHON_BIN=$(which python) MIPNERF360_ROOT=/path/to/360_v2 ./scripts/run_ablation.sh
# restricted rows: 10% of the full model's final primitive count
ABLATION_SCENES=garden ABLATION_VARIANTS="full no_uv" \
ABLATION_EXTRA_ARGS="--max_Gaussians_per_model <N>" ./scripts/run_ablation.sh
```

The primitive-reduction experiments train with the default configuration and a
hard cap `--max_Gaussians_per_model <N>` on the primitive count. For synthetic
scenes the cap also limits the initial random point cloud.

### Mesh extraction

Like 2DGS, FlaRe uses a separate geometry configuration for meshing: depth
distortion `1.0` from iteration 3000, normal consistency `0.05` from iteration
7000 (with a 3000-iteration ramp) and a decoder that trains for the whole run.
The normal term needs neighboring pixels, so these presets train on one
complete camera per iteration.

```bash
python source/train.py --config mesh_nerf_synthetic --source_path /path/to/nerf_synthetic/lego
python source/extract_mesh.py \
    --scene_path /path/to/nerf_synthetic/lego \
    --checkpoint output/<run-id>/checkpoints/last.checkpoint \
    --renderer flare --depth_mode median --resolution 1 \
    --bg_color_R 1 --bg_color_G 1 --bg_color_B 1 \
    --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 6.0 \
    --output_dir meshes/lego
```

The evaluated mesh is the raw fused `flare_fuse.ply`. For real scenes, train
with `--config mesh_mipnerf360` and omit the background and TSDF flags, which
then follow the 2DGS defaults.

The NeRF Synthetic evaluation is in
[`scripts/mesh_benchmark/`](scripts/mesh_benchmark):

- `export_gt_blender.py` exports world-space ground-truth meshes from the
  original Blender scenes (run inside Blender 4.2), and
  `verify_gt_alignment.py` checks their silhouettes against the dataset alpha;
- `evaluate_mesh.py` culls the mesh to the training-view visual hull, samples
  1M points by area, keeps the points visible from a training camera, and
  reports accuracy, completeness, Chamfer distance, F1 and normal consistency;
- `run_method_all.sh flare [scene ...]` trains, extracts (median-depth TSDF of
  the last checkpoint) and evaluates every scene.

Paths are read from the environment (`NERF_SYNTHETIC`, `MESH_BENCH_ROOT`,
`FLARE_PYTHON`, `CONDA_SH`; defaults in `env.sh`). The ground-truth meshes are
expected in `$MESH_BENCH_ROOT/gt/<scene>.ply`. Baselines were run with their
official code in their geometry settings and evaluated with the same
`evaluate_mesh.py`.

### Geometric editing

FlaRe primitives are exported as editable octagonal faces, edited or animated
(for example in Blender) and rendered back with the learned appearance:

```bash
python source/export_edit_ply.py \
    --checkpoint output/<run-id>/checkpoints/best.checkpoint \
    --output edits/base.ply
python source/render_edit_animation.py \
    --checkpoint output/<run-id>/checkpoints/best.checkpoint \
    --ply_dir edits/frames \
    --scene_path /path/to/scene \
    --output_dir edits/renders \
    --camera 0 --resolution 1
```

The scene path, resolution, image directory and background must match
training. Each face and its eight vertices represent one primitive: do not add,
remove, merge or reorder vertices, and keep the training scene's coordinate
system (disable axis conversion on import and export). `--deform sin` applies a
procedural sine displacement without an external editor (see `--help`).
`python scripts/smoke_test_edit_io.py` tests the interchange on the CPU.

After an edit, each primitive is refitted to its deformed polygon (centroid,
SVD tangent frame, projected extents). The renderer then corrects its
appearance (`--appearance_correction full`, the default): a per-primitive linear
map `A` restores the learned texture coordinates under shear, and the view
direction is rotated back into the primitive's original frame. `--drop_torn`
hides primitives whose deformed polygon folds over itself. Other procedural
edits: `--deform twist|stretch|bend`.

**NeuralEditor deformation benchmark.** `scripts/neuraleditor/` reproduces the
editing table on NeRF Synthetic with NeuralEditor's cages and test cameras.
The base models use the default configuration with the `(u, v)` gradient
enabled (`python source/train.py --source_path <scene> --uv_geometry_gradient`);
`run_scene.py` reads `<root>/bases/<scene>/output/1/checkpoints/best.checkpoint`.
`prepare_deformation.py` deforms the editing proxy in Blender with NeuralEditor's
unchanged `mesh_deform.py`; `run_scene.py --variants full_drop_lift` refits and
renders the 90 test views (`benchmark.py`); `make_paper_tables.py --variant
full_drop_lift` writes the table. `_lift` raises restored view directions that
fall below the lowest training camera to its elevation
(`--view_min_elevation auto`).

### Stylization

`source/render_style.py` adapts the CLIPGaussian objectives (directional CLIP
loss on the full render and on 64 random 128-px crops, VGG-19 content loss and,
for objects, a background term) to FlaRe. It optimizes the explicit colors, the
shared decoder except its view-direction branch, one descriptor shift shared by
all primitives, and the geometry with small step sizes.

```bash
python source/render_style.py \
    --source_path /path/to/360_v2/garden \
    --checkpoint output/<run-id>/checkpoints/best.checkpoint \
    --output_path style-renders/starry_night \
    --images images_4 \
    --style_image /path/to/starry_night.jpg      # or --style_prompt "..."
```

The benchmark in [`scripts/style_benchmark/`](scripts/style_benchmark) follows
the CLIPGaussian protocol (lego, hotdog, garden, bonsai; fire, mosaic, scream,
starry night; text and image conditioning; 16 scene/style pairs per condition):

```bash
source scripts/style_benchmark/env.sh          # paths: STYLE_BENCH_ROOT, NERF_SYNTHETIC, MIPNERF360, ...
scripts/style_benchmark/train_bases.sh         # FlaRe base models (style_* presets)
python3 scripts/style_benchmark/make_jobs.py   # stylization + metric jobs
python3 scripts/style_benchmark/gpu_queue.py --jobs $STYLE_BENCH_ROOT/jobs/benchmark.tsv --gpus 0
```

`clip_metrics.py` computes the CLIP metrics as CLIPGaussian's `metrics.py`, and
`consistency_metrics.py` the short- and long-range consistency (RAFT optical
flow, softmax splatting, LPIPS and RMSE between frames `i` and `i+1` / `i+7`).
`aggregate.py` and `paper_tables.py` produce the tables. The metric scripts run
in the CLIPGaussian environment (`GS_PYTHON`).

### Ray tracing

[VIEWER.md](VIEWER.md) describes the optional OptiX ray tracer that renders a
trained scene together with inserted meshes (glass or diffuse materials).

### LUT-Encoding

`scripts/encoding_2d_benchmark.py` runs the controlled 2D comparison of the
LUT encoding with hash grids (`--help` lists the paper configuration).
`scripts/calculate_model_size.py <checkpoint>` reports the inference-model size.

<!-- PUBLIC-CITATION-START -->
## Citation

```bibtex
@article{byrski2026flare,
  title={Floating Radiance Networks},
  author={Byrski, Krzysztof and Tobiasz, Rafal and Wilczynski, Grzegorz and Zielinski, Mikolaj and Baran, Dawid and Belter, Dominik and Tabor, Jacek and Spurek, Przemyslaw},
  journal={arXiv preprint arXiv:2608.05920},
  year={2026},
  url={https://arxiv.org/abs/2608.05920}
}
```
<!-- PUBLIC-CITATION-END -->

## License

FlaRe is distributed under the research-only [3D Gaussian Splatting License](LICENSE).
The repository includes code derived from the original 3D Gaussian Splatting
implementation; please review the license before use or redistribution.
