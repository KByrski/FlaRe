#!/usr/bin/env python3
"""Evaluate the best FLARE checkpoint on a scene's test split."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent
# FLARE_RENDERER_DIR selects another build of the extension (e.g. a test build).
RENDERER_DIR = Path(os.environ.get("FLARE_RENDERER_DIR", SOURCE_DIR / "renderer" / "output"))

if str(RENDERER_DIR) not in sys.path:
    sys.path.insert(0, str(RENDERER_DIR))

if os.name == "nt":
    os.add_dll_directory(str(Path(torch.__file__).resolve().parent / "lib"))

import PYOPTIXFLARERENDERER as flare_renderer

from checkpoint_io import load_model_checkpoint
from lpipsPyTorch.modules.lpips import LPIPS
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.camera_utils import cameraList_from_camInfos
from utils.image_utils import psnr
from utils.loss_utils import ssim
from utils.edge_metrics import reference_edge_metrics
from utils.descriptor_utils import pack_renderer_inputs
from utils.camera_exposure import interpolate_exposure, pose_knn


MIB = 1024.0 * 1024.0
PSNR_LINE = re.compile(
    r"^\s*(?P<iteration>\d+)\s*:\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate base and FlaRe using the checkpoint with the best test FlaRe PSNR."
    )
    parser.add_argument(
        "--scene_path",
        "--source_path",
        "-s",
        dest="scene_path",
        required=True,
        type=Path,
        help="Training scene directory (COLMAP or Blender format).",
    )
    parser.add_argument(
        "--model_path",
        "-m",
        required=True,
        type=Path,
        help="Model directory containing stats/ and checkpoints/.",
    )
    parser.add_argument(
        "--resolution",
        "-r",
        default=-1,
        type=int,
        help="Resolution setting with the same semantics as train.py (default: -1).",
    )
    parser.add_argument(
        "--images",
        default="images",
        help="COLMAP image directory name relative to the scene (default: images).",
    )
    parser.add_argument("--bg_color_R", type=float, default=0.0)
    parser.add_argument("--bg_color_G", type=float, default=0.0)
    parser.add_argument("--bg_color_B", type=float, default=0.0)
    parser.add_argument("--number_of_sides", type=int, default=8)
    parser.add_argument(
        "--ray_termination_T_threshold_inference", type=float, default=0.01
    )
    parser.add_argument(
        "--radiance_opacity_mode",
        choices=("auto", "learned", "explicit_only"),
        default="auto",
        help=(
            "Decoder opacity policy. 'auto' reads checkpoint metadata and "
            "falls back to 'learned' for historical checkpoints."
        ),
    )
    parser.add_argument(
        "--learned_opacity_weight",
        type=float,
        default=None,
        help=(
            "Override the opacity decoder blend in [0, 1]. By default it is "
            "reconstructed from checkpoint metadata and the selected iteration."
        ),
    )
    parser.add_argument(
        "--learned_color_weight",
        type=float,
        default=None,
        help=(
            "Override the RGB decoder blend in [0, 1]. By default it is "
            "reconstructed from checkpoint metadata and the selected iteration."
        ),
    )
    parser.add_argument(
        "--radiance_color_mode",
        choices=("auto", "relu", "bounded_residual"),
        default="auto",
        help="RGB decoder parameterization; 'auto' reads checkpoint metadata.",
    )
    parser.add_argument(
        "--skip_metrics",
        action="store_true",
        help="Render the complete test set without calculating PSNR/SSIM/LPIPS.",
    )
    parser.add_argument(
        "--checkpoint_role",
        default="best",
        help=(
            "Checkpoint to evaluate: 'best' (default) or a role recorded in "
            "checkpoint_metadata.json, e.g. 'best_at_10000' saved by "
            "--best_checkpoint_snapshot_interval."
        ),
    )
    parser.add_argument(
        "--output_name",
        default="evaluation.json",
        help="File name of the result in <model_path>/stats.",
    )
    return parser.parse_args()


def find_best_iteration(model_path: Path, role: str = "best") -> tuple[int, float, Path, Path]:
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    rolling_checkpoint = model_path / "checkpoints" / f"{role}.checkpoint"
    if role != "best" and not (metadata_path.is_file() and rolling_checkpoint.is_file()):
        raise FileNotFoundError(f"Checkpoint role {role!r} not found in {model_path}")
    if metadata_path.is_file() and rolling_checkpoint.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        best = metadata.get(role, {})
        if role != "best" and "iteration" in best and "value" not in best:
            # Roles such as "last" record only the iteration; report the PSNR logged at that
            # iteration (or -1 when it was not logged) instead of falling back to "best".
            stats_path = model_path / "stats" / "PSNR_test_FlaRe.txt"
            logged = -1.0
            if stats_path.is_file():
                for line in stats_path.read_text(encoding="utf-8").splitlines():
                    match = PSNR_LINE.match(line)
                    if match is not None and int(match.group("iteration")) == int(best["iteration"]):
                        logged = float(match.group("value"))
            return int(best["iteration"]), logged, stats_path, rolling_checkpoint
        if "iteration" in best and "value" in best:
            metric_name = str(best.get("metric", "PSNR_test_FlaRe"))
            return (
                int(best["iteration"]),
                float(best["value"]),
                model_path / "stats" / (metric_name + ".txt"),
                rolling_checkpoint,
            )

    stats_path = model_path / "stats" / "PSNR_test_FlaRe.txt"
    if not stats_path.is_file():
        raise FileNotFoundError(f"FlaRe PSNR history not found: {stats_path}")

    values: list[tuple[int, float]] = []
    invalid_lines: list[int] = []
    for line_number, line in enumerate(stats_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = PSNR_LINE.match(line)
        if match is None:
            invalid_lines.append(line_number)
            continue
        values.append((int(match.group("iteration")), float(match.group("value"))))

    if invalid_lines:
        lines = ", ".join(map(str, invalid_lines))
        raise ValueError(f"Invalid rows in {stats_path} at line(s): {lines}")
    if not values:
        raise ValueError(f"No PSNR measurements found in: {stats_path}")

    # Prefer the newest checkpoint when multiple iterations have the same best PSNR.
    iteration, logged_psnr = max(values, key=lambda item: (item[1], item[0]))
    checkpoint_path = (
        model_path
        / "checkpoints"
        / str(iteration)
        / f"iter_{iteration}.checkpoint"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint selected by {stats_path.name} does not exist: {checkpoint_path}"
        )

    return iteration, logged_psnr, stats_path, checkpoint_path


def resolve_radiance_opacity_mode(model_path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        stored = metadata.get("radiance", {}).get("opacity_mode")
        if stored in ("learned", "explicit_only"):
            return stored
    return "learned"


def resolve_learned_color_weight(
    model_path: Path, iteration: int, requested: float | None
) -> float:
    if requested is not None:
        if not 0.0 <= requested <= 1.0:
            raise ValueError("learned_color_weight must be in [0, 1]")
        return requested
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        return 1.0
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    radiance = metadata.get("radiance", {})
    start = int(radiance.get("color_transition_start_iteration", -1))
    end = int(radiance.get("color_transition_end_iteration", -1))
    if start < 0 and end < 0:
        return 1.0
    if not 0 <= start < end:
        raise ValueError(
            f"Invalid radiance color transition in {metadata_path}: {start}, {end}"
        )
    return float(np.clip((iteration - start) / (end - start), 0.0, 1.0))


def resolve_learned_opacity_weight(
    model_path: Path, iteration: int, requested: float | None
) -> float:
    if requested is not None:
        if not 0.0 <= requested <= 1.0:
            raise ValueError("learned_opacity_weight must be in [0, 1]")
        return requested
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        return 1.0
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    radiance = metadata.get("radiance", {})
    start = int(radiance.get("opacity_transition_start_iteration", -1))
    end = int(radiance.get("opacity_transition_end_iteration", -1))
    maximum_weight = float(radiance.get("opacity_maximum_weight", 1.0))
    if not 0.0 <= maximum_weight <= 1.0:
        raise ValueError(
            f"Invalid maximum opacity weight in {metadata_path}: {maximum_weight}"
        )
    if start < 0 and end < 0:
        return maximum_weight
    if not 0 <= start < end:
        raise ValueError(
            f"Invalid radiance opacity transition in {metadata_path}: {start}, {end}"
        )
    return maximum_weight * float(
        np.clip((iteration - start) / (end - start), 0.0, 1.0)
    )


def resolve_radiance_color_mode(model_path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        stored = metadata.get("radiance", {}).get("color_mode")
        if stored in ("relu", "bounded_residual"):
            return stored
    return "relu"


def load_test_cameras(args: argparse.Namespace) -> list[dict[str, object]]:
    scene_path = args.scene_path
    if (scene_path / "sparse").is_dir():
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            str(scene_path), args.images, True
        )
    elif (scene_path / "transforms_train.json").is_file():
        scene_info = sceneLoadTypeCallbacks["Blender"](
            str(scene_path),
            args.bg_color_R,
            args.bg_color_G,
            args.bg_color_B,
            True,
        )
    else:
        raise ValueError(
            f"Cannot recognize scene format in {scene_path}; expected sparse/ or transforms_train.json"
        )

    camera_args = SimpleNamespace(
        resolution=args.resolution,
        data_device="cuda",
        bg_color_R=args.bg_color_R,
        bg_color_G=args.bg_color_G,
        bg_color_B=args.bg_color_B,
    )
    cameras = cameraList_from_camInfos(scene_info.test_cameras, 1.0, camera_args)
    if not cameras:
        raise ValueError(f"The scene has no test cameras: {scene_path}")

    views: list[dict[str, object]] = []
    for index, camera in enumerate(cameras):
        views.append(
            {
                "name": camera.image_name or f"view_{index:04d}",
                "width": camera.image_width,
                "height": camera.image_height,
                "fov_x": float(camera.FoVx),
                "fov_y": float(camera.FoVy),
                "origin": torch.tensor(
                    -camera.R @ camera.T, dtype=torch.float32
                ),
                "right": torch.tensor(
                    camera.R.transpose(1, 0)[0, :], dtype=torch.float32
                ),
                "down": torch.tensor(
                    camera.R.transpose(1, 0)[1, :], dtype=torch.float32
                ),
                "forward": torch.tensor(
                    camera.R.transpose(1, 0)[2, :], dtype=torch.float32
                ),
                "ground_truth": camera.original_image.detach().cpu().contiguous(),
            }
        )

    del cameras, scene_info
    gc.collect()
    torch.cuda.empty_cache()
    return views


def load_model(checkpoint_path: Path, device: torch.device) -> dict[str, object]:
    return load_model_checkpoint(checkpoint_path, device)


def resolve_test_camera_exposure(
    model_path: Path,
    checkpoint_iteration: int,
    views: list[dict[str, object]],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Infer held-out exposure only from the selected training checkpoint."""
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    configuration = metadata.get("camera_exposure", {})
    if not configuration.get("enabled", False):
        return None
    selected = None
    # best/last first; best_at_<iteration> snapshots hold the same state.
    roles = ["best", "last"] + sorted(
        role for role in metadata if role.startswith("best_at_")
    )
    for role in roles:
        candidate = metadata.get(role, {})
        if not isinstance(candidate, dict):
            continue
        if int(candidate.get("iteration", -1)) == checkpoint_iteration:
            selected = candidate.get("camera_exposure_state")
            if selected is not None:
                break
    if selected is None:
        raise ValueError(
            "camera exposure is enabled but the selected checkpoint has no state"
        )

    train_origins = torch.tensor(
        configuration["training_origins"], dtype=torch.float32
    )
    train_forwards = torch.tensor(
        configuration["training_forwards"], dtype=torch.float32
    )
    test_origins = torch.stack([view["origin"] for view in views])
    test_forwards = torch.stack([view["forward"] for view in views])
    neighbor_indices, neighbor_weights = pose_knn(
        train_origins,
        train_forwards,
        test_origins,
        test_forwards,
        neighbors=int(configuration["neighbors"]),
        orientation_weight=float(configuration["orientation_weight"]),
    )
    log_gain = torch.tensor(selected["log_gain"], dtype=torch.float32)
    bias = torch.tensor(selected["bias"], dtype=torch.float32)
    return interpolate_exposure(
        log_gain, bias, neighbor_indices, neighbor_weights
    )


def process_gpu_memory_mb() -> tuple[float, str]:
    """Return this process' current GPU memory, including native CUDA/OptiX allocations."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        current_pid = os.getpid()
        memory = 0.0
        found = False
        for row in result.stdout.splitlines():
            fields = [field.strip() for field in row.split(",")]
            if len(fields) >= 2 and int(fields[0]) == current_pid:
                memory += float(fields[1])
                found = True
        if found:
            return memory, "nvidia-smi process used_memory"
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError):
        pass

    return torch.cuda.memory_reserved() / MIB, "torch.cuda.memory_reserved fallback"


def render_one(
    mode: str,
    renderer: object,
    view: dict[str, object],
    model: dict[str, object],
    args: argparse.Namespace,
    device: torch.device,
    exposure_log_gain: torch.Tensor | None = None,
    exposure_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float, str]:
    width = int(view["width"])
    height = int(view["height"])
    pixel_count = width * height

    right = view["right"].to(device)
    down = view["down"].to(device)
    forward = view["forward"].to(device)
    origins = view["origin"].to(device).repeat(pixel_count, 1)

    directions = flare_renderer.GenerateRays(
        right,
        down,
        forward,
        width,
        height,
        float(view["fov_x"]),
        float(view["fov_y"]),
    ).reshape(pixel_count, 3)
    directions /= torch.linalg.vector_norm(directions, dim=1, keepdim=True)
    image = torch.zeros((pixel_count, 3), dtype=torch.float32, device=device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()

    if mode == "base":
        renderer.Forward_inference_base(
            origins,
            directions,
            image,
            args.bg_color_R,
            args.bg_color_G,
            args.bg_color_B,
            model["m"],
            model["s"],
            model["q"],
            model["RGBA"],
            model["k"],
            args.ray_termination_T_threshold_inference,
        )
    elif mode == "FlaRe":
        renderer.Forward_inference(
            model["conditioning_variable_fp16"],
            model["features"],
            model["w1_fp16"],
            model["b1"],
            model["w2_fp16"],
            model["b2"],
            model["w3_fp16"],
            model["b3"],
            origins,
            directions,
            image,
            args.bg_color_R,
            args.bg_color_G,
            args.bg_color_B,
            model["m"],
            model["s"],
            model["q"],
            model["RGBA"],
            model["k"],
            args.ray_termination_T_threshold_inference,
        )
    else:
        raise ValueError(f"Unknown rendering mode: {mode}")

    end.record()
    end.synchronize()
    elapsed_seconds = start.elapsed_time(end) / 1000.0
    memory_mb, memory_source = process_gpu_memory_mb()

    image = image.clamp(0.0, 1.0)
    if exposure_log_gain is not None:
        if exposure_bias is None:
            raise ValueError("exposure bias is required with exposure gain")
        image = (
            torch.exp(exposure_log_gain.to(device)) * image
            + exposure_bias.to(device)
        ).clamp(0.0, 1.0)
    image_chw = (
        image
        .reshape(height, width, 3)
        .permute(2, 0, 1)
        .contiguous()
        .cpu()
    )
    return image_chw, elapsed_seconds, memory_mb, memory_source


def save_render(image: torch.Tensor, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    pixels = (
        image.permute(1, 2, 0).mul(255.0).round().byte().numpy()
    )
    Image.fromarray(pixels, mode="RGB").save(destination)


# Paper: novel-view synthesis renders the held-out views with the same
# ray-queryable primitive representation used during optimization.
def render_dataset(
    mode: str,
    renderer: object,
    views: list[dict[str, object]],
    model: dict[str, object],
    args: argparse.Namespace,
    device: torch.device,
    renders_path: Path,
    test_exposure: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    # Warm up module loading/JIT paths without including them in FPS.
    warmup_gain = None if test_exposure is None else test_exposure[0][0:1]
    warmup_bias = None if test_exposure is None else test_exposure[1][0:1]
    render_one(
        mode, renderer, views[0], model, args, device,
        warmup_gain, warmup_bias,
    )
    torch.cuda.synchronize()

    images: list[torch.Tensor] = []
    render_seconds: list[float] = []
    memory_mb: list[float] = []
    memory_source = ""

    print(f"Rendering test split with {mode} ({len(views)} views)...", flush=True)
    for index, view in enumerate(views):
        exposure_gain = None if test_exposure is None else test_exposure[0][index:index + 1]
        exposure_bias = None if test_exposure is None else test_exposure[1][index:index + 1]
        image, elapsed, used_memory, memory_source = render_one(
            mode, renderer, view, model, args, device,
            exposure_gain, exposure_bias,
        )
        if not args.skip_metrics:
            images.append(image)
        render_seconds.append(elapsed)
        memory_mb.append(used_memory)

        image_name = Path(str(view["name"])).stem
        save_render(image, renders_path / mode / f"{index:04d}_{image_name}.png")
        print(
            f"  {index + 1:4d}/{len(views)}: "
            f"{elapsed * 1000.0:.3f} ms, {used_memory:.1f} MiB",
            flush=True,
        )

    total_render_seconds = sum(render_seconds)
    performance = {
        "fps": len(views) / total_render_seconds,
        "average_render_time_ms": 1000.0 * total_render_seconds / len(views),
        "average_gpu_memory_mb": sum(memory_mb) / len(memory_mb),
        "gpu_memory_measurement": memory_source,
    }
    return images, performance


# Paper: quantitative benchmark protocol reports PSNR, SSIM, and LPIPS.
def calculate_metrics(
    images: list[torch.Tensor],
    views: list[dict[str, object]],
    lpips_vgg: LPIPS,
    device: torch.device,
) -> dict[str, object]:
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    lpips_values: list[float] = []
    edge_metric_values: dict[str, list[float]] = {}
    per_view: list[dict[str, object]] = []

    with torch.no_grad():
        for image, view in zip(images, views):
            rendered = image.unsqueeze(0).to(device)
            ground_truth = view["ground_truth"].unsqueeze(0).to(device)
            view_psnr = float(psnr(rendered, ground_truth).mean().item())
            view_ssim = float(ssim(rendered, ground_truth).item())
            view_lpips = float(lpips_vgg(rendered, ground_truth).item())
            view_edge_metrics = reference_edge_metrics(rendered, ground_truth)
            psnr_values.append(view_psnr)
            ssim_values.append(view_ssim)
            lpips_values.append(view_lpips)
            for name, value in view_edge_metrics.items():
                edge_metric_values.setdefault(name, []).append(value)
            per_view.append(
                {
                    "name": str(view["name"]),
                    "psnr": view_psnr,
                    "ssim": view_ssim,
                    "lpips_vgg": view_lpips,
                    **view_edge_metrics,
                }
            )

    result: dict[str, object] = {
        "psnr": sum(psnr_values) / len(psnr_values),
        "ssim": sum(ssim_values) / len(ssim_values),
        "lpips_vgg": sum(lpips_values) / len(lpips_values),
        "edge_definition": "top 10% GT Sobel luminance magnitude per view",
        "per_view": per_view,
    }
    result.update(
        {
            name: sum(values) / len(values)
            for name, values in edge_metric_values.items()
        }
    )
    return result


def main() -> int:
    args = parse_args()
    args.scene_path = args.scene_path.expanduser().resolve()
    args.model_path = args.model_path.expanduser().resolve()
    args.radiance_opacity_mode = resolve_radiance_opacity_mode(
        args.model_path, args.radiance_opacity_mode
    )
    args.radiance_color_mode = resolve_radiance_color_mode(
        args.model_path, args.radiance_color_mode
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    iteration, logged_psnr, psnr_path, checkpoint_path = find_best_iteration(
        args.model_path, args.checkpoint_role
    )
    args.learned_color_weight = resolve_learned_color_weight(
        args.model_path, iteration, args.learned_color_weight
    )
    args.learned_opacity_weight = resolve_learned_opacity_weight(
        args.model_path, iteration, args.learned_opacity_weight
    )
    metric_name = psnr_path.stem
    print(
        f"Selected iteration {iteration} with logged {metric_name} {logged_psnr:.8f}",
        flush=True,
    )
    print(f"Checkpoint: {checkpoint_path}", flush=True)

    views = load_test_cameras(args)
    test_exposure = resolve_test_camera_exposure(
        args.model_path, iteration, views
    )
    if test_exposure is not None:
        print(
            "Applying test exposure interpolated from training-camera poses.",
            flush=True,
        )
    model = load_model(checkpoint_path, device)
    gaussian_count = int(model["m"].shape[0])
    has_base_rgb = "RGB" in model

    # The 17-entry historical schema contains only FlaRe appearance. Ones are
    # the neutral multiplier for the compound RGB ABI, so FlaRe remains exact;
    # the unavailable explicit base renderer is skipped rather than fabricated.
    rgb_for_abi = model["RGB"] if has_base_rgb else torch.ones(
        (gaussian_count, 3), dtype=torch.float32, device=device
    )
    model["RGBA"] = torch.cat((rgb_for_abi, model["A"]), dim=1).contiguous()
    (
        model["conditioning_variable_fp16"],
        model["w1_fp16"],
    ) = pack_renderer_inputs(
        model["conditioning_variable"],
        model["w1_uv"],
        model["w1_v"],
        model["w1_conditioning"],
    )
    model["w2_fp16"] = model["w2"].to(torch.float16).contiguous()
    model["w3_fp16"] = model["w3"].to(torch.float16).contiguous()

    max_batch_size = max(int(view["width"]) * int(view["height"]) for view in views)
    renderer = flare_renderer.CPyOptiXFLARERenderer(
        args.number_of_sides, 11.3449, max_batch_size
    )
    renderer.SetLearnedOpacityEnabled(args.radiance_opacity_mode == "learned")
    renderer.SetLearnedOpacityParameters(args.learned_opacity_weight, 0.0)
    renderer.SetLearnedColorWeight(args.learned_color_weight)
    renderer.SetBoundedResidualColorEnabled(
        args.radiance_color_mode == "bounded_residual"
    )
    renderer.SetGeometry(
        model["m"],
        torch.exp(model["s"]),
        model["q"],
        torch.sigmoid(model["A"]),
        1.0 + torch.nn.functional.softplus(model["k"]),
    )
    torch.cuda.synchronize()
    resident_memory_mb, resident_memory_source = process_gpu_memory_mb()

    renders_path = args.model_path / "renders" / f"evaluation_{iteration}"
    base_images: list[torch.Tensor] = []
    if has_base_rgb:
        base_images, base_results = render_dataset(
            "base", renderer, views, model, args, device, renders_path,
            test_exposure,
        )
        base_results["available"] = True
    else:
        print(
            "Legacy 17-entry checkpoint: base RGB is unavailable; "
            "rendering FlaRe only.",
            flush=True,
        )
        base_results = {
            "available": False,
            "reason": "17-entry FlaRe-only checkpoint has no explicit base RGB",
        }
    flare_images, flare_results = render_dataset(
        "FlaRe", renderer, views, model, args, device, renders_path,
        test_exposure,
    )
    flare_results["available"] = True

    if not args.skip_metrics:
        print("Loading LPIPS-VGG and calculating image metrics...", flush=True)
        lpips_vgg = LPIPS("vgg").to(device).eval()
        if has_base_rgb:
            base_results.update(calculate_metrics(base_images, views, lpips_vgg, device))
        flare_results.update(calculate_metrics(flare_images, views, lpips_vgg, device))

    test_resolutions = sorted(
        {f'{int(view["width"])}x{int(view["height"])}' for view in views}
    )
    evaluation = {
        "scene_path": str(args.scene_path),
        "model_path": str(args.model_path),
        "resolution_argument": args.resolution,
        "test_resolutions": test_resolutions,
        "test_view_count": len(views),
        "selection": {
            "checkpoint_role": args.checkpoint_role,
            "metric": metric_name,
            "metric_file": str(psnr_path),
            "iteration": iteration,
            "logged_psnr": logged_psnr,
            "checkpoint": str(checkpoint_path),
        },
        "number_of_gaussians": gaussian_count,
        "radiance_opacity_mode": args.radiance_opacity_mode,
        "learned_opacity_weight": args.learned_opacity_weight,
        "radiance_color_mode": args.radiance_color_mode,
        "learned_color_weight": args.learned_color_weight,
        "camera_exposure_interpolated_from_training_poses": (
            test_exposure is not None
        ),
        "checkpoint_schema_entries": model["checkpoint_schema_entries"],
        "checkpoint_training_time_seconds": model["training_time_seconds"],
        "resident_gpu_memory_mb": resident_memory_mb,
        "resident_gpu_memory_measurement": resident_memory_source,
        "base": base_results,
        "FlaRe": flare_results,
        "renders_path": str(renders_path),
        "gpu": {
            "name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
        },
    }

    stats_path = args.model_path / "stats"
    stats_path.mkdir(parents=True, exist_ok=True)
    output_path = stats_path / args.output_name
    output_path.write_text(
        json.dumps(evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(json.dumps(evaluation, indent=2, allow_nan=False), flush=True)
    print(f"Saved evaluation to: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
