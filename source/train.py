#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the 3DGS_LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import tkinter as tk
import time
import os
import gc
import json
import shutil
import torch
import torch.nn as nn
import math
import torch.optim as optim
import numpy as np
from PIL import Image, ImageTk
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from utils.depth_utils import ray_parameters_to_depth_and_normal
from argparse import ArgumentParser
from arguments import (
    ApplicationParams,
    ArchitectureParams,
    EssentialParams,
    LearningParams,
    PerformanceParams,
    parse_args_with_config,
)
from utils.random_utils import numpy_generator, torch_generator
from utils.background_utils import sample_training_background
from utils.descriptor_utils import (
    BACKWARD_WARPS_PER_SM,
    pack_renderer_inputs,
    pack_projected_renderer_weights,
    prepare_projected_conditioning_inputs,
    renderer_descriptor_dim,
)
from utils.densification_geometry import (
    scale_aware_clone_split_masks,
    symmetric_long_axis_split,
)
from utils.densification_budget import (
    budgeted_densification_mask,
    enforce_survivor_budget,
)
from utils.densification_opacity import child_opacity_logits, clone_opacity_logits
from utils.densification_optimizer import two_child_adam_moments
from utils.gsplat_densification import GsplatDensificationTracker
from utils.scale_constraints import project_log_scales_
from utils.camera_exposure import (
    apply_camera_exposure,
    exposure_regularization,
    interpolate_exposure,
    pose_knn,
)
# ### ### ### ### ###

device_id = torch.cuda.current_device()
prop = torch.cuda.get_device_properties(device_id)
SM_count = prop.multi_processor_count

# ### ### ### ### ###

if os.name == "nt":
    torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.add_dll_directory(torch_lib_path)
    os.add_dll_directory("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin")
renderer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "renderer", "output"))
if renderer_path not in sys.path:
    sys.path.insert(0, renderer_path)
import PYOPTIXFLARERENDERER as py_OptiX_FLARE_renderer
# ### ### ### ### ###


def radiance_color_weight(iteration, transition_start, transition_end):
    if transition_start < 0 and transition_end < 0:
        return 1.0
    if not 0 <= transition_start < transition_end:
        raise ValueError(
            "radiance color transition must be disabled with two negative "
            "values or satisfy 0 <= start < end"
        )
    return float(np.clip(
        (iteration - transition_start) / (transition_end - transition_start),
        0.0,
        1.0,
    ))


def GenerateRays(
        indices,
        O, R, D, F,
        width, height, number_of_poses,
        fov_X, fov_Y
):
    double_tan_half_fov_X = 2.0 * np.tan(0.5 * fov_X)
    double_tan_half_fov_Y = 2.0 * np.tan(0.5 * fov_Y)
    indices = indices.to(torch.int64).unsqueeze(1)
    poses_indices = indices // (width * height)
    pixel_indices = indices % (width * height)
    y = pixel_indices // width
    x = pixel_indices % width
    d_x = (-0.5 + ((x + 0.5) / width)) * double_tan_half_fov_X
    d_y = (-0.5 + ((y + 0.5) / height)) * double_tan_half_fov_Y
    d_z = 1.0
    R = torch.gather(R, 0, poses_indices.expand(-1, 3))
    D = torch.gather(D, 0, poses_indices.expand(-1, 3))
    F = torch.gather(F, 0, poses_indices.expand(-1, 3))
    O = torch.gather(O, 0, poses_indices.expand(-1, 3))
    v = (R * d_x) + (D * d_y) + (F * d_z)
    return (O, v)
def coherent_ray_order_key(indices, tile=16):
    """Sort key grouping flat ray indices by camera, then 16x16 pixel tile."""
    pose = indices // (width * height)
    pixel = indices % (width * height)
    y = pixel // width
    x = pixel % width
    tiles_x = (width + tile - 1) // tile
    tiles_y = (height + tile - 1) // tile
    tile_index = (pose * tiles_y + y // tile) * tiles_x + x // tile
    return tile_index * (tile * tile) + (y % tile) * tile + (x % tile)
def maybe_empty_cuda_cache():
    torch.cuda.synchronize()
    if iteration % ap.gc_collect_interval == 0:
        gc.collect()
    if iteration % ap.cuda_empty_cache_interval == 0:
        torch.cuda.empty_cache()
def _checkpoint_root():
    return os.path.join("output", str(next_available_dir_id), "checkpoints")
def _checkpoint_metadata_path():
    return os.path.join(_checkpoint_root(), "checkpoint_metadata.json")
def _write_checkpoint_metadata():
    path = _checkpoint_metadata_path()
    temporary_path = path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as metadata_file:
        json.dump(checkpoint_metadata, metadata_file, indent=2)
        metadata_file.write("\n")
    os.replace(temporary_path, path)
def _checkpoint_payload():
    payload = (
        RGB, A, k,
        w1_uv, w1_v, w1_conditioning, b1, w2, b2, w3, b3,
        conditioning_variable, features, m, s, q,
        optimizer.state_dict(), training_time,
    )
    return payload
def _prune_legacy_checkpoints():
    """Remove old per-iteration files once both rolling checkpoints exist."""
    root = _checkpoint_root()
    keep = {
        os.path.abspath(os.path.join(root, "best.checkpoint")),
        os.path.abspath(os.path.join(root, "last.checkpoint")),
    }
    for directory, _, files in os.walk(root, topdown=False):
        for filename in files:
            path = os.path.abspath(os.path.join(directory, filename))
            if filename.startswith("best_at_") and directory == root:
                continue  # SnapshotBestCheckpoint
            if filename.endswith(".checkpoint") and path not in keep:
                os.remove(path)
        if directory != root:
            try:
                os.rmdir(directory)
            except OSError:
                pass
def SaveCheckpoint(role, metric_name=None, metric_value=None):
    """Replace either the best or last rolling checkpoint."""
    if role not in ("best", "last"):
        raise ValueError("Checkpoint role must be 'best' or 'last'")
    root = _checkpoint_root()
    os.makedirs(root, exist_ok=True)
    destination = os.path.join(root, role + ".checkpoint")
    temporary_path = destination + ".tmp"
    if os.path.exists(temporary_path):
        os.remove(temporary_path)
    # Reclaim the previous latest file before serialization. The best checkpoint
    # remains available if training is interrupted during this write, and peak
    # checkpoint storage never grows to three full checkpoint files.
    if role == "last" and os.path.exists(destination):
        os.remove(destination)
    last_path = os.path.join(root, "last.checkpoint")
    last_metadata = checkpoint_metadata.get("last", {})
    can_link_last = (
            role == "best"
            and os.path.isfile(last_path)
            and last_metadata.get("iteration") == iteration
    )
    if can_link_last:
        try:
            os.link(last_path, temporary_path)
        except OSError:
            shutil.copy2(last_path, temporary_path)
    else:
        torch.save(_checkpoint_payload(), temporary_path)
    os.replace(temporary_path, destination)
    entry = {"iteration": int(iteration)}
    if metric_name is not None:
        entry["metric"] = metric_name
        entry["value"] = float(metric_value)
    if lp.camera_exposure_enabled:
        entry["camera_exposure_state"] = {
            "log_gain": camera_exposure_log_gain.detach().cpu().reshape(-1).tolist(),
            "bias": camera_exposure_bias.detach().cpu().reshape(-1).tolist(),
        }
    checkpoint_metadata["architecture"] = {"descriptor_dim": int(descriptor_dim)}
    checkpoint_metadata[role] = entry
    _write_checkpoint_metadata()
    if os.path.isfile(os.path.join(root, "best.checkpoint")) and os.path.isfile(last_path):
        _prune_legacy_checkpoints()
    print("Saved " + role + " checkpoint: " + destination, flush=True)
def SnapshotBestCheckpoint():
    """Keep the best checkpoint as of this iteration (best_at_<iteration>).

    With best_checkpoint_snapshot_interval, every Nth iteration's best checkpoint
    (selected on test PSNR among the evaluations so far) is kept, so one long
    run yields the result of shorter training budgets. A hard link costs no disk
    space while the best checkpoint does not change; checkpoints are always
    replaced, never rewritten, so the link keeps its content.
    """
    interval = ap.best_checkpoint_snapshot_interval
    if interval <= 0 or iteration % interval != 0:
        return
    root = _checkpoint_root()
    source = os.path.join(root, "best.checkpoint")
    if not os.path.isfile(source) or "best" not in checkpoint_metadata:
        return
    role = f"best_at_{iteration}"
    destination = os.path.join(root, role + ".checkpoint")
    if os.path.exists(destination):
        os.remove(destination)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    checkpoint_metadata[role] = dict(
        checkpoint_metadata["best"],
        snapshot_iteration=int(iteration),
        snapshot_training_time_seconds=float(training_time),
    )
    _write_checkpoint_metadata()
    print(f"Kept best checkpoint as of iteration {iteration}: {destination}", flush=True)
def LaunchFinalEvaluation():
    """Replace training so its GPU allocations are released before rendering."""
    evaluate_script = os.path.join(os.path.dirname(__file__), "evaluate.py")
    model_path = os.path.abspath(os.path.join("output", str(next_available_dir_id)))
    command = [
        sys.executable, evaluate_script,
        "--scene_path", os.path.abspath(ep.source_path),
        "--model_path", model_path,
        "--resolution", str(ep.resolution),
        "--images", ep.images,
        "--bg_color_R", str(ep.bg_color_R),
        "--bg_color_G", str(ep.bg_color_G),
        "--bg_color_B", str(ep.bg_color_B),
        "--number_of_sides", str(pp.number_of_sides),
        "--ray_termination_T_threshold_inference",
        str(pp.ray_termination_T_threshold_inference),
        "--radiance_opacity_mode", "explicit_only",
        "--radiance_color_mode", "bounded_residual",
        "--skip_metrics",
    ]
    print("Training finished. Rendering the complete test set from the best checkpoint...", flush=True)
    os.execv(sys.executable, command)
# ### ### ### ### ###

parser = ArgumentParser(description="Training script parameters")

# ### ### ### ### ###

ep = EssentialParams(parser)
arch = ArchitectureParams(parser)
pp = PerformanceParams(parser)
lp = LearningParams(parser)
ap = ApplicationParams(parser)
args = parse_args_with_config(parser)
ep = ep.extract(args)
arch = arch.extract(args)
pp = pp.extract(args)
lp = lp.extract(args)
ap = ap.extract(args)
# ### ### ### ### ###

if (ap.real_time_preview):
    from pynput.mouse import Controller
    mouse = Controller()

# ### ### ### ### ###

reg_depth_a = -(ep.t_near * ep.t_far) / (ep.t_far - ep.t_near)
reg_depth_b = ep.t_far / (ep.t_far - ep.t_near)
# ### ### ### ### ###

safe_state(False, ep.seed)
batch_generator = torch_generator(ep.seed, "batches", "cpu")
background_rng = numpy_generator(ep.seed, "background")
gaussians = GaussianModel(arch.descriptor_dim, seed=ep.seed)
if (ep.model_path == ""):
    # Create directories
    if (not os.path.exists("output")):
        os.makedirs("output")
    next_available_dir_id = 0
    for entry in os.listdir("output"):
        full_path = os.path.join("output", entry)
        if os.path.isdir(full_path):
            if (int(entry) > next_available_dir_id):
                next_available_dir_id = int(entry)
    next_available_dir_id += 1
    os.makedirs(os.path.join("output", str(next_available_dir_id)))
    os.makedirs(os.path.join("output", str(next_available_dir_id), "checkpoints"))
    os.makedirs(os.path.join("output", str(next_available_dir_id), "renders"))
    os.makedirs(os.path.join("output", str(next_available_dir_id), "screenshots"))
    os.makedirs(os.path.join("output", str(next_available_dir_id), "stats"))
    # ##############################################################################################

    # Train model from scratch
    scene = Scene(ep, pp, lp, gaussians)
    gaussians.training_setup(lp)
else:
    next_available_dir_id = int(ep.model_path)
    # Load model from iteration
    scene = Scene(ep, pp, lp, gaussians, ep.start_iter)

descriptor_dim = int(gaussians.conditioning_variable.shape[1])
logical_input_dim = 32 + descriptor_dim
native_descriptor_dim = renderer_descriptor_dim(descriptor_dim)
inference_input_dim = 32 + native_descriptor_dim
if tuple(gaussians.w1_conditioning.shape) != (64, descriptor_dim):
    raise ValueError(
        "w1_conditioning and conditioning_variable use incompatible descriptor dimensions"
    )
print(
    f"Radiance descriptor dimension: {descriptor_dim}; logical MLP input "
    f"dimension: {logical_input_dim}; projected training CUDA input dimension: 32; "
    f"native inference CUDA input dimension: {inference_input_dim}"
)

# ### ### ### ### ###

width = scene.train_cameras[1.0][0].image_width
height = scene.train_cameras[1.0][0].image_height
bitmap_width = int(width * ap.preview_resolution_scale)
bitmap_height = int(height * ap.preview_resolution_scale)
max_batch_size = max(width * height, bitmap_width * bitmap_height)
# ### ### ### ### ###

number_of_poses = len(scene.train_cameras[1.0])
fov_x_list = []
fov_y_list = []
O_list = []
R_list = []
D_list = []
F_list = []
bitmap_list = []
alpha_list = []
for pose in range(number_of_poses):
    fov_x_pose = torch.tensor(scene.train_cameras[1.0][pose].FoVx, dtype=torch.float32, device="cuda").unsqueeze(0)
    fov_y_pose = torch.tensor(scene.train_cameras[1.0][pose].FoVy, dtype=torch.float32, device="cuda").unsqueeze(0)
    O_pose = torch.tensor(-scene.train_cameras[1.0][pose].R @ scene.train_cameras[1.0][pose].T, dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    R_pose = torch.tensor(scene.train_cameras[1.0][pose].R.transpose(1, 0)[0, :], dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    D_pose = torch.tensor(scene.train_cameras[1.0][pose].R.transpose(1, 0)[1, :], dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    F_pose = torch.tensor(scene.train_cameras[1.0][pose].R.transpose(1, 0)[2, :], dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    bitmap_pose = scene.train_cameras[1.0][pose].foreground_image.to(dtype=torch.float32).reshape(3,
                                                                                                  height * width).transpose(
        0, 1)
    alpha_pose = scene.train_cameras[1.0][pose].gt_alpha_mask.to(dtype=torch.float32).reshape(height * width, 1)
    # ### ### ### ### ###

    fov_x_list.append(fov_x_pose)
    fov_y_list.append(fov_y_pose)
    O_list.append(O_pose)
    R_list.append(R_pose)
    D_list.append(D_pose)
    F_list.append(F_pose)
    bitmap_list.append(bitmap_pose)
    alpha_list.append(alpha_pose)
fov_x = torch.cat(fov_x_list, 0)
fov_y = torch.cat(fov_y_list, 0)
O = torch.cat(O_list, 0)
R = torch.cat(R_list, 0)
D = torch.cat(D_list, 0)
F = torch.cat(F_list, 0)
bitmap = torch.cat(bitmap_list, 0)
alpha = torch.cat(alpha_list, 0)
# ### ### ### ### ###

number_of_poses_test = len(scene.test_cameras[1.0])
fov_x_list = []
fov_y_list = []
O_list = []
R_list = []
D_list = []
F_list = []
bitmap_list = []
alpha_list = []
for pose in range(number_of_poses_test):
    fov_x_pose = torch.tensor(scene.test_cameras[1.0][pose].FoVx, dtype=torch.float32, device="cuda").unsqueeze(0)
    fov_y_pose = torch.tensor(scene.test_cameras[1.0][pose].FoVy, dtype=torch.float32, device="cuda").unsqueeze(0)
    O_pose = torch.tensor(-scene.test_cameras[1.0][pose].R @ scene.test_cameras[1.0][pose].T, dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    R_pose = torch.tensor(scene.test_cameras[1.0][pose].R.transpose(1, 0)[0, :], dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    D_pose = torch.tensor(scene.test_cameras[1.0][pose].R.transpose(1, 0)[1, :], dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    F_pose = torch.tensor(scene.test_cameras[1.0][pose].R.transpose(1, 0)[2, :], dtype=torch.float32,
                          device="cuda").unsqueeze(0)
    bitmap_pose = scene.test_cameras[1.0][pose].foreground_image.to(dtype=torch.float32).reshape(3,
                                                                                                 height * width).transpose(
        0, 1)
    alpha_pose = scene.test_cameras[1.0][pose].gt_alpha_mask.to(dtype=torch.float32).reshape(height * width, 1)
    # ### ### ### ### ###

    fov_x_list.append(fov_x_pose)
    fov_y_list.append(fov_y_pose)
    O_list.append(O_pose)
    R_list.append(R_pose)
    D_list.append(D_pose)
    F_list.append(F_pose)
    bitmap_list.append(bitmap_pose)
    alpha_list.append(alpha_pose)
fov_x_test = torch.cat(fov_x_list, 0)
fov_y_test = torch.cat(fov_y_list, 0)
O_test = torch.cat(O_list, 0)
R_test = torch.cat(R_list, 0)
D_test = torch.cat(D_list, 0)
F_test = torch.cat(F_list, 0)
bitmap_test = torch.cat(bitmap_list, 0)
alpha_test = torch.cat(alpha_list, 0)
fixed_background = torch.tensor(
    [ep.bg_color_R, ep.bg_color_G, ep.bg_color_B],
    dtype=torch.float32,
    device="cuda",
).reshape(1, 3)
transparent_random_background_enabled = (
    pp.random_background and bool(torch.any(alpha < 1.0).item())
)
if not 0.0 <= pp.opaque_random_background_probability <= 1.0:
    raise ValueError(
        "opaque_random_background_probability must be in [0, 1]"
    )
if not (
    0.0 <= pp.opaque_random_background_min
    <= pp.opaque_random_background_max <= 1.0
):
    raise ValueError(
        "opaque random-background bounds must satisfy "
        "0 <= min <= max <= 1"
    )
if pp.opaque_random_background_end_iter < -1:
    raise ValueError(
        "opaque_random_background_end_iter must be -1 or non-negative"
    )
print(
    "Random-background transparency carving: "
    + ("enabled" if transparent_random_background_enabled else "disabled"),
    flush=True,
)
print(
    "Opaque-background coverage augmentation: "
    + (
        "enabled "
        f"(probability={pp.opaque_random_background_probability:.3f}, "
        f"gray=[{pp.opaque_random_background_min:.3f}, "
        f"{pp.opaque_random_background_max:.3f}], "
        f"end={pp.opaque_random_background_end_iter})"
        if pp.opaque_random_background
        else "disabled"
    ),
    flush=True,
)
# ### ### ### ### ###

# O_cam = O[27,:].clone()
# R_cam = R[27,:].clone()
# D_cam = D[27,:].clone()
# F_cam = F[27,:].clone()
O_cam = O_test[0, :].clone()
R_cam = R_test[0, :].clone()
D_cam = D_test[0, :].clone()
F_cam = F_test[0, :].clone()
# ### ### ### ### ###

renderer = py_OptiX_FLARE_renderer.CPyOptiXFLARERenderer(
    pp.number_of_sides,
    11.3449,
    max_batch_size
)
# Paper: the rendered opacity is the explicit sigmoid(A) alone, and the decoder
# predicts a bounded multiplicative colour modulation in (0.5, 2.0).
renderer.SetLearnedOpacityEnabled(False)
renderer.SetLearnedOpacityParameters(1.0, 0.0)
renderer.SetBoundedResidualColorEnabled(True)
if ap.gc_collect_interval < 1:
    raise ValueError("gc_collect_interval must be at least 1")
if ap.cuda_empty_cache_interval < 1:
    raise ValueError("cuda_empty_cache_interval must be at least 1")
if ap.best_checkpoint_snapshot_interval < 0 or ap.best_checkpoint_snapshot_interval % 1000 != 0:
    raise ValueError(
        "best_checkpoint_snapshot_interval must be 0 or a multiple of the "
        "1000-iteration evaluation interval"
    )
if ap.train_view_evaluation not in ("every", "final", "never"):
    raise ValueError(
        "train_view_evaluation must be 'every', 'final' or 'never', got "
        f"{ap.train_view_evaluation!r}"
    )
color_transition_disabled = (
    pp.radiance_color_transition_start_iter < 0
    and pp.radiance_color_transition_end_iter < 0
)
if not color_transition_disabled and not (
    0 <= pp.radiance_color_transition_start_iter
    < pp.radiance_color_transition_end_iter
):
    raise ValueError(
        "radiance color transition must be disabled with two negative values "
        "or satisfy 0 <= start < end"
    )
print(
    "Radiance color transition: "
    + (
        "disabled (fully learned)"
        if color_transition_disabled
        else (
            f"neutral through {pp.radiance_color_transition_start_iter}, "
            f"fully learned at {pp.radiance_color_transition_end_iter}"
        )
    ),
    flush=True,
)
# ### ### ### ### ###

w1_uv = gaussians.w1_uv
w1_v = gaussians.w1_v
w1_conditioning = gaussians.w1_conditioning
b1 = gaussians.b1
w2 = gaussians.w2
b2 = gaussians.b2
w3 = gaussians.w3
b3 = gaussians.b3
features = gaussians.features
conditioning_variable = gaussians.conditioning_variable
RGB = gaussians.RGB
A = gaussians.A
k = gaussians.k
m = gaussians.m
s = gaussians.s
q = gaussians.q
# ### ### ### ### ###

iteration = gaussians.iteration + 1;
training_time = gaussians.training_time;
optimizer = gaussians.optimizer
# ### ### ### ### ###

if not -1 <= lp.view_encoding_max_level <= 3:
    raise ValueError("view_encoding_max_level must lie in [-1, 3]")


def decoder_frozen_at(current_iteration):
    # The shared decoder (MLP weights and LUT features) gets no update after
    # decoder_freeze_iter.
    return lp.decoder_freeze_iter >= 0 and current_iteration > lp.decoder_freeze_iter


def inactive_view_encoding_columns(level):
    # w1_v columns are ordered (axis, level, sin/cos), matching the native
    # B fragments and gsplat_densification._view_direction_encoding.
    return [
        axis * 8 + 2 * frequency_level + component
        for axis in range(3)
        for frequency_level in range(level + 1, 4)
        for component in range(2)
    ]


# View-direction frequencies above view_encoding_max_level stay exactly zero.
inactive_view_columns = inactive_view_encoding_columns(lp.view_encoding_max_level)
with torch.no_grad():
    w1_v[:, inactive_view_columns] = 0.0
    if not lp.uv_encoding_enabled:
        w1_uv.zero_()
if not lp.uv_encoding_enabled:
    print("UV encoding: disabled (w1_uv held at zero)", flush=True)
print(f"View encoding: maximum level {lp.view_encoding_max_level}", flush=True)
# Paper: densification candidates are ranked by the screen-space positional
# gradient of an auxiliary 3DGS rasterization pass (gsplat). Its inputs are
# detached, so it never updates the FlaRe parameters.
gsplat_densification_tracker = GsplatDensificationTracker(
    camera_origins=O,
    camera_right=R,
    camera_down=D,
    camera_forward=F,
    fov_x=fov_x,
    fov_y=fov_y,
    foreground=bitmap,
    alpha=alpha,
    background=fixed_background,
    width=width,
    height=height,
    near=ep.t_near,
    far=ep.t_far,
    gaussian_count=int(m.shape[0]),
    dssim_weight=pp.gsplat_densification_dssim_weight,
    normal_scale_ratio=pp.gsplat_densification_normal_scale_ratio,
    # Colour and opacity of each primitive as the FlaRe decoder predicts them
    # at its centre, with the generalized-Gaussian scale correction.
    neural_radiance_proxy=True,
)
checkpoint_metadata = {}
metadata_path = _checkpoint_metadata_path()
if os.path.isfile(metadata_path):
    with open(metadata_path, "r", encoding="utf-8") as metadata_file:
        checkpoint_metadata = json.load(metadata_file)

if ep.warmup_end_iter <= ep.warmup_start_iter:
    raise ValueError(
        "warmup_end_iter must be greater than warmup_start_iter "
        f"(got {ep.warmup_start_iter} -> {ep.warmup_end_iter})"
    )
if lp.camera_exposure_enabled and ep.warmup_end_iter > 1:
    raise ValueError(
        "camera exposure currently requires warmup_end_iter <= 1 so one "
        "photometric path owns its gradients"
    )
if lp.camera_exposure_lr <= 0.0:
    raise ValueError("camera_exposure_lr must be positive")
for exposure_name, exposure_value in (
    ("camera_exposure_gain_l2", lp.camera_exposure_gain_l2),
    ("camera_exposure_bias_l2", lp.camera_exposure_bias_l2),
    ("camera_exposure_smoothness", lp.camera_exposure_smoothness),
    ("camera_exposure_orientation_weight", lp.camera_exposure_orientation_weight),
    ("camera_exposure_max_log_gain", lp.camera_exposure_max_log_gain),
    ("camera_exposure_max_bias", lp.camera_exposure_max_bias),
):
    if exposure_value < 0.0:
        raise ValueError(f"{exposure_name} must be non-negative")
if lp.camera_exposure_neighbors <= 0:
    raise ValueError("camera_exposure_neighbors must be positive")

camera_exposure_log_gain = torch.zeros(
    (number_of_poses, 1), dtype=torch.float32, device="cuda",
    requires_grad=lp.camera_exposure_enabled,
)
camera_exposure_bias = torch.zeros_like(
    camera_exposure_log_gain, requires_grad=lp.camera_exposure_enabled
)
camera_exposure_neighbor_indices = None
camera_exposure_test_neighbor_indices = None
camera_exposure_test_neighbor_weights = None
camera_exposure_optimizer = None
if lp.camera_exposure_enabled:
    restored_exposure = None
    loaded_iteration = int(iteration - 1)
    for checkpoint_role in ("last", "best"):
        candidate = checkpoint_metadata.get(checkpoint_role, {})
        if int(candidate.get("iteration", -1)) == loaded_iteration:
            restored_exposure = candidate.get("camera_exposure_state")
            if restored_exposure is not None:
                break
    if restored_exposure is not None:
        restored_gain = torch.as_tensor(
            restored_exposure["log_gain"], dtype=torch.float32, device="cuda"
        ).reshape(-1, 1)
        restored_bias = torch.as_tensor(
            restored_exposure["bias"], dtype=torch.float32, device="cuda"
        ).reshape(-1, 1)
        if restored_gain.shape != camera_exposure_log_gain.shape:
            raise ValueError("checkpoint camera-exposure count does not match scene")
        with torch.no_grad():
            camera_exposure_log_gain.copy_(restored_gain)
            camera_exposure_bias.copy_(restored_bias)
    camera_exposure_neighbor_indices, _ = pose_knn(
        O, F, O, F,
        neighbors=lp.camera_exposure_neighbors,
        orientation_weight=lp.camera_exposure_orientation_weight,
        exclude_self=True,
    )
    (
        camera_exposure_test_neighbor_indices,
        camera_exposure_test_neighbor_weights,
    ) = pose_knn(
        O, F, O_test, F_test,
        neighbors=lp.camera_exposure_neighbors,
        orientation_weight=lp.camera_exposure_orientation_weight,
    )
    camera_exposure_optimizer = optim.Adam(
        [camera_exposure_log_gain, camera_exposure_bias],
        lr=lp.camera_exposure_lr,
        eps=1.0e-15,
    )
    print(
        "Camera exposure compensation enabled: scalar gain+bias, "
        f"lr={lp.camera_exposure_lr:g}, neighbors={lp.camera_exposure_neighbors}, "
        "test values interpolated from training poses",
        flush=True,
    )
restored_radiance = checkpoint_metadata.get("radiance", {})
restored_color_start = restored_radiance.get("color_transition_start_iteration")
restored_color_end = restored_radiance.get("color_transition_end_iteration")
if (
    ep.model_path != ""
    and restored_color_start is not None
    and restored_color_end is not None
    and (
        int(restored_color_start), int(restored_color_end)
    ) != (
        pp.radiance_color_transition_start_iter,
        pp.radiance_color_transition_end_iter,
    )
):
    raise ValueError(
        "Checkpoint radiance color transition is "
        f"({restored_color_start}, {restored_color_end}), but this run requested "
        f"({pp.radiance_color_transition_start_iter}, "
        f"{pp.radiance_color_transition_end_iter}). Resume with the original schedule."
    )
checkpoint_metadata["architecture"] = {"descriptor_dim": descriptor_dim}
checkpoint_metadata["camera_exposure"] = {
    "enabled": bool(lp.camera_exposure_enabled),
    "learning_rate": float(lp.camera_exposure_lr),
    "gain_l2": float(lp.camera_exposure_gain_l2),
    "bias_l2": float(lp.camera_exposure_bias_l2),
    "smoothness": float(lp.camera_exposure_smoothness),
    "neighbors": int(lp.camera_exposure_neighbors),
    "orientation_weight": float(lp.camera_exposure_orientation_weight),
    "maximum_log_gain": float(lp.camera_exposure_max_log_gain),
    "maximum_bias": float(lp.camera_exposure_max_bias),
    "training_origins": O.detach().cpu().tolist() if lp.camera_exposure_enabled else None,
    "training_forwards": F.detach().cpu().tolist() if lp.camera_exposure_enabled else None,
}
checkpoint_metadata["randomness"] = {
    "seed": int(ep.seed),
    "named_streams": True,
}
checkpoint_metadata["background_training"] = {
    "transparent_random_enabled": bool(
        transparent_random_background_enabled
    ),
    "opaque_random_enabled": bool(pp.opaque_random_background),
    "opaque_probability": float(
        pp.opaque_random_background_probability
    ),
    "opaque_minimum": float(pp.opaque_random_background_min),
    "opaque_maximum": float(pp.opaque_random_background_max),
    "opaque_end_iteration": int(
        pp.opaque_random_background_end_iter
    ),
}
checkpoint_metadata["decoder_freeze_iteration"] = int(lp.decoder_freeze_iter)
checkpoint_metadata["uv_geometry_gradient"] = bool(lp.uv_geometry_gradient)
checkpoint_metadata["densification"] = {
    "opacity_pruning_threshold": float(
        pp.opacity_threshold_for_Gauss_removal
    ),
    "minimum_effective_scale": float(
        pp.min_s_norm_threshold_for_Gauss_removal
    ),
    "minimum_raw_scale": float(pp.min_s_coef_clipping_threshold),
    "maximum_raw_scale_scene_fraction": float(
        pp.max_s_coef_clipping_threshold
    ),
    "clone_scale_ratio": float(pp.densification_clone_scale_ratio),
    "gsplat_window": int(pp.gsplat_densification_window),
    "gsplat_gradient_threshold": float(
        pp.gsplat_densification_grad_threshold
    ),
    "gsplat_dssim_weight": float(pp.gsplat_densification_dssim_weight),
    "gsplat_normal_scale_ratio": float(
        pp.gsplat_densification_normal_scale_ratio
    ),
}
checkpoint_metadata["radiance"] = {
    "opacity_mode": "explicit_only",
    "color_mode": "bounded_residual",
    "color_transition_start_iteration": int(
        pp.radiance_color_transition_start_iter
    ),
    "color_transition_end_iteration": int(
        pp.radiance_color_transition_end_iter
    ),
    "view_encoding_max_level": int(lp.view_encoding_max_level),
    "uv_encoding_enabled": bool(lp.uv_encoding_enabled),
}
best_entry = checkpoint_metadata.get("best", {})
best_checkpoint_metric = best_entry.get("metric")
best_checkpoint_value = float(best_entry.get("value", -np.inf))
if ep.early_stopping_patience < 0:
    raise ValueError("early_stopping_patience must be non-negative")
# Test evaluations run every 1000 iterations; a resumed run continues counting
# from its best checkpoint.
evaluations_since_best = (
    max(0, (int(ep.start_iter) - int(best_entry["iteration"])) // 1000)
    if "iteration" in best_entry else 0
)
if ep.early_stopping_patience > 0:
    print(
        f"Early stopping: after {ep.early_stopping_patience} evaluations without "
        f"a new best checkpoint ({evaluations_since_best} so far)",
        flush=True,
    )
# ### ### ### ### ###

# Keep the normalization scale independent of the optimized primitives.  A
# Gaussian outlier must not be able to enlarge the scale limit for every other
# Gaussian in the scene.
scene_extent = float(scene.cameras_extent)
if not np.isfinite(scene_extent) or scene_extent <= 0.0:
    raise ValueError("The camera-derived scene extent must be finite and positive")
max_s_coefficient = pp.max_s_coef_clipping_threshold * scene_extent
if (
    not np.isfinite(max_s_coefficient)
    or max_s_coefficient < pp.min_s_coef_clipping_threshold
):
    raise ValueError(
        "The maximum Gaussian scale must be finite and no smaller than the minimum scale"
    )
min_log_s = math.log(pp.min_s_coef_clipping_threshold)
max_log_s = math.log(max_s_coefficient)
print(f"Fixed camera scene extent: {scene_extent}", flush=True)
print(f"Maximum Gaussian scale coefficient: {max_s_coefficient}", flush=True)
if not 0 < pp.gsplat_densification_window <= pp.densification_frequency:
    raise ValueError(
        "gsplat_densification_window must lie in (0, densification_frequency]"
    )
if pp.gsplat_densification_grad_threshold < 0.0:
    raise ValueError("gsplat_densification_grad_threshold must be non-negative")
if not 0.0 <= pp.gsplat_densification_dssim_weight <= 1.0:
    raise ValueError("gsplat_densification_dssim_weight must be in [0, 1]")
if pp.densification_clone_scale_ratio < 0.0:
    raise ValueError("densification_clone_scale_ratio must be non-negative")
if pp.max_Gaussians_per_model == 0 or pp.max_Gaussians_per_model < -1:
    raise ValueError("max_Gaussians_per_model must be -1 (unlimited) or positive")
try:
    import gsplat
except ImportError as error:
    raise RuntimeError(
        "densification requires the gsplat package (`pip install gsplat`)"
    ) from error
print(
    "Densification: gsplat "
    f"{gsplat.__version__} screen-space gradients over the last "
    f"{pp.gsplat_densification_window} iterations, "
    f"threshold={pp.gsplat_densification_grad_threshold:.3e}, "
    f"clone/split boundary={pp.densification_clone_scale_ratio:.3g} x scene extent",
    flush=True,
)

del gaussians
del scene
maybe_empty_cuda_cache()
# ### ### ### ### ###

with torch.no_grad():
    project_log_scales_(
        s,
        minimum_log_scale=min_log_s,
        maximum_log_scale=max_log_s,
    )
renderer.SetGeometry(m, torch.exp(s), q, torch.sigmoid(A), 1.0 + torch.nn.functional.softplus(k))
# Gradients through the LUT's input coordinates (u, v) reach the geometry
# (m, s, q) only with --uv_geometry_gradient (off by default).
renderer.SetUVGeometryGradientsEnabled(bool(lp.uv_geometry_gradient))
print(
    "Texture gradient to geometry (m, s, q): "
    + ("enabled" if lp.uv_geometry_gradient else "disabled"),
    flush=True,
)
# ### ### ### ### ###

# Normal consistency (mesh configurations) needs complete rasters, so those
# runs train on one full camera per iteration. Otherwise each batch holds
# width * height rays drawn at random from all training cameras.
single_camera_training_enabled = pp.reg_normal_lambda > 0.0
print(
    "Training ray sampling: "
    + ("single full camera" if single_camera_training_enabled else "mixed random rays"),
    flush=True,
)
if single_camera_training_enabled:
    indices = torch.randperm(
        number_of_poses, dtype=torch.int64, device="cpu",
        generator=batch_generator,
    )
else:
    indices = torch.randperm(
        number_of_poses * height * width, dtype=torch.int64, device="cpu",
        generator=batch_generator,
    )
batch_start_index = 0
batch_size = width * height
# ### ### ### ### ###

PSNR_max_base = -np.inf
PSNR_max_FlaRe = -np.inf
# ### ### ### ### ###


def train():
    global optimizer
    global conditioning_variable, RGB, A, k, m, s, q
    global indices, batch_start_index
    global training_time
    global PSNR_max_base, PSNR_max_FlaRe
    t1 = time.perf_counter()
    # Paper: the colour modulation is blended linearly from unity to the
    # decoder prediction (also used for the w/o-decoder ablation).
    learned_color_weight = radiance_color_weight(
        iteration,
        pp.radiance_color_transition_start_iter,
        pp.radiance_color_transition_end_iter,
    )
    renderer.SetLearnedColorWeight(learned_color_weight)
    if iteration in (
        pp.radiance_color_transition_start_iter,
        pp.radiance_color_transition_end_iter,
    ):
        print(
            f"[Radiance color transition] iteration={iteration}, "
            f"learned_weight={learned_color_weight:.6f}",
            flush=True,
        )
    densification_iter = (
            (iteration >= pp.densification_start_iter) and
            (iteration <= pp.densification_end_iter) and
            (iteration % pp.densification_frequency == 0)
    )
    first_densification_event = (
        pp.densification_start_iter
        + (-pp.densification_start_iter) % pp.densification_frequency
    )
    if iteration <= first_densification_event:
        next_densification_event = first_densification_event
    else:
        next_densification_event = (
            iteration + (-iteration) % pp.densification_frequency
        )
    # The auxiliary rasterizer renders one training view per iteration during
    # the gsplat_densification_window iterations preceding each event.
    collect_gsplat_densification = (
        iteration < pp.densification_end_iter
        and next_densification_event <= pp.densification_end_iter
        and 0 <= next_densification_event - iteration
        < pp.gsplat_densification_window
    )
    depth_lambda = (
        pp.reg_depth_lambda if iteration > pp.reg_depth_start_iter else 0.0
    )
    normal_ramp = np.clip(
        (iteration - pp.reg_normal_start_iter)
        / max(float(pp.reg_normal_ramp_iters), 1.0),
        0.0,
        1.0,
    )
    normal_lambda = pp.reg_normal_lambda * normal_ramp
    background_values = sample_training_background(
        iteration=iteration,
        rng=background_rng,
        transparent_random_enabled=transparent_random_background_enabled,
        opaque_random_enabled=pp.opaque_random_background,
        opaque_probability=pp.opaque_random_background_probability,
        opaque_minimum=pp.opaque_random_background_min,
        opaque_maximum=pp.opaque_random_background_max,
        opaque_end_iteration=pp.opaque_random_background_end_iter,
    )
    if background_values is not None:
        background = torch.as_tensor(background_values, device="cuda").reshape(1, 3)
        background_R, background_G, background_B = background_values.tolist()
    else:
        background = fixed_background
        background_R = ep.bg_color_R
        background_G = ep.bg_color_G
        background_B = ep.bg_color_B
    if single_camera_training_enabled:
        training_pose = int(indices[batch_start_index].item())
        end_of_batch = batch_start_index + 1 >= number_of_poses
        indices_chunk = torch.arange(batch_size, dtype=torch.int64, device="cuda")
        indices_chunk += training_pose * batch_size
        batch_fov_x = fov_x[training_pose].item()
        batch_fov_y = fov_y[training_pose].item()
    else:
        batch_end_index = min(
            batch_start_index + batch_size,
            number_of_poses * height * width,
        )
        end_of_batch = batch_end_index >= number_of_poses * height * width
        indices_chunk = indices[batch_start_index:batch_end_index].to(device="cuda")
        # The same random rays, processed in camera / 16x16-tile order so that
        # warps trace coherent rays; the loss and gradient are unchanged.
        indices_chunk = indices_chunk[
            torch.argsort(coherent_ray_order_key(indices_chunk))
        ]
        batch_fov_x = fov_x[0].item()
        batch_fov_y = fov_y[0].item()
    (O_chunk, v_chunk) = GenerateRays(
        indices_chunk,
        O, R, D, F,
        width, height, number_of_poses,
        batch_fov_x, batch_fov_y
    )
    v_chunk = v_chunk / torch.sqrt(torch.sum(v_chunk * v_chunk, 1, keepdim=True))

    RGBA = torch.cat([RGB, A], 1)
    # ### ### ### ### ###

    dL_dRGB_final = torch.zeros_like(RGB)
    dL_dA_final = torch.zeros_like(A)
    dL_dk_final = torch.zeros_like(k)
    dL_dw3_final = torch.zeros(8, 64, dtype=torch.float32, device="cuda")
    dL_db3_final = torch.zeros(8, dtype=torch.float32, device="cuda")
    dL_dw2_final = torch.zeros(64, 64, dtype=torch.float32, device="cuda")
    dL_db2_final = torch.zeros(64, dtype=torch.float32, device="cuda")
    dL_dw1_final = torch.zeros(64, 32, dtype=torch.float32, device="cuda")
    dL_dw1_conditioning_final = torch.zeros_like(w1_conditioning)
    dL_db1_final = torch.zeros(64, dtype=torch.float32, device="cuda")
    dL_d_conditioning_final = torch.zeros_like(conditioning_variable)
    dL_d_features_final = torch.zeros_like(features, dtype=torch.float32, device="cuda")
    dL_dm_final = torch.zeros_like(m)
    dL_ds_final = torch.zeros_like(s)
    dL_dq_final = torch.zeros_like(q)
    # ### ### ### ### ###

    # Optional warmup (off by default): a base path with only view-independent
    # primitive RGB and opacity.
    # Base model
    if (warmup_lambda < 1.0):
        img_RGB_unclamped = torch.zeros((batch_size, 3), dtype=torch.float32, device="cuda");

        # Paper: geometry-aware depth regularization accumulates ordered-hit
        # moments; this supports the geometry-oriented training variant.
        # (L_d, o_total, to_total, dL_do_total)
        depth_reg_depth_accums = torch.zeros((batch_size, 4), dtype=torch.float32, device="cuda");
        depth_and_index = torch.zeros((batch_size, 2), dtype=torch.float32, device="cuda")
        surface_normal = torch.zeros((batch_size, 3), dtype=torch.float32, device="cuda")
        normal_reg_accums = torch.zeros((batch_size, 4), dtype=torch.float32, device="cuda")
        renderer.Forward_training_base(
            O_chunk, v_chunk, img_RGB_unclamped,

            background_R, background_G, background_B,

            m, s, q, RGBA, k,

            pp.ray_termination_T_threshold_training,

            depth_reg_depth_accums, reg_depth_a, reg_depth_b,
            depth_and_index, surface_normal, normal_reg_accums
        )
        if normal_lambda > 0.0:
            expected_t = depth_reg_depth_accums[:, 3] / depth_reg_depth_accums[:, 1].clamp_min(1.0e-8)
            _, surface_normal, _ = ray_parameters_to_depth_and_normal(
                expected_t,
                depth_reg_depth_accums[:, 1] > 0.01,
                O_chunk,
                v_chunk,
                F[training_pose],
                height,
                width,
                pp.reg_normal_depth_edge_threshold,
            )
            surface_normal = surface_normal.reshape(batch_size, 3).contiguous()
        # ### ### ### ### ###

        img_RGB = torch.clamp(img_RGB_unclamped, min=0.0, max=1.0)
        img_RGB = img_RGB.detach().requires_grad_(True)
        img_RGB_for_loss = (
            apply_camera_exposure(
                img_RGB,
                camera_exposure_log_gain,
                camera_exposure_bias,
                indices_chunk // (width * height),
            )
            if lp.camera_exposure_enabled
            else img_RGB
        )
        foreground_chunk = torch.gather(bitmap, 0, indices_chunk.unsqueeze(1).expand(-1, 3))
        alpha_chunk = torch.gather(alpha, 0, indices_chunk.unsqueeze(1))
        ground_truth_chunk = foreground_chunk + background * (1.0 - alpha_chunk)
        pixel_mse = torch.mean((img_RGB_for_loss - ground_truth_chunk) ** 2)
        loss = pixel_mse
        loss.backward()
        with torch.no_grad():
            dL_dI = img_RGB.grad
            clamped = (img_RGB_unclamped != img_RGB)
            # ### ### ### ### ###

            dL_dRGB = torch.zeros_like(RGB)
            dL_dA = torch.zeros_like(A)
            dL_dk = torch.zeros_like(k)
            dL_dm = torch.zeros_like(m)
            dL_ds = torch.zeros_like(s)
            dL_dq = torch.zeros_like(q)
            # ### ### ### ### ###

            # (0, o_cum, to_cum, dL_do_cum)
            depth_normal_reg_prefix_sums = torch.zeros((batch_size, 4), dtype=torch.float32,
                                                       device="cuda");


            renderer.Backward_base(
                O_chunk, v_chunk,

                background_R, background_G, background_B,

                m, s, q, RGBA, k,

                img_RGB, dL_dI * (~clamped), dL_dRGB, dL_dA, dL_dk, dL_dm, dL_ds, dL_dq,

                pp.ray_termination_T_threshold_training,

                depth_reg_depth_accums, depth_normal_reg_prefix_sums,
                         depth_lambda / batch_size, reg_depth_a, reg_depth_b,
                depth_and_index, surface_normal, normal_reg_accums,
                         normal_lambda / batch_size
            )
            # ### ### ### ### ###

            dL_dRGB_final += (1.0 - warmup_lambda) * dL_dRGB
            dL_dA_final += (1.0 - warmup_lambda) * dL_dA
            dL_dk_final += (1.0 - warmup_lambda) * dL_dk
            dL_dm_final += (1.0 - warmup_lambda) * dL_dm
            dL_ds_final += (1.0 - warmup_lambda) * dL_ds
            dL_dq_final += (1.0 - warmup_lambda) * dL_dq
        # ### ### ### ### ###

        # PSNR is defined from MSE, not from the optimized L1/DSSIM mixture.
        PSNR_base = (-10.0 * torch.log10(pixel_mse.clamp_min(1.0e-12))).item()
        if (PSNR_base > PSNR_max_base):
            PSNR_max_base = PSNR_base
    # ### ### ### ### ###

    # During the optional warmup, gradients from the constant base renderer and
    # the full local-radiance model are blended by lambda.
    # FlaRe model
    if (warmup_lambda > 0.0):
        conditioning_projected_values, w1_conditioning_projected = (
            prepare_projected_conditioning_inputs(
                conditioning_variable.detach(),
                w1_conditioning.detach(),
            )
        )
        conditioning_projection = torch.mm(
            conditioning_projected_values,
            w1_conditioning_projected.transpose(0, 1),
        )
        w1_fixed_fp16 = pack_projected_renderer_weights(
            w1_uv.detach(),
            w1_v.detach(),
        )
        w2_fp16 = w2.detach().to(torch.float16)
        w3_fp16 = w3.detach().to(torch.float16)
        # ### ### ### ### ###

        img_RGB_unclamped = torch.zeros((batch_size, 3), dtype=torch.float32, device="cuda");

        # (L_d, o_total, to_total, dL_do_total)
        depth_reg_depth_accums = torch.zeros((batch_size, 4), dtype=torch.float32, device="cuda");
        depth_and_index = torch.zeros((batch_size, 2), dtype=torch.float32, device="cuda")
        surface_normal = torch.zeros((batch_size, 3), dtype=torch.float32, device="cuda")
        normal_reg_accums = torch.zeros((batch_size, 4), dtype=torch.float32, device="cuda")
        # Paper: full Phi((u, v), d, z_i) rendering path with LUT encoding,
        # the shared auto-decoder, and generalized-Gaussian compositing.
        renderer.Forward_training(
            conditioning_projection,
            features,

            w1_fixed_fp16,
            b1,
            w2_fp16,
            b2,
            w3_fp16,
            b3,

            O_chunk, v_chunk, img_RGB_unclamped,

            background_R, background_G, background_B,

            m, s, q, RGBA, k,

            pp.ray_termination_T_threshold_training,

            depth_reg_depth_accums, reg_depth_a, reg_depth_b,
            depth_and_index, surface_normal, normal_reg_accums
        )
        if normal_lambda > 0.0:
            expected_t = depth_reg_depth_accums[:, 3] / depth_reg_depth_accums[:, 1].clamp_min(1.0e-8)
            _, surface_normal, _ = ray_parameters_to_depth_and_normal(
                expected_t,
                depth_reg_depth_accums[:, 1] > 0.01,
                O_chunk,
                v_chunk,
                F[training_pose],
                height,
                width,
                pp.reg_normal_depth_edge_threshold,
            )
            surface_normal = surface_normal.reshape(batch_size, 3).contiguous()
        # ### ### ### ### ###

        img_RGB = torch.clamp(img_RGB_unclamped, min=0.0, max=1.0)
        img_RGB = img_RGB.detach().requires_grad_(True)
        img_RGB_for_loss = (
            apply_camera_exposure(
                img_RGB,
                camera_exposure_log_gain,
                camera_exposure_bias,
                indices_chunk // (width * height),
            )
            if lp.camera_exposure_enabled
            else img_RGB
        )
        foreground_chunk = torch.gather(bitmap, 0, indices_chunk.unsqueeze(1).expand(-1, 3))
        alpha_chunk = torch.gather(alpha, 0, indices_chunk.unsqueeze(1))
        ground_truth_chunk = foreground_chunk + background * (1.0 - alpha_chunk)
        pixel_mse = torch.mean((img_RGB_for_loss - ground_truth_chunk) ** 2)
        loss = pixel_mse
        if lp.camera_exposure_enabled:
            loss = loss + exposure_regularization(
                camera_exposure_log_gain,
                camera_exposure_bias,
                camera_exposure_neighbor_indices,
                gain_l2=lp.camera_exposure_gain_l2,
                bias_l2=lp.camera_exposure_bias_l2,
                smoothness=lp.camera_exposure_smoothness,
            )
        loss.backward()
        with torch.no_grad():
            dL_dI = img_RGB.grad
            clamped = (img_RGB_unclamped != img_RGB)
            # ### ### ### ### ###

            dL_dRGB = torch.zeros_like(RGB)
            dL_dA = torch.zeros_like(A)
            dL_dk = torch.zeros_like(k)
            backward_workspace_count = BACKWARD_WARPS_PER_SM * SM_count
            dL_dw3 = torch.zeros((backward_workspace_count, 8 * 64), dtype=torch.float32, device="cuda")
            dL_db3 = torch.zeros((backward_workspace_count, 8 * 8), dtype=torch.float32, device="cuda")
            dL_dw2 = torch.zeros((backward_workspace_count, 64 * 64), dtype=torch.float32, device="cuda")
            dL_db2 = torch.zeros((backward_workspace_count, 64 * 8), dtype=torch.float32, device="cuda")
            dL_dw1 = torch.zeros((backward_workspace_count, 64 * 32), dtype=torch.float32, device="cuda")
            dL_db1 = torch.zeros((backward_workspace_count, 64 * 8), dtype=torch.float32, device="cuda")
            dL_d_conditioning_projection = torch.zeros_like(conditioning_projection)
            dL_d_features = torch.zeros_like(features, dtype=torch.float32, device="cuda")
            dL_dm = torch.zeros_like(m)
            dL_ds = torch.zeros_like(s)
            dL_dq = torch.zeros_like(q)
            # ### ### ### ### ###

            # (0, o_cum, to_cum, dL_do_cum)
            depth_normal_reg_prefix_sums = torch.zeros((batch_size, 4), dtype=torch.float32,
                                                       device="cuda");

            # A frozen decoder needs no weight or LUT-feature gradients: the
            # native backward skips them and the reductions below are not run.
            decoder_gradients_needed = not decoder_frozen_at(iteration)
            renderer.SetDecoderGradientsEnabled(decoder_gradients_needed)

            renderer.Backward(
                conditioning_projection,
                features,

                w1_fixed_fp16,
                b1,
                w2_fp16,
                b2,
                w3_fp16,
                b3,

                O_chunk, v_chunk,

                background_R, background_G, background_B,

                m, s, q, RGBA, k,

                img_RGB, dL_dI * (~clamped), dL_dRGB, dL_dA, dL_dk, dL_dw3, dL_db3, dL_dw2, dL_db2, dL_dw1, dL_db1,
                dL_d_conditioning_projection, dL_d_features, dL_dm, dL_ds, dL_dq,

                pp.ray_termination_T_threshold_training,

                depth_reg_depth_accums, depth_normal_reg_prefix_sums,
                         depth_lambda / batch_size, reg_depth_a, reg_depth_b,
                depth_and_index, surface_normal, normal_reg_accums,
                         normal_lambda / batch_size
            )
            if decoder_gradients_needed:
                dL_dw3 = dL_dw3.sum(0)
                dL_dw3 = dL_dw3.reshape((8, 2, 32))
                dL_dw3 = dL_dw3.transpose(1, 2)
                dL_dw3 = dL_dw3.reshape((8, 8, -1))
                dL_dw3 = dL_dw3.transpose(0, 1)
                dL_dw3 = dL_dw3.flatten(1, 2)
                dL_db3 = dL_db3.sum(0)
                dL_db3 = dL_db3.reshape((2, 32))
                dL_db3 = dL_db3.transpose(0, 1)
                dL_db3 = dL_db3.reshape((8, 8))
                dL_db3 = dL_db3.sum(1)
                dL_dw2 = dL_dw2.sum(0)
                dL_dw2 = dL_dw2.reshape((64, 2, 32))
                dL_dw2 = dL_dw2.transpose(1, 2)
                dL_dw2 = dL_dw2.reshape((8, 8, 8, -1))
                dL_dw2 = dL_dw2.transpose(1, 2)
                dL_dw2 = dL_dw2.flatten(0, 1)
                dL_dw2 = dL_dw2.flatten(1, 2)
                dL_db2 = dL_db2.sum(0)
                dL_db2 = dL_db2.reshape((8, 2, 32))
                dL_db2 = dL_db2.transpose(1, 2)
                dL_db2 = dL_db2.reshape((8, 8, -1))
                dL_db2 = dL_db2.sum(2)
                dL_db2 = dL_db2.flatten(0, 1)
                dL_dw1 = dL_dw1.sum(0)
                dL_dw1 = dL_dw1.reshape((32, 2, 32))
                dL_dw1 = dL_dw1.transpose(1, 2)
                dL_dw1 = dL_dw1.reshape((8, 4, 8, -1))
                dL_dw1 = dL_dw1.transpose(1, 2)
                dL_dw1 = dL_dw1.flatten(0, 1)
                dL_dw1 = dL_dw1.flatten(1, 2)
                dL_db1 = dL_db1.sum(0)
                dL_db1 = dL_db1.reshape((8, 2, 32))
                dL_db1 = dL_db1.transpose(1, 2)
                dL_db1 = dL_db1.reshape((8, 8, -1))
                dL_db1 = dL_db1.sum(2)
                dL_db1 = dL_db1.flatten(0, 1)
            dL_d_conditioning = torch.mm(
                dL_d_conditioning_projection,
                w1_conditioning_projected,
            )
            if decoder_gradients_needed:
                dL_dw1_conditioning = torch.mm(
                    dL_d_conditioning_projection.transpose(0, 1),
                    conditioning_projected_values,
                )
            # ### ### ### ### ###

            dL_dRGB_final += warmup_lambda * dL_dRGB
            dL_dA_final += warmup_lambda * dL_dA
            dL_dk_final += warmup_lambda * dL_dk
            if decoder_gradients_needed:
                dL_dw3_final += warmup_lambda * dL_dw3
                dL_db3_final += warmup_lambda * dL_db3
                dL_dw2_final += warmup_lambda * dL_dw2
                dL_db2_final += warmup_lambda * dL_db2
                dL_dw1_final += warmup_lambda * dL_dw1
                dL_dw1_conditioning_final += warmup_lambda * dL_dw1_conditioning
                dL_db1_final += warmup_lambda * dL_db1
                dL_d_features_final += warmup_lambda * dL_d_features
            dL_d_conditioning_final += warmup_lambda * dL_d_conditioning
            dL_dm_final += warmup_lambda * dL_dm
            dL_ds_final += warmup_lambda * dL_ds
            dL_dq_final += warmup_lambda * dL_dq
        # ### ### ### ### ###

        # Keep progress PSNR comparable with baseline and evaluation metrics.
        PSNR_FlaRe = (-10.0 * torch.log10(pixel_mse.clamp_min(1.0e-12))).item()
        if (PSNR_FlaRe > PSNR_max_FlaRe):
            PSNR_max_FlaRe = PSNR_FlaRe
    # ### ### ### ### ###
    if collect_gsplat_densification:
        gsplat_densification_tracker.collect(
            means=m,
            log_scales=s,
            quaternions=q,
            opacity_logits=A,
            colors=RGB,
            kappa_logits=k,
            descriptors=conditioning_variable,
            features=features,
            w1_uv=w1_uv,
            w1_view=w1_v,
            w1_conditioning=w1_conditioning,
            b1=b1,
            w2=w2,
            b2=b2,
            w3=w3,
            b3=b3,
            learned_color_weight=learned_color_weight,
            learned_opacity=False,
            bounded_residual_color=True,
            iteration=iteration,
        )

    # Paper: densification and pruning update the explicit primitive set
    # during optimization; the optional cap drives the primitive-budget study.
    if (densification_iter):
        # Adam moments of the centres before this step; the first child of a
        # split inherits them, the second the post-step moments.
        if (iteration == 1):
            m_before_exp_avg = torch.zeros_like(m)
            m_before_exp_avg_sq = torch.zeros_like(m)
        else:
            state_dict_old = optimizer.state_dict()
            state_old = state_dict_old['state']
            m_before_exp_avg = state_old[13]['exp_avg'].clone()
            m_before_exp_avg_sq = state_old[13]['exp_avg_sq'].clone()
    # ### ### ### ### ###

    s_squared = torch.exp(s.detach()) ** 2
    # ### ### ### ### ###

    w1_uv.grad = dL_dw1_final[:, 0:8]
    if not lp.uv_encoding_enabled:
        w1_uv.grad.zero_()
    w1_v.grad = dL_dw1_final[:, 8:32]
    w1_v.grad[:, inactive_view_columns] = 0.0
    w1_conditioning.grad = dL_dw1_conditioning_final
    b1.grad = dL_db1_final
    w2.grad = dL_dw2_final
    b2.grad = dL_db2_final
    w3.grad = nn.functional.pad(dL_dw3_final, (0, 0, 0, 8), "constant", 0.0)
    b3.grad = nn.functional.pad(dL_db3_final, (0, 8), "constant", 0.0)
    features.grad = dL_d_features_final
    # Optional decoder freeze: grad=None makes Adam skip the MLP weights and the
    # shared LUT features entirely (no update, no momentum), as for descriptors.
    decoder_frozen = decoder_frozen_at(iteration)
    if decoder_frozen:
        for decoder_parameter in (w1_uv, w1_v, w1_conditioning, b1, w2, b2, w3, b3, features):
            decoder_parameter.grad = None
        if iteration == lp.decoder_freeze_iter + 1:
            print(f"[Decoder freeze] iteration={iteration}, MLP and LUT features frozen", flush=True)
    # A zero gradient is not a hard freeze: Adam momentum would still move the
    # descriptors. grad=None makes Adam skip both the update and state decay.
    conditioning_variable.grad = dL_d_conditioning_final
    RGB.grad = dL_dRGB_final
    A.grad = dL_dA_final
    k.grad = dL_dk_final
    m.grad = dL_dm_final
    # Paper: L_s discourages excessively large planar primitives.
    s.grad = dL_ds_final + (
                (pp.reg_scale_lambda / m.shape[0]) * (s_squared / torch.sqrt(s_squared.sum(1, keepdim=True))))
    q.grad = dL_dq_final
    # ### ### ### ### ###

    optimizer.step()
    with torch.no_grad():
        # Stale moments from a resumed full-bandwidth run must not revive
        # masked view features.
        w1_v[:, inactive_view_columns] = 0.0
        if not lp.uv_encoding_enabled:
            w1_uv.zero_()
    if lp.camera_exposure_enabled:
        camera_exposure_optimizer.step()
        camera_exposure_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            # Fix the radiance/exposure gauge: exposure may explain only
            # relative camera variation, while FlaRe owns the dataset mean.
            camera_exposure_log_gain.sub_(camera_exposure_log_gain.mean())
            camera_exposure_bias.sub_(camera_exposure_bias.mean())
            camera_exposure_log_gain.clamp_(
                -lp.camera_exposure_max_log_gain,
                lp.camera_exposure_max_log_gain,
            )
            camera_exposure_bias.clamp_(
                -lp.camera_exposure_max_bias,
                lp.camera_exposure_max_bias,
            )
    # ### ### ### ### ###

    if end_of_batch:
        permutation_size = (
            number_of_poses
            if single_camera_training_enabled
            else number_of_poses * height * width
        )
        indices = torch.randperm(
            permutation_size, dtype=torch.int64, device="cpu",
            generator=batch_generator,
        )
        batch_start_index = 0
    elif single_camera_training_enabled:
        batch_start_index += 1
    else:
        batch_start_index = batch_end_index
    # ###############################################################################################

    if (lp.lr_RGB_exp_decay_coef <= 0.0):
        lr_RGB_current = float(np.maximum(lp.lr_RGB * np.exp(lp.lr_RGB_exp_decay_coef * iteration), lp.lr_RGB_final))
    else:
        lr_RGB_current = float(np.minimum(lp.lr_RGB * np.exp(lp.lr_RGB_exp_decay_coef * iteration), lp.lr_RGB_final))
    if (lp.lr_A_exp_decay_coef <= 0.0):
        lr_A_current = float(np.maximum(lp.lr_A * np.exp(lp.lr_A_exp_decay_coef * iteration), lp.lr_A_final))
    else:
        lr_A_current = float(np.minimum(lp.lr_A * np.exp(lp.lr_A_exp_decay_coef * iteration), lp.lr_A_final))
    if (lp.lr_k_exp_decay_coef <= 0.0):
        lr_k_current = float(np.maximum(lp.lr_k * np.exp(lp.lr_k_exp_decay_coef * iteration), lp.lr_k_final))
    else:
        lr_k_current = float(np.minimum(lp.lr_k * np.exp(lp.lr_k_exp_decay_coef * iteration), lp.lr_k_final))
    if (lp.lr_w1_uv_exp_decay_coef <= 0.0):
        lr_w1_uv_current = float(
            np.maximum(lp.lr_w1_uv * np.exp(lp.lr_w1_uv_exp_decay_coef * iteration), lp.lr_w1_uv_final))
    else:
        lr_w1_uv_current = float(
            np.minimum(lp.lr_w1_uv * np.exp(lp.lr_w1_uv_exp_decay_coef * iteration), lp.lr_w1_uv_final))
    if (lp.lr_w1_v_exp_decay_coef <= 0.0):
        lr_w1_v_current = float(
            np.maximum(lp.lr_w1_v * np.exp(lp.lr_w1_v_exp_decay_coef * iteration), lp.lr_w1_v_final))
    else:
        lr_w1_v_current = float(
            np.minimum(lp.lr_w1_v * np.exp(lp.lr_w1_v_exp_decay_coef * iteration), lp.lr_w1_v_final))
    if (lp.lr_w1_conditioning_exp_decay_coef <= 0.0):
        lr_w1_conditioning_current = float(
            np.maximum(lp.lr_w1_conditioning * np.exp(lp.lr_w1_conditioning_exp_decay_coef * iteration),
                       lp.lr_w1_conditioning_final))
    else:
        lr_w1_conditioning_current = float(
            np.minimum(lp.lr_w1_conditioning * np.exp(lp.lr_w1_conditioning_exp_decay_coef * iteration),
                       lp.lr_w1_conditioning_final))
    if (lp.lr_b1_exp_decay_coef <= 0.0):
        lr_b1_current = float(np.maximum(lp.lr_b1 * np.exp(lp.lr_b1_exp_decay_coef * iteration), lp.lr_b1_final))
    else:
        lr_b1_current = float(np.minimum(lp.lr_b1 * np.exp(lp.lr_b1_exp_decay_coef * iteration), lp.lr_b1_final))
    if (lp.lr_w2_exp_decay_coef <= 0.0):
        lr_w2_current = float(np.maximum(lp.lr_w2 * np.exp(lp.lr_w2_exp_decay_coef * iteration), lp.lr_w2_final))
    else:
        lr_w2_current = float(np.minimum(lp.lr_w2 * np.exp(lp.lr_w2_exp_decay_coef * iteration), lp.lr_w2_final))
    if (lp.lr_b2_exp_decay_coef <= 0.0):
        lr_b2_current = float(np.maximum(lp.lr_b2 * np.exp(lp.lr_b2_exp_decay_coef * iteration), lp.lr_b2_final))
    else:
        lr_b2_current = float(np.minimum(lp.lr_b2 * np.exp(lp.lr_b2_exp_decay_coef * iteration), lp.lr_b2_final))
    if (lp.lr_w3_exp_decay_coef <= 0.0):
        lr_w3_current = float(np.maximum(lp.lr_w3 * np.exp(lp.lr_w3_exp_decay_coef * iteration), lp.lr_w3_final))
    else:
        lr_w3_current = float(np.minimum(lp.lr_w3 * np.exp(lp.lr_w3_exp_decay_coef * iteration), lp.lr_w3_final))
    if (lp.lr_b3_exp_decay_coef <= 0.0):
        lr_b3_current = float(np.maximum(lp.lr_b3 * np.exp(lp.lr_b3_exp_decay_coef * iteration), lp.lr_b3_final))
    else:
        lr_b3_current = float(np.minimum(lp.lr_b3 * np.exp(lp.lr_b3_exp_decay_coef * iteration), lp.lr_b3_final))
    if (lp.lr_conditioning_exp_decay_coef <= 0.0):
        lr_conditioning_current = float(
            np.maximum(lp.lr_conditioning * np.exp(lp.lr_conditioning_exp_decay_coef * iteration),
                       lp.lr_conditioning_final))
    else:
        lr_conditioning_current = float(
            np.minimum(lp.lr_conditioning * np.exp(lp.lr_conditioning_exp_decay_coef * iteration),
                       lp.lr_conditioning_final))
    if (lp.lr_features_exp_decay_coef <= 0.0):
        lr_features_current = float(
            np.maximum(lp.lr_features * np.exp(lp.lr_features_exp_decay_coef * iteration), lp.lr_features_final))
    else:
        lr_features_current = float(
            np.minimum(lp.lr_features * np.exp(lp.lr_features_exp_decay_coef * iteration), lp.lr_features_final))
    if (lp.lr_m_exp_decay_coef <= 0.0):
        lr_m_current = float(np.maximum(lp.lr_m * np.exp(lp.lr_m_exp_decay_coef * iteration), lp.lr_m_final))
    else:
        lr_m_current = float(np.minimum(lp.lr_m * np.exp(lp.lr_m_exp_decay_coef * iteration), lp.lr_m_final))
    if (lp.lr_s_exp_decay_coef <= 0.0):
        lr_s_current = float(np.maximum(lp.lr_s * np.exp(lp.lr_s_exp_decay_coef * iteration), lp.lr_s_final))
    else:
        lr_s_current = float(np.minimum(lp.lr_s * np.exp(lp.lr_s_exp_decay_coef * iteration), lp.lr_s_final))
    if (lp.lr_q_exp_decay_coef <= 0.0):
        lr_q_current = float(np.maximum(lp.lr_q * np.exp(lp.lr_q_exp_decay_coef * iteration), lp.lr_q_final))
    else:
        lr_q_current = float(np.minimum(lp.lr_q * np.exp(lp.lr_q_exp_decay_coef * iteration), lp.lr_q_final))
    # ### ### ### ### ###

    if (densification_iter):
        with torch.no_grad():
            m = m.detach()
            s = s.detach()
            q = q.detach()
            RGB = RGB.detach()
            A = A.detach()
            k = k.detach()
            conditioning_variable = conditioning_variable.detach()
            # ### ### ### ### ###

            state_dict_old = optimizer.state_dict()
            state_old = state_dict_old['state']
            # Paper: remove primitives whose effective generalized-Gaussian
            # support is negligible under the opacity and scale thresholds.
            # Opacity pruning
            k_final = 1.0 + torch.nn.functional.softplus(k)
            A_final = torch.sigmoid(A)
            scale = torch.clamp(k_final * (11.3449 + (2.0 * torch.log(A_final))), min=0.0)
            scale = (scale ** (1.0 / (2.0 * k_final))) / np.sqrt(11.3449)
            s_norm = torch.sqrt((torch.exp(s) ** 2).sum(1)) * scale.squeeze(1)
            mask_threshold_pruning = (
                    (A >= np.log(pp.opacity_threshold_for_Gauss_removal / (
                                1.0 - pp.opacity_threshold_for_Gauss_removal))).squeeze(1) &
                    (s_norm >= pp.min_s_norm_threshold_for_Gauss_removal)
            )
            mask_opacity, budget_pruned_count = enforce_survivor_budget(
                mask_threshold_pruning,
                A_final.squeeze(1),
                pp.max_Gaussians_per_model,
            )
            densification_gaussian_budget = pp.max_Gaussians_per_model
            m_prune = m[mask_opacity];
            m_prune_exp_avg = state_old[13]['exp_avg'][mask_opacity];
            m_prune_exp_avg_sq = state_old[13]['exp_avg_sq'][mask_opacity];

            s_prune = s[mask_opacity]
            s_prune_exp_avg = state_old[14]['exp_avg'][mask_opacity]
            s_prune_exp_avg_sq = state_old[14]['exp_avg_sq'][mask_opacity]
            q_prune = q[mask_opacity]
            q_prune_exp_avg = state_old[15]['exp_avg'][mask_opacity]
            q_prune_exp_avg_sq = state_old[15]['exp_avg_sq'][mask_opacity]
            RGB_prune = RGB[mask_opacity]
            RGB_prune_exp_avg = state_old[0]['exp_avg'][mask_opacity]
            RGB_prune_exp_avg_sq = state_old[0]['exp_avg_sq'][mask_opacity]
            A_prune = A[mask_opacity]
            A_prune_exp_avg = state_old[1]['exp_avg'][mask_opacity]
            A_prune_exp_avg_sq = state_old[1]['exp_avg_sq'][mask_opacity]
            k_prune = k[mask_opacity]
            k_prune_exp_avg = state_old[2]['exp_avg'][mask_opacity]
            k_prune_exp_avg_sq = state_old[2]['exp_avg_sq'][mask_opacity]
            conditioning_variable_prune = conditioning_variable[mask_opacity]
            conditioning_variable_prune_exp_avg = state_old[11]['exp_avg'][mask_opacity]
            conditioning_variable_prune_exp_avg_sq = state_old[11]['exp_avg_sq'][mask_opacity]
            # Paper: candidates are the primitives whose accumulated
            # screen-space positional gradient (auxiliary gsplat pass) exceeds
            # the threshold; the budget keeps the largest scores.
            gsplat_score, gsplat_observation_count, _ = (
                gsplat_densification_tracker.scores()
            )
            kept_gsplat_score = gsplat_score[mask_opacity]
            observed = gsplat_observation_count[mask_opacity] >= 1.0
            gsplat_selection_score = torch.where(
                observed,
                kept_gsplat_score,
                torch.zeros_like(kept_gsplat_score),
            )
            mask_densify, _ = budgeted_densification_mask(
                gsplat_selection_score,
                pp.gsplat_densification_grad_threshold,
                int(m_prune.shape[0]),
                densification_gaussian_budget,
            )
            # Small candidates are cloned, large ones split along their longer
            # axis. Both operations add exactly one primitive.
            mask_clone, mask_split = scale_aware_clone_split_masks(
                mask_densify,
                s_prune,
                scene_extent=scene_extent,
                clone_scale_ratio=pp.densification_clone_scale_ratio,
            )
            if not torch.equal(mask_clone | mask_split, mask_densify):
                raise RuntimeError("Clone/split partition lost selected primitives")
            mask_orig = ~mask_split
            (
                m_densify_first,
                m_densify_second,
                s_densify_split,
            ) = symmetric_long_axis_split(
                m_prune[mask_split],
                s_prune[mask_split],
                q_prune[mask_split],
            )

            m_orig = m_prune[mask_orig];
            m_orig_exp_avg = m_prune_exp_avg[mask_orig];
            m_orig_exp_avg_sq = m_prune_exp_avg_sq[mask_orig];

            m_clone = m_prune[mask_clone]
            m_clone_exp_avg = m_prune_exp_avg[mask_clone]
            m_clone_exp_avg_sq = m_prune_exp_avg_sq[mask_clone]

            m_densify_before = m_densify_first;
            m_densify_before_exp_avg = m_before_exp_avg[mask_opacity][mask_split];
            m_densify_before_exp_avg_sq = m_before_exp_avg_sq[mask_opacity][mask_split];

            m_densify = m_densify_second;
            m_densify_exp_avg = m_prune_exp_avg[mask_split];
            m_densify_exp_avg_sq = m_prune_exp_avg_sq[mask_split];

            m_densify_new = torch.cat([m_densify_before, m_densify], 0)
            m_densify_new_exp_avg, m_densify_new_exp_avg_sq = two_child_adam_moments(
                m_densify_before_exp_avg,
                m_densify_before_exp_avg_sq,
                m_densify_exp_avg,
                m_densify_exp_avg_sq,
                "inherit",
            )
            del m_densify_before, m_densify
            del m_densify_first, m_densify_second
            del m_densify_before_exp_avg, m_densify_exp_avg
            del m_densify_before_exp_avg_sq, m_densify_exp_avg_sq
            m_new = torch.cat([m_orig, m_clone, m_densify_new], 0)
            m_new_exp_avg = torch.cat(
                [m_orig_exp_avg, m_clone_exp_avg, m_densify_new_exp_avg], 0
            )
            m_new_exp_avg_sq = torch.cat(
                [m_orig_exp_avg_sq, m_clone_exp_avg_sq, m_densify_new_exp_avg_sq], 0
            )
            del m_orig, m_clone, m_densify_new
            del m_orig_exp_avg, m_clone_exp_avg, m_densify_new_exp_avg
            del m_orig_exp_avg_sq, m_clone_exp_avg_sq, m_densify_new_exp_avg_sq
            del m_prune
            del m_prune_exp_avg
            del m_prune_exp_avg_sq
            del m_before_exp_avg
            del m_before_exp_avg_sq
            del m
            # ### ### ### ### ###

            s_orig = s_prune[mask_orig]
            s_orig_exp_avg = s_prune_exp_avg[mask_orig]
            s_orig_exp_avg_sq = s_prune_exp_avg_sq[mask_orig]
            s_clone = s_prune[mask_clone]
            s_clone_exp_avg = s_prune_exp_avg[mask_clone]
            s_clone_exp_avg_sq = s_prune_exp_avg_sq[mask_clone]
            s_densify = s_densify_split
            s_densify_exp_avg = s_prune_exp_avg[mask_split]
            s_densify_exp_avg_sq = s_prune_exp_avg_sq[mask_split]
            s_densify_new = torch.cat([s_densify, s_densify], 0)
            s_densify_new_exp_avg, s_densify_new_exp_avg_sq = two_child_adam_moments(
                s_densify_exp_avg,
                s_densify_exp_avg_sq,
                s_densify_exp_avg,
                s_densify_exp_avg_sq,
                # Split children drop the directional first moment of their
                # scales and keep the second moment.
                "reset_first_moment",
            )
            del s_densify
            del s_densify_split
            del s_densify_exp_avg
            del s_densify_exp_avg_sq
            s_new = torch.cat([s_orig, s_clone, s_densify_new], 0)
            s_new_exp_avg = torch.cat(
                [s_orig_exp_avg, s_clone_exp_avg, s_densify_new_exp_avg], 0
            )
            s_new_exp_avg_sq = torch.cat(
                [s_orig_exp_avg_sq, s_clone_exp_avg_sq, s_densify_new_exp_avg_sq], 0
            )
            del s_orig, s_clone, s_densify_new
            del s_orig_exp_avg, s_clone_exp_avg, s_densify_new_exp_avg
            del s_orig_exp_avg_sq, s_clone_exp_avg_sq, s_densify_new_exp_avg_sq
            del s_prune
            del s_prune_exp_avg
            del s_prune_exp_avg_sq
            del s
            # ### ### ### ### ###

            q_orig = q_prune[mask_orig]
            q_orig_exp_avg = q_prune_exp_avg[mask_orig]
            q_orig_exp_avg_sq = q_prune_exp_avg_sq[mask_orig]
            q_clone = q_prune[mask_clone]
            q_clone_exp_avg = q_prune_exp_avg[mask_clone]
            q_clone_exp_avg_sq = q_prune_exp_avg_sq[mask_clone]
            q_densify = q_prune[mask_split]
            q_densify_exp_avg = q_prune_exp_avg[mask_split]
            q_densify_exp_avg_sq = q_prune_exp_avg_sq[mask_split]
            q_densify_new = torch.cat([q_densify, q_densify], 0)
            q_densify_new_exp_avg = torch.cat([q_densify_exp_avg, q_densify_exp_avg], 0)
            q_densify_new_exp_avg_sq = torch.cat([q_densify_exp_avg_sq, q_densify_exp_avg_sq], 0)
            del q_densify
            del q_densify_exp_avg
            del q_densify_exp_avg_sq
            q_new = torch.cat([q_orig, q_clone, q_densify_new], 0)
            q_new_exp_avg = torch.cat(
                [q_orig_exp_avg, q_clone_exp_avg, q_densify_new_exp_avg], 0
            )
            q_new_exp_avg_sq = torch.cat(
                [q_orig_exp_avg_sq, q_clone_exp_avg_sq, q_densify_new_exp_avg_sq], 0
            )
            del q_orig, q_clone, q_densify_new
            del q_orig_exp_avg, q_clone_exp_avg, q_densify_new_exp_avg
            del q_orig_exp_avg_sq, q_clone_exp_avg_sq, q_densify_new_exp_avg_sq
            del q_prune
            del q_prune_exp_avg
            del q_prune_exp_avg_sq
            del q
            # ### ### ### ### ###

            RGB_orig = RGB_prune[mask_orig]
            RGB_orig_exp_avg = RGB_prune_exp_avg[mask_orig]
            RGB_orig_exp_avg_sq = RGB_prune_exp_avg_sq[mask_orig]
            RGB_clone = RGB_prune[mask_clone]
            RGB_clone_exp_avg = RGB_prune_exp_avg[mask_clone]
            RGB_clone_exp_avg_sq = RGB_prune_exp_avg_sq[mask_clone]
            RGB_densify = RGB_prune[mask_split]
            RGB_densify_exp_avg = RGB_prune_exp_avg[mask_split]
            RGB_densify_exp_avg_sq = RGB_prune_exp_avg_sq[mask_split]
            RGB_densify_new = torch.cat([RGB_densify, RGB_densify], 0)
            RGB_densify_new_exp_avg = torch.cat([RGB_densify_exp_avg, RGB_densify_exp_avg], 0)
            RGB_densify_new_exp_avg_sq = torch.cat([RGB_densify_exp_avg_sq, RGB_densify_exp_avg_sq], 0)
            del RGB_densify
            del RGB_densify_exp_avg
            del RGB_densify_exp_avg_sq
            RGB_new = torch.cat([RGB_orig, RGB_clone, RGB_densify_new], 0)
            RGB_new_exp_avg = torch.cat(
                [RGB_orig_exp_avg, RGB_clone_exp_avg, RGB_densify_new_exp_avg], 0
            )
            RGB_new_exp_avg_sq = torch.cat(
                [RGB_orig_exp_avg_sq, RGB_clone_exp_avg_sq, RGB_densify_new_exp_avg_sq], 0
            )
            del RGB_orig, RGB_clone, RGB_densify_new
            del RGB_orig_exp_avg, RGB_clone_exp_avg, RGB_densify_new_exp_avg
            del RGB_orig_exp_avg_sq, RGB_clone_exp_avg_sq, RGB_densify_new_exp_avg_sq
            del RGB_prune
            del RGB_prune_exp_avg
            del RGB_prune_exp_avg_sq
            del RGB
            # ### ### ### ### ###

            A_orig = A_prune[mask_orig]
            A_orig_exp_avg = A_prune_exp_avg[mask_orig]
            A_orig_exp_avg_sq = A_prune_exp_avg_sq[mask_orig]
            # A clone retains its parent and appends a coincident copy. In
            # conserve mode both copies receive alpha'=1-sqrt(1-alpha), so the
            # densification event does not change their combined forward
            # opacity. Copy mode preserves the historical 2DGS behaviour.
            A_clone_parent = A_prune[mask_clone]
            A_clone_parent_new, A_clone = clone_opacity_logits(
                A_clone_parent, "conserve"
            )
            clone_in_orig = mask_clone[mask_orig]
            A_orig[clone_in_orig] = A_clone_parent_new
            A_clone_exp_avg = A_prune_exp_avg[mask_clone]
            A_clone_exp_avg_sq = A_prune_exp_avg_sq[mask_clone]
            del A_clone_parent, A_clone_parent_new
            A_densify = A_prune[mask_split]
            A_densify_exp_avg = A_prune_exp_avg[mask_split]
            A_densify_exp_avg_sq = A_prune_exp_avg_sq[mask_split]
            # Each split child gets alpha' = 1 - sqrt(1 - alpha), preserving
            # the parent's composited opacity.
            A_densify_child = child_opacity_logits(A_densify, "conserve")
            A_densify_new = torch.cat([A_densify_child, A_densify_child], 0)
            A_densify_new_exp_avg, A_densify_new_exp_avg_sq = two_child_adam_moments(
                A_densify_exp_avg,
                A_densify_exp_avg_sq,
                A_densify_exp_avg,
                A_densify_exp_avg_sq,
                "inherit",
            )
            del A_densify
            del A_densify_child
            del A_densify_exp_avg
            del A_densify_exp_avg_sq
            A_new = torch.cat([A_orig, A_clone, A_densify_new], 0)
            A_new_exp_avg = torch.cat(
                [A_orig_exp_avg, A_clone_exp_avg, A_densify_new_exp_avg], 0
            )
            A_new_exp_avg_sq = torch.cat(
                [A_orig_exp_avg_sq, A_clone_exp_avg_sq, A_densify_new_exp_avg_sq], 0
            )
            del A_orig, A_clone, A_densify_new
            del A_orig_exp_avg, A_clone_exp_avg, A_densify_new_exp_avg
            del A_orig_exp_avg_sq, A_clone_exp_avg_sq, A_densify_new_exp_avg_sq
            del A_prune
            del A_prune_exp_avg
            del A_prune_exp_avg_sq
            del A
            # ### ### ### ### ###

            k_orig = k_prune[mask_orig]
            k_orig_exp_avg = k_prune_exp_avg[mask_orig]
            k_orig_exp_avg_sq = k_prune_exp_avg_sq[mask_orig]
            k_clone = k_prune[mask_clone]
            k_clone_exp_avg = k_prune_exp_avg[mask_clone]
            k_clone_exp_avg_sq = k_prune_exp_avg_sq[mask_clone]
            k_densify = k_prune[mask_split]
            k_densify_exp_avg = k_prune_exp_avg[mask_split]
            k_densify_exp_avg_sq = k_prune_exp_avg_sq[mask_split]
            k_densify_new = torch.cat([k_densify, k_densify], 0)
            k_densify_new_exp_avg = torch.cat([k_densify_exp_avg, k_densify_exp_avg], 0)
            k_densify_new_exp_avg_sq = torch.cat([k_densify_exp_avg_sq, k_densify_exp_avg_sq], 0)
            del k_densify
            del k_densify_exp_avg
            del k_densify_exp_avg_sq
            k_new = torch.cat([k_orig, k_clone, k_densify_new], 0)
            k_new_exp_avg = torch.cat(
                [k_orig_exp_avg, k_clone_exp_avg, k_densify_new_exp_avg], 0
            )
            k_new_exp_avg_sq = torch.cat(
                [k_orig_exp_avg_sq, k_clone_exp_avg_sq, k_densify_new_exp_avg_sq], 0
            )
            del k_orig, k_clone, k_densify_new
            del k_orig_exp_avg, k_clone_exp_avg, k_densify_new_exp_avg
            del k_orig_exp_avg_sq, k_clone_exp_avg_sq, k_densify_new_exp_avg_sq
            del k_prune
            del k_prune_exp_avg
            del k_prune_exp_avg_sq
            del k
            # ### ### ### ### ###

            conditioning_variable_orig = conditioning_variable_prune[mask_orig]
            conditioning_variable_orig_exp_avg = conditioning_variable_prune_exp_avg[mask_orig]
            conditioning_variable_orig_exp_avg_sq = conditioning_variable_prune_exp_avg_sq[mask_orig]
            conditioning_variable_clone = conditioning_variable_prune[mask_clone]
            conditioning_variable_clone_exp_avg = conditioning_variable_prune_exp_avg[mask_clone]
            conditioning_variable_clone_exp_avg_sq = conditioning_variable_prune_exp_avg_sq[mask_clone]
            conditioning_variable_densify = conditioning_variable_prune[mask_split]
            conditioning_variable_densify_exp_avg = conditioning_variable_prune_exp_avg[mask_split]
            conditioning_variable_densify_exp_avg_sq = conditioning_variable_prune_exp_avg_sq[mask_split]
            conditioning_variable_densify_new = torch.cat(
                [conditioning_variable_densify, conditioning_variable_densify], 0)
            conditioning_variable_densify_new_exp_avg = torch.cat(
                [conditioning_variable_densify_exp_avg, conditioning_variable_densify_exp_avg], 0)
            conditioning_variable_densify_new_exp_avg_sq = torch.cat(
                [conditioning_variable_densify_exp_avg_sq, conditioning_variable_densify_exp_avg_sq], 0)
            del conditioning_variable_densify
            del conditioning_variable_densify_exp_avg
            del conditioning_variable_densify_exp_avg_sq
            conditioning_variable_new = torch.cat(
                [conditioning_variable_orig, conditioning_variable_clone,
                 conditioning_variable_densify_new], 0)
            conditioning_variable_new_exp_avg = torch.cat(
                [conditioning_variable_orig_exp_avg, conditioning_variable_clone_exp_avg,
                 conditioning_variable_densify_new_exp_avg], 0)
            conditioning_variable_new_exp_avg_sq = torch.cat(
                [conditioning_variable_orig_exp_avg_sq, conditioning_variable_clone_exp_avg_sq,
                 conditioning_variable_densify_new_exp_avg_sq], 0)
            del conditioning_variable_orig, conditioning_variable_clone, conditioning_variable_densify_new
            del conditioning_variable_orig_exp_avg, conditioning_variable_clone_exp_avg, conditioning_variable_densify_new_exp_avg
            del conditioning_variable_orig_exp_avg_sq, conditioning_variable_clone_exp_avg_sq, conditioning_variable_densify_new_exp_avg_sq
            del conditioning_variable_prune
            del conditioning_variable_prune_exp_avg
            del conditioning_variable_prune_exp_avg_sq
            del conditioning_variable
            # ### ### ### ### ###
            state_old[13]['exp_avg'] = m_new_exp_avg
            state_old[13]['exp_avg_sq'] = m_new_exp_avg_sq
            state_old[14]['exp_avg'] = s_new_exp_avg
            state_old[14]['exp_avg_sq'] = s_new_exp_avg_sq
            state_old[15]['exp_avg'] = q_new_exp_avg
            state_old[15]['exp_avg_sq'] = q_new_exp_avg_sq
            state_old[0]['exp_avg'] = RGB_new_exp_avg
            state_old[0]['exp_avg_sq'] = RGB_new_exp_avg_sq
            state_old[1]['exp_avg'] = A_new_exp_avg
            state_old[1]['exp_avg_sq'] = A_new_exp_avg_sq
            state_old[2]['exp_avg'] = k_new_exp_avg
            state_old[2]['exp_avg_sq'] = k_new_exp_avg_sq
            state_old[11]['exp_avg'] = conditioning_variable_new_exp_avg
            state_old[11]['exp_avg_sq'] = conditioning_variable_new_exp_avg_sq
            # ### ### ### ### ###

            m = m_new
            s = s_new
            q = q_new
            RGB = RGB_new
            A = A_new
            k = k_new
            conditioning_variable = conditioning_variable_new
            expected_topology_count = int(mask_opacity.sum().item()) + int(
                mask_densify.sum().item()
            )
            topology_tensors = {
                "m": m,
                "s": s,
                "q": q,
                "RGB": RGB,
                "A": A,
                "k": k,
                "conditioning_variable": conditioning_variable,
                "m_exp_avg": m_new_exp_avg,
                "m_exp_avg_sq": m_new_exp_avg_sq,
                "s_exp_avg": s_new_exp_avg,
                "s_exp_avg_sq": s_new_exp_avg_sq,
                "q_exp_avg": q_new_exp_avg,
                "q_exp_avg_sq": q_new_exp_avg_sq,
                "RGB_exp_avg": RGB_new_exp_avg,
                "RGB_exp_avg_sq": RGB_new_exp_avg_sq,
                "A_exp_avg": A_new_exp_avg,
                "A_exp_avg_sq": A_new_exp_avg_sq,
                "k_exp_avg": k_new_exp_avg,
                "k_exp_avg_sq": k_new_exp_avg_sq,
                "conditioning_exp_avg": conditioning_variable_new_exp_avg,
                "conditioning_exp_avg_sq": conditioning_variable_new_exp_avg_sq,
            }
            inconsistent_topology = {
                name: int(tensor.shape[0])
                for name, tensor in topology_tensors.items()
                if int(tensor.shape[0]) != expected_topology_count
            }
            if inconsistent_topology:
                raise RuntimeError(
                    "Clone/split topology produced inconsistent row counts: "
                    f"expected {expected_topology_count}, got {inconsistent_topology}"
                )
            if (
                pp.max_Gaussians_per_model != -1
                and int(m.shape[0]) > pp.max_Gaussians_per_model
            ):
                raise RuntimeError(
                    "Hard Gaussian budget was exceeded after densification: "
                    f"{int(m.shape[0])} > {pp.max_Gaussians_per_model}"
                )

            gsplat_densification_tracker.reset(int(m.shape[0]))

            project_log_scales_(
                s.data,
                minimum_log_scale=min_log_s,
                maximum_log_scale=max_log_s,
            )
            RGB.data.clamp_(min=0.0)

            # ### ### ### ### ###

            m.requires_grad_(True)
            s.requires_grad_(True)
            q.requires_grad_(True)
            RGB.requires_grad_(True)
            A.requires_grad_(True)
            k.requires_grad_(True)
            conditioning_variable.requires_grad_(True)
            # ### ### ### ### ###

            param_group = [
                {'params': [RGB], 'lr': lr_RGB_current},  # 0
                {'params': [A], 'lr': lr_A_current},  # 1
                {'params': [k], 'lr': lr_k_current},  # 2
                {'params': [w1_uv], 'lr': lr_w1_uv_current},  # 3
                {'params': [w1_v], 'lr': lr_w1_v_current},  # 4
                {'params': [w1_conditioning], 'lr': lr_w1_conditioning_current},  # 5
                {'params': [b1], 'lr': lr_b1_current},  # 6
                {'params': [w2], 'lr': lr_w2_current},  # 7
                {'params': [b2], 'lr': lr_b2_current},  # 8
                {'params': [w3], 'lr': lr_w3_current},  # 9
                {'params': [b3], 'lr': lr_b3_current},  # 10
                {'params': [conditioning_variable], 'lr': lr_conditioning_current},  # 11
                {'params': [features], 'lr': lr_features_current},  # 12
                {'params': [m], 'lr': lr_m_current},  # 13
                {'params': [s], 'lr': lr_s_current},  # 14
                {'params': [q], 'lr': lr_q_current},  # 15
            ]
            optimizer = optim.Adam(param_group)
            # ### ### ### ### ###

            state_dict_new = optimizer.state_dict()
            state_dict_new['state'] = state_old
            optimizer.load_state_dict(state_dict_new)
    else:
        project_log_scales_(
            s.data,
            minimum_log_scale=min_log_s,
            maximum_log_scale=max_log_s,
        )
        RGB.data.clamp_(min=0.0)

        # ### ### ### ### ###

        optimizer.param_groups[0]['lr'] = lr_RGB_current
        optimizer.param_groups[1]['lr'] = lr_A_current
        optimizer.param_groups[2]['lr'] = lr_k_current
        optimizer.param_groups[3]['lr'] = lr_w1_uv_current
        optimizer.param_groups[4]['lr'] = lr_w1_v_current
        optimizer.param_groups[5]['lr'] = lr_w1_conditioning_current
        optimizer.param_groups[6]['lr'] = lr_b1_current
        optimizer.param_groups[7]['lr'] = lr_w2_current
        optimizer.param_groups[8]['lr'] = lr_b2_current
        optimizer.param_groups[9]['lr'] = lr_w3_current
        optimizer.param_groups[10]['lr'] = lr_b3_current
        optimizer.param_groups[11]['lr'] = lr_conditioning_current
        optimizer.param_groups[12]['lr'] = lr_features_current
        optimizer.param_groups[13]['lr'] = lr_m_current
        optimizer.param_groups[14]['lr'] = lr_s_current
        optimizer.param_groups[15]['lr'] = lr_q_current
    # ### ### ### ### ###

    t2 = time.perf_counter()
    training_time += t2 - t1;

    # ### ### ### ### ###

    kappa_min = 1.0 + torch.nn.functional.softplus(torch.min(k)).item()
    kappa_avg = 1.0 + torch.nn.functional.softplus(torch.mean(k)).item()
    kappa_max = 1.0 + torch.nn.functional.softplus(torch.max(k)).item()
    progress_bar_1.update(1)
    if (warmup_lambda < 1.0):
        progress_bar_2.set_description_str(f"Batch PSNR base       : {PSNR_base} (Max: {PSNR_max_base})")
    else:
        progress_bar_2.set_description_str(f"Batch PSNR base       : - (Max: - )")
    if (warmup_lambda > 0.0):
        progress_bar_3.set_description_str(f"Batch PSNR FlaRe      : {PSNR_FlaRe} (Max: {PSNR_max_FlaRe})")
    else:
        progress_bar_3.set_description_str(f"Batch PSNR FlaRe      : - (Max: - )")
    progress_bar_4.set_description_str(f"kappa [min, avg, max] : {kappa_min, kappa_avg, kappa_max}")
    progress_bar_5.set_description_str(f"Number of Gaussians   : {m.shape[0]}")
# ### ### ### ### ###

def UpdateCamera():
    global O_cam, R_cam, D_cam, F_cam
    global camera_changed
    # ##############################################################################################

    # Get mouse position delta
    pt = mouse.position
    root.update()
    cx = root.winfo_rootx() + (root.winfo_width() // 2)
    cy = root.winfo_rooty() + (root.winfo_height() // 2)
    dx = pt[0] - cx
    dy = pt[1] - cy
    mouse.position = (cx, cy)
    # Rotate coordinate frame
    yaw = -2.0 * math.pi * (dx / 1000.0)
    (R_cam, D_cam, F_cam) = (
        (R_cam * math.cos(yaw)) + (F_cam * math.sin(yaw)),
        D_cam,
        (F_cam * math.cos(yaw)) - (R_cam * math.sin(yaw)),
    )
    pitch = -2.0 * math.pi * (dy / 1000.0)
    (R_cam, D_cam, F_cam) = (
        R_cam,
        (D_cam * math.cos(pitch)) + (F_cam * math.sin(pitch)),
        (F_cam * math.cos(pitch)) - (D_cam * math.sin(pitch))
    )
    # ##############################################################################################

    if (keys["a"]):
        O_cam -= R_cam * 0.025
    if (keys["d"]):
        O_cam += R_cam * 0.025
    if (keys["space"]):
        O_cam -= D_cam * 0.025
    if (keys["c"]):
        O_cam += D_cam * 0.025
    if (keys["s"]):
        O_cam -= F_cam * 0.025
    if (keys["w"]):
        O_cam += F_cam * 0.025
    # ##############################################################################################

    camera_changed = any(keys.values()) or (dx != 0) or (dy != 0) or t_key_released
# ### ### ### ### ###

def Preview():
    global tk_image
    # ##############################################################################################

    with torch.no_grad():
        O_chunk = O_cam.repeat(bitmap_height * bitmap_width, 1)
        v_chunk = py_OptiX_FLARE_renderer.GenerateRays(R_cam, D_cam, F_cam, bitmap_width, bitmap_height,
                                                       fov_x[0].item(), fov_y[0].item()).reshape(
            bitmap_width * bitmap_height, 3)
        v_chunk = v_chunk / torch.sqrt(torch.sum(v_chunk * v_chunk, 1, keepdim=True));

        v_chunk = v_chunk.reshape(bitmap_height, bitmap_width, 3)
        RGBA = torch.cat([RGB, A], 1)
        conditioning_variable_fp16, w1_fp16 = pack_renderer_inputs(
            conditioning_variable.detach(),
            w1_uv.detach(),
            w1_v.detach(),
            w1_conditioning.detach(),
        )
        w2_fp16 = w2.detach().to(torch.float16)
        w3_fp16 = w3.detach().to(torch.float16)
        img_RGB = torch.zeros(bitmap_width * bitmap_height, 3, dtype=torch.float32, device="cuda");

        if (mode == 0):
            renderer.Forward_inference_base(
                O_chunk, v_chunk, img_RGB,

                ep.bg_color_R, ep.bg_color_G, ep.bg_color_B,

                m, s, q, RGBA, k,

                pp.ray_termination_T_threshold_inference
            )
        else:
            renderer.Forward_inference(
                conditioning_variable_fp16,
                features,

                w1_fp16,
                b1,
                w2_fp16,
                b2,
                w3_fp16,
                b3,

                O_chunk, v_chunk, img_RGB,

                ep.bg_color_R, ep.bg_color_G, ep.bg_color_B,

                m, s, q, RGBA, k,

                pp.ray_termination_T_threshold_inference
            )
        img_RGB = torch.clamp(img_RGB, min=0.0, max=1.0).reshape((bitmap_height, bitmap_width, 3)) * 255.0
        img_array = img_RGB.detach().cpu().numpy().astype(np.uint8)
        pil_image = Image.fromarray(img_array, 'RGB')
        tk_image = ImageTk.PhotoImage(image=pil_image)
        canvas.itemconfig(image_on_canvas, image=tk_image)
# ### ### ### ### ###

def ShouldSaveTrainingRender(completed_iteration):
    """Return whether this completed iteration belongs to the monitoring schedule."""
    if completed_iteration < 0:
        return False
    if completed_iteration <= 100:
        return completed_iteration % 10 == 0
    if completed_iteration <= 1000:
        return completed_iteration % 100 == 0
    return completed_iteration % 1000 == 0


def SaveTrainingRender(completed_iteration):
    """Render a fixed held-out view so runs can be compared iteration by iteration."""
    if not ShouldSaveTrainingRender(completed_iteration):
        return

    render_dir = os.path.join("output", str(next_available_dir_id), "renders")
    os.makedirs(render_dir, exist_ok=True)
    render_path = os.path.join(render_dir, f"iteration_{completed_iteration:06d}.png")

    with torch.no_grad():
        pose_num = 0
        O_chunk = O_test[pose_num, :].repeat(height * width, 1)
        v_chunk = py_OptiX_FLARE_renderer.GenerateRays(
            R_test[pose_num, :],
            D_test[pose_num, :],
            F_test[pose_num, :],
            width,
            height,
            fov_x_test[pose_num].item(),
            fov_y_test[pose_num].item(),
        ).reshape(height, width, 3)
        v_chunk = v_chunk / torch.linalg.vector_norm(v_chunk, dim=2, keepdim=True)

        RGBA = torch.cat([RGB, A], 1)
        conditioning_variable_fp16, w1_fp16 = pack_renderer_inputs(
            conditioning_variable.detach(),
            w1_uv.detach(),
            w1_v.detach(),
            w1_conditioning.detach(),
        )
        img_RGB = torch.zeros(height * width, 3, dtype=torch.float32, device="cuda")
        renderer.Forward_inference(
            conditioning_variable_fp16,
            features,
            w1_fp16,
            b1,
            w2.detach().to(torch.float16),
            b2,
            w3.detach().to(torch.float16),
            b3,
            O_chunk,
            v_chunk,
            img_RGB,
            ep.bg_color_R,
            ep.bg_color_G,
            ep.bg_color_B,
            m,
            s,
            q,
            RGBA,
            k,
            pp.ray_termination_T_threshold_inference,
        )
        img_RGB = torch.clamp(img_RGB, min=0.0, max=1.0)
        if lp.camera_exposure_enabled:
            test_log_gain, test_bias = interpolate_exposure(
                camera_exposure_log_gain,
                camera_exposure_bias,
                camera_exposure_test_neighbor_indices[pose_num:pose_num + 1],
                camera_exposure_test_neighbor_weights[pose_num:pose_num + 1],
            )
            img_RGB = apply_camera_exposure(
                img_RGB, test_log_gain, test_bias
            )
        image_array = (
            img_RGB.reshape(height, width, 3)
            .mul(255.0)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        Image.fromarray(image_array, "RGB").save(render_path)
    print(f"Saved training render: {render_path}", flush=True)
# ### ### ### ### ###

def Evaluate():
    global best_checkpoint_metric, best_checkpoint_value
    global evaluations_since_best
    progress_bar_1.clear()
    progress_bar_2.clear()
    progress_bar_3.clear()
    progress_bar_4.clear()
    progress_bar_5.clear()
    progress_bar_6.clear()
    progress_bar_1.disable = True
    progress_bar_2.disable = True
    progress_bar_3.disable = True
    progress_bar_4.disable = True
    progress_bar_5.disable = True
    progress_bar_6.disable = True
    progress_bar_6.refresh()
    progress_bar_5.refresh()
    progress_bar_4.refresh()
    progress_bar_3.refresh()
    progress_bar_2.refresh()
    progress_bar_1.refresh()
    dir_path = os.path.join("output", str(next_available_dir_id), "stats")
    with torch.no_grad():
        RGBA = torch.cat([RGB, A], 1)
        conditioning_variable_fp16, w1_fp16 = pack_renderer_inputs(
            conditioning_variable.detach(),
            w1_uv.detach(),
            w1_v.detach(),
            w1_conditioning.detach(),
        )
        w2_fp16 = w2.detach().to(torch.float16)
        w3_fp16 = w3.detach().to(torch.float16)
        if lp.camera_exposure_enabled:
            test_exposure_log_gain, test_exposure_bias = interpolate_exposure(
                camera_exposure_log_gain,
                camera_exposure_bias,
                camera_exposure_test_neighbor_indices,
                camera_exposure_test_neighbor_weights,
            )
        else:
            test_exposure_log_gain = test_exposure_bias = None
        # ### ### ### ### ###

        ################
        # Base model   #
        ################

        if (warmup_lambda < 1.0):
            # TRAIN
            PSNR_total = 0.0
            t1 = time.perf_counter()
            for i in range(number_of_poses):
                pose_num = i
                O_chunk = O[pose_num, :].repeat(height * width, 1)
                v_chunk = py_OptiX_FLARE_renderer.GenerateRays(R[pose_num, :], D[pose_num, :], F[pose_num, :], width,
                                                               height, fov_x[pose_num].item(),
                                                               fov_y[pose_num].item()).reshape(width * height, 3)
                v_chunk = v_chunk / torch.sqrt(torch.sum(v_chunk * v_chunk, 1, keepdim=True));

                v_chunk = v_chunk.reshape(height, width, 3)
                img_RGB = torch.zeros(width * height, 3, dtype=torch.float32, device="cuda");

                renderer.Forward_inference_base(
                    O_chunk, v_chunk, img_RGB,

                    ep.bg_color_R, ep.bg_color_G, ep.bg_color_B,

                    m, s, q, RGBA, k,

                    pp.ray_termination_T_threshold_inference
                )
                foreground_chunk = bitmap.reshape(number_of_poses, width * height, 3)[pose_num]
                alpha_chunk = alpha.reshape(number_of_poses, width * height, 1)[pose_num]
                ground_truth_chunk = foreground_chunk + fixed_background * (1.0 - alpha_chunk)
                rendered_for_metrics = torch.clamp(img_RGB, min=0.0, max=1.0)
                if lp.camera_exposure_enabled:
                    rendered_for_metrics = apply_camera_exposure(
                        rendered_for_metrics,
                        camera_exposure_log_gain[pose_num:pose_num + 1],
                        camera_exposure_bias[pose_num:pose_num + 1],
                    )
                loss_inference = torch.mean((rendered_for_metrics - ground_truth_chunk) ** 2)
                PSNR_inference = (-10.0 * (
                            torch.log(loss_inference) / torch.log(torch.tensor([10.0], device="cuda")))).item()
                PSNR_total += PSNR_inference
                print(i, ' : ', PSNR_inference, sep='')
            t2 = time.perf_counter()
            PSNR_avg_base = PSNR_total / number_of_poses
            FPS_base = number_of_poses / (t2 - t1)
            print('FPS (train, base): ', FPS_base, sep='')
            print('AVG PSNR (train, base): ', PSNR_avg_base, sep='')
            # ### ### ### ### ###

            # TEST
            PSNR_total = 0.0
            t1 = time.perf_counter()
            for i in range(number_of_poses_test):
                pose_num = i
                O_chunk = O_test[pose_num, :].repeat(height * width, 1)
                v_chunk = py_OptiX_FLARE_renderer.GenerateRays(R_test[pose_num, :], D_test[pose_num, :],
                                                               F_test[pose_num, :], width, height,
                                                               fov_x_test[pose_num].item(),
                                                               fov_y_test[pose_num].item()).reshape(width * height, 3)
                v_chunk = v_chunk / torch.sqrt(torch.sum(v_chunk * v_chunk, 1, keepdim=True));

                v_chunk = v_chunk.reshape(height, width, 3)
                img_RGB = torch.zeros(width * height, 3, dtype=torch.float32, device="cuda");

                renderer.Forward_inference_base(
                    O_chunk, v_chunk, img_RGB,

                    ep.bg_color_R, ep.bg_color_G, ep.bg_color_B,

                    m, s, q, RGBA, k,

                    pp.ray_termination_T_threshold_inference
                )
                foreground_chunk = bitmap_test.reshape(number_of_poses_test, width * height, 3)[pose_num]
                alpha_chunk = alpha_test.reshape(number_of_poses_test, width * height, 1)[pose_num]
                ground_truth_chunk = foreground_chunk + fixed_background * (1.0 - alpha_chunk)
                rendered_for_metrics = torch.clamp(img_RGB, min=0.0, max=1.0)
                if lp.camera_exposure_enabled:
                    rendered_for_metrics = apply_camera_exposure(
                        rendered_for_metrics,
                        test_exposure_log_gain[pose_num:pose_num + 1],
                        test_exposure_bias[pose_num:pose_num + 1],
                    )
                loss_inference = torch.mean((rendered_for_metrics - ground_truth_chunk) ** 2)
                PSNR_inference = (-10.0 * (
                            torch.log(loss_inference) / torch.log(torch.tensor([10.0], device="cuda")))).item()
                PSNR_total += PSNR_inference
                print(i, ' : ', PSNR_inference, sep='')
            t2 = time.perf_counter()
            PSNR_avg_test_base = PSNR_total / number_of_poses_test
            FPS_test_base = number_of_poses_test / (t2 - t1)
            print('FPS (test, base): ', FPS_test_base, sep='')
            print('AVG PSNR (test, base): ', PSNR_avg_test_base, sep='')
        # ### ### ### ### ###

        ################
        # FlaRe model  #
        ################

        if (warmup_lambda > 0.0):
            # TEST
            PSNR_total = 0.0
            t1 = time.perf_counter()
            for i in range(number_of_poses_test):
                pose_num = i
                O_chunk = O_test[pose_num, :].repeat(height * width, 1)
                v_chunk = py_OptiX_FLARE_renderer.GenerateRays(R_test[pose_num, :], D_test[pose_num, :],
                                                               F_test[pose_num, :], width, height,
                                                               fov_x_test[pose_num].item(),
                                                               fov_y_test[pose_num].item()).reshape(width * height, 3)
                v_chunk = v_chunk / torch.sqrt(torch.sum(v_chunk * v_chunk, 1, keepdim=True));

                v_chunk = v_chunk.reshape(height, width, 3)
                img_RGB = torch.zeros(width * height, 3, dtype=torch.float32, device="cuda");

                renderer.Forward_inference(
                    conditioning_variable_fp16,
                    features,

                    w1_fp16,
                    b1,
                    w2_fp16,
                    b2,
                    w3_fp16,
                    b3,

                    O_chunk, v_chunk, img_RGB,

                    ep.bg_color_R, ep.bg_color_G, ep.bg_color_B,

                    m, s, q, RGBA, k,

                    pp.ray_termination_T_threshold_inference
                )
                foreground_chunk = bitmap_test.reshape(number_of_poses_test, width * height, 3)[pose_num]
                alpha_chunk = alpha_test.reshape(number_of_poses_test, width * height, 1)[pose_num]
                ground_truth_chunk = foreground_chunk + fixed_background * (1.0 - alpha_chunk)
                rendered_for_metrics = torch.clamp(img_RGB, min=0.0, max=1.0)
                if lp.camera_exposure_enabled:
                    rendered_for_metrics = apply_camera_exposure(
                        rendered_for_metrics,
                        test_exposure_log_gain[pose_num:pose_num + 1],
                        test_exposure_bias[pose_num:pose_num + 1],
                    )
                loss_inference = torch.mean((rendered_for_metrics - ground_truth_chunk) ** 2)
                PSNR_inference = (-10.0 * (
                            torch.log(loss_inference) / torch.log(torch.tensor([10.0], device="cuda")))).item()
                PSNR_total += PSNR_inference
                print(i, ' : ', PSNR_inference, sep='')
            t2 = time.perf_counter()
            PSNR_avg_test_FlaRe = PSNR_total / number_of_poses_test
            FPS_test_FlaRe = number_of_poses_test / (t2 - t1)
            print('FPS (test, FlaRe): ', FPS_test_FlaRe, sep='')
            print('AVG PSNR (test, FlaRe): ', PSNR_avg_test_FlaRe, sep='')
            # ### ### ### ### ###

            # Checkpoint selection and early stopping use only the test views,
            # so the training views (PSNR_train_FlaRe.txt) can be limited to the
            # final evaluation: end_iter, or the one that triggers early stopping.
            evaluate_train_views = ap.train_view_evaluation == "every"
            if ap.train_view_evaluation == "final":
                improves_best = (
                    best_checkpoint_metric != "PSNR_test_FlaRe"
                    or PSNR_avg_test_FlaRe > best_checkpoint_value
                )
                evaluate_train_views = iteration >= ep.end_iter or (
                    ep.early_stopping_patience > 0
                    and not improves_best
                    and evaluations_since_best + 1 >= ep.early_stopping_patience
                )
            if evaluate_train_views:
                # TRAIN
                PSNR_total = 0.0
                t1 = time.perf_counter()
                for i in range(number_of_poses):
                    pose_num = i
                    O_chunk = O[pose_num, :].repeat(height * width, 1)
                    v_chunk = py_OptiX_FLARE_renderer.GenerateRays(R[pose_num, :], D[pose_num, :], F[pose_num, :], width,
                                                                   height, fov_x[pose_num].item(),
                                                                   fov_y[pose_num].item()).reshape(width * height, 3)
                    v_chunk = v_chunk / torch.sqrt(torch.sum(v_chunk * v_chunk, 1, keepdim=True));

                    v_chunk = v_chunk.reshape(height, width, 3)
                    img_RGB = torch.zeros(width * height, 3, dtype=torch.float32, device="cuda");

                    renderer.Forward_inference(
                        conditioning_variable_fp16,
                        features,

                        w1_fp16,
                        b1,
                        w2_fp16,
                        b2,
                        w3_fp16,
                        b3,

                        O_chunk, v_chunk, img_RGB,

                        ep.bg_color_R, ep.bg_color_G, ep.bg_color_B,

                        m, s, q, RGBA, k,

                        pp.ray_termination_T_threshold_inference
                    )
                    foreground_chunk = bitmap.reshape(number_of_poses, width * height, 3)[pose_num]
                    alpha_chunk = alpha.reshape(number_of_poses, width * height, 1)[pose_num]
                    ground_truth_chunk = foreground_chunk + fixed_background * (1.0 - alpha_chunk)
                    rendered_for_metrics = torch.clamp(img_RGB, min=0.0, max=1.0)
                    if lp.camera_exposure_enabled:
                        rendered_for_metrics = apply_camera_exposure(
                            rendered_for_metrics,
                            camera_exposure_log_gain[pose_num:pose_num + 1],
                            camera_exposure_bias[pose_num:pose_num + 1],
                        )
                    loss_inference = torch.mean((rendered_for_metrics - ground_truth_chunk) ** 2)
                    PSNR_inference = (-10.0 * (
                                torch.log(loss_inference) / torch.log(torch.tensor([10.0], device="cuda")))).item()
                    PSNR_total += PSNR_inference
                    print(i, ' : ', PSNR_inference, sep='')
                t2 = time.perf_counter()
                PSNR_avg_FlaRe = PSNR_total / number_of_poses
                FPS_FlaRe = number_of_poses / (t2 - t1)
                print('FPS (train, FlaRe): ', FPS_FlaRe, sep='')
                print('AVG PSNR (train, FlaRe): ', PSNR_avg_FlaRe, sep='')
        # ### ### ### ### ###

        if (warmup_lambda < 1):
            f = open(os.path.join(dir_path, "PSNR_train_base.txt"), "a", encoding="utf-8")
            f.write(str(iteration) + ': ' + str(PSNR_avg_base) + '\n')
            f.close()
            f = open(os.path.join(dir_path, "PSNR_test_base.txt"), "a", encoding="utf-8")
            f.write(str(iteration) + ': ' + str(PSNR_avg_test_base) + '\n')
            f.close()
            f = open(os.path.join(dir_path, "FPS_train_base.txt"), "a", encoding="utf-8")
            f.write(str(iteration) + ': ' + str(FPS_base) + '\n')
            f.close()
            f = open(os.path.join(dir_path, "FPS_test_base.txt"), "a", encoding="utf-8")
            f.write(str(iteration) + ': ' + str(FPS_test_base) + '\n')
            f.close()
        if (warmup_lambda > 0):
            if evaluate_train_views:
                f = open(os.path.join(dir_path, "PSNR_train_FlaRe.txt"), "a", encoding="utf-8")
                f.write(str(iteration) + ': ' + str(PSNR_avg_FlaRe) + '\n')
                f.close()
            f = open(os.path.join(dir_path, "PSNR_test_FlaRe.txt"), "a", encoding="utf-8")
            f.write(str(iteration) + ': ' + str(PSNR_avg_test_FlaRe) + '\n')
            f.close()
            if evaluate_train_views:
                f = open(os.path.join(dir_path, "FPS_train_FlaRe.txt"), "a", encoding="utf-8")
                f.write(str(iteration) + ': ' + str(FPS_FlaRe) + '\n')
                f.close()
            f = open(os.path.join(dir_path, "FPS_test_FlaRe.txt"), "a", encoding="utf-8")
            f.write(str(iteration) + ': ' + str(FPS_test_FlaRe) + '\n')
            f.close()
        f = open(os.path.join(dir_path, "training_stats.txt"), "a", encoding="utf-8")
        f.write(
            str(iteration)
            + ': training_time_seconds='
            + str(training_time)
            + ', number_of_gaussians='
            + str(m.shape[0])
            + ', camera_exposure_enabled='
            + str(lp.camera_exposure_enabled)
            + ', camera_exposure_log_gain_std='
            + (
                'None'
                if not lp.camera_exposure_enabled
                else str(float(camera_exposure_log_gain.std().item()))
            )
            + ', camera_exposure_bias_std='
            + (
                'None'
                if not lp.camera_exposure_enabled
                else str(float(camera_exposure_bias.std().item()))
            )
            + '\n'
        )
        f.close()
        if (warmup_lambda > 0.0):
            selected_metric = "PSNR_test_FlaRe"
            selected_value = PSNR_avg_test_FlaRe
        else:
            selected_metric = "PSNR_test_base"
            selected_value = PSNR_avg_test_base
        # Once FlaRe becomes active, it supersedes the warm-up base metric.
        replaces_warmup_metric = (
                best_checkpoint_metric == "PSNR_test_base"
                and selected_metric == "PSNR_test_FlaRe"
        )
        if (
                best_checkpoint_metric is None
                or replaces_warmup_metric
                or (
                selected_metric == best_checkpoint_metric
                and selected_value > best_checkpoint_value
        )
        ):
            best_checkpoint_metric = selected_metric
            best_checkpoint_value = selected_value
            SaveCheckpoint("best", selected_metric, selected_value)
            evaluations_since_best = 0
        else:
            evaluations_since_best += 1
    progress_bar_1.disable = False
    progress_bar_2.disable = False
    progress_bar_3.disable = False
    progress_bar_4.disable = False
    progress_bar_5.disable = False
    progress_bar_6.disable = False
    progress_bar_1.refresh()
    progress_bar_2.refresh()
    progress_bar_3.refresh()
    progress_bar_4.refresh()
    progress_bar_5.refresh()
    progress_bar_6.refresh()
    maybe_empty_cuda_cache()
# ### ### ### ### ###

def EarlyStoppingReached():
    """True once early_stopping_patience evaluations passed without a new best."""
    if ep.early_stopping_patience <= 0 or evaluations_since_best < ep.early_stopping_patience:
        return False
    best_iteration = checkpoint_metadata.get("best", {}).get("iteration")
    checkpoint_metadata["early_stopping"] = {
        "iteration": int(iteration),
        "best_iteration": best_iteration,
        "patience": int(ep.early_stopping_patience),
    }
    _write_checkpoint_metadata()
    print(
        f"\nEarly stopping at iteration {iteration}: no new best test PSNR in "
        f"{evaluations_since_best} evaluations (best at iteration {best_iteration}, "
        f"{best_checkpoint_value:.4f} dB).",
        flush=True,
    )
    return True
# ### ### ### ### ###

def training():
    global warmup_lambda
    global mode
    global t_key_released
    # ##############################################################################################

    if (ap.real_time_preview):
        # Optional warmup: lambda increases linearly from the base renderer to FlaRe.
        warmup_lambda = np.clip((iteration - ep.warmup_start_iter) / (ep.warmup_end_iter - ep.warmup_start_iter), 0, 1)

        if (free_roam):
            UpdateCamera()
        training_paused = free_roam and camera_changed
        if not training_paused:
            train()
            renderer.SetGeometry(m, torch.exp(s), q, torch.sigmoid(A), 1.0 + torch.nn.functional.softplus(k))
            SaveTrainingRender(iteration)
        if (t_key_released):
            mode = (mode + 1) % 2
            t_key_released = False
        if (((iteration - 1) % ap.preview_frequency == 0) or training_paused):
            Preview()
        if not training_paused:
            finish_iteration()
        maybe_empty_cuda_cache()
        if (iteration <= ep.end_iter):
            root.after(10, training)
        else:
            root.destroy()
            LaunchFinalEvaluation()
    else:
        while (True):
            # Optional warmup: lambda increases linearly from the base renderer to FlaRe.
            warmup_lambda = np.clip((iteration - ep.warmup_start_iter) / (ep.warmup_end_iter - ep.warmup_start_iter), 0,
                                    1)
            train()
            renderer.SetGeometry(m, torch.exp(s), q, torch.sigmoid(A), 1.0 + torch.nn.functional.softplus(k))
            SaveTrainingRender(iteration)
            finish_iteration()
            if (iteration > ep.end_iter):
                break
            maybe_empty_cuda_cache()
        LaunchFinalEvaluation()


def finish_iteration():
    """Checkpoint and evaluate every 1000 iterations, then advance."""
    global iteration
    if (iteration % 1000 == 0 or iteration >= ep.end_iter):
        SaveCheckpoint("last")
        Evaluate()
        SnapshotBestCheckpoint()
        if EarlyStoppingReached():
            # Ends the loop through the normal path, which renders the
            # test set from best.checkpoint.
            iteration = ep.end_iter
    iteration += 1
# ### ### ### ### ###


if (ap.real_time_preview):
    root = tk.Tk()
    root.title("FLARE")
    root.resizable(0, 0)
    canvas = tk.Canvas(root, bd=0, highlightthickness=0, width=bitmap_width, height=bitmap_height, bg="black")
    canvas.pack()
    img_array = torch.zeros((bitmap_height, bitmap_width, 3)).numpy().astype(np.uint8)
    pil_image = Image.fromarray(img_array, 'RGB')
    tk_image = ImageTk.PhotoImage(image=pil_image)
    image_on_canvas = canvas.create_image(0, 0, anchor=tk.NW, image=tk_image)
    #########

    free_roam = False
    # Keys
    keys = {
        "w": False,
        "s": False,
        "a": False,
        "d": False,
        "space": False,
        "c": False,
        "t": False
    }
    #########

    def handle_keypress(event):
        global keys
        global t_key_released
        key = event.keysym.lower()
        if key in keys:
            if (key == 't'):
                t_key_released = False
            keys[key] = True
            #########


    def handle_keyrelease(event):
        global keys
        global t_key_released
        key = event.keysym.lower()
        if key in keys:
            if (key == 't'):
                t_key_released = True
            keys[key] = False
            #########


    def handle_doubleclick(event):
        global free_roam
        free_roam = not free_roam
        if (free_roam):
            root.update()
            cx = root.winfo_rootx() + (root.winfo_width() // 2)
            cy = root.winfo_rooty() + (root.winfo_height() // 2)
            mouse.position = (cx, cy)
    #########

    root.bind("<Key>", handle_keypress)
    root.bind("<KeyRelease>", handle_keyrelease)
    root.bind("<Double-Button-1>", handle_doubleclick)

#########

# Show absolute training progress also after a resume. ``iteration`` is the
# next iteration to execute, so exactly ``iteration - 1`` steps are complete.
completed_iterations = max(0, iteration - 1)
progress_bar_1 = tqdm(
    initial=completed_iterations,
    total=ep.end_iter,
    desc="",
    position=5,
)
progress_bar_2 = tqdm(total=0, bar_format='{desc}', position=4)
progress_bar_3 = tqdm(total=0, bar_format='{desc}', position=3)
progress_bar_4 = tqdm(total=0, bar_format='{desc}', position=2)
progress_bar_5 = tqdm(total=0, bar_format='{desc}', position=1)
progress_bar_6 = tqdm(total=0, bar_format='{desc}', position=0)
#########

mode = 0
t_key_released = False
SaveTrainingRender(iteration - 1)
if hasattr(gc, "freeze"):
    # Remove transient initialization cycles before making the remaining,
    # deliberately long-lived scene/training objects permanent to cyclic GC.
    # New cycles created by an iteration are still handled by gc.collect().
    gc.collect()
    gc.freeze()
    print(
        f"Python GC: froze {gc.get_freeze_count()} long-lived objects; "
        f"full collection every {ap.gc_collect_interval} iteration(s).",
        flush=True,
    )
training()
if (ap.real_time_preview):
    root.mainloop()
