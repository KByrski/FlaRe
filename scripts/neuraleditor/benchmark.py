#!/usr/bin/env python3
"""NeuralEditor deformation benchmark (Chen et al., CVPR 2023) for FlaRe.

Protocol (as in GaMeS, EKS and IRIS): the model is trained on the NeRF Synthetic
training split; the editing proxy is deformed in Blender with NeuralEditor's cage
files (prepare_deformation.py); the deformed proxy is fitted back to primitives
(flare_edit_io.vertices_to_primitives) and rendered from NeuralEditor's 90 test
cameras of the deformed object (views_test/transforms.json), on a black
background; PSNR / SSIM / LPIPS against NeuralEditor's ground-truth renders.

NeuralEditor's test cameras are expressed in a frame rotated by 90 degrees about
the world z axis with respect to the NeRF Synthetic training frame (the `oz`
matrix of NeuralEditor's mesh_deform.py). --camera_rotation_z -90 (default)
rotates the cameras back into the training frame; the lighting of the ground
truth is the unchanged Blender lighting, so no appearance change goes with it.
For materials, mic and ship, NeuralEditor's mesh_deform.py writes the deformed
PLY after that rotation, so --deformed_ply_rotation_z -90 undoes it there.

    FLARE_RENDERER_DIR=... python3 scripts/neuraleditor/benchmark.py \
        --checkpoint <best.checkpoint> --scene ~/Datasets/nerf_synthetic_neuraleditor/lego \
        --deformed_ply <lego_deformed.ply> --out_dir <dir> [--appearance_correction full|texture|view|none] [--drop_torn]
        [--view_min_elevation auto]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "source"))

from evaluate import flare_renderer, load_model, load_test_cameras, render_one, save_render  # noqa: E402
from flare_edit_io import lift_view_restoration, read_edit_ply, torn_primitives, training_min_elevation  # noqa: E402
from render_edit_animation import apply_appearance_correction, fit_edit, hide_primitives  # noqa: E402
from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from utils.descriptor_utils import pack_renderer_inputs  # noqa: E402
from utils.image_utils import psnr  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path, help="scene with transforms_test.json = NeuralEditor views_test")
    ap.add_argument("--deformed_ply", type=Path, default=None, help="deformed proxy; omitted = undeformed model (naive)")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--camera_rotation_z", type=float, default=-90.0, help="degrees, applied to the test cameras")
    ap.add_argument("--deformed_ply_rotation_z", type=float, default=0.0,
                    help="degrees about world z applied to the deformed proxy: -90 for materials, mic and ship, whose "
                         "NeuralEditor mesh_deform.py writes the PLY after the `oz` (+90 deg) rotation")
    ap.add_argument("--appearance_correction", choices=("full", "texture", "view", "none", "piecewise", "piecewise_full"),
                    default="full")
    ap.add_argument("--drop_torn", type=float, nargs="?", const=0.0, default=None, metavar="MIN_WEDGE_RATIO",
                    help="hide primitives whose deformed proxy polygon is no longer star-shaped (flare_edit_io.torn_primitives)")
    ap.add_argument("--view_min_elevation", default=None, metavar="DEG|auto",
                    help="per view, lift the restored view direction (R) of each primitive to at least this camera "
                         "elevation; auto = the lowest training camera (flare_edit_io.lift_view_restoration)")
    ap.add_argument("--bg", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    ap.add_argument("--save_renders", action="store_true")
    ap.add_argument("--stride", type=int, default=1, help="evaluate every k-th view (debugging)")
    a = ap.parse_args()

    args = argparse.Namespace(scene_path=a.scene.resolve(), resolution=1, images="images", bg_color_R=a.bg[0],
                              bg_color_G=a.bg[1], bg_color_B=a.bg[2], ray_termination_T_threshold_inference=0.01,
                              number_of_sides=8)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    views = load_test_cameras(args)[:: a.stride]
    t = math.radians(a.camera_rotation_z)
    rotation = torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
    for view in views:
        for key in ("origin", "right", "down", "forward"):
            view[key] = (rotation @ view[key]).contiguous()

    model = load_model(a.checkpoint.resolve(), device)
    count = int(model["m"].shape[0])
    model["RGBA"] = torch.cat((model["RGB"], model["A"]), 1).contiguous()
    model["conditioning_variable_fp16"], model["w1_fp16"] = pack_renderer_inputs(
        model["conditioning_variable"], model["w1_uv"], model["w1_v"], model["w1_conditioning"])
    model["w2_fp16"], model["w3_fp16"] = model["w2"].half().contiguous(), model["w3"].half().contiguous()
    metadata = json.loads((a.checkpoint.resolve().parent / "checkpoint_metadata.json").read_text())
    renderer = flare_renderer.CPyOptiXFLARERenderer(8, 11.3449, max(int(v["width"]) * int(v["height"]) for v in views))
    renderer.SetBoundedResidualColorEnabled(metadata.get("radiance_color_mode", "bounded_residual") == "bounded_residual")
    renderer.SetLearnedOpacityEnabled(metadata.get("radiance_opacity_mode", "explicit_only") == "learned")

    info = {"checkpoint": str(a.checkpoint), "scene": str(a.scene), "deformed_ply": str(a.deformed_ply),
            "camera_rotation_z": a.camera_rotation_z, "deformed_ply_rotation_z": a.deformed_ply_rotation_z, "appearance_correction": a.appearance_correction,
            "drop_torn": a.drop_torn, "background": list(a.bg), "primitives": count, "views": len(views)}
    min_elevation = None
    if a.view_min_elevation is not None:
        if a.appearance_correction not in ("full", "view", "piecewise_full"):
            raise ValueError("--view_min_elevation needs a view restoration (--appearance_correction full, view or piecewise_full)")
        min_elevation = training_min_elevation(a.scene) if a.view_min_elevation == "auto" else float(a.view_min_elevation)
        info["view_min_elevation"] = min_elevation
    if a.deformed_ply is not None:
        vertices = read_edit_ply(a.deformed_ply.resolve(), count).to(device)
        if a.deformed_ply_rotation_z != 0.0:
            t = math.radians(a.deformed_ply_rotation_z)
            ply_rotation = torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]], device=device)
            vertices = vertices @ ply_rotation.T
        reference_q = model["q"].clone()
        model["m"], model["s"], model["q"], frames, wedges = fit_edit(vertices, model, reference_q, a.appearance_correction)
        texture = frames[:, 0:4].view(-1, 2, 2)
        info["texture_A_mean_abs_dev_from_identity"] = float((texture - torch.eye(2, device=device)).abs().mean())
        info["texture_A_det_min_max"] = [float(torch.linalg.det(texture).min()), float(torch.linalg.det(texture).max())]
        trace = frames[:, 4] + frames[:, 9] + frames[:, 14]
        info["view_rotation_mean_deg"] = float(torch.rad2deg(torch.acos(((trace - 1.0) / 2.0).clamp(-1.0, 1.0))).mean())
        if a.drop_torn is not None:
            torn = torn_primitives(vertices, model["q"], a.drop_torn)
            hide_primitives(model, model["A"], model["RGBA"], torn)
            info["torn_dropped"] = int(torn.sum())
            info["torn_dropped_fraction"] = float(torn.float().mean())
    else:
        frames, wedges = None, None
    renderer.SetGeometry(model["m"], torch.exp(model["s"]), model["q"], torch.sigmoid(model["A"]),
                         1.0 + torch.nn.functional.softplus(model["k"]))
    if frames is not None:
        apply_appearance_correction(renderer, frames, a.appearance_correction, wedges)
    else:
        renderer.ClearAppearanceCorrection()
        renderer.ClearPiecewiseCorrection()

    lpips_alex = LPIPS("alex").to(device).eval()
    lpips_vgg = LPIPS("vgg").to(device).eval()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    per_view, times, lifted_fraction = [], [], []
    with torch.no_grad():
        for view in views:
            if min_elevation is not None:
                view_frames = frames.clone()
                if a.appearance_correction in ("view", "piecewise_full"):  # A = I, as in apply_appearance_correction
                    view_frames[:, 0:4] = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=frames.dtype, device=device)
                view_frames, lifted = lift_view_restoration(view_frames, model["m"], view["origin"], min_elevation)
                renderer.SetAppearanceCorrection(view_frames)
                lifted_fraction.append(float(lifted.float().mean()))
            image, elapsed, _, _ = render_one("FlaRe", renderer, view, model, args, device)
            times.append(elapsed)
            rendered = image.unsqueeze(0).to(device)
            gt = view["ground_truth"].unsqueeze(0).to(device)
            per_view.append({"name": str(view["name"]), "psnr": float(psnr(rendered, gt).mean()), "ssim": float(ssim(rendered, gt)),
                             "lpips_alex": float(lpips_alex(rendered, gt)), "lpips_vgg": float(lpips_vgg(rendered, gt))})
            if a.save_renders:
                save_render(image, a.out_dir / "renders" / f"{view['name']}.png")
    summary = {k: sum(v[k] for v in per_view) / len(per_view) for k in ("psnr", "ssim", "lpips_alex", "lpips_vgg")}
    summary["render_ms"] = 1000.0 * sum(times[1:]) / max(1, len(times) - 1)
    if lifted_fraction:
        summary["view_lifted_fraction_mean"] = sum(lifted_fraction) / len(lifted_fraction)
    result = {**info, **summary, "per_view": per_view, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (a.out_dir / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({**info, **summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
