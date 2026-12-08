"""Evaluate a reconstructed mesh against the NeRF Synthetic ground truth.

Protocol (identical for every method):
  1. Visual-hull culling: remove predicted triangles whose centroid projects
     outside the (dilated) image alpha of any training view that sees it.
  2. Observed surfaces: sample points uniformly by area on the culled
     prediction and on the GT mesh; keep only points visible from at least one
     training camera (ray-cast against the same mesh). Hidden interiors that no
     method could observe are excluded on both sides.
  3. Exact point-to-mesh distances:
       accuracy     = mean distance, predicted points -> full GT mesh
       completeness = mean distance, observed GT points -> culled prediction
       Chamfer      = (accuracy + completeness) / 2
       F-score@tau  = harmonic mean of precision (pred within tau of GT) and
                      recall (GT within tau of pred)
       normal consistency = mean |cos| between the triangle normals at each
                      sample and its closest point on the other mesh, averaged
                      over both directions.
Distances are in Blender world units (the scenes span about 2.6 units).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, cast, load_cameras, load_mesh, raycasting_scene  # noqa: E402

TAUS = (0.005, 0.01, 0.02)


def dilated_masks(cameras, threshold: float, dilation: int) -> list[np.ndarray]:
    masks = []
    structure = np.ones((2 * dilation + 1, 2 * dilation + 1), dtype=bool)
    for camera in cameras:
        mask = camera.alpha() > threshold
        if dilation > 0:
            mask = ndimage.binary_dilation(mask, structure=structure)
        masks.append(mask)
    return masks


def visual_hull_keep(points: np.ndarray, cameras, masks) -> np.ndarray:
    """Inside the dilated mask of every training view whose frame contains the
    point, and inside the frame of at least one view."""
    keep = np.ones(len(points), dtype=bool)
    seen = np.zeros(len(points), dtype=bool)
    for camera, mask in zip(cameras, masks):
        uv, depth = camera.project(points)
        u = np.floor(uv[:, 0]).astype(np.int64)
        v = np.floor(uv[:, 1]).astype(np.int64)
        inside = (depth > 0) & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
        seen |= inside
        outside_mask = np.zeros(len(points), dtype=bool)
        outside_mask[inside] = ~mask[v[inside], u[inside]]
        keep &= ~outside_mask
    return keep & seen


def cull_mesh(mesh: o3d.geometry.TriangleMesh, cameras, masks) -> o3d.geometry.TriangleMesh:
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    centroids = vertices[triangles].mean(axis=1)
    keep = visual_hull_keep(centroids, cameras, masks)
    culled = o3d.geometry.TriangleMesh(mesh)
    culled.remove_triangles_by_mask(~keep)
    culled.remove_unreferenced_vertices()
    return culled


def sample_surface(mesh: o3d.geometry.TriangleMesh, count: int, rng: np.random.Generator):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    valid = area > 0
    probabilities = np.where(valid, area, 0.0)
    probabilities /= probabilities.sum()
    chosen = rng.choice(len(triangles), size=count, p=probabilities)
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    points = (1 - r1) * a[chosen] + r1 * (1 - r2) * b[chosen] + r1 * r2 * c[chosen]
    normals = cross[chosen] / np.maximum(np.linalg.norm(cross[chosen], axis=1, keepdims=True), 1e-12)
    return points, normals, float(area.sum())


def visible_from_any(points: np.ndarray, scene, cameras, eps: float = 1e-3,
                     batch: int = 2_000_000) -> np.ndarray:
    visible = np.zeros(len(points), dtype=bool)
    for camera in cameras:
        candidates = np.flatnonzero(~visible)
        if len(candidates) == 0:
            break
        uv, depth = camera.project(points[candidates])
        inside = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < camera.width) \
            & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height)
        candidates = candidates[inside]
        for start in range(0, len(candidates), batch):
            ids = candidates[start:start + batch]
            offsets = points[ids] - camera.origin
            distance = np.linalg.norm(offsets, axis=1)
            directions = offsets / distance[:, None]
            origins = np.broadcast_to(camera.origin, directions.shape)
            t_hit = cast(scene, origins, directions)
            visible[ids[t_hit >= distance - eps]] = True
    return visible


def closest(scene, points: np.ndarray, triangle_normals: np.ndarray):
    query = o3d.core.Tensor(points.astype(np.float32))
    result = scene.compute_closest_points(query)
    nearest = result["points"].numpy()
    ids = result["primitive_ids"].numpy().astype(np.int64)
    distance = np.linalg.norm(points - nearest, axis=1)
    return distance, triangle_normals[ids]


def unit_triangle_normals(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    cross = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                     vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    return cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)


def gt_observed_samples(scene_name: str, cameras, masks, count: int, seed: int):
    """Observed GT surface: culled exactly like predictions (this only drops
    geometry outside every camera frame, e.g. two far light planes in lego),
    then visibility-filtered against the full GT mesh."""
    cache = BENCH / "gt" / f"{scene_name}_observed_{count}_{seed}.npz"
    if cache.exists():
        data = np.load(cache)
        return data["points"], data["normals"]
    full = load_mesh(BENCH / "gt" / f"{scene_name}.ply")
    scene = raycasting_scene(full)
    mesh = cull_mesh(full, cameras, masks)
    print(f"GT {scene_name}: culling kept {len(mesh.triangles)}/{len(full.triangles)} triangles",
          flush=True)
    rng = np.random.default_rng(seed)
    points, normals, _ = sample_surface(mesh, count * 4, rng)
    visible = visible_from_any(points, scene, cameras)
    points, normals = points[visible][:count], normals[visible][:count]
    np.savez_compressed(cache, points=points, normals=normals)
    return points, normals


def evaluate(mesh_path: Path, scene_name: str, count: int, seed: int,
             mask_threshold: float, dilation: int) -> dict:
    started = time.time()
    cameras = load_cameras(scene_name, "train")
    masks = dilated_masks(cameras, mask_threshold, dilation)

    gt_mesh = load_mesh(BENCH / "gt" / f"{scene_name}.ply")
    gt_scene = raycasting_scene(gt_mesh)
    gt_normals_tri = unit_triangle_normals(gt_mesh)
    gt_points, gt_normals = gt_observed_samples(scene_name, cameras, masks, count, seed)

    raw = load_mesh(mesh_path)
    raw_triangles = len(raw.triangles)
    culled = cull_mesh(raw, cameras, masks)
    if len(culled.triangles) == 0:
        raise ValueError(f"{mesh_path}: no triangles left after visual-hull culling")
    pred_scene = raycasting_scene(culled)
    pred_normals_tri = unit_triangle_normals(culled)

    rng = np.random.default_rng(seed + 1)
    pred_points, pred_normals, _ = sample_surface(culled, count * 4, rng)
    visible = visible_from_any(pred_points, pred_scene, cameras)
    pred_points, pred_normals = pred_points[visible][:count], pred_normals[visible][:count]

    accuracy_d, gt_n_at_pred = closest(gt_scene, pred_points, gt_normals_tri)
    completeness_d, pred_n_at_gt = closest(pred_scene, gt_points, pred_normals_tri)

    result = {
        "mesh": str(mesh_path),
        "scene": scene_name,
        "triangles_raw": raw_triangles,
        "triangles_culled": len(culled.triangles),
        "vertices_culled": len(culled.vertices),
        "pred_samples": int(len(pred_points)),
        "gt_samples": int(len(gt_points)),
        "accuracy": float(accuracy_d.mean()),
        "completeness": float(completeness_d.mean()),
        "accuracy_median": float(np.median(accuracy_d)),
        "completeness_median": float(np.median(completeness_d)),
        "normal_consistency": float(0.5 * (
            np.abs((pred_normals * gt_n_at_pred).sum(1)).mean()
            + np.abs((gt_normals * pred_n_at_gt).sum(1)).mean())),
    }
    result["chamfer"] = 0.5 * (result["accuracy"] + result["completeness"])
    for tau in TAUS:
        precision = float((accuracy_d < tau).mean())
        recall = float((completeness_d < tau).mean())
        f_score = 2 * precision * recall / max(precision + recall, 1e-12)
        result[f"precision@{tau}"] = precision
        result[f"recall@{tau}"] = recall
        result[f"fscore@{tau}"] = f_score
    result["seconds"] = time.time() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask_threshold", type=float, default=0.1)
    parser.add_argument("--dilation", type=int, default=2)
    args = parser.parse_args()
    result = evaluate(args.mesh, args.scene, args.samples, args.seed,
                      args.mask_threshold, args.dilation)
    text = json.dumps(result, indent=1)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
