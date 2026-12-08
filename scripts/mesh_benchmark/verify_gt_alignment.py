"""Check that exported GT meshes align with the NeRF Synthetic images.

Ray-casts the GT mesh from test cameras and compares its silhouette with the
image alpha (> 0.5). Reports IoU and the fraction of silhouette pixels that
the images do not show (hidden or extra geometry).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, SCENES, cast, load_cameras, load_mesh, raycasting_scene  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="*", default=list(SCENES))
    parser.add_argument("--views", type=int, default=25)
    args = parser.parse_args()
    summary = {}
    for scene_name in args.scenes:
        mesh = load_mesh(BENCH / "gt" / f"{scene_name}.ply")
        scene = raycasting_scene(mesh)
        cameras = load_cameras(scene_name, "test")
        picks = np.linspace(0, len(cameras) - 1, args.views).round().astype(int)
        ious, extra, missing = [], [], []
        for index in picks:
            camera = cameras[index]
            origins, directions = camera.rays()
            hit = np.isfinite(cast(scene, origins, directions)).reshape(camera.height, camera.width)
            alpha = camera.alpha() > 0.5
            union = np.logical_or(hit, alpha).sum()
            ious.append(np.logical_and(hit, alpha).sum() / max(union, 1))
            extra.append(np.logical_and(hit, ~alpha).sum() / max(hit.sum(), 1))
            missing.append(np.logical_and(~hit, alpha).sum() / max(alpha.sum(), 1))
        summary[scene_name] = {
            "iou_mean": float(np.mean(ious)), "iou_min": float(np.min(ious)),
            "extra_mean": float(np.mean(extra)), "missing_mean": float(np.mean(missing)),
        }
        print(f"{scene_name:10s} IoU mean {np.mean(ious):.4f} min {np.min(ious):.4f} "
              f"| GT-not-in-image {np.mean(extra):.4f} | image-not-in-GT {np.mean(missing):.4f}",
              flush=True)
    path = BENCH / "gt" / "alignment.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update(summary)
    path.write_text(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
