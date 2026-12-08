"""Shared helpers for the NeRF Synthetic mesh benchmark."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

SCENES = ("chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship")
# Paths (same environment variables as env.sh); the defaults are the original benchmark machine.
REPO = Path(os.environ.get("FLARE_REPO", Path(__file__).resolve().parents[2]))
DATASET = Path(os.environ.get("NERF_SYNTHETIC", str(Path.home() / "Datasets" / "nerf_synthetic")))
BENCH = Path(os.environ.get("MESH_BENCH_ROOT", str(Path.home() / "mesh_benchmark")))
PYTHON = os.environ.get("FLARE_PYTHON", sys.executable)


@dataclass
class Camera:
    name: str
    c2w: np.ndarray  # 4x4 Blender/OpenGL camera-to-world (camera looks down -Z)
    width: int
    height: int
    focal: float
    alpha_path: Path

    @property
    def origin(self) -> np.ndarray:
        return self.c2w[:3, 3]

    def rays(self, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Ray origins and unit directions through pixel centres, row-major."""
        js = np.arange(0, self.width, stride) + 0.5
        is_ = np.arange(0, self.height, stride) + 0.5
        jj, ii = np.meshgrid(js, is_)
        directions = np.stack(
            [(jj - self.width / 2) / self.focal,
             -(ii - self.height / 2) / self.focal,
             -np.ones_like(jj)], axis=-1)
        directions = directions @ self.c2w[:3, :3].T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        origins = np.broadcast_to(self.origin, directions.shape)
        return origins.reshape(-1, 3), directions.reshape(-1, 3)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (u = column, v = row) and camera depth (>0 in front)."""
        w2c = np.linalg.inv(self.c2w)
        cam = points @ w2c[:3, :3].T + w2c[:3, 3]
        depth = -cam[:, 2]
        safe = np.where(depth > 1e-8, depth, 1e-8)
        u = cam[:, 0] / safe * self.focal + self.width / 2
        v = -cam[:, 1] / safe * self.focal + self.height / 2
        return np.stack([u, v], axis=-1), depth

    def alpha(self) -> np.ndarray:
        with Image.open(self.alpha_path) as image:
            return np.asarray(image.convert("RGBA").getchannel("A"), dtype=np.float32) / 255.0


def load_cameras(scene: str, split: str) -> list[Camera]:
    path = DATASET / scene
    contents = json.loads((path / f"transforms_{split}.json").read_text())
    cameras = []
    for frame in contents["frames"]:
        image_path = path / (frame["file_path"] + ".png")
        with Image.open(image_path) as image:
            width, height = image.size
        focal = 0.5 * width / math.tan(0.5 * contents["camera_angle_x"])
        cameras.append(Camera(
            name=Path(frame["file_path"]).name,
            c2w=np.array(frame["transform_matrix"], dtype=np.float64),
            width=width, height=height, focal=focal, alpha_path=image_path))
    return cameras


def load_mesh(path: Path) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) == 0:
        raise ValueError(f"{path} has no triangles")
    return mesh


def raycasting_scene(mesh: o3d.geometry.TriangleMesh) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def cast(scene: o3d.t.geometry.RaycastingScene, origins: np.ndarray,
         directions: np.ndarray) -> np.ndarray:
    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    return result["t_hit"].numpy()
