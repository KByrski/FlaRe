#!/usr/bin/env python3
"""Verify that descriptor ablations use paired, independent RNG streams."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "source"
SIMPLE_KNN_DIR = SOURCE_DIR / "submodules" / "simple-knn"
for search_path in (SOURCE_DIR, SIMPLE_KNN_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.random_utils import torch_generator


def assert_equal(name: str, first: torch.Tensor, second: torch.Tensor) -> None:
    if not torch.equal(first, second):
        difference = (first - second).abs().max().item()
        raise AssertionError(f"{name} differs; max absolute difference={difference}")


def assert_close(
    name: str, first: torch.Tensor, second: torch.Tensor, atol: float = 1.0e-6
) -> None:
    if not torch.allclose(first, second, rtol=0.0, atol=atol):
        difference = (first - second).abs().max().item()
        raise AssertionError(f"{name} differs; max absolute difference={difference}")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.cuda.set_device(0)

    seed = 37
    small = GaussianModel(2, seed=seed)
    large = GaussianModel(96, seed=seed)

    for name in ("w1_uv", "w1_v", "w2", "w3", "features"):
        assert_equal(name, getattr(small, name), getattr(large, name))

    # Remove the intended Kaiming fan-in scaling before checking that common
    # W_conditioning coordinates came from the same master random tensor.
    small_base = small.w1_conditioning / (0.1 * math.sqrt(2.0 / 2))
    large_base = large.w1_conditioning[:, :2] / (
        0.1 * math.sqrt(2.0 / 96)
    )
    assert_close("paired W_conditioning samples", small_base, large_base)

    points = np.array(
        [
            [-0.4, -0.2, 2.0],
            [0.3, -0.1, 2.2],
            [-0.2, 0.4, 2.4],
            [0.5, 0.3, 2.6],
        ],
        dtype=np.float32,
    )
    colors = np.array(
        [[0.8, 0.1, 0.2], [0.1, 0.8, 0.2], [0.2, 0.1, 0.8], [0.7, 0.7, 0.2]],
        dtype=np.float32,
    )
    cloud = BasicPointCloud(
        points=points, colors=colors, normals=np.zeros_like(points)
    )
    params = SimpleNamespace(initial_conditioning_std=0.01, initial_opacity=0.01, initial_k=1.01)
    small.create_from_pcd(params, cloud, 1.0)
    large.create_from_pcd(params, cloud, 1.0)

    assert_equal("geometry rotations", small.q, large.q)
    assert_equal(
        "paired descriptor coordinates",
        small.conditioning_variable,
        large.conditioning_variable[:, :2],
    )

    small_batches = torch.randperm(
        128,
        generator=torch_generator(seed, "batches", "cpu"),
    )
    large_batches = torch.randperm(
        128,
        generator=torch_generator(seed, "batches", "cpu"),
    )
    assert_equal("batch permutation", small_batches, large_batches)

    other_seed = GaussianModel(2, seed=seed + 1)
    if torch.equal(small.w2, other_seed.w2):
        raise AssertionError("Changing the experiment seed did not change W2")

    print(
        "[seed-smoke] PASS: shared parameters, geometry, descriptor prefixes, "
        "and batches are paired across descriptor dimensions",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
