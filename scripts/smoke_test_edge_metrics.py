#!/usr/bin/env python3
"""CPU smoke tests for reference-defined edge reconstruction metrics."""

from __future__ import annotations

import os
import sys

import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_ROOT = os.path.join(REPO_ROOT, "source")
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

from utils.edge_metrics import reference_edge_metrics, sobel_gradients


def main() -> None:
    ground_truth = torch.zeros(1, 3, 32, 32)
    stripe_values = ((torch.arange(32) // 4) % 2).to(torch.float32)
    ground_truth[:] = stripe_values.view(1, 1, 1, 32)
    identical = reference_edge_metrics(ground_truth, ground_truth)
    assert identical["edge_psnr_top10pct"] >= 119.0
    assert identical["nonedge_psnr_bottom90pct"] >= 119.0
    assert abs(identical["edge_gradient_magnitude_ratio"] - 1.0) < 1.0e-5
    assert identical["edge_gradient_relative_l1"] < 1.0e-5
    assert identical["edge_gradient_orientation_cosine"] > 0.999

    blurred = torch.nn.functional.avg_pool2d(
        ground_truth, kernel_size=5, stride=1, padding=2
    )
    degraded = reference_edge_metrics(blurred, ground_truth)
    assert degraded["edge_psnr_top10pct"] < identical["edge_psnr_top10pct"]
    assert degraded["edge_gradient_magnitude_ratio"] < 1.0
    assert degraded["edge_gradient_relative_l1"] > 0.0

    gx, gy = sobel_gradients(ground_truth)
    assert gx.shape == gy.shape == (1, 1, 32, 32)
    assert torch.isfinite(gx).all() and torch.isfinite(gy).all()
    print("Edge metric smoke test: OK")


if __name__ == "__main__":
    main()
