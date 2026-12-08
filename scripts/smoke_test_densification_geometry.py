#!/usr/bin/env python3
"""CPU tests for the geometry-only long-axis densification experiment."""

from __future__ import annotations

import math
import os
import sys

import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_ROOT = os.path.join(REPO_ROOT, "source")
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

from utils.densification_geometry import (
    scale_aware_clone_split_masks,
    symmetric_long_axis_split,
)


def assert_close(actual, expected, message):
    if not torch.allclose(actual, expected, atol=1.0e-6, rtol=0.0):
        raise AssertionError(f"{message}:\nactual={actual}\nexpected={expected}")


def main():
    selected = torch.tensor([True, True, True, False])
    partition_scales = torch.log(
        torch.tensor([[0.05, 0.02], [0.1, 0.01], [0.2, 0.3], [0.01, 0.01]])
    )
    clone, split = scale_aware_clone_split_masks(
        selected, partition_scales, scene_extent=10.0, clone_scale_ratio=0.01
    )
    assert torch.equal(clone, torch.tensor([True, True, False, False]))
    assert torch.equal(split, torch.tensor([False, False, True, False]))
    assert torch.equal(clone | split, selected)
    assert not bool((clone & split).any())

    centres = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
    log_scales = torch.log(torch.tensor([[4.0, 2.0], [1.0, 3.0]]))
    half_sqrt_two = math.sqrt(0.5)
    quaternions = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [half_sqrt_two, 0.0, 0.0, half_sqrt_two],
    ])

    first, second, child_scales = symmetric_long_axis_split(
        centres, log_scales, quaternions
    )
    # Parent 0 splits along world X. Parent 1's longer local Y axis is rotated
    # by 90 degrees around Z and therefore points along world -X.
    expected_offsets = torch.tensor([[2.0, 0.0, 0.0], [-1.5, 0.0, 0.0]])
    assert_close(first, centres - expected_offsets, "first child centres")
    assert_close(second, centres + expected_offsets, "second child centres")
    assert_close((first + second) * 0.5, centres, "midpoint preservation")
    assert_close(
        torch.exp(child_scales),
        torch.tensor([[2.0, 2.0], [1.0, 1.5]]),
        "longer scale must be halved",
    )

    empty = torch.empty(0, 3)
    empty_first, empty_second, empty_scales = symmetric_long_axis_split(
        empty, torch.empty(0, 2), torch.empty(0, 4)
    )
    assert empty_first.shape == empty_second.shape == (0, 3)
    assert empty_scales.shape == (0, 2)
    print("Densification geometry smoke test: OK")


if __name__ == "__main__":
    main()
