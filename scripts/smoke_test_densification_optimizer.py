#!/usr/bin/env python3
"""CPU tests for child Adam-state policies."""

from __future__ import annotations

import os
import sys

import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_ROOT = os.path.join(REPO_ROOT, "source")
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

from utils.densification_optimizer import two_child_adam_moments


def main():
    first = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    first_sq = first + 10.0
    second = first + 20.0
    second_sq = first + 30.0

    inherited, inherited_sq = two_child_adam_moments(
        first, first_sq, second, second_sq, "inherit"
    )
    assert torch.equal(inherited, torch.cat([first, second], dim=0))
    assert torch.equal(inherited_sq, torch.cat([first_sq, second_sq], dim=0))

    reset_first, inherited_variance = two_child_adam_moments(
        first, first_sq, second, second_sq, "reset_first_moment"
    )
    assert not bool(reset_first.any())
    assert torch.equal(
        inherited_variance, torch.cat([first_sq, second_sq], dim=0)
    )

    reset, reset_sq = two_child_adam_moments(
        first, first_sq, second, second_sq, "reset_geometry_opacity"
    )
    assert reset.shape == inherited.shape and reset_sq.shape == inherited_sq.shape
    assert not bool(reset.any()) and not bool(reset_sq.any())
    # The helper must not mutate the parent state tensors.
    assert torch.equal(first, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert torch.equal(second, torch.tensor([[21.0, 22.0], [23.0, 24.0]]))

    empty = torch.empty(0, 2)
    empty_m, empty_v = two_child_adam_moments(
        empty, empty, empty, empty, "reset_geometry_opacity"
    )
    assert empty_m.shape == empty_v.shape == (0, 2)
    print("Densification optimizer-state smoke test: OK")


if __name__ == "__main__":
    main()
