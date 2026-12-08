#!/usr/bin/env python3
"""CPU tests for opacity-conserving split and clone densification."""

from __future__ import annotations

import os
import sys

import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_ROOT = os.path.join(REPO_ROOT, "source")
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

from utils.densification_opacity import (
    child_opacity,
    child_opacity_logits,
    clone_opacity_logits,
)


def main():
    parent = torch.tensor([1.0e-6, 0.001, 0.1, 0.5, 0.9, 0.999999])
    child = child_opacity(parent, "conserve")
    recomposed = 1.0 - (1.0 - child) ** 2
    if not torch.allclose(recomposed, parent, atol=2.0e-7, rtol=2.0e-6):
        raise AssertionError(f"Opacity was not conserved: {recomposed} vs {parent}")
    if not bool((child <= parent).all()):
        raise AssertionError("A conserving child must not be more opaque than its parent")

    logits = torch.logit(parent)
    child_from_logits = torch.sigmoid(child_opacity_logits(logits, "conserve"))
    # The trainable source is the logit. Near alpha=1, float32 logit/sigmoid
    # round-tripping changes alpha slightly and the square root amplifies it.
    expected_from_logits = child_opacity(torch.sigmoid(logits), "conserve")
    if not torch.allclose(
        child_from_logits, expected_from_logits, atol=2.0e-7, rtol=2.0e-6
    ):
        raise AssertionError("Logit and opacity implementations disagree")
    if not torch.equal(child_opacity_logits(logits, "copy"), logits):
        raise AssertionError("Copy mode must preserve parent logits exactly")

    # A split replaces one parent with two children. A clone keeps the parent
    # and adds one child, but conserve mode deliberately updates the retained
    # parent to the same child opacity; both operations therefore use the same
    # two-copy composition identity.
    clone_parent_logits, clone_child_logits = clone_opacity_logits(
        logits, "conserve"
    )
    clone_parent = torch.sigmoid(clone_parent_logits)
    clone_child = torch.sigmoid(clone_child_logits)
    clone_recomposed = 1.0 - (1.0 - clone_parent) * (1.0 - clone_child)
    if not torch.allclose(
        clone_recomposed, torch.sigmoid(logits), atol=2.0e-7, rtol=2.0e-6
    ):
        raise AssertionError("Opacity-conserving clone changed forward alpha")

    copied_parent, copied_child = clone_opacity_logits(logits, "copy")
    if not torch.equal(copied_parent, logits) or not torch.equal(
        copied_child, logits
    ):
        raise AssertionError("Copy clone mode must leave both logits unchanged")

    empty = torch.empty(0)
    assert child_opacity_logits(empty, "conserve").numel() == 0
    print("Densification opacity smoke test: OK")


if __name__ == "__main__":
    main()
