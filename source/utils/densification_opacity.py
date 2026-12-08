"""Opacity policies for replacing one Gaussian with two children."""

from __future__ import annotations

import torch


def child_opacity(parent_opacity: torch.Tensor, mode: str) -> torch.Tensor:
    """Return each child's opacity for the requested two-child split policy."""
    if mode == "copy":
        return parent_opacity
    if mode != "conserve":
        raise ValueError(f"Unknown densification opacity mode: {mode!r}")
    # Solve 1 - (1 - alpha_child)^2 = alpha_parent. log1p/expm1 keeps
    # low-opacity values accurate, where direct subtraction loses precision.
    return -torch.expm1(0.5 * torch.log1p(-parent_opacity))


def child_opacity_logits(parent_logits: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply ``child_opacity`` while preserving FlaRe's logit parameterization."""
    if mode == "copy":
        return parent_logits
    opacity = child_opacity(torch.sigmoid(parent_logits), mode)
    epsilon = torch.finfo(parent_logits.dtype).eps
    return torch.logit(opacity.clamp(min=epsilon, max=1.0 - epsilon))


def clone_opacity_logits(
    parent_logits: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return retained-parent and appended-child logits for cloning."""
    child_logits = child_opacity_logits(parent_logits, mode)
    if mode == "copy":
        return parent_logits, child_logits
    # In conserve mode the retained parent and its coincident clone must have
    # equal reduced opacity for their composition to reproduce the old alpha.
    return child_logits, child_logits
