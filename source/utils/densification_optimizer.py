"""Optimizer-state policies for newly created densification children."""

from __future__ import annotations

import torch


def two_child_adam_moments(
    first_exp_avg: torch.Tensor,
    first_exp_avg_sq: torch.Tensor,
    second_exp_avg: torch.Tensor,
    second_exp_avg_sq: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Adam moments in first-child, second-child output order."""
    if mode not in ("inherit", "reset_first_moment", "reset_geometry_opacity"):
        raise ValueError(f"Unknown child Adam moment mode: {mode!r}")
    exp_avg = torch.cat([first_exp_avg, second_exp_avg], dim=0)
    exp_avg_sq = torch.cat([first_exp_avg_sq, second_exp_avg_sq], dim=0)
    if mode in ("reset_first_moment", "reset_geometry_opacity"):
        exp_avg.zero_()
    if mode == "reset_geometry_opacity":
        exp_avg_sq.zero_()
    return exp_avg, exp_avg_sq
