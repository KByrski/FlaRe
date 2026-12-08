"""Geometry of the clone/split densification operations."""

from __future__ import annotations

import math

import torch

from utils.general_utils import build_rotation


def scale_aware_clone_split_masks(
    selected_mask: torch.Tensor,
    log_scales: torch.Tensor,
    scene_extent: float,
    clone_scale_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition selected NeXels using the 2DGS/3DGS percent-dense rule.

    A selected primitive whose largest tangent scale is no greater than
    ``clone_scale_ratio * scene_extent`` is cloned.  Larger primitives are
    split.  The returned masks are disjoint and their union is exactly the
    input selection.
    """
    selected_mask = selected_mask.reshape(-1).bool()
    if log_scales.ndim != 2 or log_scales.shape[1] != 2:
        raise ValueError(f"Expected two tangent log-scales, got {tuple(log_scales.shape)}")
    if selected_mask.numel() != log_scales.shape[0]:
        raise ValueError("Selection and log scales must have the same row count")
    if scene_extent <= 0.0:
        raise ValueError("scene_extent must be positive")
    if clone_scale_ratio < 0.0:
        raise ValueError("clone_scale_ratio must be non-negative")

    maximum_scale = torch.exp(log_scales).amax(dim=1)
    clone_mask = selected_mask & (
        maximum_scale <= clone_scale_ratio * scene_extent
    )
    split_mask = selected_mask & ~clone_mask
    return clone_mask, split_mask


def symmetric_long_axis_split(
    centres: torch.Tensor,
    log_scales: torch.Tensor,
    quaternions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return two symmetric children with the longer tangent scale halved.

    For a parent with longer tangent standard deviation ``sigma`` and world
    axis ``v``, the child centres are ``mu +/- 0.5 * sigma * v``. Both children
    receive identical log-scales, with the longer scale divided by two.

    Appearance, opacity and optimizer-state policy deliberately remain outside
    this function so geometry can be ablated independently.
    """
    if centres.ndim != 2 or centres.shape[1] != 3:
        raise ValueError(f"Expected centres shaped [N, 3], got {tuple(centres.shape)}")
    if log_scales.ndim != 2 or log_scales.shape[1] != 2:
        raise ValueError(f"Expected two tangent log-scales, got {tuple(log_scales.shape)}")
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError(f"Expected quaternions shaped [N, 4], got {tuple(quaternions.shape)}")
    if not (centres.shape[0] == log_scales.shape[0] == quaternions.shape[0]):
        raise ValueError("Split geometry inputs must contain the same number of parents")

    number_of_parents = centres.shape[0]
    if number_of_parents == 0:
        return centres.clone(), centres.clone(), log_scales.clone()

    longer_axis = log_scales.argmax(dim=1)
    rows = torch.arange(number_of_parents, device=centres.device)
    world_axis = build_rotation(quaternions)[rows, :, longer_axis]
    offset = 0.5 * torch.exp(log_scales[rows, longer_axis])[:, None] * world_axis

    child_log_scales = log_scales.clone()
    child_log_scales[rows, longer_axis] -= math.log(2.0)
    return centres - offset, centres + offset, child_log_scales
