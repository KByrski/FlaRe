"""Deterministic masks for enforcing a hard Gaussian budget."""

from __future__ import annotations

import torch


def enforce_survivor_budget(
    keep_mask: torch.Tensor,
    importance: torch.Tensor,
    budget: int,
) -> tuple[torch.Tensor, int]:
    """Keep at most ``budget`` primitives, preferring greater importance.

    This is normally a no-op: it is the recovery path for an oversized
    initialization or checkpoint. Opacity is the current caller's importance
    signal because renderer contribution statistics are not available yet.
    """
    keep_mask = keep_mask.reshape(-1)
    importance = importance.reshape(-1)
    if keep_mask.numel() != importance.numel():
        raise ValueError("keep_mask and importance must have the same length")
    if budget == -1:
        return keep_mask, 0
    if budget <= 0:
        raise ValueError("Gaussian budget must be -1 (unlimited) or positive")

    survivor_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
    excess = int(survivor_indices.numel()) - budget
    if excess <= 0:
        return keep_mask, 0

    survivor_importance = importance[survivor_indices]
    # Stable sorting makes equal-score ties reproducible by original index.
    chosen_local = torch.argsort(
        survivor_importance, descending=True, stable=True
    )[:budget]
    budgeted_mask = torch.zeros_like(keep_mask)
    budgeted_mask[survivor_indices[chosen_local]] = True
    return budgeted_mask, excess


def budgeted_densification_mask(
    motion: torch.Tensor,
    threshold: float,
    current_count: int,
    budget: int,
) -> tuple[torch.Tensor, int]:
    """Select threshold-passing parents without exceeding the hard budget.

    Replacing one parent by two children increases the population by one, so
    the number of selected parents cannot exceed ``budget - current_count``.
    When necessary, candidates with the greatest motion are selected.
    Returns the mask and the number of eligible candidates suppressed by the
    budget.
    """
    motion = motion.reshape(-1)
    eligible = motion >= threshold
    eligible_count = int(eligible.sum().item())
    if budget == -1:
        return eligible, 0
    if budget <= 0:
        raise ValueError("Gaussian budget must be -1 (unlimited) or positive")

    slots = max(0, budget - int(current_count))
    selected_count = min(slots, eligible_count)
    if selected_count == eligible_count:
        return eligible, 0
    selected = torch.zeros_like(eligible)
    if selected_count > 0:
        eligible_indices = torch.nonzero(eligible, as_tuple=False).squeeze(1)
        chosen_local = torch.argsort(
            motion[eligible_indices], descending=True, stable=True
        )[:selected_count]
        selected[eligible_indices[chosen_local]] = True
    return selected, eligible_count - selected_count
