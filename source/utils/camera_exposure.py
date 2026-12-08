"""Low-capacity camera exposure compensation without test-image leakage."""

from __future__ import annotations

import torch


def pose_knn(
    reference_origins: torch.Tensor,
    reference_forwards: torch.Tensor,
    query_origins: torch.Tensor,
    query_forwards: torch.Tensor,
    *,
    neighbors: int,
    orientation_weight: float,
    exclude_self: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pose-neighbor indices and normalized inverse-distance weights."""
    if reference_origins.ndim != 2 or reference_origins.shape[1] != 3:
        raise ValueError("reference_origins must have shape [N, 3]")
    if query_origins.ndim != 2 or query_origins.shape[1] != 3:
        raise ValueError("query_origins must have shape [Q, 3]")
    if reference_forwards.shape != reference_origins.shape:
        raise ValueError("reference_forwards must match reference_origins")
    if query_forwards.shape != query_origins.shape:
        raise ValueError("query_forwards must match query_origins")
    if neighbors <= 0:
        raise ValueError("neighbors must be positive")
    if orientation_weight < 0.0:
        raise ValueError("orientation_weight must be non-negative")

    reference_count = reference_origins.shape[0]
    if exclude_self and query_origins.shape[0] != reference_count:
        raise ValueError("exclude_self requires matching query/reference sets")
    maximum_neighbors = reference_count - (1 if exclude_self else 0)
    if maximum_neighbors <= 0:
        raise ValueError("at least two reference cameras are required")
    neighbors = min(int(neighbors), maximum_neighbors)

    center = reference_origins.mean(dim=0, keepdim=True)
    extent = torch.linalg.vector_norm(
        reference_origins - center, dim=1
    ).amax().clamp_min(1.0e-6)
    position_distance = torch.cdist(query_origins, reference_origins) / extent

    reference_forward_unit = torch.nn.functional.normalize(
        reference_forwards, dim=1
    )
    query_forward_unit = torch.nn.functional.normalize(query_forwards, dim=1)
    cosine = torch.mm(query_forward_unit, reference_forward_unit.transpose(0, 1))
    orientation_distance = (1.0 - cosine.clamp(-1.0, 1.0))
    distance = position_distance + float(orientation_weight) * orientation_distance
    if exclude_self:
        distance.fill_diagonal_(float("inf"))

    selected_distance, selected_indices = torch.topk(
        distance, k=neighbors, dim=1, largest=False, sorted=True
    )
    weights = selected_distance.clamp_min(1.0e-4).reciprocal()
    weights /= weights.sum(dim=1, keepdim=True)
    return selected_indices, weights


def interpolate_exposure(
    train_log_gain: torch.Tensor,
    train_bias: torch.Tensor,
    neighbor_indices: torch.Tensor,
    neighbor_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolate scalar exposure parameters from training cameras."""
    log_gain = train_log_gain.reshape(-1)
    bias = train_bias.reshape(-1)
    if neighbor_indices.shape != neighbor_weights.shape:
        raise ValueError("neighbor indices and weights must have equal shapes")
    if neighbor_indices.dtype != torch.int64:
        raise TypeError("neighbor_indices must use int64")
    interpolated_gain = (
        log_gain[neighbor_indices] * neighbor_weights
    ).sum(dim=1, keepdim=True)
    interpolated_bias = (
        bias[neighbor_indices] * neighbor_weights
    ).sum(dim=1, keepdim=True)
    return interpolated_gain, interpolated_bias


def apply_camera_exposure(
    image: torch.Tensor,
    log_gain: torch.Tensor,
    bias: torch.Tensor,
    camera_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply scalar gain and bias to flat rays or a single camera image."""
    if image.shape[-1] != 3:
        raise ValueError("image must have RGB in its final dimension")
    if camera_indices is None:
        selected_gain = log_gain.reshape(-1, 1)
        selected_bias = bias.reshape(-1, 1)
        if selected_gain.shape[0] != 1:
            raise ValueError("single-image exposure requires one gain and bias")
    else:
        selected_gain = log_gain.reshape(-1)[camera_indices].unsqueeze(1)
        selected_bias = bias.reshape(-1)[camera_indices].unsqueeze(1)
    return (torch.exp(selected_gain) * image + selected_bias).clamp(0.0, 1.0)


def exposure_regularization(
    log_gain: torch.Tensor,
    bias: torch.Tensor,
    neighbor_indices: torch.Tensor,
    *,
    gain_l2: float,
    bias_l2: float,
    smoothness: float,
) -> torch.Tensor:
    """Penalize non-neutral exposure and discontinuities across camera poses."""
    gain_flat = log_gain.reshape(-1)
    bias_flat = bias.reshape(-1)
    loss = gain_l2 * gain_flat.square().mean()
    loss = loss + bias_l2 * bias_flat.square().mean()
    if smoothness > 0.0:
        gain_delta = gain_flat[:, None] - gain_flat[neighbor_indices]
        bias_delta = bias_flat[:, None] - bias_flat[neighbor_indices]
        loss = loss + smoothness * (
            gain_delta.square().mean() + bias_delta.square().mean()
        )
    return loss
