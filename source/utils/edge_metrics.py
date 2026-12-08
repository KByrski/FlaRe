"""Reference-defined edge metrics for rendered RGB images."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _luminance(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("expected an NCHW RGB tensor")
    weights = image.new_tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)
    return (image * weights).sum(dim=1, keepdim=True)


def sobel_gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return horizontal and vertical luminance derivatives."""
    luminance = _luminance(image)
    kernel_x = luminance.new_tensor(
        ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
    ).view(1, 1, 3, 3) / 8.0
    kernel_y = kernel_x.transpose(2, 3).contiguous()
    padded = F.pad(luminance, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, kernel_x), F.conv2d(padded, kernel_y)


def reference_edge_metrics(
    rendered: torch.Tensor,
    ground_truth: torch.Tensor,
    *,
    edge_quantile: float = 0.9,
    epsilon: float = 1.0e-12,
) -> dict[str, float]:
    """Measure reconstruction quality on GT-defined high-gradient pixels."""
    if rendered.shape != ground_truth.shape:
        raise ValueError("rendered and ground-truth tensors must have equal shapes")
    if rendered.ndim != 4 or rendered.shape[0] != 1:
        raise ValueError("edge metrics currently expect a single NCHW image")
    if not 0.0 < edge_quantile < 1.0:
        raise ValueError("edge_quantile must be in (0, 1)")

    pred_gx, pred_gy = sobel_gradients(rendered)
    gt_gx, gt_gy = sobel_gradients(ground_truth)
    pred_magnitude = torch.sqrt(pred_gx.square() + pred_gy.square() + epsilon)
    gt_magnitude = torch.sqrt(gt_gx.square() + gt_gy.square() + epsilon)

    flat_gt_magnitude = gt_magnitude.flatten()
    edge_pixel_count = max(
        1, int(math.ceil((1.0 - edge_quantile) * flat_gt_magnitude.numel()))
    )
    edge_indices = torch.topk(
        flat_gt_magnitude, edge_pixel_count, sorted=False
    ).indices
    flat_edge_mask = torch.zeros_like(flat_gt_magnitude, dtype=torch.bool)
    flat_edge_mask[edge_indices] = True
    edge_mask = flat_edge_mask.reshape_as(gt_magnitude)
    threshold = flat_gt_magnitude[edge_indices].min()
    nonedge_mask = ~edge_mask
    rgb_squared_error = (rendered - ground_truth).square().mean(dim=1, keepdim=True)
    edge_mse = rgb_squared_error[edge_mask].mean().clamp_min(epsilon)
    nonedge_mse = rgb_squared_error[nonedge_mask].mean().clamp_min(epsilon)

    gt_edge_magnitude = gt_magnitude[edge_mask]
    pred_edge_magnitude = pred_magnitude[edge_mask]
    magnitude_ratio = pred_edge_magnitude.mean() / gt_edge_magnitude.mean().clamp_min(epsilon)
    relative_magnitude_l1 = (
        (pred_edge_magnitude - gt_edge_magnitude).abs().mean()
        / gt_edge_magnitude.mean().clamp_min(epsilon)
    )
    orientation_cosine = (
        pred_gx * gt_gx + pred_gy * gt_gy
    ) / (pred_magnitude * gt_magnitude).clamp_min(epsilon)

    return {
        "edge_psnr_top10pct": float((-10.0 * torch.log10(edge_mse)).item()),
        "nonedge_psnr_bottom90pct": float(
            (-10.0 * torch.log10(nonedge_mse)).item()
        ),
        "edge_gradient_magnitude_ratio": float(magnitude_ratio.item()),
        "edge_gradient_relative_l1": float(relative_magnitude_l1.item()),
        "edge_gradient_orientation_cosine": float(
            orientation_cosine[edge_mask].mean().item()
        ),
        "edge_threshold": float(threshold.item()),
        "edge_pixel_fraction": float(edge_mask.float().mean().item()),
    }
