"""Logical-to-native descriptor layout helpers for the CUDA renderer."""

from __future__ import annotations

import torch
import torch.nn.functional as F


SUPPORTED_DESCRIPTOR_DIMS = (2, 4, 8, 16, 32, 48, 64, 96)
NATIVE_MIN_DESCRIPTOR_DIM = 16
# The backward renderer launches one 128-thread block per SM. Its four warps
# own independent network-gradient workspaces.
BACKWARD_THREADS_PER_BLOCK = 128
BACKWARD_WARPS_PER_SM = BACKWARD_THREADS_PER_BLOCK // 32


def validate_descriptor_dim(descriptor_dim: int) -> int:
    descriptor_dim = int(descriptor_dim)
    if descriptor_dim not in SUPPORTED_DESCRIPTOR_DIMS:
        supported = ", ".join(map(str, SUPPORTED_DESCRIPTOR_DIMS))
        raise ValueError(
            f"descriptor_dim must be one of {supported}; got {descriptor_dim}"
        )
    return descriptor_dim


def renderer_descriptor_dim(descriptor_dim: int) -> int:
    """Return the physical descriptor width consumed by native CUDA kernels."""
    return max(NATIVE_MIN_DESCRIPTOR_DIM, validate_descriptor_dim(descriptor_dim))


def pad_renderer_descriptors(descriptors: torch.Tensor) -> torch.Tensor:
    """Zero-pad only the native renderer view; keep the model tensor logical."""
    if descriptors.ndim != 2:
        raise ValueError(
            f"descriptors must have shape [N, D], got {tuple(descriptors.shape)}"
        )
    logical_dim = validate_descriptor_dim(descriptors.shape[1])
    padding = renderer_descriptor_dim(logical_dim) - logical_dim
    if padding:
        descriptors = F.pad(descriptors, (0, padding), "constant", 0.0)
    return descriptors.contiguous()


def pad_renderer_conditioning_weights(weights: torch.Tensor) -> torch.Tensor:
    """Pad W_conditioning with inactive zero columns for native CUDA."""
    if weights.ndim != 2 or weights.shape[0] != 64:
        raise ValueError(
            "conditioning weights must have shape [64, D], got "
            f"{tuple(weights.shape)}"
        )
    logical_dim = validate_descriptor_dim(weights.shape[1])
    padding = renderer_descriptor_dim(logical_dim) - logical_dim
    if padding:
        weights = F.pad(weights, (0, padding), "constant", 0.0)
    return weights.contiguous()


def pack_renderer_inputs(
    descriptors: torch.Tensor,
    w1_uv: torch.Tensor,
    w1_view: torch.Tensor,
    w1_conditioning: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create FP16 native inputs while preserving compact trainable tensors."""
    if descriptors.shape[1] != w1_conditioning.shape[1]:
        raise ValueError(
            "descriptor and conditioning-weight dimensions disagree: "
            f"{descriptors.shape[1]} != {w1_conditioning.shape[1]}"
        )
    padded_descriptors = pad_renderer_descriptors(descriptors)
    padded_weights = pad_renderer_conditioning_weights(w1_conditioning)
    w1 = torch.cat((w1_uv, w1_view, padded_weights), dim=1)
    return (
        padded_descriptors.to(torch.float16).contiguous(),
        w1.to(torch.float16).contiguous(),
    )


def prepare_projected_conditioning_inputs(
    descriptors: torch.Tensor,
    w1_conditioning: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 operands quantized like the native FP16 first layer.

    The native renderer consumes FP16 descriptors and weights but accumulates
    their products into FP32.  Retaining the rounded operands in FP32 keeps the
    cached training path consistent with native inference while still allowing
    the projection and its chain-rule gradients to use regular FP32 GEMMs.
    """
    if descriptors.ndim != 2:
        raise ValueError(
            f"descriptors must have shape [N, D], got {tuple(descriptors.shape)}"
        )
    if w1_conditioning.ndim != 2 or w1_conditioning.shape[0] != 64:
        raise ValueError(
            "conditioning weights must have shape [64, D], got "
            f"{tuple(w1_conditioning.shape)}"
        )
    validate_descriptor_dim(descriptors.shape[1])
    if descriptors.shape[1] != w1_conditioning.shape[1]:
        raise ValueError(
            "descriptor and conditioning-weight dimensions disagree: "
            f"{descriptors.shape[1]} != {w1_conditioning.shape[1]}"
        )
    descriptors_quantized = descriptors.to(torch.float16).to(torch.float32)
    weights_quantized = w1_conditioning.to(torch.float16).to(torch.float32)
    return descriptors_quantized.contiguous(), weights_quantized.contiguous()


def project_renderer_conditioning(
    descriptors: torch.Tensor,
    w1_conditioning: torch.Tensor,
) -> torch.Tensor:
    """Precompute the native-FP16 descriptor contribution in FP32."""
    descriptors_quantized, weights_quantized = prepare_projected_conditioning_inputs(
        descriptors, w1_conditioning
    )
    return torch.mm(
        descriptors_quantized,
        weights_quantized.transpose(0, 1),
    ).contiguous()


def pack_projected_renderer_weights(
    w1_uv: torch.Tensor,
    w1_view: torch.Tensor,
) -> torch.Tensor:
    """Pack only the hit-position and view encodings for projected training."""
    if w1_uv.shape != (64, 8):
        raise ValueError(f"w1_uv must have shape [64, 8], got {tuple(w1_uv.shape)}")
    if w1_view.shape != (64, 24):
        raise ValueError(
            f"w1_view must have shape [64, 24], got {tuple(w1_view.shape)}"
        )
    return torch.cat((w1_uv, w1_view), dim=1).to(torch.float16).contiguous()
