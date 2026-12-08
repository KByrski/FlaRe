#!/usr/bin/env python3
"""Numerical and metamorphic gradient tests for the native FlaRe renderer."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from utils.descriptor_utils import (
    BACKWARD_WARPS_PER_SM,
    SUPPORTED_DESCRIPTOR_DIMS,
    pack_projected_renderer_weights,
    prepare_projected_conditioning_inputs,
    project_renderer_conditioning,
)


def projected_inputs(
    network: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    projection = project_renderer_conditioning(
        network["conditioning"], network["w1"][:, 32:]
    )
    w1 = pack_projected_renderer_weights(
        network["w1"][:, :8], network["w1"][:, 8:32]
    )
    return projection, w1


def stage(message: str) -> None:
    print(f"[gradient-smoke] {message}", flush=True)


def reduce_first_layer_gradient(
    workspace: torch.Tensor, input_dim: int
) -> torch.Tensor:
    """Decode the renderer's warp-fragment workspace into [64, input_dim]."""
    gradient = workspace.sum(0)
    gradient = gradient.reshape((input_dim, 2, 32))
    gradient = gradient.transpose(1, 2)
    gradient = gradient.reshape((8, input_dim // 8, 8, -1))
    gradient = gradient.transpose(1, 2)
    gradient = gradient.flatten(0, 1)
    return gradient.flatten(1, 2)


def deterministic_tensor(
    shape: tuple[int, ...], scale: float, phase: float, device: torch.device
) -> torch.Tensor:
    count = math.prod(shape)
    values = torch.arange(count, dtype=torch.float32, device=device)
    return (torch.sin(values * 0.017 + phase) * scale).reshape(shape)


def make_network(
    descriptor_dim: int, device: torch.device
) -> dict[str, torch.Tensor]:
    input_dim = 32 + descriptor_dim
    return {
        "conditioning": torch.linspace(
            -0.25, 0.25, descriptor_dim, device=device, dtype=torch.float16
        ).reshape(1, descriptor_dim).contiguous(),
        "features": torch.linspace(
            -0.02, 0.02, 13_154, device=device, dtype=torch.float32
        ).contiguous(),
        "w1": deterministic_tensor((64, input_dim), 0.06, 0.1, device)
        .to(torch.float16)
        .contiguous(),
        "b1": torch.full((64,), 0.15, dtype=torch.float32, device=device),
        "w2": deterministic_tensor((64, 64), 0.035, 0.7, device)
        .to(torch.float16)
        .contiguous(),
        "b2": torch.full((64,), 0.12, dtype=torch.float32, device=device),
        "w3": deterministic_tensor((16, 64), 0.04, 1.3, device)
        .to(torch.float16)
        .contiguous(),
        "b3": torch.tensor(
            [0.30, 0.25, 0.20, 0.15] + [0.0] * 12,
            dtype=torch.float32,
            device=device,
        ),
    }


def forward_training(
    renderer: object,
    network: dict[str, torch.Tensor],
    origins: torch.Tensor,
    directions: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    background: tuple[float, float, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ray_count = origins.shape[0]
    image = torch.zeros((ray_count, 3), dtype=torch.float32, device=origins.device)
    auxiliary = {
        "depth": torch.zeros((ray_count, 4), device=origins.device),
        "depth_and_index": torch.zeros((ray_count, 2), device=origins.device),
        "normal": torch.zeros((ray_count, 3), device=origins.device),
        "normal_accums": torch.zeros((ray_count, 4), device=origins.device),
    }
    conditioning_projection, fixed_w1 = projected_inputs(network)
    renderer.Forward_training(
        conditioning_projection,
        network["features"],
        fixed_w1,
        network["b1"],
        network["w2"],
        network["b2"],
        network["w3"],
        network["b3"],
        origins,
        directions,
        image,
        *background,
        geometry["means"],
        geometry["log_scales"],
        geometry["quaternions"],
        geometry["rgba"],
        geometry["k_raw"],
        1.0e-4,
        auxiliary["depth"],
        -0.01,
        1.01,
        auxiliary["depth_and_index"],
        auxiliary["normal"],
        auxiliary["normal_accums"],
    )
    torch.cuda.synchronize()
    return image, auxiliary


def backward(
    renderer: object,
    network: dict[str, torch.Tensor],
    origins: torch.Tensor,
    directions: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    background: tuple[float, float, float],
    image: torch.Tensor,
    auxiliary: dict[str, torch.Tensor],
    upstream: torch.Tensor,
    sm_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    descriptor_dim = network["conditioning"].shape[1]
    input_dim = 32
    ray_count = origins.shape[0]
    d_w1_workspace = torch.zeros(
        (BACKWARD_WARPS_PER_SM * sm_count, 64 * input_dim),
        device=origins.device,
    )
    d_projection = torch.zeros((1, 64), dtype=torch.float32, device=origins.device)
    zeros_rgb = torch.zeros_like(geometry["rgb"])
    zeros_scalar = torch.zeros_like(geometry["opacity_logits"])
    zeros_means = torch.zeros_like(geometry["means"])
    zeros_scales = torch.zeros_like(geometry["log_scales"])
    zeros_quaternions = torch.zeros_like(geometry["quaternions"])
    depth_prefix = torch.zeros((ray_count, 4), device=origins.device)

    conditioning_projection, fixed_w1 = projected_inputs(network)
    # One camera is enough to verify the CUDA projection itself. The expected
    # result can then be reconstructed from the accumulated world-space mean
    # gradient without ambiguity from camera cancellation.
    screen_R = torch.tensor(
        [2.0 * math.tan(0.5) / 8.0, 0.0, 0.0],
        dtype=torch.float32,
        device=origins.device,
    ).expand(ray_count, -1).contiguous()
    screen_D = torch.tensor(
        [0.0, 2.0 * math.tan(0.5) / 8.0, 0.0],
        dtype=torch.float32,
        device=origins.device,
    ).expand(ray_count, -1).contiguous()
    camera_F = torch.tensor(
        [0.0, 0.0, 1.0], dtype=torch.float32, device=origins.device
    ).expand(ray_count, -1).contiguous()
    camera_indices = torch.zeros(
        (ray_count,), dtype=torch.int32, device=origins.device
    )
    projected_gradient = torch.zeros(
        (1, geometry["means"].shape[0], 2),
        dtype=torch.float32,
        device=origins.device,
    )
    renderer.SetProjectedGradientBuffers(
        screen_R,
        screen_D,
        camera_F,
        camera_indices,
        projected_gradient,
        1.0,
    )
    renderer.Backward(
        conditioning_projection,
        network["features"],
        fixed_w1,
        network["b1"],
        network["w2"],
        network["b2"],
        network["w3"],
        network["b3"],
        origins,
        directions,
        *background,
        geometry["means"],
        geometry["log_scales"],
        geometry["quaternions"],
        geometry["rgba"],
        geometry["k_raw"],
        image,
        upstream,
        zeros_rgb,
        zeros_scalar.clone(),
        zeros_scalar.clone(),
        torch.zeros((BACKWARD_WARPS_PER_SM * sm_count, 8 * 64), device=origins.device),
        torch.zeros((BACKWARD_WARPS_PER_SM * sm_count, 8 * 8), device=origins.device),
        torch.zeros((BACKWARD_WARPS_PER_SM * sm_count, 64 * 64), device=origins.device),
        torch.zeros((BACKWARD_WARPS_PER_SM * sm_count, 64 * 8), device=origins.device),
        d_w1_workspace,
        torch.zeros((BACKWARD_WARPS_PER_SM * sm_count, 64 * 8), device=origins.device),
        d_projection,
        torch.zeros_like(network["features"]),
        zeros_means,
        zeros_scales,
        zeros_quaternions,
        1.0e-4,
        auxiliary["depth"],
        depth_prefix,
        0.0,
        -0.01,
        1.01,
        auxiliary["depth_and_index"],
        auxiliary["normal"],
        auxiliary["normal_accums"],
        0.0,
    )
    torch.cuda.synchronize()
    fixed_w1_gradient = reduce_first_layer_gradient(d_w1_workspace, input_dim)
    conditioning_float, conditioning_weights_float = (
        prepare_projected_conditioning_inputs(
            network["conditioning"], network["w1"][:, 32:]
        )
    )
    conditioning_w_gradient = torch.mm(d_projection.transpose(0, 1), conditioning_float)
    conditioning_gradient = torch.mm(d_projection, conditioning_weights_float)
    logical_w1_gradient = torch.cat((fixed_w1_gradient, conditioning_w_gradient), dim=1)
    return (
        logical_w1_gradient,
        conditioning_gradient,
        zeros_means,
        projected_gradient,
    )


def scalar_loss(
    renderer: object,
    network: dict[str, torch.Tensor],
    origins: torch.Tensor,
    directions: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    background: tuple[float, float, float],
    upstream: torch.Tensor,
) -> float:
    image, _ = forward_training(
        renderer, network, origins, directions, geometry, background
    )
    return float((image * upstream).sum().item())


def numerical_gradient(
    renderer: object,
    network: dict[str, torch.Tensor],
    tensor_name: str,
    index: tuple[int, ...],
    epsilon: float,
    origins: torch.Tensor,
    directions: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    background: tuple[float, float, float],
    upstream: torch.Tensor,
) -> float:
    tensor = network[tensor_name]
    original = float(tensor[index].item())
    tensor[index] = original + epsilon
    plus = scalar_loss(
        renderer, network, origins, directions, geometry, background, upstream
    )
    tensor[index] = original - epsilon
    minus = scalar_loss(
        renderer, network, origins, directions, geometry, background, upstream
    )
    tensor[index] = original
    return (plus - minus) / (2.0 * epsilon)


def assert_gradient_close(
    description: str, analytic: float, numerical: float
) -> tuple[float, float]:
    if not math.isfinite(analytic) or not math.isfinite(numerical):
        raise AssertionError(
            f"{description}: non-finite gradient; "
            f"analytic={analytic}, numerical={numerical}"
        )
    absolute_error = abs(analytic - numerical)
    relative_error = absolute_error / max(abs(analytic), abs(numerical), 1.0e-6)
    # Backward intentionally uses BF16 Tensor Core products while forward uses
    # FP16. Central differences also perturb FP16 parameters, so agreement is
    # expected within a few percent rather than machine precision.
    if absolute_error > 5.0e-5 and relative_error > 0.35:
        raise AssertionError(
            f"{description}: analytic={analytic:.8g}, numerical={numerical:.8g}, "
            f"abs_error={absolute_error:.3g}, rel_error={relative_error:.3%}"
        )
    return absolute_error, relative_error


def main() -> int:
    project_dir = Path(__file__).resolve().parents[1]
    renderer_dir = project_dir / "source" / "renderer" / "output"
    sys.path.insert(0, str(renderer_dir))
    import PYOPTIXFLARERENDERER as flare

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count

    width = height = 8
    ray_count = width * height
    renderer = flare.CPyOptiXFLARERenderer(8, 11.3449, ray_count)
    right = torch.tensor([1.0, 0.0, 0.0], device=device)
    down = torch.tensor([0.0, 1.0, 0.0], device=device)
    forward = torch.tensor([0.0, 0.0, 1.0], device=device)
    directions = flare.GenerateRays(
        right, down, forward, width, height, 1.0, 1.0
    ).reshape(ray_count, 3)
    directions = torch.nn.functional.normalize(directions, dim=1)
    origins = torch.zeros((ray_count, 3), device=device)

    rgb = torch.tensor([[0.8, 0.7, 0.6]], device=device)
    opacity_logits = torch.tensor([[math.log(0.9 / 0.1)]], device=device)
    geometry = {
        "means": torch.tensor([[0.0, 0.0, 3.0]], device=device),
        "log_scales": torch.full((1, 2), math.log(0.8), device=device),
        "quaternions": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device),
        "rgb": rgb,
        "opacity_logits": opacity_logits,
        "rgba": torch.cat((rgb, opacity_logits), dim=1),
        "k_raw": torch.tensor([[math.log(math.expm1(1.0))]], device=device),
    }
    renderer.SetGeometry(
        geometry["means"],
        torch.exp(geometry["log_scales"]),
        geometry["quaternions"],
        torch.sigmoid(geometry["opacity_logits"]),
        1.0 + torch.nn.functional.softplus(geometry["k_raw"]),
    )
    background = (0.01, 0.02, 0.03)
    upstream = torch.linspace(
        -0.75, 0.95, ray_count * 3, device=device, dtype=torch.float32
    ).reshape(ray_count, 3)

    # The very small D=2/4 models have correspondingly small descriptor
    # contributions. A larger exactly representable FP16 step keeps their
    # central differences above forward quantization noise.
    epsilon = 0.0625
    for descriptor_dim in SUPPORTED_DESCRIPTOR_DIMS:
        network = make_network(descriptor_dim, device)
        image, auxiliary = forward_training(
            renderer, network, origins, directions, geometry, background
        )
        if not bool(torch.isfinite(image).all()):
            raise AssertionError(
                f"D={descriptor_dim} projected training forward returned NaN or Inf"
            )
        analytic_w1, analytic_z, analytic_means, projected_gradient = backward(
            renderer,
            network,
            origins,
            directions,
            geometry,
            background,
            image,
            auxiliary,
            upstream,
            sm_count,
        )
        center_depth = float(
            torch.dot(
                geometry["means"][0] - origins[0],
                torch.tensor([0.0, 0.0, 1.0], device=device),
            ).item()
        )
        pixel_world_step = 2.0 * math.tan(0.5) / width
        expected_projected = torch.stack(
            (
                analytic_means[:, 0] * center_depth * pixel_world_step,
                analytic_means[:, 1] * center_depth * pixel_world_step,
            ),
            dim=1,
        )
        projected_error = float(
            (projected_gradient[0] - expected_projected).abs().max().item()
        )
        if projected_error > 5.0e-5:
            raise AssertionError(
                f"D={descriptor_dim} projected center-gradient mismatch: "
                f"{projected_error}"
            )

        w_descriptor = analytic_w1[:, 32:]
        w_indices = torch.topk(w_descriptor.abs().flatten(), k=3).indices
        z_indices = torch.topk(
            analytic_z.abs().flatten(), k=min(3, descriptor_dim)
        ).indices
        errors = []
        for flat_index in w_indices.tolist():
            row = flat_index // descriptor_dim
            column = flat_index % descriptor_dim
            numerical = numerical_gradient(
                renderer,
                network,
                "w1",
                (row, 32 + column),
                epsilon,
                origins,
                directions,
                geometry,
                background,
                upstream,
            )
            errors.append(
                assert_gradient_close(
                    f"D={descriptor_dim} dL/dW_conditioning[{row},{column}]",
                    float(w_descriptor[row, column].item()),
                    numerical,
                )
            )
        for column in z_indices.tolist():
            numerical = numerical_gradient(
                renderer,
                network,
                "conditioning",
                (0, column),
                epsilon,
                origins,
                directions,
                geometry,
                background,
                upstream,
            )
            errors.append(
                assert_gradient_close(
                    f"D={descriptor_dim} dL/dz[{column}]",
                    float(analytic_z[0, column].item()),
                    numerical,
                )
            )
        max_abs = max(error[0] for error in errors)
        max_rel = max(error[1] for error in errors)
        stage(
            f"D={descriptor_dim} finite differences: PASS; "
            f"max_abs_error={max_abs:.3g}, max_rel_error={max_rel:.2%}; "
            f"projected_center_error={projected_error:.3g}"
        )

    small = make_network(16, device)
    large = make_network(32, device)
    # Preserve fixed encodings and the first 16 descriptor coordinates; make
    # the additional descriptor subspace exactly inactive.
    large["conditioning"].zero_()
    large["conditioning"][:, :16] = small["conditioning"]
    large["w1"].zero_()
    large["w1"][:, :32] = small["w1"][:, :32]
    large["w1"][:, 32:48] = small["w1"][:, 32:48]
    for name in ("features", "b1", "w2", "b2", "w3", "b3"):
        large[name].copy_(small[name])

    small_image, small_aux = forward_training(
        renderer, small, origins, directions, geometry, background
    )
    large_image, large_aux = forward_training(
        renderer, large, origins, directions, geometry, background
    )
    forward_error = float((small_image - large_image).abs().max().item())
    if not math.isfinite(forward_error):
        raise AssertionError("D=16 -> D=32 embedded forward produced NaN or Inf")
    if forward_error > 1.0e-6:
        raise AssertionError(
            f"D=16 -> D=32 embedded forward mismatch: {forward_error}"
        )

    small_w1, small_z, _, _ = backward(
        renderer,
        small,
        origins,
        directions,
        geometry,
        background,
        small_image,
        small_aux,
        upstream,
        sm_count,
    )
    large_w1, large_z, _, _ = backward(
        renderer,
        large,
        origins,
        directions,
        geometry,
        background,
        large_image,
        large_aux,
        upstream,
        sm_count,
    )
    shared_w_error = max(
        float((small_w1[:, :32] - large_w1[:, :32]).abs().max().item()),
        float((small_w1[:, 32:48] - large_w1[:, 32:48]).abs().max().item()),
    )
    shared_z_error = float((small_z - large_z[:, :16]).abs().max().item())
    inactive_z_error = float(large_z[:, 16:].abs().max().item())
    inactive_w_error = float(large_w1[:, 48:].abs().max().item())
    if max(shared_w_error, shared_z_error) > 2.5e-5:
        raise AssertionError(
            "D=16 -> D=32 shared-gradient mismatch: "
            f"W={shared_w_error}, z={shared_z_error}"
        )
    if max(inactive_z_error, inactive_w_error) > 2.5e-5:
        raise AssertionError(
            "D=16 -> D=32 zero tail produced gradients: "
            f"W={inactive_w_error}, z={inactive_z_error}"
        )
    stage(
        "D=16 -> D=32 zero-tail metamorphic forward/backward: PASS; "
        f"forward_error={forward_error:.3g}, "
        f"shared_W_error={shared_w_error:.3g}, shared_z_error={shared_z_error:.3g}"
    )
    stage("PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"[gradient-smoke] FAIL: {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
