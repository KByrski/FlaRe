#!/usr/bin/env python3
"""Standalone CUDA/OptiX smoke test for the integrated FLARE renderer."""

from __future__ import annotations

import math
from pathlib import Path
import sys


def stage(message: str) -> None:
    print(f"[smoke] {message}", flush=True)


def main() -> int:
    project_dir = Path(__file__).resolve().parent.parent
    source_dir = project_dir / "source"
    renderer_dir = project_dir / "source" / "renderer" / "output"
    module_path = renderer_dir / "PYOPTIXFLARERENDERER.so"
    ptx_path = renderer_dir / "shaders.cu.ptx"

    if not module_path.is_file():
        raise FileNotFoundError(f"Renderer module not found: {module_path}")
    if not ptx_path.is_file():
        raise FileNotFoundError(f"OptiX PTX not found: {ptx_path}")

    sys.path.insert(0, str(source_dir))
    sys.path.insert(0, str(renderer_dir))

    import torch

    stage(f"renderer directory: {renderer_dir}")
    stage(f"PyTorch {torch.__version__}, torch CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to PyTorch")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    stage(f"GPU: {gpu_name}; compute capability: {capability}")
    # if "RTX 5090" not in gpu_name:
    #     raise RuntimeError(f"Expected RTX 5090, got {gpu_name}")
    # if capability != (8, 9):
    #     raise RuntimeError(f"Expected compute capability (8, 9), got {capability}")

    import PYOPTIXFLARERENDERER as flare
    from utils.descriptor_utils import (
        BACKWARD_WARPS_PER_SM,
        SUPPORTED_DESCRIPTOR_DIMS,
        pack_renderer_inputs,
        pack_projected_renderer_weights,
        project_renderer_conditioning,
        renderer_descriptor_dim,
    )

    stage("native module import: OK")

    width = 8
    height = 8
    ray_count = width * height
    renderer = flare.CPyOptiXFLARERenderer(8, 11.3449, ray_count)
    renderer.SetProfilingEnabled(True)
    stage("renderer/OptiX constructor: OK")

    right = torch.tensor([1.0, 0.0, 0.0], device=device)
    down = torch.tensor([0.0, 1.0, 0.0], device=device)
    forward = torch.tensor([0.0, 0.0, 1.0], device=device)
    directions = flare.GenerateRays(
        right,
        down,
        forward,
        width,
        height,
        1.0,
        1.0,
    ).reshape(ray_count, 3)
    directions /= torch.linalg.vector_norm(directions, dim=1, keepdim=True)
    torch.cuda.synchronize()

    if directions.shape != (ray_count, 3):
        raise AssertionError(f"Unexpected ray shape: {tuple(directions.shape)}")
    if not bool(torch.isfinite(directions).all()):
        raise AssertionError("GenerateRays returned NaN or Inf")
    stage("GenerateRays CUDA kernel: OK")

    means = torch.tensor([[0.0, 0.0, 3.0]], device=device)
    log_scales = torch.full((1, 2), math.log(0.75), device=device)
    quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    rgb = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    opacity_logits = torch.tensor([[math.log(0.9 / 0.1)]], device=device)
    k_raw = torch.tensor([[math.log(math.expm1(1.0))]], device=device)

    renderer.SetGeometry(
        means,
        torch.exp(log_scales),
        quaternions,
        torch.sigmoid(opacity_logits),
        1.0 + torch.nn.functional.softplus(k_raw),
    )
    torch.cuda.synchronize()
    stage("SetGeometry/OptiX acceleration structure: OK")

    origins = torch.zeros((ray_count, 3), device=device)
    image = torch.zeros((ray_count, 3), device=device)
    rgba = torch.cat((rgb, opacity_logits), dim=1)
    background = (0.01, 0.02, 0.03)

    renderer.Forward_inference_base(
        origins,
        directions,
        image,
        *background,
        means,
        log_scales,
        quaternions,
        rgba,
        k_raw,
        1.0e-4,
    )
    torch.cuda.synchronize()

    if not bool(torch.isfinite(image).all()):
        raise AssertionError("Renderer returned NaN or Inf")
    if image[:, 0].max().item() <= max(background):
        raise AssertionError("The test Gaussian did not contribute to the image")

    stage(
        "Forward_inference_base: OK; "
        f"range=[{image.min().item():.6f}, {image.max().item():.6f}]"
    )

    geometry_image = torch.zeros_like(image)
    rendered_normal = torch.zeros_like(image)
    alpha = torch.zeros((ray_count,), device=device)
    expected_depth_numerator = torch.zeros_like(alpha)
    renderer.Forward_inference_base_with_geometry(
        origins,
        directions,
        geometry_image,
        rendered_normal,
        alpha,
        expected_depth_numerator,
        *background,
        means,
        log_scales,
        quaternions,
        rgba,
        k_raw,
        1.0e-4,
    )
    depth_and_index = torch.empty((ray_count, 2), device=device)
    renderer.GetMedianDepth_base(
        origins,
        directions,
        means,
        log_scales,
        quaternions,
        rgba,
        k_raw,
        1.0e-4,
        depth_and_index,
    )
    torch.cuda.synchronize()

    if not bool(torch.isfinite(geometry_image).all()):
        raise AssertionError("Geometry renderer returned NaN or Inf RGB")
    if not bool(torch.isfinite(rendered_normal).all()):
        raise AssertionError("Geometry renderer returned NaN or Inf normals")
    if not bool(torch.isfinite(alpha).all()):
        raise AssertionError("Geometry renderer returned NaN or Inf alpha")
    if alpha.max().item() <= 0.0:
        raise AssertionError("Geometry renderer returned an empty alpha image")
    valid_expected = alpha > 0.0
    expected_t = expected_depth_numerator[valid_expected] / alpha[valid_expected]
    if not bool(torch.isfinite(expected_t).all()) or expected_t.min().item() <= 0.0:
        raise AssertionError("Expected depth is invalid")
    median_t = depth_and_index[:, 0]
    median_indices = depth_and_index[:, 1].contiguous().view(torch.int32)
    valid_median = median_indices >= 0
    if not bool(valid_median.any()):
        raise AssertionError("Median-depth pass did not hit the test Gaussian")
    if not bool(torch.isfinite(median_t[valid_median]).all()):
        raise AssertionError("Median-depth pass returned NaN or Inf")
    stage(
        "geometry buffers: OK; "
        f"alpha_max={alpha.max().item():.6f}, "
        f"expected_t=[{expected_t.min().item():.6f}, {expected_t.max().item():.6f}], "
        f"median_hits={valid_median.sum().item()}"
    )

    source_dir = project_dir / "source"
    sys.path.insert(0, str(source_dir))
    from utils.depth_utils import ray_parameters_to_depth_and_normal

    training_image = torch.zeros_like(image)
    depth_reg_accums = torch.zeros((ray_count, 4), device=device)
    training_depth_and_index = torch.zeros((ray_count, 2), device=device)
    surface_normal = torch.zeros_like(image)
    normal_reg_accums = torch.zeros((ray_count, 4), device=device)
    renderer.Forward_training_base(
        origins,
        directions,
        training_image,
        *background,
        means,
        log_scales,
        quaternions,
        rgba,
        k_raw,
        1.0e-4,
        depth_reg_accums,
        -0.01,
        1.01,
        training_depth_and_index,
        surface_normal,
        normal_reg_accums,
    )
    training_t = depth_reg_accums[:, 3] / depth_reg_accums[:, 1].clamp_min(1.0e-8)
    _, reconstructed_normal, training_valid = ray_parameters_to_depth_and_normal(
        training_t,
        depth_reg_accums[:, 1] > 0.01,
        origins,
        directions,
        forward,
        height,
        width,
    )
    surface_normal.copy_(reconstructed_normal.reshape(ray_count, 3))
    surface_normal[training_valid.reshape(-1), 0] += 0.2
    surface_normal.copy_(torch.nn.functional.normalize(surface_normal, dim=1))

    dL_dRGB = torch.zeros_like(rgb)
    dL_dA = torch.zeros_like(opacity_logits)
    dL_dk = torch.zeros_like(k_raw)
    dL_dm = torch.zeros_like(means)
    dL_ds = torch.zeros_like(log_scales)
    dL_dq = torch.zeros_like(quaternions)
    depth_normal_prefix_sums = torch.zeros((ray_count, 4), device=device)
    renderer.Backward_base(
        origins,
        directions,
        *background,
        means,
        log_scales,
        quaternions,
        rgba,
        k_raw,
        training_image,
        torch.zeros_like(training_image),
        dL_dRGB,
        dL_dA,
        dL_dk,
        dL_dm,
        dL_ds,
        dL_dq,
        1.0e-4,
        depth_reg_accums,
        depth_normal_prefix_sums,
        0.0,
        -0.01,
        1.01,
        training_depth_and_index,
        surface_normal,
        normal_reg_accums,
        1.0 / ray_count,
    )
    torch.cuda.synchronize()
    gradients = torch.cat((dL_dA.flatten(), dL_dq.flatten()))
    if not bool(torch.isfinite(gradients).all()):
        raise AssertionError("Normal-consistency backward returned NaN or Inf")
    if gradients.abs().max().item() <= 0.0:
        raise AssertionError("Normal-consistency backward returned only zero gradients")
    stage(
        "normal-consistency forward/backward: OK; "
        f"valid_surface_pixels={training_valid.sum().item()}, "
        f"max_gradient={gradients.abs().max().item():.6g}"
    )

    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    for descriptor_dim in SUPPORTED_DESCRIPTOR_DIMS:
        explicit_opacity_test = descriptor_dim == 48
        bounded_residual_test = descriptor_dim in (48, 64)
        renderer.SetLearnedOpacityEnabled(not explicit_opacity_test)
        renderer.SetLearnedColorWeight(0.0 if explicit_opacity_test else 1.0)
        renderer.SetBoundedResidualColorEnabled(bounded_residual_test)
        native_descriptor_dim = renderer_descriptor_dim(descriptor_dim)
        input_dim = 32 + native_descriptor_dim
        logical_conditioning = torch.linspace(
            -0.1, 0.1, descriptor_dim, device=device, dtype=torch.float16
        ).reshape(1, descriptor_dim).contiguous()
        lut_features = torch.linspace(
            -0.01, 0.01, 13154, device=device, dtype=torch.float32
        ).contiguous()
        w1_uv = torch.full((64, 8), 0.01, device=device)
        w1_view = torch.full((64, 24), 0.01, device=device)
        w1_conditioning = torch.full(
            (64, descriptor_dim), 0.01, device=device
        )
        conditioning, w1 = pack_renderer_inputs(
            logical_conditioning, w1_uv, w1_view, w1_conditioning
        )
        conditioning_projection = project_renderer_conditioning(
            logical_conditioning, w1_conditioning
        )
        w1_fixed = pack_projected_renderer_weights(w1_uv, w1_view)
        b1 = torch.full((64,), 0.05, device=device, dtype=torch.float32)
        w2 = torch.full((64, 64), 0.01, device=device, dtype=torch.float16)
        b2 = torch.full((64,), 0.05, device=device, dtype=torch.float32)
        w3 = torch.full((16, 64), 0.01, device=device, dtype=torch.float16)
        b3 = torch.zeros((16,), device=device, dtype=torch.float32)

        flare_training_image = torch.zeros_like(image)
        flare_depth_accums = torch.zeros((ray_count, 4), device=device)
        flare_depth_and_index = torch.zeros((ray_count, 2), device=device)
        flare_surface_normal = torch.zeros_like(image)
        flare_normal_accums = torch.zeros((ray_count, 4), device=device)
        renderer.Forward_training(
            conditioning_projection,
            lut_features,
            w1_fixed,
            b1,
            w2,
            b2,
            w3,
            b3,
            origins,
            directions,
            flare_training_image,
            *background,
            means,
            log_scales,
            quaternions,
            rgba,
            k_raw,
            1.0e-4,
            flare_depth_accums,
            -0.01,
            1.01,
            flare_depth_and_index,
            flare_surface_normal,
            flare_normal_accums,
        )
        torch.cuda.synchronize()
        if not bool(torch.isfinite(flare_training_image).all()):
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} training forward returned NaN or Inf"
            )

        flare_inference_image = torch.zeros_like(image)
        renderer.Forward_inference(
            conditioning,
            lut_features,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            origins,
            directions,
            flare_inference_image,
            *background,
            means,
            log_scales,
            quaternions,
            rgba,
            k_raw,
            1.0e-4,
        )
        torch.cuda.synchronize()
        if not bool(torch.isfinite(flare_inference_image).all()):
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} inference returned NaN or Inf"
            )
        projected_forward_error = float(
            (flare_training_image - flare_inference_image).abs().max().item()
        )
        if projected_forward_error > 5.0e-4:
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} projected/native forward "
                f"mismatch: {projected_forward_error}"
            )

        # The fourth decoder output is the learned opacity logit.  In
        # explicit-only mode it must have no forward influence, while the
        # optional learned mode must still respond to it.
        if explicit_opacity_test:
            opacity_shifted_b3 = b3.clone()
            opacity_shifted_b3[3] = 8.0
            explicit_shifted_image = torch.zeros_like(image)
            renderer.Forward_inference(
                conditioning,
                lut_features,
                w1,
                b1,
                w2,
                b2,
                w3,
                opacity_shifted_b3,
                origins,
                directions,
                explicit_shifted_image,
                *background,
                means,
                log_scales,
                quaternions,
                rgba,
                k_raw,
                1.0e-4,
            )
            torch.cuda.synchronize()
            explicit_alpha_error = float(
                (explicit_shifted_image - flare_inference_image).abs().max().item()
            )
            if explicit_alpha_error != 0.0:
                raise AssertionError(
                    "explicit-only opacity still depends on decoder alpha; "
                    f"max image error={explicit_alpha_error}"
                )

            renderer.SetLearnedOpacityEnabled(True)
            learned_image = torch.zeros_like(image)
            learned_shifted_image = torch.zeros_like(image)
            for target, bias in (
                (learned_image, b3),
                (learned_shifted_image, opacity_shifted_b3),
            ):
                renderer.Forward_inference(
                    conditioning,
                    lut_features,
                    w1,
                    b1,
                    w2,
                    b2,
                    w3,
                    bias,
                    origins,
                    directions,
                    target,
                    *background,
                    means,
                    log_scales,
                    quaternions,
                    rgba,
                    k_raw,
                    1.0e-4,
                )
            torch.cuda.synchronize()
            learned_alpha_effect = float(
                (learned_shifted_image - learned_image).abs().max().item()
            )
            if learned_alpha_effect <= 1.0e-5:
                raise AssertionError(
                    "learned opacity did not respond to the decoder alpha bias; "
                    f"max image change={learned_alpha_effect}"
                )
            renderer.SetLearnedOpacityParameters(0.0, 0.0)
            neutral_opacity_image = torch.zeros_like(image)
            renderer.Forward_inference(
                conditioning,
                lut_features,
                w1,
                b1,
                w2,
                b2,
                w3,
                b3,
                origins,
                directions,
                neutral_opacity_image,
                *background,
                means,
                log_scales,
                quaternions,
                rgba,
                k_raw,
                1.0e-4,
            )
            torch.cuda.synchronize()
            opacity_curriculum_error = float(
                (neutral_opacity_image - flare_inference_image).abs().max().item()
            )
            if opacity_curriculum_error > 2.0e-6:
                raise AssertionError(
                    "opacity curriculum weight zero is not explicit-only; "
                    f"max image error={opacity_curriculum_error}"
                )
            renderer.SetLearnedOpacityParameters(1.0, 0.0)
            renderer.SetLearnedOpacityEnabled(False)

            color_shifted_b3 = b3.clone()
            color_shifted_b3[:3] = 8.0
            neutral_shifted_image = torch.zeros_like(image)
            renderer.Forward_inference(
                conditioning,
                lut_features,
                w1,
                b1,
                w2,
                b2,
                w3,
                color_shifted_b3,
                origins,
                directions,
                neutral_shifted_image,
                *background,
                means,
                log_scales,
                quaternions,
                rgba,
                k_raw,
                1.0e-4,
            )
            torch.cuda.synchronize()
            neutral_color_error = float(
                (neutral_shifted_image - flare_inference_image).abs().max().item()
            )
            if neutral_color_error != 0.0:
                raise AssertionError(
                    "neutral RGB multiplier still depends on decoder color; "
                    f"max image error={neutral_color_error}"
                )

            renderer.SetLearnedColorWeight(1.0)
            learned_color_image = torch.zeros_like(image)
            learned_color_shifted_image = torch.zeros_like(image)
            for target, bias in (
                (learned_color_image, b3),
                (learned_color_shifted_image, color_shifted_b3),
            ):
                renderer.Forward_inference(
                    conditioning,
                    lut_features,
                    w1,
                    b1,
                    w2,
                    b2,
                    w3,
                    bias,
                    origins,
                    directions,
                    target,
                    *background,
                    means,
                    log_scales,
                    quaternions,
                    rgba,
                    k_raw,
                    1.0e-4,
                )
            torch.cuda.synchronize()
            learned_color_effect = float(
                (learned_color_shifted_image - learned_color_image).abs().max().item()
            )
            if learned_color_effect <= 1.0e-5:
                raise AssertionError(
                    "learned RGB multiplier did not respond to decoder color bias; "
                    f"max image change={learned_color_effect}"
                )
            renderer.SetLearnedColorWeight(0.25)
            quarter_color_image = torch.zeros_like(image)
            renderer.Forward_inference(
                conditioning,
                lut_features,
                w1,
                b1,
                w2,
                b2,
                w3,
                b3,
                origins,
                directions,
                quarter_color_image,
                *background,
                means,
                log_scales,
                quaternions,
                rgba,
                k_raw,
                1.0e-4,
            )
            torch.cuda.synchronize()
            expected_quarter_image = torch.lerp(
                flare_inference_image, learned_color_image, 0.25
            )
            quarter_blend_error = float(
                (quarter_color_image - expected_quarter_image).abs().max().item()
            )
            if quarter_blend_error > 2.0e-6:
                raise AssertionError(
                    "RGB curriculum is not linear at weight 0.25; "
                    f"max image error={quarter_blend_error}"
                )
            renderer.SetLearnedColorWeight(0.0)
        flare_median = torch.zeros((ray_count, 2), device=device)
        renderer.GetMedianDepth(
            conditioning,
            lut_features,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            origins,
            directions,
            means,
            log_scales,
            quaternions,
            rgba,
            k_raw,
            1.0e-4,
            flare_median,
        )
        torch.cuda.synchronize()
        flare_median_indices = flare_median[:, 1].contiguous().view(torch.int32)
        flare_valid_median = flare_median_indices >= 0
        if not bool(flare_valid_median.any()):
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} median depth returned no hits"
            )
        if not bool(torch.isfinite(flare_median[flare_valid_median, 0]).all()):
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} median depth is invalid for hits"
            )

        dL_dRGB = torch.zeros_like(rgb)
        dL_dA = torch.zeros_like(opacity_logits)
        dL_dk = torch.zeros_like(k_raw)
        workspace_count = BACKWARD_WARPS_PER_SM * sm_count
        dL_dw3 = torch.zeros((workspace_count, 8 * 64), device=device)
        dL_db3 = torch.zeros((workspace_count, 8 * 8), device=device)
        dL_dw2 = torch.zeros((workspace_count, 64 * 64), device=device)
        dL_db2 = torch.zeros((workspace_count, 64 * 8), device=device)
        dL_dw1 = torch.zeros((workspace_count, 64 * 32), device=device)
        dL_db1 = torch.zeros((workspace_count, 64 * 8), device=device)
        dL_d_conditioning_projection = torch.zeros_like(conditioning_projection)
        dL_d_features = torch.zeros_like(lut_features)
        dL_dm = torch.zeros_like(means)
        dL_ds = torch.zeros_like(log_scales)
        dL_dq = torch.zeros_like(quaternions)
        depth_normal_prefix_sums = torch.zeros((ray_count, 4), device=device)
        renderer.Backward(
            conditioning_projection,
            lut_features,
            w1_fixed,
            b1,
            w2,
            b2,
            w3,
            b3,
            origins,
            directions,
            *background,
            means,
            log_scales,
            quaternions,
            rgba,
            k_raw,
            flare_training_image,
            torch.ones_like(flare_training_image) / ray_count,
            dL_dRGB,
            dL_dA,
            dL_dk,
            dL_dw3,
            dL_db3,
            dL_dw2,
            dL_db2,
            dL_dw1,
            dL_db1,
            dL_d_conditioning_projection,
            dL_d_features,
            dL_dm,
            dL_ds,
            dL_dq,
            1.0e-4,
            flare_depth_accums,
            depth_normal_prefix_sums,
            0.0,
            -0.01,
            1.01,
            flare_depth_and_index,
            flare_surface_normal,
            flare_normal_accums,
            0.0,
        )
        torch.cuda.synchronize()
        if not explicit_opacity_test and descriptor_dim == 64:
            identity_dL_dw3 = torch.zeros_like(dL_dw3)
            identity_dL_db3 = torch.zeros_like(dL_db3)
            identity_dL_dw2 = torch.zeros_like(dL_dw2)
            identity_dL_db2 = torch.zeros_like(dL_db2)
            identity_dL_dw1 = torch.zeros_like(dL_dw1)
            identity_dL_db1 = torch.zeros_like(dL_db1)
            identity_projection_gradient = torch.zeros_like(
                dL_d_conditioning_projection
            )
            identity_features_gradient = torch.zeros_like(dL_d_features)
            renderer.SetLearnedOpacityParameters(1.0, 1.0e-3)
            renderer.Backward(
                conditioning_projection, lut_features,
                w1_fixed, b1, w2, b2, w3, b3,
                origins, directions, *background,
                means, log_scales, quaternions, rgba, k_raw,
                flare_training_image, torch.zeros_like(flare_training_image),
                torch.zeros_like(dL_dRGB), torch.zeros_like(dL_dA),
                torch.zeros_like(dL_dk),
                identity_dL_dw3, identity_dL_db3,
                identity_dL_dw2, identity_dL_db2,
                identity_dL_dw1, identity_dL_db1,
                identity_projection_gradient, identity_features_gradient,
                torch.zeros_like(dL_dm), torch.zeros_like(dL_ds),
                torch.zeros_like(dL_dq), 1.0e-4,
                flare_depth_accums, torch.zeros_like(depth_normal_prefix_sums),
                0.0, -0.01, 1.01, flare_depth_and_index,
                flare_surface_normal, flare_normal_accums, 0.0,
            )
            torch.cuda.synchronize()
            reduced_identity_db3 = identity_dL_db3.sum(0).reshape((2, 32)).transpose(0, 1)
            reduced_identity_db3 = reduced_identity_db3.reshape((8, 8)).sum(1)
            identity_opacity_gradient = float(reduced_identity_db3[3].item())
            if not identity_opacity_gradient < 0.0:
                raise AssertionError(
                    "learned-opacity identity prior must push opacity toward one; "
                    f"bias gradient={identity_opacity_gradient}"
                )
            renderer.SetLearnedOpacityParameters(1.0, 0.0)
            stage(
                "learned opacity identity gradient: OK; "
                f"bias_gradient={identity_opacity_gradient:.6g}"
            )
        if explicit_opacity_test:
            reduced_db3 = dL_db3.sum(0).reshape((2, 32)).transpose(0, 1)
            reduced_db3 = reduced_db3.reshape((8, 8)).sum(1)
            decoder_opacity_gradient = float(abs(reduced_db3[3].item()))
            if decoder_opacity_gradient != 0.0:
                raise AssertionError(
                    "explicit-only decoder opacity gradient is not zero: "
                    f"{decoder_opacity_gradient}"
                )
            if dL_dw1.abs().max().item() != 0.0 or dL_db3.abs().max().item() != 0.0:
                raise AssertionError(
                    "neutral explicit radiance returned non-zero network gradients"
                )
            explicit_parameter_gradients = torch.cat(
                (dL_dRGB.flatten(), dL_dA.flatten(), dL_dm.flatten())
            )
            if explicit_parameter_gradients.abs().max().item() <= 0.0:
                raise AssertionError(
                    "neutral explicit radiance returned zero explicit/geometry gradients"
                )
            stage(
                "explicit radiance invariance/backward: OK; "
                f"explicit_error={explicit_alpha_error:.3g}, "
                f"learned_effect={learned_alpha_effect:.6g}, "
                f"opacity_curriculum_error={opacity_curriculum_error:.3g}, "
                f"neutral_color_error={neutral_color_error:.3g}, "
                f"learned_color_effect={learned_color_effect:.6g}, "
                f"quarter_blend_error={quarter_blend_error:.3g}, "
                f"network_gradient={dL_dw1.abs().max().item():.3g}"
            )
        dL_d_conditioning = torch.mm(
            dL_d_conditioning_projection, w1_conditioning
        )

        checked_tensors = {
            "inference image": flare_inference_image,
            "median depth": flare_median[flare_valid_median, 0],
            "first-layer gradient": dL_dw1,
            "descriptor gradient": dL_d_conditioning,
        }
        invalid_tensors = [
            name
            for name, tensor in checked_tensors.items()
            if not bool(torch.isfinite(tensor).all())
        ]
        if invalid_tensors:
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} returned NaN or Inf in: "
                + ", ".join(invalid_tensors)
            )
        if not explicit_opacity_test and dL_dw1.abs().max().item() <= 0.0:
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} returned zero first-layer gradients"
            )
        if not explicit_opacity_test and dL_d_conditioning.abs().max().item() <= 0.0:
            raise AssertionError(
                f"FlaRe descriptor_dim={descriptor_dim} returned zero descriptor gradients"
            )
        stage(
            f"descriptor_dim={descriptor_dim}: training/inference/depth/backward OK; "
            f"training_input_dim=32, inference_input_dim={input_dim}, "
            f"native_descriptor_dim={native_descriptor_dim}, "
            f"color_mode={'bounded_residual' if bounded_residual_test else 'relu'}, "
            f"projected_forward_error={projected_forward_error:.3g}, "
            f"max_descriptor_gradient="
            f"{dL_d_conditioning[:, :descriptor_dim].abs().max().item():.6g}"
        )

    renderer.SetLearnedOpacityEnabled(True)
    renderer.SetLearnedColorWeight(1.0)
    renderer.SetBoundedResidualColorEnabled(False)

    profiling_stats = renderer.GetProfilingStats()
    for direction in ("forward", "backward"):
        profile = profiling_stats[direction]
        active_rays = profile["active_rays"]
        if profile["passes"] <= 0 or profile["kernel_ms"] <= 0.0:
            raise AssertionError(f"Invalid {direction} profiling counters: {profile}")
        if len(active_rays) != profile["passes"] + 1 or active_rays[-1] != 0:
            raise AssertionError(f"Invalid {direction} active-ray history: {active_rays}")
        if any(next_count > count for count, next_count in zip(active_rays, active_rays[1:])):
            raise AssertionError(f"Non-monotonic {direction} active-ray history: {active_rays}")
    stage(
        "native profiling: OK; "
        f"forward_passes={profiling_stats['forward']['passes']}, "
        f"backward_passes={profiling_stats['backward']['passes']}"
    )

    invalid_conditioning = torch.zeros((1, 24), device=device, dtype=torch.float16)
    invalid_w1 = torch.zeros((64, 56), device=device, dtype=torch.float16)
    try:
        renderer.Forward_inference(
            invalid_conditioning,
            lut_features,
            invalid_w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            origins,
            directions,
            torch.zeros_like(image),
            *background,
            means,
            log_scales,
            quaternions,
            rgba,
            k_raw,
            1.0e-4,
        )
    except RuntimeError as error:
        if "descriptor_dim must be one of" not in str(error):
            raise
    else:
        raise AssertionError("The native renderer accepted descriptor_dim=24")
    stage("unsupported descriptor dimension validation: OK")

    stage("PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"[smoke] FAIL: {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
