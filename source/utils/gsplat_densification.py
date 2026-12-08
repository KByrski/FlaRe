"""Auxiliary gsplat renderer used only to score densification candidates.

Inputs are detached from the FlaRe optimization graph. Back-propagation
through gsplat therefore gathers screen-space statistics without updating any
trainable FlaRe parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
import time

import torch
import torch.nn.functional as functional

from utils.loss_utils import ssim


_LUT_RESOLUTIONS = (16, 25, 40, 64)
_LUT_FEATURE_COUNT = 2 * sum(resolution * resolution for resolution in _LUT_RESOLUTIONS)


def _quantized(tensor: torch.Tensor) -> torch.Tensor:
    """Match the FP16 operands consumed by the native tensor-core MLP."""
    return tensor.detach().to(torch.float16).to(torch.float32)


def _center_lut_encoding(features: torch.Tensor) -> torch.Tensor:
    """Evaluate FlaRe's four 2D LUT levels at local coordinates (0, 0)."""
    if features.numel() != _LUT_FEATURE_COUNT:
        raise ValueError(
            f"FlaRe LUT must contain {_LUT_FEATURE_COUNT} values, "
            f"got {features.numel()}"
        )
    feature_pairs = features.detach().reshape(-1, 2)
    encoded = []
    offset = 0
    for resolution in _LUT_RESOLUTIONS:
        coordinate = 0.5 * (resolution - 1)
        lower = int(coordinate)
        upper = min(lower + 1, resolution - 1)
        fraction = coordinate - lower
        row0 = offset + lower * resolution
        row1 = offset + upper * resolution
        f00 = feature_pairs[row0 + lower]
        f10 = feature_pairs[row0 + upper]
        f01 = feature_pairs[row1 + lower]
        f11 = feature_pairs[row1 + upper]
        f0 = torch.lerp(f00, f10, fraction)
        f1 = torch.lerp(f01, f11, fraction)
        encoded.append(torch.lerp(f0, f1, fraction))
        offset += resolution * resolution
    return _quantized(torch.cat(encoded, dim=0))


def _view_direction_encoding(direction: torch.Tensor) -> torch.Tensor:
    """FlaRe's sin/cos encoding with frequencies pi * {1, 2, 4, 8}."""
    frequencies = torch.tensor(
        (1.0, 2.0, 4.0, 8.0), dtype=direction.dtype, device=direction.device
    )
    angles = torch.pi * direction.unsqueeze(-1) * frequencies
    encoded = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1)
    return _quantized(encoded.reshape(direction.shape[0], 24))


@torch.no_grad()
def evaluate_center_radiance_proxy(
    *,
    means: torch.Tensor,
    camera_origin: torch.Tensor,
    base_colors: torch.Tensor,
    base_opacity_logits: torch.Tensor,
    descriptors: torch.Tensor,
    features: torch.Tensor,
    w1_uv: torch.Tensor,
    w1_view: torch.Tensor,
    w1_conditioning: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    learned_color_weight: float,
    learned_opacity: bool,
    bounded_residual_color: bool,
    learned_opacity_weight: float = 1.0,
    chunk_size: int = 131072,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bake a view-dependent FlaRe colour/opacity into gsplat primitives.

    The local coordinate is fixed at the nexel centre. This cannot reproduce
    intra-primitive LUT variation, but it includes the descriptor, current
    viewing direction and the same shared MLP/activations as the native path.
    All returned values are detached: the auxiliary renderer remains a pure
    densification diagnostic and never optimizes radiance parameters.
    """
    count = means.shape[0]
    if base_colors.shape != (count, 3):
        raise ValueError("base_colors must have shape [N, 3]")
    if base_opacity_logits.shape != (count, 1):
        raise ValueError("base_opacity_logits must have shape [N, 1]")
    if descriptors.shape[0] != count:
        raise ValueError("descriptor count must match the Gaussian count")
    if chunk_size <= 0:
        raise ValueError("neural proxy chunk_size must be positive")

    lut = _center_lut_encoding(features)
    w1_uv_q = _quantized(w1_uv)
    w1_view_q = _quantized(w1_view)
    w1_conditioning_q = _quantized(w1_conditioning)
    w2_q = _quantized(w2)
    w3_q = _quantized(w3)
    lut_projection = torch.mv(w1_uv_q, lut)
    baked_colors = []
    baked_opacities = []
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        direction = functional.normalize(
            means[start:end].detach() - camera_origin.reshape(1, 3), dim=1
        )
        view_encoding = _view_direction_encoding(direction)
        descriptor_q = _quantized(descriptors[start:end])
        hidden = (
            torch.mm(view_encoding, w1_view_q.transpose(0, 1))
            + torch.mm(descriptor_q, w1_conditioning_q.transpose(0, 1))
            + lut_projection.reshape(1, 64)
            + b1.detach().reshape(1, 64)
        )
        hidden = _quantized(functional.hardswish(hidden))
        hidden = functional.linear(hidden, w2_q, b2.detach())
        hidden = _quantized(functional.hardswish(hidden))
        output = functional.linear(hidden, w3_q, b3.detach())[:, :4]

        if bounded_residual_color:
            multiplier = torch.exp(torch.log(torch.tensor(2.0, device=output.device)) * torch.tanh(output[:, :3]))
        else:
            multiplier = functional.relu(output[:, :3])
        multiplier = 1.0 + float(learned_color_weight) * (multiplier - 1.0)
        baked_colors.append(base_colors[start:end].detach() * multiplier)

        opacity = torch.sigmoid(base_opacity_logits[start:end].detach())
        if learned_opacity:
            opacity_multiplier = torch.sigmoid(output[:, 3:4])
            opacity_multiplier = 1.0 + float(learned_opacity_weight) * (
                opacity_multiplier - 1.0
            )
            opacity = opacity * opacity_multiplier
        baked_opacities.append(opacity)

    return (
        torch.cat(baked_colors, dim=0).contiguous(),
        torch.cat(baked_opacities, dim=0).reshape(-1).contiguous(),
    )


def generalized_gaussian_scale_factor(kappa: torch.Tensor) -> torch.Tensor:
    """Per-axis standard deviation of FlaRe's isotropic 2D radial profile."""
    kappa = kappa.detach().clamp_min(1.0e-4)
    log_variance = (
        -torch.log(torch.tensor(2.0, dtype=kappa.dtype, device=kappa.device))
        + torch.log(2.0 * kappa) / kappa
        + torch.lgamma(2.0 / kappa)
        - torch.lgamma(1.0 / kappa)
    )
    return torch.exp(0.5 * log_variance)


@dataclass(frozen=True)
class GsplatCollectionDiagnostics:
    camera_index: int
    loss: float
    visible_gaussians: int


def camera_matrices_from_axes(
    origins: torch.Tensor,
    right: torch.Tensor,
    down: torch.Tensor,
    forward: torch.Tensor,
    fov_x: torch.Tensor,
    fov_y: torch.Tensor,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build OpenCV-style world-to-camera matrices and pinhole intrinsics."""
    camera_count = origins.shape[0]
    expected_shape = (camera_count, 3)
    if any(
        tensor.shape != expected_shape
        for tensor in (origins, right, down, forward)
    ):
        raise ValueError("camera origins and axes must have shape [C, 3]")
    if fov_x.numel() != camera_count or fov_y.numel() != camera_count:
        raise ValueError("fov tensors must contain one value per camera")

    viewmats = torch.eye(
        4, dtype=origins.dtype, device=origins.device
    ).unsqueeze(0).repeat(camera_count, 1, 1)
    viewmats[:, 0, :3] = right
    viewmats[:, 1, :3] = down
    viewmats[:, 2, :3] = forward
    viewmats[:, 0, 3] = -(right * origins).sum(dim=1)
    viewmats[:, 1, 3] = -(down * origins).sum(dim=1)
    viewmats[:, 2, 3] = -(forward * origins).sum(dim=1)

    focal_x = float(width) / (2.0 * torch.tan(0.5 * fov_x.reshape(-1)))
    focal_y = float(height) / (2.0 * torch.tan(0.5 * fov_y.reshape(-1)))
    intrinsics = torch.zeros(
        (camera_count, 3, 3), dtype=origins.dtype, device=origins.device
    )
    intrinsics[:, 0, 0] = focal_x
    intrinsics[:, 1, 1] = focal_y
    intrinsics[:, 0, 2] = float(width) * 0.5
    intrinsics[:, 1, 2] = float(height) * 0.5
    intrinsics[:, 2, 2] = 1.0
    return viewmats.contiguous(), intrinsics.contiguous()


class GsplatDensificationTracker:
    """Accumulate the screen-space center gradient used by vanilla 3DGS."""

    def __init__(
        self,
        *,
        camera_origins: torch.Tensor,
        camera_right: torch.Tensor,
        camera_down: torch.Tensor,
        camera_forward: torch.Tensor,
        fov_x: torch.Tensor,
        fov_y: torch.Tensor,
        foreground: torch.Tensor,
        alpha: torch.Tensor,
        background: torch.Tensor,
        width: int,
        height: int,
        near: float,
        far: float,
        gaussian_count: int,
        dssim_weight: float = 0.2,
        normal_scale_ratio: float = 0.01,
        absolute_gradient: bool = False,
        neural_radiance_proxy: bool = False,
    ):
        if not 0.0 <= dssim_weight <= 1.0:
            raise ValueError("gsplat DSSIM weight must be in [0, 1]")
        if normal_scale_ratio <= 0.0:
            raise ValueError("gsplat normal scale ratio must be positive")
        if foreground.shape != (camera_origins.shape[0] * height * width, 3):
            raise ValueError("foreground must contain flattened camera images")
        if alpha.shape != (camera_origins.shape[0] * height * width, 1):
            raise ValueError("alpha must contain flattened camera masks")

        self.viewmats, self.intrinsics = camera_matrices_from_axes(
            camera_origins, camera_right, camera_down, camera_forward,
            fov_x, fov_y, width, height,
        )
        self.camera_origins = camera_origins
        self.camera_count = int(camera_origins.shape[0])
        self.foreground = foreground.reshape(
            self.camera_count, height, width, 3
        )
        self.alpha = alpha.reshape(self.camera_count, height, width, 1)
        self.background = background.reshape(1, 1, 1, 3)
        self.width = int(width)
        self.height = int(height)
        self.near = float(near)
        self.far = float(far)
        self.dssim_weight = float(dssim_weight)
        self.normal_scale_ratio = float(normal_scale_ratio)
        self.absolute_gradient = bool(absolute_gradient)
        self.neural_radiance_proxy = bool(neural_radiance_proxy)
        self._cuda_backend_ready = False
        self.reset(gaussian_count)

    def reset(self, gaussian_count: int) -> None:
        if gaussian_count < 0:
            raise ValueError("gaussian_count must be non-negative")
        self.gradient_sum = torch.zeros(
            gaussian_count, dtype=torch.float32, device=self.viewmats.device
        )
        self.observation_count = torch.zeros_like(self.gradient_sum)
        self.maximum_radius = torch.zeros_like(self.gradient_sum)
        self.collected_views = 0

    def collect(
        self,
        *,
        means: torch.Tensor,
        log_scales: torch.Tensor,
        quaternions: torch.Tensor,
        opacity_logits: torch.Tensor,
        colors: torch.Tensor,
        kappa_logits: torch.Tensor | None = None,
        descriptors: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        w1_uv: torch.Tensor | None = None,
        w1_view: torch.Tensor | None = None,
        w1_conditioning: torch.Tensor | None = None,
        b1: torch.Tensor | None = None,
        w2: torch.Tensor | None = None,
        b2: torch.Tensor | None = None,
        w3: torch.Tensor | None = None,
        b3: torch.Tensor | None = None,
        learned_color_weight: float = 1.0,
        learned_opacity: bool = False,
        learned_opacity_weight: float = 1.0,
        bounded_residual_color: bool = True,
        iteration: int,
    ) -> GsplatCollectionDiagnostics:
        """Render one full view and accumulate detached 3DGS statistics."""
        if means.shape != (self.gradient_sum.numel(), 3):
            raise ValueError("gsplat tracker topology does not match FlaRe")
        if log_scales.shape != (means.shape[0], 2):
            raise ValueError("FlaRe log scales must have shape [N, 2]")
        if quaternions.shape != (means.shape[0], 4):
            raise ValueError("FlaRe quaternions must have shape [N, 4]")

        # A system CUDA toolkit can be older than the toolkit installed in the
        # active conda environment. Blackwell/sm_120 requires CUDA 12.8, so
        # make PyTorch's JIT extension loader use the active environment's
        # nvcc when it is available.
        conda_nvcc = os.path.join(sys.prefix, "bin", "nvcc")
        if os.path.isfile(conda_nvcc):
            os.environ["CUDA_HOME"] = sys.prefix
            conda_bin = os.path.join(sys.prefix, "bin")
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if not path_entries or path_entries[0] != conda_bin:
                os.environ["PATH"] = os.pathsep.join(
                    [conda_bin] + [p for p in path_entries if p != conda_bin]
                )
            from torch.utils import cpp_extension
            cpp_extension.CUDA_HOME = sys.prefix
            # NVIDIA's conda toolkit stores headers below targets/, while
            # torch.utils.cpp_extension only adds CUDA_HOME/include.  nvcc
            # finds that layout itself, but gsplat's ordinary C++ sources do
            # not, so expose it through the compiler's standard include path.
            cuda_target_include = os.path.join(
                sys.prefix, "targets", "x86_64-linux", "include"
            )
            if os.path.isdir(cuda_target_include):
                cpath_entries = [
                    path for path in os.environ.get("CPATH", "").split(os.pathsep)
                    if path
                ]
                if cuda_target_include not in cpath_entries:
                    os.environ["CPATH"] = os.pathsep.join(
                        [cuda_target_include] + cpath_entries
                    )
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability(means.device)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        # gsplat otherwise defaults to ten concurrent compiler processes.
        # Its largest CUDA translation units need substantial host RAM, so a
        # fresh JIT build can be killed even though the CUDA code itself is
        # valid.  Users can explicitly override this before launching FlaRe.
        os.environ.setdefault("MAX_JOBS", "1")

        from gsplat.rendering import rasterization

        first_cuda_call = not self._cuda_backend_ready
        if first_cuda_call:
            print(
                "[gsplat] Loading the CUDA backend. A first run or changed "
                "CUDA/PyTorch build may compile sm_120 kernels for several "
                "minutes before the training progress bar advances.",
                flush=True,
            )
            cuda_backend_started = time.perf_counter()

        # Training views are visited in order, one per iteration.
        camera_index = (int(iteration) - 1) % self.camera_count
        auxiliary_means = means.detach().requires_grad_(True)
        planar_scales = torch.exp(log_scales.detach())
        if self.neural_radiance_proxy:
            proxy_arguments = (
                kappa_logits, descriptors, features, w1_uv, w1_view,
                w1_conditioning, b1, w2, b2, w3, b3,
            )
            if any(value is None for value in proxy_arguments):
                raise ValueError(
                    "neural gsplat proxy requires kappa, descriptor and MLP tensors"
                )
            kappa = 1.0 + functional.softplus(kappa_logits.detach())
            planar_scales = planar_scales * generalized_gaussian_scale_factor(kappa)
            auxiliary_colors, opacities = evaluate_center_radiance_proxy(
                means=means,
                camera_origin=self.camera_origins[camera_index],
                base_colors=colors,
                base_opacity_logits=opacity_logits,
                descriptors=descriptors,
                features=features,
                w1_uv=w1_uv,
                w1_view=w1_view,
                w1_conditioning=w1_conditioning,
                b1=b1,
                w2=w2,
                b2=b2,
                w3=w3,
                b3=b3,
                learned_color_weight=learned_color_weight,
                learned_opacity=learned_opacity,
                learned_opacity_weight=learned_opacity_weight,
                bounded_residual_color=bounded_residual_color,
            )
        else:
            opacities = torch.sigmoid(opacity_logits.detach()).reshape(-1)
            auxiliary_colors = colors.detach().clamp(0.0, 1.0).contiguous()
        normal_scale = (
            planar_scales.amin(dim=1, keepdim=True) * self.normal_scale_ratio
        ).clamp_min(1.0e-8)
        scales = torch.cat((planar_scales, normal_scale), dim=1).contiguous()
        target = (
            self.foreground[camera_index]
            + self.background[0] * (1.0 - self.alpha[camera_index])
        )
        rendered, rendered_alpha, info = rasterization(
            means=auxiliary_means,
            quats=quaternions.detach().contiguous(),
            scales=scales,
            opacities=opacities,
            colors=auxiliary_colors,
            viewmats=self.viewmats[camera_index : camera_index + 1],
            Ks=self.intrinsics[camera_index : camera_index + 1],
            width=self.width,
            height=self.height,
            near_plane=self.near,
            far_plane=self.far,
            packed=True,
            absgrad=self.absolute_gradient,
            render_mode="RGB",
        )
        if first_cuda_call:
            self._cuda_backend_ready = True
            print(
                "[gsplat] CUDA backend ready after "
                f"{time.perf_counter() - cuda_backend_started:.1f}s.",
                flush=True,
            )
        means2d = info["means2d"]
        means2d.retain_grad()
        # gsplat 1.5.3 validates batched backgrounds incorrectly in packed
        # mode. Explicit alpha compositing is equivalent and preserves the
        # memory-efficient packed projection.
        rendered = (
            rendered[0]
            + (1.0 - rendered_alpha[0]) * self.background[0]
        ).clamp(0.0, 1.0)
        l1 = (rendered - target).abs().mean()
        if self.dssim_weight > 0.0:
            dssim = 1.0 - ssim(
                rendered.permute(2, 0, 1).unsqueeze(0),
                target.permute(2, 0, 1).unsqueeze(0),
            )
            loss = (
                (1.0 - self.dssim_weight) * l1
                + self.dssim_weight * dssim
            )
        else:
            loss = l1
        loss.backward()

        gradient = (
            means2d.absgrad if self.absolute_gradient else means2d.grad
        )
        if gradient is None:
            raise RuntimeError("gsplat did not produce a means2d gradient")
        gradient = gradient.detach().clone()
        gradient[:, 0] *= self.width * 0.5
        gradient[:, 1] *= self.height * 0.5
        gaussian_ids = info["gaussian_ids"].to(torch.int64)
        radii = info["radii"].amax(dim=-1).detach()
        self.gradient_sum.index_add_(0, gaussian_ids, gradient.norm(dim=-1))
        self.observation_count.index_add_(
            0, gaussian_ids, torch.ones_like(gaussian_ids, dtype=torch.float32)
        )
        self.maximum_radius[gaussian_ids] = torch.maximum(
            self.maximum_radius[gaussian_ids], radii
        )
        self.collected_views += 1
        diagnostics = GsplatCollectionDiagnostics(
            camera_index=camera_index,
            loss=float(loss.detach().item()),
            visible_gaussians=int(gaussian_ids.numel()),
        )
        del rendered, loss, auxiliary_means, means2d, info
        return diagnostics

    def scores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.gradient_sum / self.observation_count.clamp_min(1.0),
            self.observation_count,
            self.maximum_radius,
        )
