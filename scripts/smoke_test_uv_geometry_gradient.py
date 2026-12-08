#!/usr/bin/env python3
"""Smoke test for SetUVGeometryGradientsEnabled.

With a textured LUT, switching the texture gradient to the geometry off must
(a) leave the decoder and descriptor gradients unchanged, (b) change dL/dm,
and (c) change nothing when the LUT carries no texture.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import smoke_test_renderer_gradients as G  # noqa: E402


def main() -> int:
    sys.path.insert(0, str(SCRIPT_DIR.parent / "source" / "renderer" / "output"))
    import PYOPTIXFLARERENDERER as flare

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count

    width = height = 8
    ray_count = width * height
    renderer = flare.CPyOptiXFLARERenderer(8, 11.3449, ray_count)
    directions = flare.GenerateRays(
        torch.tensor([1.0, 0.0, 0.0], device=device),
        torch.tensor([0.0, 1.0, 0.0], device=device),
        torch.tensor([0.0, 0.0, 1.0], device=device),
        width, height, 1.0, 1.0,
    ).reshape(ray_count, 3)
    directions = torch.nn.functional.normalize(directions, dim=1)
    origins = torch.zeros((ray_count, 3), device=device)

    rgb = torch.tensor([[0.8, 0.7, 0.6]], device=device)
    opacity_logits = torch.tensor([[math.log(0.9 / 0.1)]], device=device)
    geometry = {
        "means": torch.tensor([[0.05, -0.03, 3.0]], device=device),
        "log_scales": torch.tensor([[math.log(0.9), math.log(0.6)]], device=device),
        "quaternions": torch.nn.functional.normalize(
            torch.tensor([[0.98, 0.0, 0.0, 0.199]], device=device), dim=1),
        "rgb": rgb,
        "opacity_logits": opacity_logits,
        "rgba": torch.cat((rgb, opacity_logits), dim=1),
        "k_raw": torch.tensor([[math.log(math.expm1(1.0))]], device=device),
    }
    renderer.SetGeometry(
        geometry["means"], torch.exp(geometry["log_scales"]), geometry["quaternions"],
        torch.sigmoid(geometry["opacity_logits"]),
        1.0 + torch.nn.functional.softplus(geometry["k_raw"]),
    )
    background = (0.01, 0.02, 0.03)
    upstream = torch.linspace(-0.75, 0.95, ray_count * 3, device=device).reshape(ray_count, 3)

    network = G.make_network(48, device)
    index = torch.arange(network["features"].numel(), dtype=torch.float32, device=device)
    network["features"] = (0.8 * torch.sin(index * 0.37) + 0.5 * torch.cos(index * 0.11)).contiguous()
    network["w1"][:, :8] = G.deterministic_tensor((64, 8), 0.5, 0.3, device).to(torch.float16)

    def gradients(enabled: bool):
        renderer.SetUVGeometryGradientsEnabled(enabled)
        image, auxiliary = G.forward_training(
            renderer, network, origins, directions, geometry, background)
        w1, z, means, _ = G.backward(
            renderer, network, origins, directions, geometry, background,
            image, auxiliary, upstream, sm_count,
        )
        return w1, z, means

    w1_on, z_on, m_on = gradients(True)
    w1_off, z_off, m_off = gradients(False)
    decoder_change = max(float((w1_on - w1_off).abs().max()), float((z_on - z_off).abs().max()))
    centre_change = float((m_on - m_off).abs().max())
    print(f"[uv-geometry-gradient] decoder/descriptor gradient change {decoder_change:.3g}, "
          f"dL/dm change {centre_change:.3g}")
    # Gradients are summed with float atomics, whose order may vary between runs.
    assert decoder_change <= 1e-6, "the switch must not touch decoder or descriptor gradients"
    assert centre_change > 1e-3, "the switch should remove the texture term from dL/dm"

    network["features"] = torch.zeros_like(network["features"])
    _, _, m_on_flat = gradients(True)
    _, _, m_off_flat = gradients(False)
    flat_change = float((m_on_flat - m_off_flat).abs().max())
    print(f"[uv-geometry-gradient] without a texture: dL/dm change {flat_change:.3g}")
    assert flat_change <= 1e-6, "without a texture the switch must be a no-op"
    renderer.SetUVGeometryGradientsEnabled(True)
    print("[uv-geometry-gradient] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
