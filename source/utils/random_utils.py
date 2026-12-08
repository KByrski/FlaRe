"""Named random streams used to keep architecture ablations paired."""

from __future__ import annotations

import random

import numpy as np
import torch


# Keep offsets stable: changing them changes the initialization associated with
# an experiment seed. Independent streams prevent descriptor shape from
# advancing RNG state used by geometry, shared decoder weights, or ray batches.
STREAM_OFFSETS = {
    "dataset": 1_001,
    "w1_uv": 2_003,
    "w1_view": 3_007,
    "w1_descriptor": 4_009,
    "w2": 5_011,
    "w3": 6_013,
    "lut": 7_021,
    "descriptors": 8_023,
    "geometry_rotation": 9_031,
    "batches": 10_033,
    "background": 11_047,
    "conditioning_dropout": 12_049,
    "tiles": 13_063,
    "mcmc_relocation": 14_069,
    "mcmc_relocation_noise": 15_073,
    "mcmc_sgld": 16_091,
    "adaptive_rays": 17_099,
    "gsplat_split": 18_101,
    "gsplat_camera": 19_111,
    # Backward-compatible stream used by the standalone Nexels densifier.
    # Appended so all established experiment streams keep their exact seeds.
    "densification": 20_123,
}


def stream_seed(base_seed: int, stream: str) -> int:
    if stream not in STREAM_OFFSETS:
        raise KeyError(f"Unknown random stream: {stream}")
    # torch.Generator.manual_seed accepts signed 64-bit values. Keeping the
    # result positive also makes it directly usable by NumPy and Python.
    return (int(base_seed) + STREAM_OFFSETS[stream]) % (2**63 - 1)


def torch_generator(
    base_seed: int, stream: str, device: torch.device | str
) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(stream_seed(base_seed, stream))
    return generator


def numpy_generator(base_seed: int, stream: str) -> np.random.Generator:
    return np.random.default_rng(stream_seed(base_seed, stream))


def seed_global_generators(seed: int) -> None:
    """Seed fallback/global APIs; model-critical paths use named streams."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
