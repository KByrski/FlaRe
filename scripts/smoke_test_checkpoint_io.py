#!/usr/bin/env python3
"""Smoke-test both historical FlaRe tuple checkpoint schemas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from checkpoint_io import MODEL_TENSOR_NAMES, model_from_checkpoint


def synthetic_checkpoint(
    include_rgb: bool, descriptor_dim: int = 96, include_lineage: bool = False
) -> tuple[object, ...]:
    gaussian_count = 2
    model = {
        "RGB": torch.zeros(gaussian_count, 3),
        "A": torch.zeros(gaussian_count, 1),
        "k": torch.zeros(gaussian_count, 1),
        "w1_uv": torch.zeros(64, 8),
        "w1_v": torch.zeros(64, 24),
        "w1_conditioning": torch.zeros(64, descriptor_dim),
        "b1": torch.zeros(64),
        "w2": torch.zeros(64, 64),
        "b2": torch.zeros(64),
        "w3": torch.zeros(16, 64),
        "b3": torch.zeros(16),
        "conditioning_variable": torch.zeros(gaussian_count, descriptor_dim),
        "features": torch.zeros(13_154),
        "m": torch.zeros(gaussian_count, 3),
        "s": torch.zeros(gaussian_count, 2),
        "q": torch.zeros(gaussian_count, 4),
    }
    names = MODEL_TENSOR_NAMES if include_rgb else MODEL_TENSOR_NAMES[1:]
    tensors = tuple(model[name] for name in names)
    checkpoint = tensors + ({"state": {}}, 123.5)
    if include_lineage:
        checkpoint += (torch.zeros(gaussian_count, dtype=torch.int64),)
    return checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    descriptor_dims = [2, 4, 8, 16, 32, 48, 64, 96]
    for descriptor_dim in descriptor_dims:
        compound = model_from_checkpoint(
            synthetic_checkpoint(True, descriptor_dim), "cpu", require_rgb=True
        )
        legacy = model_from_checkpoint(
            synthetic_checkpoint(False, descriptor_dim), "cpu"
        )
        lineage = model_from_checkpoint(
            synthetic_checkpoint(True, descriptor_dim, include_lineage=True),
            "cpu",
            require_rgb=True,
        )
        assert tuple(name for name in MODEL_TENSOR_NAMES if name in compound) == MODEL_TENSOR_NAMES
        assert "RGB" not in legacy
        assert tuple(name for name in MODEL_TENSOR_NAMES if name in legacy) == MODEL_TENSOR_NAMES[1:]
        assert compound["descriptor_dim"] == descriptor_dim
        assert legacy["descriptor_dim"] == descriptor_dim
        assert compound["training_time_seconds"] == 123.5
        assert legacy["training_time_seconds"] == 123.5
        assert lineage["training_time_seconds"] == 123.5
        assert lineage["checkpoint_schema_entries"] == 19

    try:
        model_from_checkpoint(synthetic_checkpoint(False), "cpu", require_rgb=True)
    except ValueError as error:
        assert "no base RGB" in str(error)
    else:
        raise AssertionError("require_rgb=True accepted a 17-entry checkpoint")

    try:
        model_from_checkpoint((torch.zeros(1),) * 16, "cpu")
    except ValueError as error:
        assert "expected 17" in str(error)
    else:
        raise AssertionError("an unsupported tuple length was accepted")

    result = {
        "status": "passed",
        "descriptor_dims": descriptor_dims,
        "schemas": {
            "legacy_fla_re_only": {"entries": 17, "has_rgb": False},
            "compound_rgb_fla_re": {"entries": 18, "has_rgb": True},
            "compound_with_lineage": {"entries": 19, "has_rgb": True},
        },
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
