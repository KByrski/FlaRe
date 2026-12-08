#!/usr/bin/env python3
"""Summarize best test PSNR for a sequential Mip-NeRF 360 benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def psnr_from_stats(path: Path) -> tuple[int, float]:
    measurements: list[tuple[int, float]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            iteration_text, value_text = line.split(":", 1)
            measurement = (int(iteration_text), float(value_text))
        except ValueError as error:
            raise ValueError(f"Invalid PSNR row in {path}:{line_number}: {line!r}") from error
        if not math.isfinite(measurement[1]):
            raise ValueError(f"Non-finite PSNR in {path}:{line_number}")
        measurements.append(measurement)
    if not measurements:
        raise ValueError(f"No PSNR measurements in {path}")
    return max(measurements, key=lambda item: (item[1], item[0]))


def best_psnr(model_path: Path) -> tuple[int, float]:
    metadata_path = model_path / "checkpoints" / "checkpoint_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        best = metadata.get("best", {})
        if best.get("metric") == "PSNR_test_FlaRe":
            iteration = int(best["iteration"])
            value = float(best["value"])
            if math.isfinite(value):
                return iteration, value
    return psnr_from_stats(model_path / "stats" / "PSNR_test_FlaRe.txt")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.assignments.open(newline="", encoding="utf-8") as stream:
        assignments = list(csv.DictReader(stream, delimiter="\t"))

    results: list[dict[str, object]] = []
    for assignment in assignments:
        model_path = Path(assignment["model_path"])
        result: dict[str, object] = {
            "scene": assignment["scene"],
            "resolution": int(assignment["resolution"]),
            "model_path": str(model_path),
            "status": "missing",
            "best_iteration": None,
            "test_psnr": None,
        }
        try:
            iteration, value = best_psnr(model_path)
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            result["error"] = str(error)
        else:
            result.update(
                status="complete",
                best_iteration=iteration,
                test_psnr=value,
            )
        results.append(result)

    completed = [row for row in results if row["status"] == "complete"]
    mean_psnr = (
        sum(float(row["test_psnr"]) for row in completed) / len(completed)
        if completed
        else None
    )
    summary = {
        "metric": "macro average of per-scene best-checkpoint test PSNR",
        "expected_scene_count": len(results),
        "completed_scene_count": len(completed),
        "all_scenes_complete": len(completed) == len(results),
        "mean_test_psnr": mean_psnr,
        "scenes": results,
    }

    json_path = args.output_dir / "summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tsv_path = args.output_dir / "results.tsv"
    with tsv_path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "scene", "resolution", "model_path", "status",
            "best_iteration", "test_psnr", "error",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key, "") for key in fieldnames})

    print("\nMip-NeRF 360 test PSNR summary")
    print("=" * 55)
    for result in results:
        if result["status"] == "complete":
            print(
                f"{result['scene']:>10}: {float(result['test_psnr']):.6f} dB "
                f"(iteration {result['best_iteration']}, {result['model_path']})"
            )
        else:
            print(f"{result['scene']:>10}: MISSING ({result.get('error', 'unknown error')})")
    if mean_psnr is None:
        print("Mean test PSNR: unavailable")
    else:
        print(f"Mean test PSNR: {mean_psnr:.6f} dB ({len(completed)}/{len(results)} scenes)")
    print(f"Saved: {tsv_path}")
    print(f"Saved: {json_path}")
    return 0 if len(completed) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
