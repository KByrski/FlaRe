#!/usr/bin/env python3
"""Table of the NeuralEditor deformation benchmark: baselines from the EKS and IRIS papers plus FlaRe.

Baseline rows: Table 2 of EKS (arXiv 2508.02831v2) and Table 5 of IRIS (arXiv 2603.15368), identical for the shared
rows; IRIS adds its own row and averages. Metrics per scene: PSNR / SSIM / LPIPS of the 90 deformed test views.
FlaRe rows: result.json files written by benchmark.py in <root>/results/<variant>/<scene>/result.json.

    python3 scripts/neuraleditor/make_table.py --root ~/flare_neuraleditor --variants full,none --out_dir artifacts/neuraleditor
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SCENES = ["chair", "drums", "lego", "mic", "materials", "ship", "hotdog", "ficus"]  # column order of the papers
HEADERS = ["Chair", "Drums", "Lego", "Mic", "Materials", "Ship", "Hotdog", "Ficus"]
BASELINES = {  # method: {metric: [per scene in SCENES order]}
    "Naive Plotting": {"psnr": [24.58, 21.54, 25.38, 27.56, 21.59, 22.21, 26.72, 24.62],
                       "ssim": [0.930, 0.892, 0.904, 0.956, 0.867, 0.807, 0.930, 0.925],
                       "lpips": [0.050, 0.107, 0.066, 0.053, 0.126, 0.187, 0.085, 0.072]},
    "NeuralEditor": {"psnr": [25.29, 21.93, 27.14, 27.49, 23.04, 24.12, 27.14, 24.83],
                     "ssim": [0.944, 0.900, 0.945, 0.958, 0.887, 0.832, 0.937, 0.927],
                     "lpips": [0.041, 0.100, 0.038, 0.050, 0.103, 0.158, 0.078, 0.069]},
    "GaMeS": {"psnr": [24.51, 22.02, 26.65, 27.07, 21.73, 22.19, 27.26, 26.65],
              "ssim": [0.941, 0.914, 0.936, 0.960, 0.890, 0.811, 0.947, 0.947],
              "lpips": [0.039, 0.067, 0.035, 0.032, 0.077, 0.177, 0.046, 0.036]},
    "EKS": {"psnr": [26.03, 22.08, 28.04, 27.85, 23.14, 24.43, 28.23, 27.58],
            "ssim": [0.957, 0.910, 0.961, 0.964, 0.911, 0.855, 0.962, 0.951],
            "lpips": [0.030, 0.071, 0.023, 0.036, 0.062, 0.143, 0.037, 0.036]},
    "IRIS": {"psnr": [25.97, 21.72, 28.16, 27.46, 22.89, 24.16, 27.93, 27.34],
             "ssim": [0.958, 0.911, 0.962, 0.964, 0.902, 0.847, 0.960, 0.932],
             "lpips": [0.029, 0.079, 0.022, 0.035, 0.085, 0.121, 0.040, 0.056]},
}
METRICS = [("psnr", "PSNR $\\uparrow$", 2, max), ("ssim", "SSIM $\\uparrow$", 3, max), ("lpips", "LPIPS $\\downarrow$", 3, min)]
VARIANT_LABELS = {"full": "FlaRe (A + view restoration)", "none": "FlaRe w/o appearance correction", "texture": "FlaRe (texture A only)",
                  "piecewise": "FlaRe (piecewise-affine)", "piecewise_full": "FlaRe (piecewise-affine + view restoration)",
                  "view": "FlaRe (view restoration only)", "naive": "FlaRe, undeformed model",
                  "full_drop": "FlaRe (A + view restoration, torn dropped)", "texture_drop": "FlaRe (texture A, torn dropped)",
                  "piecewise_full_drop": "FlaRe (piecewise-affine + view restoration, torn dropped)",
                  "full_drop20": "FlaRe (A + view restoration, torn dropped, ratio 0.2)",
                  "full_drop_lift": "FlaRe (A + view restoration within training elevations, torn dropped)"}


def load_flare(root: Path, variant: str, lpips_key: str) -> dict[str, list[float | None]]:
    rows: dict[str, list[float | None]] = {"psnr": [], "ssim": [], "lpips": []}
    for scene in SCENES:
        path = root / "results" / variant / scene / "result.json"
        if path.exists():
            r = json.loads(path.read_text())
            rows["psnr"].append(r["psnr"]); rows["ssim"].append(r["ssim"]); rows["lpips"].append(r[lpips_key])
        else:
            for k in rows:
                rows[k].append(None)
    return rows


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if len(vals) == len(values) else None


def fmt(v, d):
    return "--" if v is None else f"{v:.{d}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(os.path.expanduser("~/flare_neuraleditor")))
    ap.add_argument("--variants", default="full")
    ap.add_argument("--lpips", default="lpips_alex", choices=["lpips_alex", "lpips_vgg"])
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parents[2] / "artifacts" / "neuraleditor")
    ap.add_argument("--name", default="table_neuraleditor")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = dict(BASELINES)
    for variant in a.variants.split(","):
        rows[VARIANT_LABELS.get(variant, f"FlaRe ({variant})")] = load_flare(a.root, variant, a.lpips)

    md, tex = [], []
    tex.append("% NeuralEditor deformation benchmark (NeRF Synthetic, 90 deformed test views per scene).")
    tex.append("% Baselines: Table 2 of EKS (arXiv 2508.02831) / Table 5 of IRIS (arXiv 2603.15368). Needs booktabs.")
    tex.append("\\begin{tabular}{l" + "c" * (len(SCENES) + 1) + "}")
    tex.append("\\toprule")
    tex.append("Method & " + " & ".join(HEADERS) + " & Avg. \\\\")
    for key, label, dec, best_fn in METRICS:
        md.append(f"\n### {label.replace('$', '').replace(chr(92) + 'uparrow', '↑').replace(chr(92) + 'downarrow', '↓')}\n")
        md.append("| Method | " + " | ".join(HEADERS) + " | Avg. |")
        md.append("|" + "---|" * (len(SCENES) + 2))
        tex.append("\\midrule")
        tex.append("\\multicolumn{%d}{l}{%s} \\\\" % (len(SCENES) + 2, label))
        table = {name: r[key] + [mean(r[key])] for name, r in rows.items()}
        best = []
        for i in range(len(SCENES) + 1):
            col = [t[i] for t in table.values() if t[i] is not None]
            best.append(best_fn(col) if col else None)
        for name, values in table.items():
            cells_md, cells_tex = [], []
            for i, v in enumerate(values):
                text = fmt(v, dec)
                is_best = v is not None and best[i] is not None and round(v, dec) == round(best[i], dec)
                cells_md.append(f"**{text}**" if is_best else text)
                cells_tex.append(f"\\textbf{{{text}}}" if is_best else text)
            md.append(f"| {name} | " + " | ".join(cells_md) + " |")
            tex.append(f"{name} & " + " & ".join(cells_tex) + " \\\\")
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}")
    head = (f"# NeuralEditor deformation benchmark\n\nBaselines from EKS (Table 2) / IRIS (Table 5); FlaRe = {a.lpips}, "
            f"black background, cameras rotated by -90 deg about z into the training frame, bold = best per column.\n")
    (a.out_dir / f"{a.name}.md").write_text(head + "\n".join(md) + "\n")
    (a.out_dir / f"{a.name}.tex").write_text("\n".join(tex) + "\n")
    print(head + "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
