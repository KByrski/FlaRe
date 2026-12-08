#!/usr/bin/env python3
"""Paper tables of the NeuralEditor deformation benchmark.

Writes to <out_dir>:
  paper_table_neuraleditor.tex              baselines (EKS Table 2 / IRIS Table 5) + FlaRe, per scene, LPIPS-VGG
  paper_table_neuraleditor_lpips_alex.tex   the same with LPIPS-Alex for FlaRe
  paper_table_neuraleditor_ablation.tex     cumulative ablation of the editing components (mean over the scenes)
  paper_tables_neuraleditor.md              preview of the three

LPIPS network: NeuralEditor (appendix, Table D) reports both AlexNet and VGG; the LPIPS of its rows in the EKS
table follow the VGG row (closer in 7/8 scenes), so the main table uses VGG.

    python3 scripts/neuraleditor/make_paper_tables.py [--variant full_drop_lift]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from make_table import BASELINES, HEADERS, SCENES, load_flare

OURS = "FlaRe (ours)"
METRICS = [("psnr", "PSNR", "$\\uparrow$", 2, True), ("ssim", "SSIM", "$\\uparrow$", 3, True),
           ("lpips", "LPIPS", "$\\downarrow$", 3, False)]
ABLATION = [  # (variant, label): each row adds one component to the previous one
    ("none", "Refit of the deformed proxy only"),
    ("texture", "+ texture correction $A$"),
    ("full", "+ view-direction restoration $R$"),
    ("full_drop", "+ removal of torn primitives"),
    ("full_drop_lift", "+ elevation limit of $R$ (full)"),
]
CAPTION = (
    "Quantitative comparison on the NeuralEditor deformation benchmark~\\cite{chen2023neuraleditor} "
    "(NeRF Synthetic, 90 test views of each deformed object). Baseline results are taken from "
    "EKS~\\cite{eks} and IRIS~\\cite{iris}. FlaRe is trained on the standard training views; its mesh proxy is "
    "deformed with NeuralEditor's cages and the primitives are refitted to it. LPIPS uses the %s network. "
    "Best results are in bold, second best are underlined."
)
ABLATION_CAPTION = (
    "Ablation of the editing components of FlaRe on the NeuralEditor deformation benchmark (mean over the eight "
    "scenes; LPIPS: %s). Each row adds one component to the previous one."
)


def mean(values):
    return sum(values) / len(values)


def ranks(column: list[float], decimals: int, higher_is_better: bool) -> list[int]:
    """0 = best, 1 = second best, 2 = other, comparing the values as printed (ties share a rank)."""
    shown = [round(v, decimals) for v in column]
    order = sorted(set(shown), reverse=higher_is_better)
    return [min(order.index(v), 2) for v in shown]


def fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def comparison_table(rows: dict[str, dict[str, list[float]]], network: str) -> tuple[str, str]:
    names = list(rows)
    columns = len(SCENES) + 2
    tex = [
        "% NeuralEditor deformation benchmark. Needs \\usepackage{booktabs} and \\usepackage{graphicx}.",
        "% Baselines: EKS (arXiv 2508.02831) Table 2 / IRIS (arXiv 2603.15368) Table 5; Avg. = mean of the 8 scenes.",
        "% Replace the citation keys chen2023neuraleditor, eks, iris with the ones of the bibliography.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{" + CAPTION % network + "}",
        "\\label{tab:neuraleditor}",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (columns - 1) + "}",
        "\\toprule",
        "Method & " + " & ".join(HEADERS) + " & Avg. \\\\",
    ]
    md = ["| Method | " + " | ".join(HEADERS) + " | Avg. |", "|" + "---|" * columns]
    for key, label, arrow, decimals, higher in METRICS:
        table = {name: rows[name][key] + [mean(rows[name][key])] for name in names}
        rank = [ranks([table[n][i] for n in names], decimals, higher) for i in range(columns - 1)]
        tex += ["\\midrule", "\\multicolumn{%d}{c}{%s %s} \\\\" % (columns, label, arrow), "\\midrule"]
        md.append(f"| **{label}** {'↑' if higher else '↓'} |" + " |" * (columns - 1))
        for j, name in enumerate(names):
            cells_tex, cells_md = [], []
            for i, value in enumerate(table[name]):
                text, r = fmt(value, decimals), rank[i][j]
                cells_tex.append("\\textbf{%s}" % text if r == 0 else "\\underline{%s}" % text if r == 1 else text)
                cells_md.append(f"**{text}**" if r == 0 else f"<u>{text}</u>" if r == 1 else text)
            tex.append(f"{name} & " + " & ".join(cells_tex) + " \\\\")
            md.append(f"| {name} | " + " | ".join(cells_md) + " |")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(tex) + "\n", "\n".join(md) + "\n"


def ablation_table(root: Path, lpips_key: str, network: str) -> tuple[str, str]:
    data = []
    for variant, label in ABLATION:
        r = load_flare(root, variant, lpips_key)
        if any(v is None for v in r["psnr"]):
            raise FileNotFoundError(f"results of variant {variant} are incomplete under {root}/results")
        data.append((label, [mean(r[k]) for k, *_ in METRICS]))
    rank = [ranks([d[1][i] for d in data], m[3], m[4]) for i, m in enumerate(METRICS)]
    tex = [
        "% Ablation of the editing components (NeuralEditor deformation benchmark). Needs \\usepackage{booktabs}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{" + ABLATION_CAPTION % network + "}",
        "\\label{tab:neuraleditor_ablation}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Variant & " + " & ".join(f"{label} {arrow}" for _, label, arrow, *_ in METRICS) + " \\\\",
        "\\midrule",
    ]
    md = ["| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ |", "|---|---|---|---|"]
    for j, (label, values) in enumerate(data):
        cells = [fmt(v, m[3]) for v, m in zip(values, METRICS)]
        tex.append(label + " & " + " & ".join("\\textbf{%s}" % c if rank[i][j] == 0 else c for i, c in enumerate(cells)) + " \\\\")
        md.append(f"| {label.replace('$', '')} | " + " | ".join(f"**{c}**" if rank[i][j] == 0 else c for i, c in enumerate(cells)) + " |")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(tex) + "\n", "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.path.expanduser("~/flare_neuraleditor")))
    ap.add_argument("--variant", default="full_drop_lift", help="FlaRe row of the comparison table")
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parents[2] / "artifacts" / "neuraleditor")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    preview = ["# NeuralEditor deformation benchmark: paper tables\n",
               f"FlaRe row = `{a.variant}`. Bold = best, underlined = second best (as printed).\n"]
    for lpips_key, network, suffix in (("lpips_vgg", "VGG", ""), ("lpips_alex", "AlexNet", "_lpips_alex")):
        flare = load_flare(a.root, a.variant, lpips_key)
        if any(v is None for values in flare.values() for v in values):
            raise FileNotFoundError(f"results of variant {a.variant} are incomplete under {a.root}/results")
        rows = {name: dict(r) for name, r in BASELINES.items()}
        rows[OURS] = flare
        tex, md = comparison_table(rows, network)
        (a.out_dir / f"paper_table_neuraleditor{suffix}.tex").write_text(tex)
        preview += [f"\n## Comparison, FlaRe LPIPS-{network} (`paper_table_neuraleditor{suffix}.tex`)\n", md]
    tex, md = ablation_table(a.root, "lpips_vgg", "VGG")
    (a.out_dir / "paper_table_neuraleditor_ablation.tex").write_text(tex)
    preview += ["\n## Ablation, LPIPS-VGG (`paper_table_neuraleditor_ablation.tex`)\n", md]
    (a.out_dir / "paper_tables_neuraleditor.md").write_text("".join(p if p.endswith("\n") else p + "\n" for p in preview))
    print("".join(p if p.endswith("\n") else p + "\n" for p in preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
