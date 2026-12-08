#!/usr/bin/env python3
"""Tables for the paper: CLIPGaussian Table 1 with the FlaRe rows and the content/quality table (extra_metrics.py).

FlaRe = the benchmark configuration (CLIPGaussian losses and weights);
protocol of the calibration (aggregate.py): black background, all views, object prompt = scene name, repo style image.
Writes artifacts/style_benchmark/{paper_table1.tex, paper_table_content.tex, paper_tables.md}.
    python3 paper_tables.py
"""
import argparse
import glob
import json
import os
from statistics import mean

import aggregate

ROOT = aggregate.ROOT
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../artifacts/style_benchmark")
PROTOCOL = ("default", "all", "name")
EXTRA = (("clip_c", "CLIP-C", 1, 2), ("lpips", "LPIPS", -1, 3), ("ssim", "SSIM", 1, 3),
         ("patch_s", "CLIP-S$_{\\text{patch}}$", 1, 2), ("aesthetic", "Aesthetic", 1, 2))
COND_NAME = {"text": "Text-conditioned", "image": "Image-conditioned"}


FLARE = "default"  # FlaRe variant of the tables (make_jobs.py --flare_variants)


def select_variant(rows, method, cond, variant, version):
    out = []
    for scene in aggregate.SCENES:
        for style in aggregate.STYLES:
            match = [r for r in rows if r["method"] == method and r["cond"] == cond and r["variant"] == variant
                     and r["scene"] == scene and r["style"] == style and r["views"] == "all" and r["obj"] == "name"
                     and (cond == "text" or r["style_version"] == version)]
            if len(match) != 1:
                return None
            out.append(match[0])
    return out


def table1():
    rows = aggregate.load_rows()
    blocks = {}
    for cond in ("text", "image"):
        version = "prompt" if cond == "text" else "repo"
        entries = [(name, list(vals), mem, "paper") for name, *vals, mem in aggregate.PAPER[cond]]
        for method, label, variant in (("clipgaussian", "CLIPGaussian (reproduced)", "default"),
                                       ("flare", "FlaRe (ours)", FLARE)):
            sel = select_variant(rows, method, cond, variant, version)
            if sel is None:
                raise SystemExit(f"{method} {variant} {cond}: not all 16 pairs have metrics yet")
            entries.append((label, list(aggregate.averages(sel)), "+0%", method))
        blocks[cond] = entries
    return blocks


def extra_table():
    out = {}
    for cond in ("text", "image"):
        out[cond] = {}
        for method in ("clipgaussian", "flare"):
            prefix = "cg_default" if method == "clipgaussian" else f"flare_{FLARE}"
            rows = [json.load(open(p)) for p in glob.glob(f"{ROOT}/metrics_extra/{prefix}_*_{cond}_*.json")]
            assert len(rows) == 16, (method, cond, len(rows))
            out[cond][method] = [mean(r[k] for r in rows) for k, *_ in EXTRA]
        gt = {}
        for p in glob.glob(f"{ROOT}/metrics_extra/*_default_*_{cond}_*.json"):
            r = json.load(open(p))
            gt.setdefault(r["scene"], r["aesthetic_gt"])
        out[cond]["gt_aesthetic"] = mean(gt.values())
    return out


CONS_KEYS = ("short_lpips_raw", "short_rmse", "long_lpips_raw", "long_rmse")


def table3():
    """CLIPGaussian Table 3 with the reproduced CLIPGaussian and FlaRe rows (consistency_metrics.py, orbit frames,
    LPIPS as in the StyleRF author's code) and the measured "Original Videos" row."""
    d = f"{ROOT}/metrics_consistency/orbit"
    gt = [json.load(open(p)) for p in glob.glob(f"{d}/gt_*.json")]
    out = {"gt_ours": [mean(g[k] for g in gt) for k in CONS_KEYS] if gt else None, "n_gt": len(gt)}
    for cond in ("text", "image"):
        out[cond] = {}
        for method, prefix in (("clipgaussian", "cg_default"), ("flare", f"flare_{FLARE}")):
            rows = [json.load(open(p)) for p in glob.glob(f"{d}/{prefix}_*_{cond}_*.json")]
            out[cond][method] = ([mean(r[k] for r in rows) for k in CONS_KEYS], len(rows))
    return out


def fmt_mem(mem):
    return mem.replace("%", "\\%").replace("−", "$-$")


def main():
    global FLARE
    ap = argparse.ArgumentParser()
    ap.add_argument("--flare_variant", default="default")
    ap.add_argument("--suffix", default="", help="appended to the output file names")
    args = ap.parse_args()
    FLARE = args.flare_variant
    os.makedirs(OUT, exist_ok=True)
    t1 = table1()
    tex = [r"\begin{tabular}{lccccc}", r"\toprule",
           r"Method & CLIP-S $\uparrow$ & CLIP-SIM $\uparrow$ & CLIP-F $\uparrow$ & CLIP-CONS $\uparrow$ & Memory size $\downarrow$ \\"]
    md = ["## Table 1 (CLIPGaussian) with FlaRe", "",
          "| Method | CLIP-S ↑ | CLIP-SIM ↑ | CLIP-F ↑ | CLIP-CONS ↑ | Memory size ↓ |", "|---|---|---|---|---|---|"]
    for cond, entries in t1.items():
        best = [max(e[1][i] for e in entries) for i in range(4)]
        tex += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{COND_NAME[cond]}}}}} \\", r"\midrule"]
        md.append(f"| *{COND_NAME[cond]}* | | | | | |")
        for name, vals, mem, kind in entries:
            if kind == "clipgaussian":
                tex.append(r"\cmidrule(lr){1-6}")
            cells_tex = [(rf"\textbf{{{v:.2f}}}" if abs(v - best[i]) < 1e-9 else f"{v:.2f}") for i, v in enumerate(vals)]
            cells_md = [(f"**{v:.2f}**" if abs(v - best[i]) < 1e-9 else f"{v:.2f}") for i, v in enumerate(vals)]
            tex.append(f"{name} & " + " & ".join(cells_tex) + f" & {fmt_mem(mem)} \\\\")
            md.append(f"| {name} | " + " | ".join(cells_md) + f" | {mem} |")
    tex += [r"\bottomrule", r"\end{tabular}"]

    ex = extra_table()
    tex2 = [r"\begin{tabular}{llccccc}", r"\toprule",
            r" & Method & CLIP-C $\uparrow$ & LPIPS $\downarrow$ & SSIM $\uparrow$ & CLIP-S$_{\text{patch}}$ $\uparrow$ & Aesthetic $\uparrow$ \\",
            r"\midrule"]
    md += ["", "## Content preservation and image quality (16 scene/style pairs per condition)", "",
           "| Condition | Method | CLIP-C ↑ | LPIPS ↓ | SSIM ↑ | CLIP-S patch ↑ | Aesthetic ↑ |", "|---|---|---|---|---|---|---|"]
    for cond in ("text", "image"):
        cg, fl = ex[cond]["clipgaussian"], ex[cond]["flare"]
        for k, (label, vals, other) in enumerate((("CLIPGaussian (reproduced)", cg, fl), ("FlaRe (ours)", fl, cg))):
            cells_tex, cells_md = [], []
            for i, (_, _, direction, dec) in enumerate(EXTRA):
                win = direction * (vals[i] - other[i]) > 0
                s = f"{vals[i]:.{dec}f}"
                cells_tex.append(rf"\textbf{{{s}}}" if win else s)
                cells_md.append(f"**{s}**" if win else s)
            first = rf"\multirow{{2}}{{*}}{{{cond.capitalize()}}}" if k == 0 else ""
            tex2.append(f"{first} & {label} & " + " & ".join(cells_tex) + r" \\")
            md.append(f"| {cond} | {label} | " + " | ".join(cells_md) + " |")
        if cond == "text":
            tex2.append(r"\midrule")
    tex2 += [r"\midrule", rf"\multicolumn{{2}}{{l}}{{GT images (reference)}} & -- & -- & -- & -- & {mean([ex['text']['gt_aesthetic'], ex['image']['gt_aesthetic']]):.2f} \\",
             r"\bottomrule", r"\end{tabular}"]
    md.append(f"| – | GT images (reference) | – | – | – | – | {ex['text']['gt_aesthetic']:.2f} |")

    t3 = table3()
    tex3 = [r"\begin{tabular}{lcccc}", r"\toprule",
            r" & \multicolumn{2}{c}{Short-range consistency} & \multicolumn{2}{c}{Long-range consistency} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Model & LPIPS $\downarrow$ & RMSE $\downarrow$ & LPIPS $\downarrow$ & RMSE $\downarrow$ \\", r"\midrule",
            "Original Videos & " + " & ".join(f"{v:.3f}" for v in aggregate.PAPER_T3_ORIGINAL) + r" \\"]
    md += ["", "## Table 3 (CLIPGaussian) with FlaRe: short-/long-range consistency", "",
           "| Model | Short LPIPS ↓ | Short RMSE ↓ | Long LPIPS ↓ | Long RMSE ↓ |", "|---|---|---|---|---|",
           "| Original Videos (paper) | " + " | ".join(f"{v:.3f}" for v in aggregate.PAPER_T3_ORIGINAL) + " |"]
    if t3["gt_ours"]:
        tex3.append("Original Videos (our measurement) & " + " & ".join(f"{v:.3f}" for v in t3["gt_ours"]) + r" \\")
        md.append("| Original Videos (our measurement) | " + " | ".join(f"{v:.3f}" for v in t3["gt_ours"]) + " |")
    for cond in ("text", "image"):
        entries = [(name, list(v), "paper") for name, *v in aggregate.PAPER_T3[cond]]
        for method, label in (("clipgaussian", "CLIPGaussian (reproduced)"), ("flare", "FlaRe (ours)")):
            vals, n = t3[cond][method]
            if n == 16:
                entries.append((label, vals, method))
        best = [min(round(e[1][i], 3) for e in entries) for i in range(4)]  # ties at the printed precision
        tex3 += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{COND_NAME[cond]}}}}} \\", r"\midrule"]
        md.append(f"| *{COND_NAME[cond]}* | | | | |")
        for name, vals, kind in entries:
            if kind == "clipgaussian":
                tex3.append(r"\cmidrule(lr){1-5}")
            tex3.append(f"{name} & " + " & ".join(rf"\textbf{{{v:.3f}}}" if round(v, 3) == best[i] else f"{v:.3f}"
                                                   for i, v in enumerate(vals)) + r" \\")
            md.append(f"| {name} | " + " | ".join(f"**{v:.3f}**" if round(v, 3) == best[i] else f"{v:.3f}"
                                                for i, v in enumerate(vals)) + " |")
    tex3 += [r"\bottomrule", r"\end{tabular}"]
    with open(f"{OUT}/paper_table3{args.suffix}.tex", "w") as f:
        f.write("\n".join(tex3) + "\n")

    with open(f"{OUT}/paper_table1{args.suffix}.tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    with open(f"{OUT}/paper_table_content{args.suffix}.tex", "w") as f:
        f.write("\n".join(tex2) + "\n")
    with open(f"{OUT}/paper_tables{args.suffix}.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
