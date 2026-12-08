#!/usr/bin/env python3
"""Aggregate CLIP metrics of the style benchmark, calibrate the protocol against CLIPGaussian Table 1, write tables.

Reads $STYLE_BENCH_ROOT/metrics/*.jsonl (clip_metrics.py) and writes $STYLE_BENCH_ROOT/results/:
  calibration.md   reproduced CLIPGaussian under every protocol variant vs. the paper (per condition)
  per_run.csv      every run x variant
  table1.md/.tex   Table 1 of CLIPGaussian with the FlaRe rows (protocol chosen with --protocol or by calibration)

A protocol = background of the NeRF Synthetic runs (default = black / white) x views (all / test) x object prompt of
CLIP-SIM (photo = "a Photo" / name = "a <scene>") x style image version (repo / zip; image condition only).
Mip-NeRF 360 runs exist only with the default background.
Only the reproduced CLIPGaussian runs enter the calibration: it selects the evaluation protocol under which the
reproduction matches the published CLIPGaussian numbers; FlaRe results do not influence the choice.
"""
import argparse
import csv
import glob
import itertools
import json
import os
from statistics import mean

ROOT = os.environ.get("STYLE_BENCH_ROOT", os.path.expanduser("~/style_benchmark"))
METRICS = ("clip_s", "clip_sim", "clip_f", "clip_cons")
HEADER = ("CLIP-S ↑", "CLIP-SIM ↑", "CLIP-F ↑", "CLIP-CONS ↑")
SCENES = ("lego", "hotdog", "garden", "bonsai")
STYLES = ("fire", "mosaic", "scream", "starry_night")
BLENDER = ("lego", "hotdog")

# CLIPGaussian (arXiv 2505.22854v2) Table 1: CLIP-S, CLIP-SIM, CLIP-F, CLIP-CONS, memory size change
PAPER = {
    "text": [("I-GS2GS", 16.80, 12.03, 99.19, 13.53, "−36%"), ("DGE", 17.59, 12.27, 99.31, 12.46, "−5%"),
             ("CLIPGaussian-Light", 23.14, 22.30, 99.17, 8.51, "+0%"), ("CLIPGaussian", 26.86, 26.31, 98.80, 2.34, "+0%")],
    "image": [("StyleGaussian", 63.69, 13.07, 98.87, 1.36, "+0%"), ("SGSST", 66.57, 16.24, 97.54, 0.91, "+0%"),
              ("ABC-GS", 68.68, 16.29, 99.10, 2.11, "+0%"), ("G-Style", 76.94, 24.94, 98.94, 1.31, "+126%"),
              ("CLIPGaussian-Light", 69.27, 17.02, 99.16, 5.26, "+0%"), ("CLIPGaussian", 72.65, 20.72, 98.78, 1.77, "+0%")],
}
PAPER_CG = {cond: rows[-1][1:5] for cond, rows in PAPER.items()}
# CLIPGaussian Table 3 (Appendix B.2.2): short-range LPIPS, RMSE, long-range LPIPS, RMSE (all lower is better)
PAPER_T3_ORIGINAL = (0.053, 0.047, 0.140, 0.123)  # "Original Videos"
PAPER_T3 = {
    "text": [("I-GS2GS", 0.048, 0.043, 0.148, 0.131), ("DGE", 0.055, 0.044, 0.148, 0.120),
             ("CLIPGaussian-Light", 0.051, 0.043, 0.132, 0.117), ("CLIPGaussian", 0.057, 0.051, 0.148, 0.125)],
    "image": [("StyleGaussian", 0.052, 0.061, 0.145, 0.144), ("SGSST", 0.040, 0.050, 0.139, 0.142),
              ("ABC-GS", 0.048, 0.043, 0.141, 0.126), ("G-Style", 0.054, 0.049, 0.145, 0.136),
              ("CLIPGaussian-Light", 0.055, 0.045, 0.139, 0.120), ("CLIPGaussian", 0.064, 0.055, 0.162, 0.132)],
}


def load_rows():
    rows = []
    for path in sorted(glob.glob(f"{ROOT}/metrics/*.jsonl")):
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["views"] = "all" if r["subset"] == "all" else "test"
        r["obj"] = "photo" if r["object_prompt"] == "a Photo" else "name"
    return rows


def select(rows, method, cond, bg, views, obj, version):
    """One row per (scene, style) under a protocol; None if any of the 16 is missing."""
    out = []
    for scene in SCENES:
        variant = bg if scene in BLENDER else "default"
        for style in STYLES:
            match = [r for r in rows if r["method"] == method and r["cond"] == cond and r["variant"] == variant
                     and r["scene"] == scene and r["style"] == style and r["views"] == views and r["obj"] == obj
                     and (cond == "text" or r["style_version"] == version)]
            if len(match) != 1:
                return None
            out.append(match[0])
    return out


def protocols(cond):
    versions = ("repo", "zip") if cond == "image" else ("prompt",)
    return list(itertools.product(("default", "white"), ("all", "test"), ("photo", "name"), versions))


def averages(sel):
    return tuple(mean(r[m] for r in sel) for m in METRICS)


def fmt(values):
    return " | ".join(f"{v:.2f}" for v in values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="", help="bg,views,obj,version (e.g. default,all,photo,repo); default: best calibration")
    args = ap.parse_args()
    rows = load_rows()
    os.makedirs(f"{ROOT}/results", exist_ok=True)

    with open(f"{ROOT}/results/per_run.csv", "w", newline="") as f:
        keys = ["method", "variant", "scene", "cond", "style", "style_version", "views", "obj", "frames"] + list(METRICS)
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: tuple(str(r.get(k)) for k in keys)))

    lines = ["# Calibration: reproduced CLIPGaussian vs. CLIPGaussian Table 1", "",
             "Mean over the 16 scene/style pairs. Δ = reproduced − paper; |Δ|₁ = sum of absolute differences.", ""]
    best = {}
    for cond in ("text", "image"):
        lines += [f"## {cond}-conditioned (paper: {fmt(PAPER_CG[cond])})", "",
                  "| NS background | views | object prompt | style image | " + " | ".join(HEADER) + " | |Δ|₁ |",
                  "|---|---|---|---|---|---|---|---|---|"]
        scored = []
        for proto in protocols(cond):
            sel = select(rows, "clipgaussian", cond, *proto)
            if sel is None:
                continue
            avg = averages(sel)
            dist = sum(abs(a - p) for a, p in zip(avg, PAPER_CG[cond]))
            scored.append((dist, proto, avg))
        for dist, proto, avg in sorted(scored):
            lines.append(f"| {' | '.join(proto)} | {fmt(avg)} | {dist:.2f} |")
        if scored:
            best[cond] = min(scored)[1]
        lines.append("")
    # one protocol for both conditions: minimise the summed distance (text uses the prompt, image a style version)
    joint = []
    for bg, views, obj, version in itertools.product(("default", "white"), ("all", "test"), ("photo", "name"), ("repo", "zip")):
        sel_t = select(rows, "clipgaussian", "text", bg, views, obj, "prompt")
        sel_i = select(rows, "clipgaussian", "image", bg, views, obj, version)
        if sel_t is None or sel_i is None:
            continue
        d = sum(sum(abs(a - p) for a, p in zip(averages(sel), PAPER_CG[c])) for sel, c in ((sel_t, "text"), (sel_i, "image")))
        joint.append((d, (bg, views, obj, version)))
    lines += ["## joint protocol (text + image)", "", "| NS background | views | object prompt | style image | |Δ|₁ text + image |",
              "|---|---|---|---|---|"]
    for d, proto in sorted(joint):
        lines.append(f"| {' | '.join(proto)} | {d:.2f} |")
    lines.append("")
    if joint:
        best_joint = min(joint)[1]
        best = {"text": best_joint[:3] + ("prompt",), "image": best_joint}
    with open(f"{ROOT}/results/calibration.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    table = ["| Method | " + " | ".join(HEADER) + " | Memory size ↓ |", "|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lccccc}", r"\toprule",
           r"Method & CLIP-S $\uparrow$ & CLIP-SIM $\uparrow$ & CLIP-F $\uparrow$ & CLIP-CONS $\uparrow$ & Memory size $\downarrow$ \\"]
    for cond in ("text", "image"):
        if args.protocol:
            proto = tuple(args.protocol.split(","))
            if cond == "text":
                proto = proto[:3] + ("prompt",)
        else:
            proto = best.get(cond)
        table.append(f"| *{cond}-conditioned* | | | | | |")
        tex += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{cond.capitalize()}-conditioned}}}} \\", r"\midrule"]
        for name, *vals, mem in PAPER[cond]:
            table.append(f"| {name} | {fmt(vals)} | {mem} |")
            tex.append(f"{name} & " + " & ".join(f"{v:.2f}" for v in vals) + rf" & {mem.replace('%', chr(92) + '%').replace('−', '$-$')} \\")
        if proto is None:
            continue
        for method, label in (("clipgaussian", "CLIPGaussian (reproduced)"), ("flare", "FlaRe (ours)")):
            sel = select(rows, method, cond, *proto)
            if sel is None:
                table.append(f"| {label} | – | – | – | – | +0% |")
                continue
            avg = averages(sel)
            table.append(f"| {label} | {fmt(avg)} | +0% |")
            tex.append(f"{label} & " + " & ".join(f"{v:.2f}" for v in avg) + r" & +0\% \\")
        table.append(f"| *protocol: {', '.join(proto)}* | | | | | |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(f"{ROOT}/results/table1.md", "w") as f:
        f.write("\n".join(table) + "\n")
    with open(f"{ROOT}/results/table1.tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    print(open(f"{ROOT}/results/calibration.md").read())
    print("\n".join(table))


if __name__ == "__main__":
    main()
