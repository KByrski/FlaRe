#!/usr/bin/env python
"""CLIP metrics of CLIPGaussian Table 1 (CLIP-S, CLIP-SIM, CLIP-F, CLIP-CONS) for many runs and protocol variants.

The computation follows the official CLIPGaussian metrics.py (repo root) exactly: CLIP ViT-L/14 from `clip.load`
(fp16 on CUDA), its own preprocess (resize 224 + center crop), images encoded one at a time and L2-normalized,
text prompts composed with the ImageNet templates of CLIPGaussian, files ordered by the digits in their names,
per-pair cosine similarities in fp16 summed into a Python/NumPy float (float64 with NumPy 1.x), results x100:
    CLIP-S    = mean cos(E(render_i), E_style)
    CLIP-SIM  = mean cos(E(render_i) - E(gt_i), E_style - E_text(object_prompt))
    CLIP-F    = 100 * sum cos(E(r_i), E(r_i+1)) / sum cos(E(g_i), E(g_i+1))
    CLIP-CONS = mean cos(E(r_i+k) - E(r_i), E(g_i+k) - E(g_i)), k = 1
Image features are cached per directory (clip_vitl14_<dir>.pt next to it), so protocol variants (views, object prompt,
style image version) reuse them. Run with the CLIPGaussian environment (here: conda env `gs`, NumPy < 2).

    python clip_metrics.py --manifest runs.jsonl --out metrics.jsonl
Manifest lines: {"key": ..., "render": dir, "gt": dir, "style_image": path | null, "style_prompt": str | null,
                 "subsets": ["all", "blender_test:100" | "llff_test:8"], "object_prompts": ["a Photo", ...], ...}
Extra keys (method, scene, ...) are copied into every output row.
"""
import argparse
import json
import os
import sys

import clip
import numpy as np
import torch
from PIL import Image

CLIPGAUSSIAN_REPO = os.environ.get("CLIPGAUSSIAN_REPO", os.path.expanduser("~/style_benchmark/repos/CLIPGaussian"))
sys.path.insert(0, CLIPGAUSSIAN_REPO)
from CLIP import compose_text_with_templates  # noqa: E402  (CLIPGaussian's template list)


def digit_sorted(files):
    return sorted(files, key=lambda f: int("".join(filter(str.isdigit, f))))


class Encoder:
    def __init__(self, device="cuda"):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-L/14", device=device)
        self.text_cache = {}

    @torch.no_grad()
    def image(self, path):
        image = self.preprocess(Image.open(path)).unsqueeze(0).to(self.device)
        feat = self.model.encode_image(image)
        feat /= feat.clone().norm(dim=-1, keepdim=True)
        return feat

    @torch.no_grad()
    def text(self, text):
        if text not in self.text_cache:
            tokens = clip.tokenize(compose_text_with_templates(text)).to(self.device)
            feat = self.model.encode_text(tokens)
            feat = feat.mean(axis=0, keepdim=True)
            feat /= feat.norm(dim=-1, keepdim=True)
            self.text_cache[text] = feat
        return self.text_cache[text]

    def directory(self, directory):
        directory = os.path.abspath(directory)
        cache_path = os.path.join(os.path.dirname(directory), f"clip_vitl14_{os.path.basename(directory)}.pt")
        files = digit_sorted(f for f in os.listdir(directory) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        stamp = {f: os.path.getmtime(os.path.join(directory, f)) for f in files}
        if os.path.exists(cache_path):
            cache = torch.load(cache_path)
            if cache.get("stamp") == stamp:
                return files, cache["features"].to(self.device)
        feats = torch.cat([self.image(os.path.join(directory, f)) for f in files], 0)
        torch.save({"stamp": stamp, "features": feats.cpu()}, cache_path)
        return files, feats


def cos(a, b):
    """Official per-pair score: fp16 cosine similarity moved to NumPy, element 0."""
    return torch.cosine_similarity(a, b, dim=1).cpu().numpy()[0]


def metrics(render, gt, style_feat, object_feat, k=1):
    """render, gt: [N, D] features of the selected frames in order (official file order)."""
    n = render.shape[0]
    style_dir = style_feat - object_feat
    s = sim = 0
    for i in range(n):
        s += cos(render[i:i + 1], style_feat)
        sim += cos(render[i:i + 1] - gt[i:i + 1], style_dir)
    f_r = f_g = cons = 0
    pairs = 0
    for i in range(n - 1):
        f_r += cos(render[i:i + 1], render[i + 1:i + 2])
        f_g += cos(gt[i:i + 1], gt[i + 1:i + 2])
        pairs += 1
    cons_pairs = 0
    for i in range(n - k):
        cons += cos(gt[i + k:i + k + 1] - gt[i:i + 1], render[i + k:i + k + 1] - render[i:i + 1])
        cons_pairs += 1
    return {
        "clip_s": float(100 * s / n),
        "clip_sim": float(100 * sim / n),
        "clip_f": float(100 * (f_r / pairs) / (f_g / pairs)),
        "clip_cons": float(100 * cons / cons_pairs),
        "frames": n,
    }


def subset_indices(spec, n):
    """'all'; 'blender_test:<n_train>' = frames after the training frames (3DGS order without --eval: train then test);
    'llff_test:<hold>' = every hold-th frame of the name-sorted COLMAP list (3DGS --eval split)."""
    if spec == "all":
        return list(range(n))
    kind, _, value = spec.partition(":")
    if kind == "blender_test":
        return list(range(int(value), n))
    if kind == "llff_test":
        return [i for i in range(n) if i % int(value) == 0]
    raise ValueError(f"unknown subset {spec}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    enc = Encoder()
    with open(args.manifest) as f:
        runs = [json.loads(line) for line in f if line.strip()]
    with open(args.out, "w") as out:
        for run in runs:
            r_files, r_feat = enc.directory(run["render"])
            g_files, g_feat = enc.directory(run["gt"])
            if r_files != g_files:
                raise RuntimeError(f"{run['key']}: render and gt file lists differ")
            if run.get("style_image"):
                style_feat = enc.image(run["style_image"])
            else:
                style_feat = enc.text(run["style_prompt"])
            for subset in run["subsets"]:
                idx = subset_indices(subset, len(r_files))
                sel = torch.tensor(idx, device=r_feat.device)
                for obj in run["object_prompts"]:
                    m = metrics(r_feat[sel], g_feat[sel], style_feat, enc.text(obj))
                    m.update({k: v for k, v in run.items() if k not in ("subsets", "object_prompts")})
                    m.update({"subset": subset, "object_prompt": obj})
                    out.write(json.dumps(m) + "\n")
            out.flush()
            print(run["key"], "done", flush=True)


if __name__ == "__main__":
    main()
