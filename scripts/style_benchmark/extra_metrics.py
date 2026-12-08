#!/usr/bin/env python
"""Additional metrics of the style benchmark (not in CLIPGaussian Table 1), fixed before they were computed for all
runs and reported for every run of both methods:

  clip_c     content: cos(CLIP ViT-L/14(render), CLIP ViT-L/14(GT of the same view)) x 100, all frames      (higher)
  lpips      content: LPIPS (AlexNet, torchmetrics) render vs GT, every 5th frame, full resolution          (lower)
  ssim       content: SSIM of the luminance render vs GT (scikit-image), every 5th frame                    (higher)
  patch_s    style at texture scale: CLIP-S of 32 random 128-px crops per frame taken at full resolution
             (the crops of the training loss), bicubic to 224 px, every 5th frame, x 100                   (higher)
  aesthetic  LAION aesthetic predictor v2 (sac+logos+ava1-l14-linearMSE) on the CLIP ViT-L/14 embedding of the
             rendered frame (official CLIP-S preprocessing), all frames, scale 1-10                         (higher)

CLIP features of renders/GT come from the clip_metrics.py caches (same model and preprocessing as CLIP-S); the style
embedding of patch_s is the one of CLIP-S (repo style image or the prompt with the CLIPGaussian templates).
Writes <out_dir>/<run>.json. Run with the `gs` environment:
    python extra_metrics.py --manifests $ROOT/jobs/manifests/*.jsonl --out_dir $ROOT/metrics_extra
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from clip_metrics import Encoder, digit_sorted

ROOT = os.environ.get("STYLE_BENCH_ROOT", os.path.expanduser("~/style_benchmark"))
AESTHETIC = f"{ROOT}/models/aesthetic/sac+logos+ava1-l14-linearMSE.pth"
STEP = 5
CROPS = 32
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class Aesthetic(torch.nn.Module):
    """improved-aesthetic-predictor MLP (linear layers with dropout, no activation, as in the original code)."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(768, 1024), torch.nn.Dropout(0.2), torch.nn.Linear(1024, 128), torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64), torch.nn.Dropout(0.1), torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x)


def load_rgb(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda"
    enc = Encoder()
    aesthetic = Aesthetic().to(dev).eval()
    aesthetic.load_state_dict(torch.load(AESTHETIC, map_location=dev, weights_only=True))
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev).eval()
    mean, std = CLIP_MEAN.to(dev), CLIP_STD.to(dev)
    for manifest in args.manifests:
        entries = [json.loads(line) for line in open(manifest) if line.strip()]
        entry = next((e for e in entries if e.get("style_version") in ("repo", "prompt")), entries[0])
        name = os.path.basename(manifest)[:-len(".jsonl")]
        out = os.path.join(args.out_dir, f"{name}.json")
        if not os.path.isdir(entry["render"]) or (os.path.exists(out) and not args.force
                                                  and os.path.getmtime(out) > os.path.getmtime(entry["render"])):
            continue
        r_files, r_feat = enc.directory(entry["render"])
        g_files, g_feat = enc.directory(entry["gt"])
        if r_files != g_files:
            raise RuntimeError(f"{name}: render and gt file lists differ")
        r_feat, g_feat = r_feat.float(), g_feat.float()
        style = (enc.image(entry["style_image"]) if entry.get("style_image") else enc.text(entry["style_prompt"])).float()
        with torch.no_grad():
            clip_c = float((r_feat * g_feat).sum(-1).mean())
            aes = float(aesthetic(r_feat).mean())
            aes_gt = float(aesthetic(g_feat).mean())
        gen = torch.Generator().manual_seed(0)
        patch, lp, ss = [], [], []
        for f in digit_sorted(r_files)[::STEP]:
            r = load_rgb(os.path.join(entry["render"], f)).unsqueeze(0).to(dev)
            g = load_rgb(os.path.join(entry["gt"], f)).unsqueeze(0).to(dev)
            h, w = r.shape[-2:]
            ys = torch.randint(0, h - 127, (CROPS,), generator=gen).tolist()
            xs = torch.randint(0, w - 127, (CROPS,), generator=gen).tolist()
            crops = torch.cat([r[..., y:y + 128, x:x + 128] for y, x in zip(ys, xs)])
            crops = F.interpolate(crops, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            with torch.no_grad():
                feat = enc.model.encode_image(((crops - mean) / std).half()).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                patch.append(float((feat @ style.T).mean()))
                lp.append(float(lpips(r.clamp(0, 1), g.clamp(0, 1))))
            lum = lambda x: (0.299 * x[0, 0] + 0.587 * x[0, 1] + 0.114 * x[0, 2]).cpu().numpy()  # noqa: E731
            ss.append(structural_similarity(lum(r), lum(g), data_range=1.0))
        result = {k: entry.get(k) for k in ("method", "variant", "scene", "cond", "style")}
        result.update(clip_c=100 * clip_c, lpips=float(np.mean(lp)), ssim=float(np.mean(ss)),
                      patch_s=100 * float(np.mean(patch)), aesthetic=aes, aesthetic_gt=aes_gt,
                      frames=len(r_files), sampled_frames=len(patch))
        with open(out, "w") as fh:
            json.dump(result, fh)
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
