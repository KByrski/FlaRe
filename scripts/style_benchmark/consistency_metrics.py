#!/usr/bin/env python
"""Short-/long-range consistency of CLIPGaussian Table 3 (Appendix B.1.2: "following the implementation and settings
from StyleRF"): warp frame i to frame i+k (k = 1 short, k = 7 long) with RAFT optical flow and softmax splatting, then
LPIPS (VGG) and RMSE against frame i+k. The per-pair computation reproduces the code posted by the StyleRF/StyleGaussian
author (github.com/Kunhao-Liu/StyleGaussian/issues/5, modified RAFT demo.py):
    images 0-255, InputPadder (multiple of 8, replicate), RAFT raft-things (= torchvision C_T_V1), iters=32;
    tenMetric = mean_c |img1 - backwarp(img2, flow)|; softsplat(img1, flow, (-10 * tenMetric).clip(-10, 10), 'soft');
    mask = splat output summed over channels != 0; lpips_vgg(splat, img2 * mask); rmse = sqrt(mse(splat/255, img2*mask/255))
LPIPS is computed both as posted (0-255 inputs, no normalization: lpips_raw) and on [-1, 1] inputs (lpips); which one
reproduces the "Original Videos" row of Table 3 is decided by calibration. Frames: the renders/ and gt/ of a run in
file order; --frames orbit keeps only frames that form a camera path (NeRF Synthetic test orbit = frames after the
training views; Mip-NeRF 360 = all frames). Writes <out>/<run>.json with means and the number of pairs.
Run with the `gs` environment:
    python consistency_metrics.py --manifests ... --out_dir $ROOT/metrics_consistency [--frames orbit] [--stride 1]
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchmetrics.functional.image.lpips import _NoTrainLpips
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from clip_metrics import digit_sorted, subset_indices

DEV = "cuda"


def load(path):  # RAFT demo.py load_image: uint8 -> float 0-255, (1, 3, H, W)
    return torch.from_numpy(np.array(Image.open(path).convert("RGB")).astype(np.uint8)).permute(2, 0, 1).float()[None].to(DEV)


class InputPadder:  # RAFT core/utils/utils.py, mode 'sintel'
    def __init__(self, dims):
        ht, wd = dims[-2:]
        pad_ht = (((ht // 8) + 1) * 8 - ht) % 8
        pad_wd = (((wd // 8) + 1) * 8 - wd) % 8
        self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, pad_ht // 2, pad_ht - pad_ht // 2]

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode="replicate") for x in inputs]


def backwarp(ten_in, ten_flow):  # softsplat repository helper, as in the posted code
    h, w = ten_flow.shape[2:]
    hor = torch.linspace(-1.0, 1.0, w, device=ten_flow.device).view(1, 1, 1, -1).repeat(1, 1, h, 1)
    ver = torch.linspace(-1.0, 1.0, h, device=ten_flow.device).view(1, 1, -1, 1).repeat(1, 1, 1, w)
    grid = torch.cat([hor, ver], 1)
    flow = torch.cat([ten_flow[:, 0:1] / ((ten_in.shape[3] - 1.0) / 2.0), ten_flow[:, 1:2] / ((ten_in.shape[2] - 1.0) / 2.0)], 1)
    return F.grid_sample(ten_in, (grid + flow).permute(0, 2, 3, 1), mode="bilinear", padding_mode="zeros", align_corners=False)


def splat(ten_in, ten_flow):
    """Forward bilinear splatting (summation) of softsplat's CUDA kernel, in PyTorch."""
    n, c, h, w = ten_in.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=DEV, dtype=torch.float32),
                            torch.arange(w, device=DEV, dtype=torch.float32), indexing="ij")
    fx = (xs + ten_flow[0, 0]).reshape(-1)
    fy = (ys + ten_flow[0, 1]).reshape(-1)
    vals = ten_in[0].reshape(c, -1)
    ok = torch.isfinite(fx) & torch.isfinite(fy)
    fx, fy, vals = fx[ok], fy[ok], vals[:, ok]
    x0, y0 = torch.floor(fx), torch.floor(fy)
    x1, y1 = x0 + 1, y0 + 1
    out = torch.zeros(c, h * w, device=DEV)
    for xi, yi, wt in ((x0, y0, (x1 - fx) * (y1 - fy)), (x1, y0, (fx - x0) * (y1 - fy)),
                       (x0, y1, (x1 - fx) * (fy - y0)), (x1, y1, (fx - x0) * (fy - y0))):
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        idx = (yi[inside] * w + xi[inside]).long()
        out.index_add_(1, idx, vals[:, inside] * wt[inside])
    return out.view(1, c, h, w)


def softsplat_soft(ten_in, ten_flow, ten_metric):  # softsplat(strMode='soft')
    ten_in = torch.cat([ten_in * ten_metric.exp(), ten_metric.exp()], 1)
    out = splat(ten_in, ten_flow)
    return out[:, :-1] / (out[:, -1:] + 0.0000001)


class Consistency:
    def __init__(self):
        self.raft = raft_large(weights=Raft_Large_Weights.C_T_V1).to(DEV).eval()
        self.lpips_net = _NoTrainLpips(net="vgg").to(DEV).eval()

    @torch.no_grad()
    def pair(self, image1, image2):
        image1, image2 = InputPadder(image1.shape).pad(image1, image2)
        # torchvision RAFT takes [-1, 1] inputs (original RAFT: 2 * (x / 255) - 1 inside the model)
        flow_up = self.raft(2 * (image1 / 255.0) - 1, 2 * (image2 / 255.0) - 1, num_flow_updates=32)[-1]
        metric = F.l1_loss(image1, backwarp(image2, flow_up), reduction="none").mean([1], True)
        alpha = 10
        soft = softsplat_soft(image1, flow_up, (-alpha * metric).clip(-alpha, alpha))
        mask = torch.where(soft.sum(1, keepdim=True) == 0.0, 0.0, 1.0)
        target = image2 * mask
        lpips_raw = float(self.lpips_net(soft, target, normalize=False).mean())  # as posted: 0-255 inputs
        lpips = float(self.lpips_net(soft / 127.5 - 1, target / 127.5 - 1, normalize=False).mean())
        rmse = float(torch.sqrt(F.mse_loss(soft / 255.0, target / 255.0, reduction="mean")))
        return lpips, lpips_raw, rmse


def frames_of(entry, files, mode):
    if mode == "all":
        return files
    scene = entry["scene"]
    if scene in ("lego", "hotdog"):  # 3DGS order without --eval: training views, then the test orbit
        n_train = int(next(s for s in entry["subsets"] if s.startswith("blender_test:")).split(":")[1])
        return [files[i] for i in subset_indices(f"blender_test:{n_train}", len(files))]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--frames", default="orbit", choices=["orbit", "all"])
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th start frame i")
    ap.add_argument("--which", default="render", choices=["render", "gt"], help="gt = the 'Original Videos' row")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cons = Consistency()
    for manifest in args.manifests:
        entry = json.loads(open(manifest).readline())
        name = os.path.basename(manifest)[:-len(".jsonl")]
        if args.which == "gt":
            name = f"gt_{entry['scene']}"
        out = os.path.join(args.out_dir, f"{name}.json")
        if os.path.exists(out):
            continue
        folder = entry[args.which if args.which == "gt" else "render"]
        files = frames_of(entry, digit_sorted(f for f in os.listdir(folder) if f.endswith(".png")), args.frames)
        result = {k: entry.get(k) for k in ("method", "variant", "scene", "cond", "style")} if args.which == "render" \
            else {"method": "gt", "scene": entry["scene"]}
        for label, k in (("short", 1), ("long", 7)):
            vals = []
            for i in range(0, len(files) - k, args.stride):
                vals.append(cons.pair(load(os.path.join(folder, files[i])), load(os.path.join(folder, files[i + k]))))
            arr = np.array(vals)
            result.update({f"{label}_lpips": float(arr[:, 0].mean()), f"{label}_lpips_raw": float(arr[:, 1].mean()),
                           f"{label}_rmse": float(arr[:, 2].mean()), f"{label}_pairs": len(vals)})
        result.update(frames=args.frames, stride=args.stride)
        with open(out, "w") as fh:
            json.dump(result, fh)
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
