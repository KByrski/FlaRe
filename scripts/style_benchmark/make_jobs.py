#!/usr/bin/env python3
"""Write the GPU job queue of the style benchmark ($STYLE_BENCH_ROOT/jobs/benchmark.tsv) for gpu_queue.py.

Safe to re-run: the queue skips jobs with a done marker and re-reads the file whenever a GPU frees up.
Order = priority: metrics of finished runs, 3DGS white-background bases, FlaRe stylizations alternating with the
default CLIPGaussian runs, CLIPGaussian calibration variants.

CLIPGaussian (official code, CLIPGaussian 3D README): 3DGS @54c035f bases (30k, no --eval, default resolution),
train_style.py --iterations 5000 with the default lambdas, render.py of every camera. Appendix B.2: "Fire" uses
feature_lr 0.02 and lego + "Fire" uses lambda_bg 100 (applied to the fire prompt and the fire image). NeRF Synthetic
objects use --object. Variants: default = black background (README), white = -w (NeRF Synthetic, calibration).

FlaRe: source/render_style.py on the reported (best) checkpoint of the base model (radiance modes from its metadata), CLIPGaussian
loss with the same lambdas, 5000 steps, style optimized and rendered on every camera in the 3DGS order
(--style_camera_split all --render_split all), official output layout, descriptors left as trained
(--zero_conditioning_dim -1). The explicit RGB is optimized with the colour-space step of CLIPGaussian's feature_lr
(0.01; 0.02 for "Fire"); the lambda_bg override of lego + "Fire" is applied as well.

    source scripts/style_benchmark/env.sh && python3 scripts/style_benchmark/make_jobs.py [--flare_variants default,white]
"""
import argparse
import json
import os

E = os.environ
HOME = os.path.expanduser("~")
ROOT = E.get("STYLE_BENCH_ROOT", f"{HOME}/style_benchmark")
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
FLARE_REPO = E.get("FLARE_REPO", os.path.abspath(os.path.join(SCRIPTS, "../..")))
NERF_SYNTHETIC = E.get("NERF_SYNTHETIC", f"{HOME}/Datasets/nerf_synthetic")
MIPNERF360 = E.get("MIPNERF360", f"{HOME}/Datasets/360_v2")
GS_PYTHON = E.get("GS_PYTHON", f"{HOME}/.conda/envs/gs/bin/python")
GS_REPO = E.get("GS_REPO", f"{ROOT}/repos/CLIPGaussian/3D/models/gs")
CG_REPO = E.get("CLIPGAUSSIAN_REPO", f"{ROOT}/repos/CLIPGaussian")

SCENES = ["lego", "garden", "hotdog", "bonsai"]
BLENDER = {"lego", "hotdog"}
# Stylization/evaluation resolution of FlaRe = the CLIPGaussian protocol (3DGS default -r -1: width capped at 1600 px,
# same PIL resize of the full-resolution images), so both methods see the same 128 px patches and GT images. The FlaRe
# base models themselves are trained at the NVS resolution of the paper (garden r=4, bonsai r=2).
FLARE_RESOLUTION = {"lego": 1, "hotdog": 1, "garden": -1, "bonsai": -1}
STYLES = ["fire", "mosaic", "scream", "starry_night"]
PROMPT = {"fire": "Fire", "mosaic": "Mosaic", "starry_night": "Starry Night by Vincent van Gogh",
          "scream": "Scream by Edvard Munch"}
CONDS = ["image", "text"]


def src(scene):
    return f"{NERF_SYNTHETIC}/{scene}" if scene in BLENDER else f"{MIPNERF360}/{scene}"


def q(s):
    return '"' + str(s).replace('"', '\\"') + '"'


def test_subset(scene):
    if scene in BLENDER:
        with open(os.path.join(src(scene), "transforms_train.json")) as f:
            return f"blender_test:{len(json.load(f)['frames'])}"
    return "llff_test:8"


def style_args(cond, style):
    if cond == "image":
        return f" --style_image {q(f'{CG_REPO}/styles/{style}.jpg')}"
    return f" --style_prompt {q(PROMPT[style])}"


def manifest_entries(name, method, variant, scene, cond, style, render, gt):
    base = dict(key=name, method=method, variant=variant, scene=scene, cond=cond, style=style, render=render, gt=gt,
                subsets=["all", test_subset(scene)], object_prompts=["a Photo", f"a {scene}"])
    if cond == "text":
        return [dict(base, style_prompt=PROMPT[style], style_image=None, style_version="prompt")]
    return [dict(base, key=f"{name}:{version}", style_prompt=None, style_image=path, style_version=version)
            for version, path in (("repo", f"{CG_REPO}/styles/{style}.jpg"),
                                  ("zip", f"{ROOT}/styles_zip/styles/{style}.jpg"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flare_variants", default="default")
    ap.add_argument("--cg_variants", default="default,white")
    args = ap.parse_args()
    flare_variants = [v for v in args.flare_variants.split(",") if v]
    cg_variants = [v for v in args.cg_variants.split(",") if v]
    os.makedirs(f"{ROOT}/jobs/manifests", exist_ok=True)
    os.makedirs(f"{ROOT}/metrics", exist_ok=True)

    metric_jobs, base_jobs, flare_jobs, cg_jobs = [], [], [], []

    def add_metrics(run_name, entries):
        manifest = f"{ROOT}/jobs/manifests/{run_name}.jsonl"
        with open(manifest, "w") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")
        metric_jobs.append((f"metrics_{run_name}", [f"{ROOT}/done/{run_name}.ok"], SCRIPTS,
                            f"{q(GS_PYTHON)} clip_metrics.py --manifest {q(manifest)} --out {q(f'{ROOT}/metrics/{run_name}.jsonl')}"))

    if "white" in cg_variants:
        for scene in sorted(BLENDER):
            base_jobs.append((f"base_3dgs_{scene}_white", [], GS_REPO,
                              f"{q(GS_PYTHON)} train.py -s {q(src(scene))} -m {q(f'{ROOT}/bases/3dgs_{scene}_white')}"
                              " -w --save_iterations 30000 --quiet"))

    for variant in flare_variants:
        for scene in SCENES:
            if variant == "white" and scene not in BLENDER:
                continue
            for cond in CONDS:
                for style in STYLES:
                    name = f"flare_{variant}_{scene}_{cond}_{style}"
                    out = f"{ROOT}/flare/{variant}/{scene}_{cond}_{style}"
                    pointer = f"{ROOT}/bases/flare_{scene}.model_path"
                    extra = style_args(cond, style)
                    if scene in BLENDER:
                        extra += " --style_object_background"
                    if style == "fire":
                        extra += f" --style_color_lr {2 * 0.01 * 0.28209479177387814}"  # feature_lr 0.02 for "Fire"
                    if style == "fire" and scene == "lego":
                        extra += " --lambda_bg 100"
                    if variant == "white":
                        extra += " --bg_color_R 1 --bg_color_G 1 --bg_color_B 1"
                    command = (f"source {q(f'{SCRIPTS}/env.sh')} && rm -rf {q(out)} && "
                               f"flare_py source/render_style.py --source_path {q(src(scene))} "
                               f"--checkpoint \"$(cat {q(pointer)})/checkpoints/best.checkpoint\" --output_path {q(out)} "
                               f"--resolution {FLARE_RESOLUTION[scene]} --style_steps 5000 --style_camera_split all "
                               f"--render_split all --export_layout official --zero_conditioning_dim -1{extra}")
                    flare_jobs.append((name, [f"@{pointer}::stats/evaluation.json"], FLARE_REPO, command))
                    add_metrics(name, manifest_entries(name, "flare", variant, scene, cond, style,
                                                       f"{out}/renders", f"{out}/gt"))

    for variant in cg_variants:
        for scene in SCENES:
            if variant == "white" and scene not in BLENDER:
                continue
            for cond in CONDS:
                for style in STYLES:
                    name = f"cg_{variant}_{scene}_{cond}_{style}"
                    base = f"{ROOT}/bases/3dgs_{scene}" + ("_white" if variant == "white" else "")
                    ply = f"{base}/point_cloud/iteration_30000/point_cloud.ply"
                    out = f"{ROOT}/clipgaussian/{variant}/{scene}_{cond}_{style}"
                    extra = (" -w" if variant == "white" else "") + style_args(cond, style)
                    if scene in BLENDER:
                        extra += " --object"
                    if style == "fire":
                        extra += " --feature_lr 0.02"
                    if style == "fire" and scene == "lego":
                        extra += " --lambda_bg 100"
                    # M360 at 1600 px does not fit a 24 GB GPU with the precomputed VGG features on the GPU: run the
                    # unchanged train_style.py through a wrapper that keeps those features in host memory
                    trainer = "train_style.py" if scene in BLENDER else (
                        f"{q(f'{SCRIPTS}/cg_train_style_lowmem.py')}")
                    prefix = "" if scene in BLENDER else "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    command = (f"rm -rf {q(out)} && {prefix}{q(GS_PYTHON)} {trainer} -s {q(src(scene))} -m {q(out)} "
                               f"--ply_path {q(ply)} --iterations 5000{extra} && "
                               f"{q(GS_PYTHON)} models/gs/render.py -m {q(out)} --skip_test")
                    cg_jobs.append((name, [ply], f"{CG_REPO}/3D", command))
                    render_root = f"{out}/train/ours_5000"
                    add_metrics(name, manifest_entries(name, "clipgaussian", variant, scene, cond, style,
                                                       f"{render_root}/renders", f"{render_root}/gt"))

    # cross-check of clip_metrics.py with the official CLIPGaussian metrics.py (all frames, "a Photo", repo style)
    check_jobs = []
    for run, cond, style, root in (
            ("cg_default_lego_image_fire", "image", "fire", f"{ROOT}/clipgaussian/default/lego_image_fire/train/ours_5000"),
            ("cg_default_lego_text_fire", "text", "fire", f"{ROOT}/clipgaussian/default/lego_text_fire/train/ours_5000"),
            ("flare_default_lego_image_mosaic", "image", "mosaic", f"{ROOT}/flare/default/lego_image_mosaic")):
        if not run.startswith("flare_") or "default" in flare_variants:
            check_jobs.append((f"official_metrics_{run}", [f"{ROOT}/done/{run}.ok"], CG_REPO,
                               f"{q(GS_PYTHON)} metrics.py --gt {q(root + '/gt')} --render {q(root + '/renders')}"
                               f"{style_args(cond, style)} > {q(f'{ROOT}/metrics/official_{run}.txt')}"))

    # NeRF Synthetic stylizations re-rendered on a white background (render only, after everything else): FlaRe from
    # styled_model.checkpoint with the radiance modes of its base model; CLIPGaussian through a separate model folder
    # (cfg_args copy + link to the stylized Gaussians) so render.py -w does not overwrite the evaluated renders.
    white_jobs = []
    for scene in sorted(BLENDER):
        for cond in CONDS:
            for style in STYLES:
                pair = f"{scene}_{cond}_{style}"
                if "default" in flare_variants:
                    run = f"{ROOT}/flare/default/{pair}"
                    pointer = f"{ROOT}/bases/flare_{scene}.model_path"
                    white_jobs.append((f"whitebg_flare_{pair}", [f"{ROOT}/done/flare_default_{pair}.ok"], FLARE_REPO,
                        f"source {q(f'{SCRIPTS}/env.sh')} && rm -rf {q(run + '/white_bg')} && flare_py source/render_style.py "
                        f"--source_path {q(src(scene))} --checkpoint {q(run + '/style_optimization/styled_model.checkpoint')} "
                        f"--metadata_checkpoint \"$(cat {q(pointer)})/checkpoints/best.checkpoint\" "
                        f"--output_path {q(run + '/white_bg')} --resolution 1 --render_split all --export_layout official "
                        f"--zero_conditioning_dim -1 --bg_color_R 1 --bg_color_G 1 --bg_color_B 1"))
                if "default" in cg_variants:
                    run = f"{ROOT}/clipgaussian/default/{pair}"
                    view = f"{ROOT}/clipgaussian/whitebg_render/{pair}"
                    white_jobs.append((f"whitebg_cg_{pair}", [f"{ROOT}/done/cg_default_{pair}.ok"], f"{CG_REPO}/3D",
                        f"rm -rf {q(view)} && mkdir -p {q(view)} && cp {q(run + '/cfg_args')} {q(view + '/')} && "
                        f"ln -s {q(run + '/point_cloud')} {q(view + '/point_cloud')} && "
                        f"{q(GS_PYTHON)} models/gs/render.py -m {q(view)} -w --skip_test"))

    path = f"{ROOT}/jobs/benchmark.tsv"
    with open(path + ".tmp", "w") as f:
        f.write("# generated by scripts/style_benchmark/make_jobs.py\n")
        # FlaRe and the default CLIPGaussian runs alternate so both methods progress; calibration variants last
        cg_default = [j for j in cg_jobs if j[0].startswith("cg_default_")]
        cg_other = [j for j in cg_jobs if not j[0].startswith("cg_default_")]
        mixed = [j for pair in zip(flare_jobs, cg_default) for j in pair]
        mixed += flare_jobs[len(cg_default):] + cg_default[len(flare_jobs):]
        for name, requires, workdir, command in metric_jobs + check_jobs + base_jobs + mixed + cg_other + white_jobs:
            f.write(f"{name}\t{','.join(requires) or '-'}\t{workdir}\t{command}\n")
    os.replace(path + ".tmp", path)
    print(f"{path}: {len(metric_jobs)} metrics, {len(base_jobs)} bases, {len(flare_jobs)} FlaRe, {len(cg_jobs)} CLIPGaussian")


if __name__ == "__main__":
    main()
