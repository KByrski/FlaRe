#!/usr/bin/env python3
"""Run the NeuralEditor benchmark variants of one scene and store them under <root>/results/<variant>/<scene>/.

Variants: full (texture correction A + view-direction restoration), none (plain refit, no
correction), texture, view, naive (undeformed model, as "Naive Plotting" of NeuralEditor). Renders of the first
variant are saved for figures.

    python3 scripts/neuraleditor/run_scene.py --scene lego [--variants full,none,texture,view,naive] [--rotation -90]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path.home()
# NeuralEditor's mesh_deform.py of these scenes writes the deformed PLY after the `oz` (+90 deg about z) rotation
PLY_ROTATED = {"materials", "mic", "ship"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--root", type=Path, default=HOME / "flare_neuraleditor")
    ap.add_argument("--variants", default="full,none,texture,view,naive")
    ap.add_argument("--rotation", type=float, default=-90.0)
    ap.add_argument("--python", default=os.environ.get("FLARE_PYTHON", sys.executable))
    ap.add_argument("--save_renders", default="full", help="comma-separated variants whose renders are saved")
    ap.add_argument("--extra", default="", help="extra arguments passed to benchmark.py")
    a = ap.parse_args()
    checkpoint = a.root / "bases" / a.scene / "output" / "1" / "checkpoints" / "best.checkpoint"
    deformed = a.root / "blender" / a.scene / f"{a.scene}_deformed.ply"
    scene = HOME / "Datasets" / "nerf_synthetic_neuraleditor" / a.scene
    for variant in a.variants.split(","):
        out = a.root / "results" / variant / a.scene
        command = [a.python, str(REPO / "scripts" / "neuraleditor" / "benchmark.py"), "--checkpoint", str(checkpoint),
                   "--scene", str(scene), "--out_dir", str(out), "--camera_rotation_z", str(a.rotation)]
        if variant != "naive":
            # <correction>[_drop[NN]][_lift]: _drop hides torn primitives (benchmark.py --drop_torn; NN = min wedge
            # ratio in %), _lift keeps the restored view direction above the lowest training camera (--view_min_elevation auto)
            base, lift = (variant[:-len("_lift")], True) if variant.endswith("_lift") else (variant, False)
            correction, _, drop = base.partition("_drop")
            command += ["--deformed_ply", str(deformed), "--appearance_correction", correction]
            if base != correction:
                command += ["--drop_torn", str(int(drop) / 100.0 if drop else 0.0)]
            if lift:
                command += ["--view_min_elevation", "auto"]
            if a.scene in PLY_ROTATED:
                command += ["--deformed_ply_rotation_z", "-90"]
        if variant in a.save_renders.split(","):
            command.append("--save_renders")
        command += a.extra.split()
        print("+", " ".join(command), flush=True)
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
