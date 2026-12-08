#!/usr/bin/env python3
"""Deform a FlaRe editing proxy with NeuralEditor's Blender cages (NeuralEditor benchmark).

NeuralEditor ships, per scene, <scene>.orig.blend, the cage corner files
(init_cage_cos*.npy / deformed_cage_cos*.npy, plus an unused rotate cage) and
mesh_deform.py, which imports <scene>.ply from the working directory, binds it to
the cages (MeshDeform modifier), moves the cages and writes <scene>_deformed.ply
(vertices in the input order, faces triangulated). This script runs that
unchanged pipeline on the FlaRe proxy (export_edit_ply.py) in its own working
directory, so NeuralEditor's own files are never overwritten.

    python3 scripts/neuraleditor/prepare_deformation.py --scene lego \
        --checkpoint <best.checkpoint> --work_dir ~/flare_neuraleditor
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path.home()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--work_dir", type=Path, default=HOME / "flare_neuraleditor")
    ap.add_argument("--neuraleditor_dir", type=Path, default=HOME / "Datasets" / "NeuralEditor")
    ap.add_argument("--blender", type=Path, default=HOME / "blender-3.3.21-linux-x64" / "blender")
    ap.add_argument("--python", default=os.environ.get("FLARE_PYTHON", sys.executable))
    a = ap.parse_args()
    scene = a.scene
    src = a.neuraleditor_dir / scene
    work = a.work_dir / "blender" / scene
    work.mkdir(parents=True, exist_ok=True)
    proxy = a.work_dir / "proxies" / f"{scene}_base.ply"
    proxy.parent.mkdir(parents=True, exist_ok=True)
    if not proxy.exists():
        subprocess.run([a.python, str(REPO / "source" / "export_edit_ply.py"), "--checkpoint", str(a.checkpoint),
                        "--output", str(proxy)], check=True)
    for name in [f"{scene}.orig.blend", "mesh_deform.py"] + [p.name for p in src.glob("*.npy") if "cos" in p.name]:
        shutil.copy(src / name, work / name)
    shutil.copy(proxy, work / f"{scene}.ply")
    for stale in (work / f"{scene}_deformed.ply", work / f"{scene}.npy"):
        if stale.exists():
            stale.unlink()
    log = work / "blender.log"
    # mesh_deform.py reads and writes in the current directory; Blender resolves
    # its arguments against the shell's directory, so change it explicitly.
    command = (f"cd {shlex.quote(str(work))} && {shlex.quote(str(a.blender))} -b "
               f"{shlex.quote(str(work / f'{scene}.orig.blend'))} -P {shlex.quote(str(work / 'mesh_deform.py'))}")
    with open(log, "w") as f:
        subprocess.run(["bash", "-c", command], stdout=f, stderr=subprocess.STDOUT, check=True)
    out = work / f"{scene}_deformed.ply"
    if not out.exists():
        raise SystemExit(f"Blender did not write {out}; see {log}")
    print(f"{scene}: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
