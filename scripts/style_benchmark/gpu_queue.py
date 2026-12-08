#!/usr/bin/env python3
"""Run a list of shell jobs on GPUs, one job per GPU at a time.

Jobs file (TSV, '#' comments, re-read whenever a GPU becomes free, so jobs can be appended while the queue runs):
    name <TAB> requires <TAB> workdir <TAB> command
`requires` is '-' or a comma-separated list of paths that must exist before the job may start
('@FILE::suffix' = the path stored in FILE joined with suffix).

A GPU is taken only after it has been idle for --idle_seconds: no compute process on it in nvidia-smi and no
other process of this user pinned to it with CUDA_VISIBLE_DEVICES (this covers the gap between two sequential
jobs launched by another script before the next one creates its CUDA context). After one of the queue's own jobs
ends, the next job may start on that GPU immediately.

Logs: <root>/logs/<name>.log. Markers: <root>/done/<name>.ok or <name>.fail; a job without a marker that is not
running is pending, so deleting a marker re-runs the job.
    python3 gpu_queue.py --jobs jobs.tsv --gpus 0,1,2,3
"""
import argparse
import os
import subprocess
import time


def gpu_uuid_to_index():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return {u.strip(): int(i) for i, u in (line.split(",") for line in out.strip().splitlines())}


def busy_gpus(own_pids):
    busy = set()
    mapping = gpu_uuid_to_index()
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    for line in out.strip().splitlines():
        if line.strip():
            busy.add(mapping.get(line.split(",")[0].strip(), -1))
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me or int(pid) in own_pids:
            continue
        try:
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        for kv in env:
            if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                value = kv.split(b"=", 1)[1].decode(errors="ignore")
                if value.isdigit():
                    busy.add(int(value))
    return busy


def requirement_met(req):
    """A path that must exist; '@FILE/suffix' means '<content of FILE>/suffix' (e.g. a model path written later)."""
    req = os.path.expanduser(req)
    if req.startswith("@"):
        pointer, _, suffix = req[1:].partition("::")
        if not os.path.exists(pointer):
            return False
        req = os.path.join(open(pointer).read().strip(), suffix)
    return os.path.exists(req)


def read_jobs(path):
    jobs = []
    for line in open(path):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, requires, workdir, command = line.split("\t", 3)
        req = [] if requires.strip() in ("", "-") else [r for r in requires.split(",") if r]
        jobs.append(dict(name=name, requires=req, workdir=os.path.expanduser(workdir), command=command))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--root", default=os.environ.get("STYLE_BENCH_ROOT", os.path.expanduser("~/style_benchmark")))
    ap.add_argument("--idle_seconds", type=float, default=120)
    ap.add_argument("--poll", type=float, default=15)
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    done_dir, log_dir = os.path.join(args.root, "done"), os.path.join(args.root, "logs")
    os.makedirs(done_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    running = {}  # gpu -> (proc, job, start, logfile)
    idle_since = {g: None for g in gpus}

    def log(msg):
        print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)

    while True:
        for g, (proc, job, t0, fh) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            fh.close()
            dt = time.time() - t0
            marker = os.path.join(done_dir, job["name"] + (".ok" if rc == 0 else ".fail"))
            with open(marker, "w") as f:
                f.write(f"gpu={g} rc={rc} seconds={dt:.1f}\n")
            log(f"[{'done' if rc == 0 else 'FAIL'}] {job['name']} gpu={g} rc={rc} {dt / 60:.1f} min")
            del running[g]
            # the GPU was ours, so the next queued job may start right away (still subject to the busy check)
            idle_since[g] = time.time() - args.idle_seconds

        jobs = read_jobs(args.jobs)
        active = {job["name"] for _, job, _, _ in running.values()}
        pending = [j for j in jobs if j["name"] not in active
                   and not any(os.path.exists(os.path.join(done_dir, j["name"] + ext)) for ext in (".ok", ".fail"))]
        if not pending and not running:
            log("[queue] all jobs finished")
            return

        own = {p.pid for p, *_ in running.values()}
        busy = busy_gpus(own)
        now = time.time()
        for g in gpus:
            if g in running:
                continue
            if g in busy:
                idle_since[g] = None
                continue
            if idle_since[g] is None:
                idle_since[g] = now
            if now - idle_since[g] < args.idle_seconds:
                continue
            ready = [j for j in pending if all(requirement_met(r) for r in j["requires"])]
            if not ready:
                break
            job = ready[0]
            pending.remove(job)
            fh = open(os.path.join(log_dir, job["name"] + ".log"), "w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            proc = subprocess.Popen(["bash", "-c", job["command"]], cwd=job["workdir"], env=env,
                                    stdout=fh, stderr=subprocess.STDOUT)
            running[g] = (proc, job, time.time(), fh)
            log(f"[start] {job['name']} gpu={g}")
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
