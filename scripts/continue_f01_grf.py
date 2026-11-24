"""Continue both fitted-shoe policies to 50k and audit held-out sample efficiency."""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("force_run", type=Path, help="run directory for the F01 force-supervised 5,000–10,000 segment")
parser.add_argument("baseline_run", type=Path, help="motion-only run directory with baseline-eval results")
parser.add_argument("output", type=Path, help="new working directory for checkpoints and held-out metrics")
args = parser.parse_args()

REPO = Path(__file__).resolve().parents[1]
PRIOR = args.force_run.resolve()
BASELINE = args.baseline_run.resolve()
ROOT = args.output.resolve()
TARGET = 50_000
MILESTONES = (7_500, *range(10_000, TARGET + 1, 5_000))
EXPERIMENT = "mshuman700_digital_shoe_tracking"
baseline_status = json.loads((BASELINE / "status.json").read_text(encoding="utf-8"))
baseline_results = json.loads((BASELINE / "baseline-eval/baseline-results.json").read_text(encoding="utf-8"))
original = {run["name"]: run for run in baseline_status["runs"]}
source = json.loads((PRIOR / "status.json").read_text(encoding="utf-8"))
jobs = {run["name"]: run for run in source["runs"]}
assert jobs.keys() == original.keys() == {"Dev3", "FR3"}

# Keep this continuation on the code present when it was queued.
ROOT.mkdir(parents=True)
shutil.copytree(REPO / "src", ROOT / "src", ignore=shutil.ignore_patterns("__pycache__"))
env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           TORCH_COMPILE_DISABLE="1", PYTHONPATH=str(ROOT / "src"))
eval_exe = REPO / ".venv/Scripts/ms-eval.exe"
devnull = subprocess.DEVNULL
flags = subprocess.CREATE_NO_WINDOW
runs = {}
evaluations = [{"name": name, "iteration": step, "state": "queued"}
               for step in MILESTONES for name in jobs]
metrics = []
training = {}
active_eval = None

def publish():
    status = {"supervisor_pid": os.getpid(), "source_status": str(PRIOR / "status.json"),
              "target_iteration": TARGET, "runs": runs, "evaluations": evaluations}
    pending = ROOT / "status.tmp"
    pending.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for attempt in range(12):
        try:
            pending.replace(ROOT / "status.json")
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.1)

def launch(args, log_path):
    with log_path.open("ab") as log:
        return subprocess.Popen(args, cwd=REPO, env=env, stdin=devnull, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=flags)

def log_row(checkpoint, iteration):
    with (checkpoint.parent / "train_log.csv").open(newline="", encoding="utf-8") as stream:
        return next((row for row in csv.DictReader(stream)
                     if row["iteration"] == str(iteration) and row.get("sim_steps")), None)

def checkpoint_at(name, iteration):
    branch = PRIOR / name if iteration <= 10_000 else ROOT / name
    suffix = f"_GRF-{name}" if branch.parent == PRIOR else f"_50k-{name}"
    return next(iter(sorted((branch / "runs" / EXPERIMENT).glob(f"*{suffix}/model_{iteration:06d}.pt"),
                            reverse=True)), None)

def start_training(name, checkpoint, attempt):
    iteration = int(checkpoint.stem.split("_")[-1])
    run_root = ROOT / name / "runs"
    snapshot = run_root / EXPERIMENT / f"source-{iteration}-{attempt}"
    snapshot.mkdir(parents=True)
    shutil.copy2(checkpoint, snapshot / checkpoint.name)
    args = jobs[name]["command"].copy()
    for flag, value in {
        "--log-root": str(run_root),
        "--agent.run-name": f"50k-{name}",
        "--agent.max-iterations": str(TARGET - iteration),
        "--agent.save-interval": "500",
        "--agent.load-run": "^" + re.escape(snapshot.name) + "$",
        "--agent.load-checkpoint": "^" + re.escape(checkpoint.name) + "$",
    }.items():
        args[args.index(flag) + 1] = value
    log = ROOT / name / f"training-attempt-{attempt}.log"
    child = launch(args, log)
    training[name] = child
    runs[name].update(state="running", attempt=attempt, pid=child.pid,
                      source_checkpoint=str(checkpoint), source_iteration=iteration,
                      command=args, log=str(log))
    publish()

def force_metrics(name, record, failed, joint_rmse, baseline_steps, step, sample_count):
    clip = f"{name}_2"
    base = baseline_results[name]["clips"][clip]
    with np.load(record) as rollout, np.load(jobs[name]["held_out_force_reference"]) as plate:
        ids = [Path(label).stem for label in rollout["names"]]
        i = ids.index(clip)
        alive = rollout["alive"][:, i]
        fps = float(rollout["fps"])
        frame = rollout["f"][alive, i] - rollout["clip_start"][i]
        force = rollout["sim_grf_z_n"][alive, i]
        assert np.array_equal(frame, np.arange(len(frame))) and np.isfinite(force).all()
        analog_frames = frame * float(plate["fps"]) / fps
        indices = np.rint(analog_frames).astype(int)
        assert np.allclose(indices, analog_frames, atol=1e-7, rtol=0)
        mask = plate["grf_z_valid"][indices].copy()
        mask[0] = False  # simulator has not taken a step immediately after reset
        error = force - plate["grf_z_n"][indices]
        prefix = round(base["termination_time_s"] * fps) if base["termination_time_s"] else len(frame)
        comparable = len(frame) >= prefix and mask[:prefix].any()
        force_count = int(mask.sum())
        return {
            "shoe": name, "trial": clip, "iteration": step, "sim_transitions_total": sample_count,
            "sim_transitions_since_force_supervision": sample_count - baseline_steps,
            "completed_clip": not failed, "seconds_reached": len(frame) / fps, "clip_seconds": base["clip_length_s"],
            "joint_rmse_deg": joint_rmse, "force_samples_scored": force_count,
            "force_rmse_n_reached_frames": float(np.sqrt(np.mean(error[mask] ** 2))) if force_count else None,
            "force_rmse_n_baseline_window": float(np.sqrt(np.mean(error[:prefix][mask[:prefix]] ** 2))) if comparable else None,
            "peak_sim_force_n": float(force.max()),
        }

def write_metrics():
    pending = ROOT / "sample-efficiency.tmp"
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(sorted(metrics, key=lambda row: (row["iteration"], row["shoe"])))
    pending.replace(ROOT / "sample-efficiency.csv")

base_steps = {}
for name, run in jobs.items():
    out = ROOT / name
    out.mkdir()
    runs[name] = {"state": "waiting_for_iteration_10000", "target_iteration": TARGET}
    base = Path(original[name]["final_checkpoint"])
    base_steps[name] = int(log_row(base, 5000)["sim_steps"])
    record = baseline_results[name]["rollouts"]
    report = baseline_results[name]["clips"][f"{name}_2"]
    metrics.append(force_metrics(
        name, record, not report["completed_clip"], report["joint_rmse_deg_before_termination"],
        base_steps[name], 5000, base_steps[name],
    ))
    (out / "shoe-calibration.json").write_text(json.dumps({"shoe_mount": original[name]["mount"]}), encoding="utf-8")
    early = PRIOR / "comparison-006200"
    early_ck = checkpoint_at(name, 6200)
    if early_ck and (early / f"{name}-rollout.npz").is_file():
        log = (early / f"{name}.log").read_text(encoding="utf-8")
        result = json.loads(log[log.rindex("\n{") + 1:])
        metrics.append(force_metrics(
            name, early / f"{name}-rollout.npz", bool(result["n_failed"]), result["joint_rmse_deg"],
            base_steps[name], 6200, int(log_row(early_ck, 6200)["sim_steps"]),
        ))

write_metrics()
publish()
while True:
    latest = {run["name"]: run for run in json.loads((PRIOR / "status.json").read_text(encoding="utf-8"))["runs"]}
    for name, state in runs.items():
        if state["state"] == "waiting_for_iteration_10000":
            if latest[name]["state"] == "completed":
                start_training(name, Path(latest[name]["final_checkpoint"]), 1)
            elif latest[name]["state"] == "failed":
                state.update(state="failed", error="The original force-supervised training segment failed.")
                publish()
        elif state["state"] == "running" and (code := training[name].poll()) is not None:
            final = checkpoint_at(name, TARGET)
            if code == 0 and final:
                state.update(state="completed", final_checkpoint=str(final), exit_code=code)
            else:
                state.update(state="failed", exit_code=code)
            publish()

    if active_eval is not None:
        task, child, log, record = active_eval
        if (code := child.poll()) is not None:
            if code == 0 and record.is_file():
                try:
                    log_text = log.read_text(encoding="utf-8")
                    result = json.loads(log_text[log_text.rindex("\n{") + 1:])
                    metrics.append(force_metrics(
                        task["name"], record, bool(result["n_failed"]), result["joint_rmse_deg"], base_steps[task["name"]],
                        task["iteration"], task["sim_transitions_total"],
                    ))
                    write_metrics()
                    task.update(state="completed", record=str(record), completed_clip=not bool(result["n_failed"]))
                except (OSError, ValueError, KeyError, AssertionError) as error:
                    task.update(state="failed", error=str(error))
            else:
                task.update(state="failed", exit_code=code)
            active_eval = None
            publish()

    if active_eval is None:
        for task in evaluations:
            if task["state"] != "queued":
                continue
            name, step = task["name"], task["iteration"]
            checkpoint = checkpoint_at(name, step)
            row = log_row(checkpoint, step) if checkpoint else None
            if row is None:
                branch_state = latest[name]["state"] if step <= 10_000 else runs[name]["state"]
                if branch_state in ("failed", "completed"):
                    task.update(state="unavailable")
                    publish()
                continue
            out = ROOT / name / f"held-out-{step:06d}"
            out.mkdir()
            log, record = out / "eval.log", out / "rollout.npz"
            args = [str(eval_exe), "--task", jobs[name]["command"][1], "--checkpoint", str(checkpoint),
                    "--motion-file", jobs[name]["held_out_motion"], "--device", "cuda:0",
                    "--shoe-calibration", str(ROOT / name / "shoe-calibration.json"), "--record", str(record)]
            child = launch(args, log)
            task.update(state="running", pid=child.pid, sim_transitions_total=int(row["sim_steps"]),
                        checkpoint=str(checkpoint), log=str(log))
            active_eval = task, child, log, record
            publish()
            break
    if active_eval is None and all(r["state"] in ("completed", "failed") for r in runs.values()):
        if all(e["state"] not in ("queued", "running") for e in evaluations):
            break
    time.sleep(4)
sys.exit(0 if all(r["state"] == "completed" for r in runs.values()) else 1)