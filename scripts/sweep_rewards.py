"""Run and evaluate a curated biomechanics reward sweep for digital-shoe tracking."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
TASK = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed"
TRAIN_MOTION = REPO / "data/f01_contact_multiclip/2026-11-24_11-46-04/Dev3-train.txt"
HELD_OUT_MOTION = REPO / "data/f01_contact_multiclip/2026-11-24_11-46-04/held-out/Dev3_2.npz"
SHOE_MOUNT = {
    "right_artifact": str(REPO / "logs/f01-contact-scratch/2026-11-24_09-20-49/Dev3/shoe/digital_shoe_right.json"),
    "left_artifact": str(REPO / "logs/f01-contact-scratch/2026-11-24_09-20-49/Dev3/shoe/digital_shoe.json"),
    "right_pitch_deg": 2.0,
    "left_pitch_deg": 2.0,
    "right_offset_m": (-0.0125, 0.0, 0.0),
    "left_offset_m": (-0.0125, 0.0, 0.0),
}


@dataclass(frozen=True)
class SweepArm:
    name: str
    hypothesis: str
    flags: tuple[str, ...]


# Curated non-grid sweep probing force amplitude, spike-tail gradient, step-averaged Fz,
# velocity kernel width, muscle compliance, and pose-vs-GRF balance.
ARMS: tuple[SweepArm, ...] = (
    SweepArm(
        name="baseline",
        hypothesis="Control: default 3D GRF + Forward Speed weights",
        flags=(),
    ),
    SweepArm(
        name="force_heavy",
        hypothesis="Boost 3D GRF and forward-speed weights strongly over pose",
        flags=(
            "--env.rewards.mimic-grf.weight", "2.0",
            "--env.rewards.mimic-grf-xy.weight", "2.0",
            "--env.rewards.mimic-forward-speed.weight", "1.5",
        ),
    ),
    SweepArm(
        name="stepavg_antispike",
        hypothesis="Score 10 ms step-averaged Fz + wide spike tail (strong gradient on 2-4 kN slams)",
        flags=(
            "--env.rewards.mimic-grf.weight", "2.0",
            "--env.rewards.mimic-grf.params.step-avg", "True",
            "--env.rewards.mimic-grf.params.scale-bw", "0.3",
            "--env.rewards.mimic-grf.params.wide-bw", "2.0",
            "--env.rewards.mimic-grf-xy.weight", "2.0",
            "--env.rewards.mimic-grf-xy.params.scale-bw", "0.2",
            "--env.rewards.mimic-grf-xy.params.wide-bw", "1.5",
            "--env.rewards.mimic-forward-speed.weight", "1.5",
        ),
    ),
    SweepArm(
        name="vel_unclamped",
        hypothesis="Revive vanished root_vel/qvel signals + step-averaged anti-spike GRF",
        flags=(
            "--env.rewards.mimic-grf.weight", "2.0",
            "--env.rewards.mimic-grf.params.step-avg", "True",
            "--env.rewards.mimic-grf.params.scale-bw", "0.3",
            "--env.rewards.mimic-grf.params.wide-bw", "2.0",
            "--env.rewards.mimic-grf-xy.weight", "2.0",
            "--env.rewards.mimic-grf-xy.params.scale-bw", "0.2",
            "--env.rewards.mimic-grf-xy.params.wide-bw", "1.5",
            "--env.rewards.mimic-forward-speed.weight", "1.5",
            "--env.rewards.mimic-root-vel.weight", "1.5",
            "--env.rewards.mimic-root-vel.params.w-exp", "1.5",
            "--env.rewards.mimic-qvel.params.w-exp", "0.5",
        ),
    ),
    SweepArm(
        name="compliant_effort",
        hypothesis="Add muscle effort regularization to damp stiff landing impacts and co-contraction",
        flags=(
            "--env.rewards.mimic-grf.weight", "2.0",
            "--env.rewards.mimic-grf.params.step-avg", "True",
            "--env.rewards.mimic-grf.params.scale-bw", "0.3",
            "--env.rewards.mimic-grf.params.wide-bw", "2.0",
            "--env.rewards.mimic-grf-xy.weight", "2.0",
            "--env.rewards.mimic-grf-xy.params.scale-bw", "0.2",
            "--env.rewards.mimic-grf-xy.params.wide-bw", "1.5",
            "--env.rewards.mimic-forward-speed.weight", "1.5",
            "--env.rewards.muscle-effort.weight", "0.35",
            "--env.rewards.muscle-effort.params.w-exp", "3.0",
        ),
    ),
    SweepArm(
        name="grf_dominant",
        hypothesis="Loosen rigid rpos pose tracking and prioritize 3D kinetic forces + compliance",
        flags=(
            "--env.rewards.mimic-rpos.weight", "3.5",
            "--env.rewards.mimic-grf.weight", "3.0",
            "--env.rewards.mimic-grf.params.step-avg", "True",
            "--env.rewards.mimic-grf.params.scale-bw", "0.25",
            "--env.rewards.mimic-grf.params.wide-bw", "2.0",
            "--env.rewards.mimic-grf-xy.weight", "2.5",
            "--env.rewards.mimic-grf-xy.params.scale-bw", "0.18",
            "--env.rewards.mimic-grf-xy.params.wide-bw", "1.5",
            "--env.rewards.mimic-forward-speed.weight", "1.5",
            "--env.rewards.muscle-effort.weight", "0.25",
        ),
    ),
    SweepArm(
        name="kinematics_speed",
        hypothesis="Tighten joint/root tracking + velocity width alongside anti-spike 3D GRF",
        flags=(
            "--env.rewards.mimic-qpos.weight", "2.0",
            "--env.rewards.mimic-root-pos.weight", "1.5",
            "--env.rewards.mimic-root-vel.params.w-exp", "2.0",
            "--env.rewards.mimic-forward-speed.weight", "2.0",
            "--env.rewards.mimic-grf.weight", "1.5",
            "--env.rewards.mimic-grf.params.step-avg", "True",
            "--env.rewards.mimic-grf.params.wide-bw", "2.0",
            "--env.rewards.mimic-grf-xy.weight", "1.5",
            "--env.rewards.mimic-grf-xy.params.wide-bw", "1.5",
        ),
    ),
)


def base_train_cmd(arm: SweepArm, out_root: Path, args) -> list[str]:
    train_exe = REPO / ".venv/Scripts/train.exe"
    return [
        str(train_exe), TASK,
        "--log-root", str(out_root / arm.name / "runs"),
        "--agent.run-name", arm.name,
        "--env.commands.motion.motion-file", str(TRAIN_MOTION),
        "--env.scene.num-envs", str(args.num_envs),
        "--env.commands.motion.compile", "False",
        "--env.commands.motion.bin-fix", "True",
        "--agent.seed", str(args.seed),
        "--agent.max-iterations", str(args.iters),
        "--agent.log-interval", "25",
        "--agent.save-interval", str(args.save_interval),
        "--agent.compile", "False",
        "--agent.wm-hidden", "(512,512,512)",
        "--agent.enc-hidden", "(512,256,128)",
        "--agent.dec-hidden", "(512,256,128)",
        "--agent.critic-hidden", "(256,128)",
        "--agent.wm-window", "4",
        "--agent.wm-batches", "8",
        "--agent.wm-batch", str(args.wm_batch),
        "--agent.wm-only-iters", "200",
        "--agent.wm-structured", "True",
        "--agent.wm-mirror", "0.5",
        "--agent.wm-contact-head", "True",
        "--agent.contact-head-hidden", "(256,256)",
        "--agent.contact-loss-weight", "1.0",
        "--agent.pi-batch", str(args.pi_batch),
        "--agent.pi-ema", "0.995",
        "--agent.utd", str(args.utd),
        "--agent.buffer-steps", "500",
        "--agent.horizon", "16",
        "--agent.collect-graph", "True",
        "--agent.no-sync", "True",
        "--agent.fused-adam", "True",
        "--agent.empty-cache", "False",
        "--agent.remat-imagination", "False",
        "--agent.cuda-graph", "True",
        "--env.commands.motion.shoes.left-artifact", SHOE_MOUNT["left_artifact"],
        "--env.commands.motion.shoes.left-pitch-deg", str(SHOE_MOUNT["left_pitch_deg"]),
        "--env.commands.motion.shoes.left-offset-m", "(-0.0125,0.0,0.0)",
        "--env.commands.motion.shoes.right-artifact", SHOE_MOUNT["right_artifact"],
        "--env.commands.motion.shoes.right-pitch-deg", str(SHOE_MOUNT["right_pitch_deg"]),
        "--env.commands.motion.shoes.right-offset-m", "(-0.0125,0.0,0.0)",
        *arm.flags,
    ]


def link_tensorboard(arm: SweepArm, out_root: Path, stamp: str) -> None:
    tb_view = REPO / "logs/tensorboard/runs"
    events = sorted((out_root / arm.name / "runs").glob("*/*/events.out.tfevents.*"))
    if not events:
        return
    dest = tb_view / f"Sweep {arm.name} ({stamp})"
    dest.mkdir(parents=True, exist_ok=True)
    for ev in events:
        target = dest / ev.name
        if not target.exists():
            target.hardlink_to(ev)


def _eval_ckpt_list(label: str, ckpts: list[Path], env, runner, plate) -> list[dict]:
    u, cmd = env.unwrapped, runner.cmd
    m, fps = cmd.motion, 1.0 / u.step_dt
    q_adr = torch.cat((cmd._free_q, cmd.robot.indexing.joint_q_adr.long()))
    rows: list[dict] = []
    for ckpt in ckpts:
        it = int(ckpt.stem.split("_")[-1])
        runner.load(str(ckpt))
        obs = TensorDict(u.reset(env_ids=torch.arange(1, device=u.device))[0], batch_size=[1])
        policy = runner.get_inference_policy()
        done, ret, failed = False, 0.0, False
        qs, fzs, fxyzs, acts, fs = [], [], [], [], []
        j_sq, n_ok = 0.0, 0.0
        with torch.no_grad():
            while not done:
                qpos = u.sim.data.qpos[0, q_adr].clone()
                qpos[:3] -= u.scene.env_origins[0]
                qs.append(qpos.cpu())
                fs.append(int(cmd.f[0]))
                fzs.append(cmd.shoe_contact.touch[0, ::2].cpu().clone())
                fxyzs.append(cmd.shoe_contact.step_force_xyz()[0].cpu().clone())
                acts.append(u.sim.data.act[0, cmd._act_adr].cpu().clone())
                obs, rew, dones, _ = env.step(policy(obs))
                ret += float(rew[0])
                done = bool(dones[0])
                failed = bool(u.reset_terminated[0])
                if not done:
                    cur_q = u.sim.data.qpos[0, cmd._q_adr]
                    j_sq += float(((cur_q - m.q[cmd.f[0]]) ** 2).mean())
                    n_ok += 1.0
        T = len(fs)
        qpos = torch.stack(qs).numpy()
        fz = torch.stack(fzs).numpy()
        fxyz = torch.stack(fxyzs).numpy()
        act = torch.stack(acts).numpy()
        frame = np.array(fs) - int(m.clip_start[0])
        ref_p = m.root_p[:T].cpu().numpy()
        vx = float(np.gradient(qpos[:, 0], 1.0 / fps).mean()) if T > 2 else 0.0
        rvx = float(np.gradient(ref_p[:, 0], 1.0 / fps).mean()) if T > 2 else 0.0
        indices = np.rint(frame * float(plate["fps"]) / fps).astype(int)
        mask = plate["grf_z_valid"][indices].copy()
        mask[0] = False
        ref_xyz = plate["grf_xyz_n"][indices]
        fz_sub = float(np.sqrt(np.mean((fz[mask] - ref_xyz[..., 2][mask]) ** 2))) if mask.any() else float("nan")
        fz_avg = float(np.sqrt(np.mean((fxyz[..., 2][mask] - ref_xyz[..., 2][mask]) ** 2))) if mask.any() else float("nan")
        fx = float(np.sqrt(np.mean((fxyz[..., 0][mask] - ref_xyz[..., 0][mask]) ** 2))) if mask.any() else float("nan")
        fy = float(np.sqrt(np.mean((fxyz[..., 1][mask] - ref_xyz[..., 1][mask]) ** 2))) if mask.any() else float("nan")
        rows.append({
            "arm": label,
            "iteration": it,
            "completed": not failed,
            "seconds": round(T / fps, 2),
            "completed_pct": round(T / 599.0 * 100.0, 1),
            "norm_return": round(ret / (float(m.clip_len[0] - 1) * cmd.max_step_reward), 4),
            "joint_rmse_deg": round(float(np.degrees(np.sqrt(j_sq / max(n_ok, 1.0)))), 2),
            "vx_mps": round(vx, 3),
            "ref_vx_mps": round(rvx, 3),
            "fz_substep_rmse_n": round(fz_sub, 1),
            "fz_avg_rmse_n": round(fz_avg, 1),
            "fx_rmse_n": round(fx, 1),
            "fy_rmse_n": round(fy, 1),
            "peak_fz_n": round(float(fxyz[1:, :, 2].max()) if T > 1 else 0.0, 1),
            "mean_act": round(float(act.mean()), 4),
        })
    return rows


def eval_targets(targets: list[tuple[str, list[Path]]]) -> list[dict]:
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build

    env, runner = build(TASK, str(HELD_OUT_MOTION), "cuda:0", shoe_mount=SHOE_MOUNT)
    plate = np.load(HELD_OUT_MOTION)
    rows: list[dict] = []
    try:
        for label, ckpts in targets:
            if ckpts:
                rows.extend(_eval_ckpt_list(label, ckpts, env, runner, plate))
    finally:
        env.close()
    return rows


def write_summary(rows: list[dict], csv_path: Path, header: str) -> None:
    if not rows:
        return
    ordered = sorted(rows, key=lambda r: (-r["seconds"], r["fz_avg_rmse_n"], r["fx_rmse_n"]))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    print(f"\n{header} -> {csv_path} ({len(ordered)} checkpoints):", flush=True)
    for r in ordered[:15]:
        print(
            f"  {r['arm']:18s} it={r['iteration']:5d} | {r['seconds']:4.2f}s ({r['completed_pct']:5.1f}%) "
            f"ret={r['norm_return']:.4f} j={r['joint_rmse_deg']:5.2f}deg vx={r['vx_mps']:.2f} | "
            f"fz_avg={r['fz_avg_rmse_n']:5.1f}N fz_sub={r['fz_substep_rmse_n']:5.1f}N "
            f"fx={r['fx_rmse_n']:5.1f}N fy={r['fy_rmse_n']:5.1f}N peak_fz={r['peak_fz_n']:6.1f}N act={r['mean_act']:.3f}",
            flush=True,
        )


def wait_for_pid(pid: int) -> None:
    if sys.platform == "win32":
        import ctypes

        SYNCHRONIZE = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if handle:
            try:
                ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
            return
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(15)


def active_train_pids() -> list[int]:
    if sys.platform != "win32":
        return []
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", "(Get-Process train -ErrorAction SilentlyContinue).Id"],
        text=True,
    ).strip()
    return [int(x) for x in out.splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", default="all", help="comma-separated arm names, or 'all'")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--utd", type=float, default=2.4)
    ap.add_argument("--wm-batch", type=int, default=2048)
    ap.add_argument("--pi-batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--wait-pid", type=int, default=0, help="wait for this PID to exit before evaluating/starting")
    ap.add_argument("--wait-gpu", action="store_true", help="wait for active train.exe processes before starting")
    ap.add_argument("--eval-run", type=Path, default=None, help="evaluate this existing run dir before starting the sweep")
    ap.add_argument("--allow-concurrent", action="store_true", help="launch even if another train.exe is running")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    by_name = {a.name: a for a in ARMS}
    selected = list(ARMS) if args.arms == "all" else [by_name[n.strip()] for n in args.arms.split(",")]
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_root = (args.out_root or REPO / "logs/f01-reward-sweep" / stamp).resolve()

    if args.dry_run:
        for arm in selected:
            print(f"[{arm.name}] {arm.hypothesis}\n  {' '.join(arm.flags) or '(defaults)'}")
        return

    out_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    if not args.eval_only:
        if args.wait_pid > 0:
            print(f"Waiting for PID {args.wait_pid} to finish...", flush=True)
            wait_for_pid(args.wait_pid)
        pids = active_train_pids()
        if pids and args.wait_gpu:
            print(f"Waiting for active train processes {pids} to finish...", flush=True)
            for p in pids:
                wait_for_pid(p)
        elif pids and not args.allow_concurrent:
            raise RuntimeError(f"Active train.exe running (PIDs {pids}); pass --wait-gpu or --wait-pid to queue cleanly.")

        if args.eval_run is not None:
            pre_ckpts = sorted(args.eval_run.glob("model_*.pt"))
            pre_rows = eval_targets([(args.eval_run.name, pre_ckpts)])
            write_summary(pre_rows, out_root / "pre_eval.csv", "Pre-sweep held-out evaluation")
            all_rows.extend(pre_rows)

        env = dict(os.environ, PYTHONUNBUFFERED="1")
        for idx, arm in enumerate(selected, 1):
            print(f"\n=== [{idx}/{len(selected)}] {arm.name}: {arm.hypothesis} ===", flush=True)
            cmd = base_train_cmd(arm, out_root, args)
            log_path = out_root / f"{arm.name}.log"
            with log_path.open("w", encoding="utf-8") as fh:
                proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
                linked = False
                while proc.poll() is None:
                    if not linked:
                        link_tensorboard(arm, out_root, stamp)
                        linked = bool(list((out_root / arm.name / "runs").glob("*/*/events.out.tfevents.*")))
                    time.sleep(10)
                link_tensorboard(arm, out_root, stamp)
                if proc.returncode != 0:
                    raise RuntimeError(f"Arm {arm.name} failed (exit {proc.returncode}); see {log_path}")
            ckpts = sorted((out_root / arm.name / "runs").glob("*/*/model_*.pt"))
            all_rows.extend(eval_targets([(arm.name, ckpts)]))
            write_summary(all_rows, out_root / "summary.csv", f"Held-out evaluation after {arm.name}")
        return

    targets = [(arm.name, sorted((out_root / arm.name / "runs").glob("*/*/model_*.pt"))) for arm in selected]
    rows = eval_targets(targets)
    write_summary(rows, out_root / "summary.csv", "Held-out evaluation")


if __name__ == "__main__":
    main()
