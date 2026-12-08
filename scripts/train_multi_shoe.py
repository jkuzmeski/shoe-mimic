"""Train or evaluate a multi-shoe (50/50 FR3 + Dev3) passive-MTP policy with the Physical Neural-Sim prior."""

import argparse
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
import yaml

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig, run_train
from mjlab.tasks.registry import load_runner_cls
from muscle_supermimic.tasks.tracking.mdp import rewards as mdp_rewards
from muscle_supermimic.tasks.tracking.mdp.motion import motion_files
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import apply_shoe_mount
from muscle_supermimic.tasks.tracking.scripts.evaluate import _apply_subject_scale_env, build, evaluate

ROOT = Path(__file__).resolve().parents[1]
FR3_CALIBRATION = ROOT / "logs/fr3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
DEV3_CALIBRATION = ROOT / "logs/dev3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
ORIGINAL = ROOT / (
    "logs/rsl_rl/mshuman700_digital_shoe_tracking/2026-11-30_23-57-06_fr3-both-rebalanced-wide1-muon-10k/params"
)
FR3_TRAIN = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23_fr3_both/calibrated_fixed/FR3/train.txt"
FR3_HELD = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23_fr3_both/calibrated_fixed/FR3/held_out.txt"
DEV3_TRAIN = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23/calibrated/Dev3-train.txt"
DEV3_HELD = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23/calibrated/Dev3/held-out/Dev3_2.npz"
TASK = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP"
TASK_METABOLIC = (
    "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP-Metabolic"
)


def combined_mount(fr3_cal: dict, dev3_cal: dict) -> dict:
    return {
        "shoes": [
            {**fr3_cal["shoe_mount"], "name": "FR3", "clip_pattern": "/fr3"},
            {**dev3_cal["shoe_mount"], "name": "Dev3", "clip_pattern": "/dev3"},
        ],
    }


def write_motion_lists(out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    train_list = out / "multi-train.txt"
    held_list = out / "multi-held-out.txt"
    train_clips = motion_files(str(FR3_TRAIN)) + motion_files(str(DEV3_TRAIN))
    held_clips = motion_files(str(FR3_HELD)) + [str(DEV3_HELD.resolve())]
    train_list.write_text("\n".join(str(Path(p).resolve()) for p in train_clips) + "\n", encoding="utf-8")
    held_list.write_text("\n".join(str(Path(p).resolve()) for p in held_clips) + "\n", encoding="utf-8")
    return train_list, held_list


def balance_shoe_clips(train_list: Path, out: Path) -> Path:
    """Select a 1:1 shoe-balanced, trial- and time-window-matched clip list into ``out/multi-train-balanced.txt``."""
    clips = [Path(p) for p in motion_files(str(train_list))]
    by_shoe_trial: dict[tuple[str, str], list[Path]] = {}
    for p in clips:
        norm = str(p).replace("\\", "/").lower()
        shoe = "dev3" if "/dev3/" in norm else "fr3"
        m = re.search(r"_(\d+)$", p.stem)
        trial = m.group(1) if m else "0"
        by_shoe_trial.setdefault((shoe, trial), []).append(p)

    fr3_trials = {t for s, t in by_shoe_trial if s == "fr3"}
    dev3_trials = {t for s, t in by_shoe_trial if s == "dev3"}
    shared_trials = sorted(fr3_trials & dev3_trials)

    def _pick_matched(fr_list: list[Path], dv_list: list[Path]) -> tuple[list[Path], list[Path]]:
        k = min(len(fr_list), len(dv_list))
        fr_by_tag = {p.parent.name: p for p in fr_list}
        dv_by_tag = {p.parent.name: p for p in dv_list}
        common_tags = sorted(set(fr_by_tag) & set(dv_by_tag))
        if len(common_tags) >= k:
            chosen = common_tags[:k]
            return [fr_by_tag[t] for t in chosen], [dv_by_tag[t] for t in chosen]
        idx_f = np.linspace(0, len(fr_list) - 1, k, dtype=int)
        idx_d = np.linspace(0, len(dv_list) - 1, k, dtype=int)
        return [fr_list[i] for i in idx_f], [dv_list[i] for i in idx_d]

    selected: list[Path] = []
    if shared_trials:
        for t in shared_trials:
            fs, ds = _pick_matched(sorted(by_shoe_trial[("fr3", t)]), sorted(by_shoe_trial[("dev3", t)]))
            selected.extend(fs)
            selected.extend(ds)
    else:
        fr_all = sorted(p for (s, _), ps in by_shoe_trial.items() if s == "fr3" for p in ps)
        dv_all = sorted(p for (s, _), ps in by_shoe_trial.items() if s == "dev3" for p in ps)
        fs, ds = _pick_matched(fr_all, dv_all)
        selected.extend(fs)
        selected.extend(ds)

    bal_list = out / "multi-train-balanced.txt"
    bal_list.write_text("\n".join(str(p.resolve()) for p in selected) + "\n", encoding="utf-8")
    n_fr = sum(1 for p in selected if "/fr3/" in str(p).replace("\\", "/").lower())
    n_dv = len(selected) - n_fr
    print(f"[Balance] {len(clips)} -> {len(selected)} clips (FR3={n_fr}, Dev3={n_dv}, shared_trials={shared_trials})", flush=True)
    return bal_list


def evaluate_checkpoint(out: Path, checkpoint: Path, mount: dict, subject_scale: dict, held_list: Path):
    out.mkdir(parents=True, exist_ok=True)
    env_yaml = checkpoint.resolve().parent / "params" / "env.yaml"
    env, runner = build(TASK, str(held_list), "cuda:0", shoe_mount=mount, subject_scale=subject_scale, env_yaml=env_yaml)
    runner.load(str(checkpoint), load_cfg={"actor": True})
    record = out / "holdout-rollout.npz"
    summary = evaluate(env, runner, record=str(record))
    by_shoe = {"FR3": [], "Dev3": []}
    for name, vals in summary.get("per_clip_err", {}).items():
        key = "Dev3" if "dev3" in name.lower() else "FR3"
        by_shoe[key].append((name, vals))
    shoe_summary = {}
    for shoe, items in by_shoe.items():
        if items:
            shoe_summary[shoe] = {
                "clips": [n for n, _ in items],
                "mean_fz_rmse_n": float(np.mean([v["fz_rmse_n"] for _, v in items if "fz_rmse_n" in v])),
                "mean_mpjpe_mm": float(np.mean([v["mpjpe_mm"] for _, v in items if "mpjpe_mm" in v])),
                "mean_return": float(np.mean([summary["per_clip"][n] for n, _ in items])),
            }
    report = {"checkpoint": str(checkpoint.resolve()), "evaluation": summary, "by_shoe": shoe_summary}
    (out / "holdout-metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(shoe_summary, indent=2), flush=True)
    env.close()


def stress_test(cfg, out: Path, steps: int):
    torch.manual_seed(cfg.agent.seed)
    cfg.env.seed = cfg.agent.seed
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg.env, device="cuda:0"))
    runner = load_runner_cls(TASK)(env, asdict(cfg.agent), device="cuda:0")
    runner.init_collection()
    counts = dict.fromkeys(("invalid_transitions", "force_limited_steps", "mtp_stop_steps"), 0)
    for first in range(0, steps, 100):
        stats = {key: [] for key in runner.stats_keys}
        runner.collect(min(100, steps - first), stats)
        for key in counts:
            counts[key] += sum(int(x) for x in stats[key])
        print("Stress test", runner.sim_steps, counts, flush=True)
    max_touch = float(runner.buffer.data["touch1"].amax())
    assert max_touch <= 8 * runner.heads.body_weight_n + 0.1
    assert all(torch.isfinite(x).all() for x in runner.wm.state_dict().values())
    assert runner.wm.inc_norm.count.item() > 0.98 * runner.sim_steps
    loss, _, _ = runner.wm_update()
    assert torch.isfinite(loss)
    report = dict(
        sim_steps=runner.sim_steps, max_touch_n=max_touch, wm_loss=float(loss),
        env_shoe_counts=[int((runner.cmd.env_shoe_id == i).sum()) for i in range(runner.cmd.shoe_contact.num_shoes)],
        **counts,
    )
    (out / "stress-check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--subject-dir",
        type=Path,
        default=None,
        help="Ingested subject directory from scripts/ingest_subject.py (uses subject_scale.json + multi-*.txt)",
    )
    parser.add_argument("--fr3-calibration", type=Path, default=None)
    parser.add_argument("--dev3-calibration", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=8000)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--utd", type=float, default=1.0, help="Updates-to-data ratio (higher collects less often)")
    parser.add_argument("--wm-batches", type=int, default=12, help="World-model gradient steps per iteration")
    parser.add_argument("--wm-batch", type=int, default=None, help="World-model minibatch size (default: agent.yaml)")
    parser.add_argument("--pi-batch", type=int, default=None, help="Policy/critic imagination batch size (default: agent.yaml)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--stress-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--no-material", action="store_true", help="Disable per-shoe 14D material descriptor ablation")
    parser.add_argument("--metabolic-weight", type=float, default=3.5, help="Metabolic cost reward weight (0 disables)")
    parser.add_argument("--metabolic-scale", type=float, default=15.0, help="Metabolic reward exponential scale (W/kg or J/kg/m)")
    parser.add_argument("--metabolic-cot", action="store_true", help="Minimize gross Cost of Transport (J/kg/m) instead of net power (W/kg)")
    parser.add_argument("--muscle-effort-weight", type=float, default=None, help="Override muscle_effort reward weight")
    parser.add_argument("--qpos-weight", type=float, default=None, help="Override mimic_qpos reward weight")
    parser.add_argument("--qpos-wexp", type=float, default=None, help="Override mimic_qpos exponential scale w_exp")
    parser.add_argument("--mimic-scale", type=float, default=None, help="Multiplier on kinematic mimic_* reward weights")
    parser.add_argument("--rpos-weight", type=float, default=None, help="Override mimic_rpos reward weight")
    parser.add_argument("--rpos-wexp", type=float, default=None, help="Override mimic_rpos exponential scale w_exp")
    parser.add_argument("--root-pos-weight", type=float, default=None, help="Override mimic_root_pos reward weight")
    parser.add_argument("--mtp-weight", type=float, default=0.0, help="Soft passive-MTP tracking reward weight (0 disables)")
    parser.add_argument("--mtp-wexp", type=float, default=10.0, help="Soft passive-MTP exponential scale w_exp")
    parser.add_argument("--grf-weight", type=float, default=None, help="Override mimic_grf reward weight")
    parser.add_argument("--grf-scale-bw", type=float, default=None, help="Override mimic_grf stance scale_bw")
    parser.add_argument("--grf-xy-weight", type=float, default=None, help="Override mimic_grf_xy reward weight")
    parser.add_argument("--speed-weight", type=float, default=None, help="Override mimic_forward_speed reward weight")
    parser.add_argument("--speed-scale", type=float, default=None, help="Override mimic_forward_speed Cauchy width (m/s)")
    parser.add_argument(
        "--flight-zero",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Penalize mid-swing ground contact against 0 on mimic_grf and mimic_grf_xy (default: enabled)",
    )
    parser.add_argument(
        "--flight-scale-bw",
        type=float,
        default=0.04,
        help="Sharp BW scale for mid-swing flight_zero penalty on mimic_grf (0 uses stance scale_bw; default: 0.04)",
    )
    parser.add_argument(
        "--balance-shoes",
        action="store_true",
        help="Train on a 1:1 shoe-balanced, trial-matched subset of clips (written to <out>/multi-train-balanced.txt)",
    )
    parser.add_argument("--rigid-tendons", action="store_true", help="Disable compliant series-elastic tendon physics")
    parser.add_argument(
        "--bristle-shear-fraction",
        type=float,
        default=None,
        help="Override tangential bristle_shear_fraction on all mounted shoes (e.g. 1.0 for true foam G_eq)",
    )
    parser.add_argument("--no-anti-cocontract", action="store_true", help="Disable activation-smoothing / effort preset")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    parser.add_argument("--no-overlap", action="store_true", help="Disable collect/wm stream overlap")
    args = parser.parse_args()

    checkpoint = None
    if args.resume_checkpoint:
        checkpoint = args.resume_checkpoint.resolve()
        if args.eval_checkpoint or args.smoke or args.stress_steps:
            parser.error("--resume-checkpoint requires training mode")
        if not checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {checkpoint}")
        if checkpoint.parent.parent != args.out.resolve().parent:
            parser.error("The checkpoint run and output run must share a parent directory")
        if checkpoint.parent == args.out.resolve():
            parser.error("Use a new output directory for the resumed run")

    if args.subject_dir is not None:
        sdir = args.subject_dir.resolve()
        subject_scale = json.loads((sdir / "subject_scale.json").read_text(encoding="utf-8"))
        train_list = sdir / "multi-train.txt"
        held_list = sdir / "multi-held-out.txt"
        args.out.mkdir(parents=True, exist_ok=True)
        fr3_cal_path = args.fr3_calibration or (
            sdir / "shoe_calibrations" / "FR3_summary.json"
            if (sdir / "shoe_calibrations" / "FR3_summary.json").is_file()
            else FR3_CALIBRATION
        )
        dev3_cal_path = args.dev3_calibration or (
            sdir / "shoe_calibrations" / "Dev3_summary.json"
            if (sdir / "shoe_calibrations" / "Dev3_summary.json").is_file()
            else DEV3_CALIBRATION
        )
        fr3_cal = json.loads(fr3_cal_path.read_text(encoding="utf-8"))
        dev3_cal = json.loads(dev3_cal_path.read_text(encoding="utf-8"))
        print(f"[Subject] {sdir.name}: FR3 cal={fr3_cal_path.name}, Dev3 cal={dev3_cal_path.name}", flush=True)
    else:
        fr3_cal = json.loads((args.fr3_calibration or FR3_CALIBRATION).read_text(encoding="utf-8"))
        dev3_cal = json.loads((args.dev3_calibration or DEV3_CALIBRATION).read_text(encoding="utf-8"))
        if fr3_cal["subject_scale"] != dev3_cal["subject_scale"]:
            raise ValueError("FR3 and Dev3 subject_scale must match for shared skeleton multi-shoe training")
        subject_scale = fr3_cal["subject_scale"]
        train_list, held_list = write_motion_lists(args.out)

    mount = combined_mount(fr3_cal, dev3_cal)
    if args.bristle_shear_fraction is not None:
        for entry in mount["shoes"]:
            entry["bristle_shear_fraction"] = float(args.bristle_shear_fraction)
        print(f"[Contact] Overriding bristle_shear_fraction={args.bristle_shear_fraction:.3f} on all shoes", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    _apply_subject_scale_env(subject_scale)

    if args.eval_checkpoint:
        evaluate_checkpoint(args.out, args.eval_checkpoint, mount, subject_scale, held_list)
        return

    task_id = TASK_METABOLIC if args.metabolic_weight > 0 else TASK
    cfg = TrainConfig.from_task(task_id)
    agent_settings = yaml.full_load((ORIGINAL / "agent.yaml").read_text(encoding="utf-8"))
    for field in fields(cfg.agent):
        if field.name in agent_settings and field.name not in {"experiment_name", "run_name"}:
            setattr(cfg.agent, field.name, agent_settings[field.name])
    prior_env = yaml.load((ORIGINAL / "env.yaml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    for name, reward in cfg.env.rewards.items():
        if name not in prior_env["rewards"]:
            continue
        original_reward = prior_env["rewards"][name]
        reward.weight = float(original_reward["weight"])
        reward.params = {key: yaml.safe_load(value) for key, value in original_reward["params"].items()}
    if args.metabolic_weight > 0:
        cfg.env.rewards["metabolic_cost"].weight = float(args.metabolic_weight)
        cfg.env.rewards["metabolic_cost"].params["scale_w_kg"] = float(args.metabolic_scale)
        if args.metabolic_cot:
            cfg.env.rewards["metabolic_cost"].params["use_cot"] = True
    for grf_term, xy_scale in (("mimic_grf", 1.0), ("mimic_grf_xy", 0.75)):
        if grf_term in cfg.env.rewards:
            cfg.env.rewards[grf_term].params["flight_zero"] = bool(args.flight_zero)
            if args.flight_zero and args.flight_scale_bw > 0:
                cfg.env.rewards[grf_term].params["flight_scale_bw"] = float(args.flight_scale_bw * xy_scale)
    if args.qpos_weight is not None:
        cfg.env.rewards["mimic_qpos"].weight = float(args.qpos_weight)
    if args.qpos_wexp is not None:
        cfg.env.rewards["mimic_qpos"].params["w_exp"] = float(args.qpos_wexp)
    if args.mimic_scale is not None:
        for k in ("mimic_qpos", "mimic_qvel", "mimic_root_pos", "mimic_root_vel",
                  "mimic_rpos", "mimic_rquat", "mimic_rvel_rot", "mimic_rvel_lin"):
            if k in cfg.env.rewards:
                cfg.env.rewards[k].weight = float(cfg.env.rewards[k].weight) * float(args.mimic_scale)
    if args.rpos_weight is not None and "mimic_rpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_rpos"].weight = float(args.rpos_weight)
    if args.rpos_wexp is not None and "mimic_rpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_rpos"].params["w_exp"] = float(args.rpos_wexp)
    if args.root_pos_weight is not None and "mimic_root_pos" in cfg.env.rewards:
        cfg.env.rewards["mimic_root_pos"].weight = float(args.root_pos_weight)
    if args.mtp_weight > 0:
        cfg.env.rewards["mimic_passive_mtp"] = RewardTermCfg(
            func=mdp_rewards.mimic_passive_mtp,
            weight=float(args.mtp_weight),
            params={"command_name": "motion", "w_exp": float(args.mtp_wexp)},
        )
    if args.grf_weight is not None and "mimic_grf" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf"].weight = float(args.grf_weight)
    if args.grf_scale_bw is not None and "mimic_grf" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf"].params["scale_bw"] = float(args.grf_scale_bw)
    if args.grf_xy_weight is not None and "mimic_grf_xy" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf_xy"].weight = float(args.grf_xy_weight)
    if args.speed_weight is not None and "mimic_forward_speed" in cfg.env.rewards:
        cfg.env.rewards["mimic_forward_speed"].weight = float(args.speed_weight)
    if args.speed_scale is not None and "mimic_forward_speed" in cfg.env.rewards:
        cfg.env.rewards["mimic_forward_speed"].params["scale_mps"] = float(args.speed_scale)
    motion = cfg.env.commands["motion"]
    if args.balance_shoes:
        train_list = balance_shoe_clips(train_list, args.out)
    motion.motion_file = str(train_list)
    motion.compliant_tendons = not args.rigid_tendons
    if not args.no_anti_cocontract:
        # Muscle activation/deactivation (10/40 ms) and 2000 Hz compliant tendons already provide
        # physiological lag; keep activation-aware allocation without double-filtering impedance commands.
        cfg.agent.impedance_tau_act = 0.0
        cfg.agent.impedance_act_aware = True
        cfg.env.rewards["muscle_effort"].weight = (
            float(args.muscle_effort_weight) if args.muscle_effort_weight is not None else 2.0
        )
    elif args.muscle_effort_weight is not None:
        cfg.env.rewards["muscle_effort"].weight = float(args.muscle_effort_weight)
    prior_motion = prior_env["commands"]["motion"]
    for key in ("sampling_mode", "lookahead", "stride", "gamma", "bin_seconds", "init_activation", "bin_fix", "fail_reset"):
        setattr(motion, key, yaml.safe_load(prior_motion[key]))
    cfg.env.auto_reset = yaml.safe_load(prior_env["auto_reset"])
    apply_shoe_mount(motion.shoes, mount)
    cfg.env.scene.num_envs = args.envs
    cfg.env.sim.nconmax = 8
    cfg.env.sim.njmax = 64
    cfg.agent.utd = float(args.utd)
    cfg.agent.wm_batches = int(args.wm_batches)
    if args.wm_batch is not None:
        cfg.agent.wm_batch = int(args.wm_batch)
    if args.pi_batch is not None:
        cfg.agent.pi_batch = int(args.pi_batch)
    cfg.agent.wm_shoe_prior = True
    cfg.agent.wm_shoe_material = not args.no_material
    cfg.agent.wm_contact_residual = True
    cfg.agent.resume = checkpoint is not None
    if cfg.agent.resume:
        cfg.agent.load_run = re.escape(checkpoint.parent.name) + r"\Z"
        cfg.agent.load_checkpoint = re.escape(checkpoint.name) + r"\Z"
    cfg.agent.upload_model = False
    cfg.agent.max_iterations = args.iterations
    cfg.agent.run_name = args.out.name
    cfg.agent.log_interval = 10
    cfg.agent.save_interval = args.save_every
    cfg.agent.compile = motion.compile = not args.no_compile
    cfg.agent.overlap_collect = cfg.agent.overlap_wm = not args.no_overlap
    if args.smoke:
        cfg.agent.wm_only_iters = 0
        cfg.agent.warmup_steps = 64
        cfg.agent.wm_batches = 1
        cfg.agent.wm_batch = 512
        cfg.agent.pi_batch = 16
        cfg.agent.horizon = 4
        cfg.agent.compile = cfg.agent.cuda_graph = cfg.agent.collect_graph = False
        cfg.agent.overlap_collect = cfg.agent.overlap_wm = False
        cfg.agent.log_interval = 1
        motion.compile = False
    if args.stress_steps:
        stress_test(cfg, args.out, args.stress_steps)
        return
    run_train(task_id, cfg, args.out.resolve())


if __name__ == "__main__":
    main()
