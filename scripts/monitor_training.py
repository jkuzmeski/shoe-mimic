"""Serve live ShoeMimic training and held-out metrics on local TensorBoard."""

import argparse
import csv
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
import re
import sys
import time

from tensorboard import program
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter


REPO = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("shoemimic.monitor")
SOURCES = ("f01-contact-scratch/*/results.csv", "f01-contact-multiclip/*/results.csv",
           "f01-contact-tuning/*/results.csv",
           "f01-grf-continuation/*/sample-efficiency.csv")
TUNING_FAMILY = "f01-contact-tuning"
TUNING_ARMS = {"utd08": "0.8", "utd16": "1.6"}
F01_LABELS = {
    "f01-contact-scratch": "Full contact scratch",
    "f01-contact-multiclip": "Full contact 9 clips scratch",
    "f01-contact-training": "Full contact warm start",
    "f01-grf-continuation": "Vertical GRF continued to 50k",
    "f01-grf-training": "Vertical GRF started at 5k",
    "f01-shod-training": "Motion only scratch",
}
EVENT_FILES = "events.out.tfevents.*"
METRICS = {
    "seconds_reached": "rollout_seconds",
    "joint_rmse_deg": "joint_angle_rmse_deg",
    "motion_return": "motion_return",
    "forward_drift_m": "forward_drift_m",
    "ap_rmse_n_reached": "ap_rmse_n_reached",
    "ml_rmse_n_reached": "ml_rmse_n_reached",
    "vertical_rmse_n_reached": "vertical_rmse_n_reached",
    "force_rmse_n_reached_frames": "vertical_rmse_n_reached",
    "cop_rmse_mm_reached": "cop_rmse_mm_reached",
    "ap_rmse_n_first_second": "ap_rmse_n_first_second",
    "ml_rmse_n_first_second": "ml_rmse_n_first_second",
    "vertical_rmse_n_first_second": "vertical_rmse_n_first_second",
    "cop_rmse_mm_first_second": "cop_rmse_mm_first_second",
    "cop_overlap_frames_reached": "cop_overlap_frames_reached",
    "cop_target_frames_reached": "cop_target_frames_reached",
}


def link_event(event, destination):
    try:
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / event.name
        if not target.exists():
            target.hardlink_to(event)
    except OSError:
        LOGGER.exception("Could not link training event %s", event)


def sync_run_names(logs, view, *, run_filter: str | None = None, include_legacy: bool = False):
    """Give TensorBoard short run names while trainers keep writing to their own event files."""
    if include_legacy:
        for family, description in F01_LABELS.items():
            root = logs / family
            held_out = logs / "tensorboard" / "held-out" / family
            for session in root.glob("????-??-??_??-??-??"):
                for shoe in ("Dev3", "FR3"):
                    label = f"F01 {shoe} - {description} ({session.name.replace('_', ' ')})"
                    train_events = (session / shoe / "runs").glob(f"*/*/{EVENT_FILES}")
                    eval_events = (held_out / session.name / shoe).glob(EVENT_FILES)
                    for paths in (train_events, eval_events):
                        for event in paths:
                            link_event(event, view / label)
        for session in (logs / TUNING_FAMILY).glob("????-??-??_??-??-??"):
            for arm, utd in TUNING_ARMS.items():
                label = f"F01 Dev3 - Full contact UTD {utd} 512 env ({session.name.replace('_', ' ')})"
                held_out = logs / "tensorboard" / "held-out" / TUNING_FAMILY / session.name / arm
                for paths in ((session / arm / "runs").glob(f"*/*/{EVENT_FILES}"), held_out.glob(EVENT_FILES)):
                    for event in paths:
                        link_event(event, view / label)
        for pattern in (f"rsl_rl/*/*/{EVENT_FILES}", f"kit-full-training/*/runs/*/*/{EVENT_FILES}"):
            for event in logs.glob(pattern):
                parts = event.parent.name.split("_", 2)
                if len(parts) >= 2:
                    name = parts[2] if len(parts) == 3 else event.parent.parent.name
                    description = name.replace("-", " ").replace("_", " ")
                    link_event(event, view / f"{description} ({' '.join(parts[:2])})")
        for event in logs.glob(f"multi-shoe-pilot/train/*/{EVENT_FILES}"):
            link_event(event, view / f"Multi-shoe - {event.parent.name.replace('-', ' ')}")
    for event in logs.glob(f"subjects/*/*/{EVENT_FILES}"):
        run_name = event.parent.name
        if run_filter and run_name != run_filter:
            continue
        link_event(event, view / f"{event.parent.parent.name} - {run_name}")
    for event in (logs / "tensorboard" / "audit").glob(f"*/*/{EVENT_FILES}"):
        run_name = event.parent.name
        if run_filter and run_name != run_filter:
            continue
        link_event(event, view / f"{event.parent.parent.name} - {run_name}")


def _finite(val) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def extract_audit_scalars(summary: dict) -> dict[str, float]:
    """Extract TensorBoard ``audit/*`` scalars from new or legacy ``audit_summary.json``."""
    out: dict[str, float] = {}

    def _put(key: str, val) -> None:
        v = _finite(val)
        if v is not None:
            out[f"audit/{key}"] = v

    for key in ("norm_return", "mpjpe_mm", "fz_rmse_n"):
        _put(key, summary.get(key))

    pwr = summary.get("power_w_kg") or {}
    _put("power_fr3_w_kg", pwr.get("fr3"))
    _put("power_dev3_w_kg", pwr.get("dev3"))
    _put("power_mean_w_kg", pwr.get("mean"))
    _put("parvo_mean_w_kg", pwr.get("parvo_mean"))

    act = summary.get("mean_activation") or {}
    _put("mean_activation", act.get("mean"))

    pwr_d = summary.get("power_delta_pct") or {}
    cot_ref_d = summary.get("cot_ref_speed_delta_pct") or {}
    cot_sim_d = summary.get("cot_delta_pct") or {}
    shoe_d = summary.get("shoe_delta_pct") or {}

    # Support legacy audit_summary.json (where only power_w_kg and raw CoT shoe_delta_pct existed).
    power_delta = pwr_d.get("all_uu")
    if power_delta is None and _finite(pwr.get("fr3")) and _finite(pwr.get("dev3")) and abs(float(pwr["fr3"])) > 1e-9:
        power_delta = 100.0 * (float(pwr["dev3"]) - float(pwr["fr3"])) / float(pwr["fr3"])
    cot_ref_delta = cot_ref_d.get("all_uu")
    cot_sim_delta = cot_sim_d.get("all_uu")
    if cot_sim_delta is None:
        cot_sim_delta = shoe_d.get("all_uu_sim_cot", shoe_d.get("all_uu"))
    parvo_delta = pwr_d.get("parvo")
    if parvo_delta is None:
        parvo_delta = cot_ref_d.get("parvo", shoe_d.get("parvo"))

    _put("power_delta_pct", power_delta)
    _put("power_drift_corrected_delta_pct", pwr_d.get("all_uu_drift_corrected"))
    _put("power_bh_delta_pct", pwr_d.get("all_bh"))
    _put("power_ho_delta_pct", pwr_d.get("ho_uu"))
    _put("cot_ref_speed_delta_pct", cot_ref_delta)
    _put("cot_ref_speed_bh_delta_pct", cot_ref_d.get("all_bh"))
    _put("cot_delta_pct", cot_sim_delta)
    _put("cot_bh_delta_pct", cot_sim_d.get("all_bh", shoe_d.get("all_bh")))
    _put("cot_ho_delta_pct", cot_sim_d.get("ho_uu", shoe_d.get("ho_uu")))
    _put("parvo_delta_pct", parvo_delta)

    if _finite(parvo_delta) is not None:
        pv = float(parvo_delta)
        if _finite(power_delta) is not None:
            _put("power_err_vs_parvo_pct", float(power_delta) - pv)
        if _finite(cot_ref_delta) is not None:
            _put("cot_ref_speed_err_vs_parvo_pct", float(cot_ref_delta) - pv)
        if _finite(cot_sim_delta) is not None:
            _put("cot_err_vs_parvo_pct", float(cot_sim_delta) - pv)

    sd = summary.get("speed_drift") or {}
    _put("speed_drift_fr3_pct", sd.get("fr3_pct"))
    _put("speed_drift_dev3_pct", sd.get("dev3_pct"))
    _put("speed_delta_pct", sd.get("delta_pct"))
    _put("speed_artifact_pct", sd.get("artifact_pct"))
    _put("ke_drift_fr3_w_kg", sd.get("fr3_ke_drift_w_kg"))
    _put("ke_drift_dev3_w_kg", sd.get("dev3_ke_drift_w_kg"))

    cf = summary.get("counterfactual") or {}
    cf_pow = cf.get("power") if isinstance(cf.get("power"), dict) else {}
    cf_cot_ref = cf.get("cot_ref_speed") if isinstance(cf.get("cot_ref_speed"), dict) else {}
    cf_cot_sim = cf.get("cot_sim_speed") if isinstance(cf.get("cot_sim_speed"), dict) else (
        cf if "mech_pct" in cf and not cf_pow else {}
    )
    _put("counterfactual_power_mech_pct", cf_pow.get("mech_pct"))
    _put("counterfactual_power_kin_pct", cf_pow.get("kin_pct"))
    _put("counterfactual_power_total_pct", cf_pow.get("total_pct"))
    _put("counterfactual_cot_ref_mech_pct", cf_cot_ref.get("mech_pct"))
    _put("counterfactual_cot_ref_kin_pct", cf_cot_ref.get("kin_pct"))
    _put("counterfactual_cot_mech_pct", cf_cot_sim.get("mech_pct"))
    _put("counterfactual_cot_kin_pct", cf_cot_sim.get("kin_pct"))
    _put("counterfactual_cot_total_pct", cf_cot_sim.get("total_pct"))
    return out


def _infer_run_step(run_dir: Path) -> int:
    """Infer final training iteration for a subject run directory (defaults to 0)."""
    steps = []
    for ckpt in run_dir.glob("model_*.pt"):
        m = re.search(r"model_(\d+)\.pt$", ckpt.name)
        if m:
            steps.append(int(m.group(1)))
    return max(steps) if steps else 0


class AuditMetrics:
    """Export ``logs/subjects/*/*/audit_summary.json`` power and CoT deltas to TensorBoard."""

    def __init__(self, logs: Path, *, run_filter: str | None = None):
        self.logs = logs
        self.run_filter = run_filter
        self.export = logs / "tensorboard" / "audit"
        self.modified: dict[Path, int] = {}
        self.written: dict[Path, set[tuple[str, int]]] = {}

    def sync(self) -> None:
        for source in sorted(self.logs.glob("subjects/*/*/audit_summary.json")):
            run_dir = source.parent
            if self.run_filter and run_dir.name != self.run_filter:
                continue
            try:
                updated = source.stat().st_mtime_ns
                if self.modified.get(source) == updated:
                    continue
                self.export_summary(source)
                self.modified[source] = updated
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                LOGGER.exception("Could not read audit summary from %s", source)

    def export_summary(self, source: Path) -> None:
        summary = json.loads(source.read_text(encoding="utf-8"))
        run_dir = source.parent
        subject = run_dir.parent.name
        dest = self.export / subject / run_dir.name
        step = _infer_run_step(run_dir)
        scalars = extract_audit_scalars(summary)
        if not scalars:
            return
        if dest not in self.written:
            dest.mkdir(parents=True, exist_ok=True)
            data = EventAccumulator(str(dest), size_guidance={"scalars": 0}).Reload()
            self.written[dest] = {(tag, ev.step) for tag in data.Tags()["scalars"] for ev in data.Scalars(tag)}
        existing = self.written[dest]
        new_vals = {tag: val for tag, val in scalars.items() if (tag, step) not in existing}
        if not new_vals:
            return
        event = event_pb2.Event(
            step=step,
            wall_time=source.stat().st_mtime,
            summary=summary_pb2.Summary(
                value=[summary_pb2.Summary.Value(tag=tag, simple_value=val) for tag, val in new_vals.items()]
            ),
        )
        writer = EventFileWriter(str(dest))
        try:
            writer.add_event(event)
            writer.flush()
            existing.update((tag, step) for tag in new_vals)
        finally:
            writer.close()


def collect_audit_rows(logs: Path, *, run_filter: str | None = None) -> list[dict]:
    """Collect structured audit rows tracking both power_delta_pct and cot_delta_pct across runs."""
    rows: list[dict] = []
    for source in sorted(logs.glob("subjects/*/*/audit_summary.json")):
        run_dir = source.parent
        if run_filter and run_dir.name != run_filter:
            continue
        summary = json.loads(source.read_text(encoding="utf-8"))
        scalars = extract_audit_scalars(summary)
        rows.append({
            "subject": summary.get("subject") or run_dir.parent.name,
            "run": summary.get("run") or run_dir.name,
            "parvo_pct": scalars.get("audit/parvo_delta_pct"),
            "power_delta_pct": scalars.get("audit/power_delta_pct"),
            "cot_ref_speed_delta_pct": scalars.get("audit/cot_ref_speed_delta_pct"),
            "cot_delta_pct": scalars.get("audit/cot_delta_pct"),
            "speed_artifact_pct": scalars.get("audit/speed_artifact_pct"),
            "power_mech_pct": scalars.get("audit/counterfactual_power_mech_pct"),
            "power_kin_pct": scalars.get("audit/counterfactual_power_kin_pct"),
            "cot_mech_pct": scalars.get("audit/counterfactual_cot_mech_pct"),
            "cot_kin_pct": scalars.get("audit/counterfactual_cot_kin_pct"),
            "fz_rmse_n": scalars.get("audit/fz_rmse_n"),
            "mpjpe_mm": scalars.get("audit/mpjpe_mm"),
        })
    return rows


def format_audit_table(rows: list[dict]) -> str:
    """Render a compact summary table comparing Parvo vs power_delta_pct and cot_delta_pct."""
    header = (
        f"{'Subject':7s} {'Run':18s} {'Parvo%':>7s} {'dPow%':>7s} {'dCoTRef%':>8s} "
        f"{'dCoTSim%':>8s} {'SpdArt%':>8s} {'FzRMSE':>7s} {'MPJPE':>6s}"
    )
    lines = [header, "-" * len(header)]
    fmt = lambda v, w=7: f"{v:+{w}.2f}" if v is not None else f"{'n/a':>{w}s}"  # noqa: E731
    fmt_u = lambda v, w=7: f"{v:{w}.1f}" if v is not None else f"{'n/a':>{w}s}"  # noqa: E731
    for r in rows:
        lines.append(
            f"{r['subject']:7s} {r['run']:18s} {fmt(r['parvo_pct'])} {fmt(r['power_delta_pct'])} "
            f"{fmt(r['cot_ref_speed_delta_pct'], 8)} {fmt(r['cot_delta_pct'], 8)} "
            f"{fmt(r['speed_artifact_pct'], 8)} {fmt_u(r['fz_rmse_n'], 7)} {fmt_u(r['mpjpe_mm'], 6)}"
        )
    return "\n".join(lines)


class HeldOutMetrics:
    def __init__(self, logs: Path):
        self.logs = logs
        self.export = logs / "tensorboard" / "held-out"
        self.modified = {}
        self.written = {}

    def sync(self):
        for pattern in SOURCES:
            for source in self.logs.glob(pattern):
                try:
                    updated = source.stat().st_mtime_ns
                    if self.modified.get(source) == updated:
                        continue
                    self.export_rows(source)
                    self.modified[source] = updated
                except (OSError, ValueError, KeyError, csv.Error):
                    LOGGER.exception("Could not read evaluation results from %s", source)

    def export_rows(self, source):
        rows = list(csv.DictReader(io.StringIO(source.read_text(encoding="utf-8-sig"))))
        family, run = source.relative_to(self.logs).parts[:2]
        groups = ((arm, "Dev3") for arm in TUNING_ARMS) if family == TUNING_FAMILY else (("Dev3", "Dev3"), ("FR3", "FR3"))
        for group, shoe in groups:
            dest = self.export / family / run / group
            selected = sorted(
                (row for row in rows if row["trial"] == f"{shoe}_2" and row.get("variant", shoe) == group),
                key=lambda row: int(row["iteration"]),
            )
            if not selected:
                continue
            if dest not in self.written:
                # Recover completed writes after a service restart without duplicating plotted steps.
                dest.mkdir(parents=True, exist_ok=True)
                data = EventAccumulator(str(dest), size_guidance={"scalars": 0}).Reload()
                self.written[dest] = {(tag, event.step) for tag in data.Tags()["scalars"] for event in data.Scalars(tag)}
            self.write_new_events(source, shoe, dest, selected)

    def write_new_events(self, source, shoe, dest, rows):
        existing = self.written[dest]
        writer = None
        try:
            for row in rows:
                step = int(row["iteration"])
                samples = row.get("sim_transitions") or row.get("sim_transitions_total")
                values = {dest_tag: float(row[csv_key]) for csv_key, dest_tag in METRICS.items() if row.get(csv_key)}
                values["sim_transitions"] = float(samples)
                values["completed_clip"] = float(row["completed_clip"].lower() == "true")
                values = {f"held-out/{k}": v for k, v in values.items()
                          if math.isfinite(v) and (f"held-out/{k}", step) not in existing}
                if not values:
                    continue
                eval_dir = f"{shoe}_2-{step:06d}" if source.name == "results.csv" else f"held-out-{step:06d}"
                eval_log = source.parent / row.get("variant", shoe) / eval_dir / "eval.log"
                timestamp = (eval_log if eval_log.exists() else source).stat().st_mtime
                event = event_pb2.Event(step=step, wall_time=timestamp, summary=summary_pb2.Summary(value=[
                    summary_pb2.Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()
                ]))
                if writer is None:
                    writer = EventFileWriter(str(dest))
                writer.add_event(event)
                writer.flush()
                existing.update((tag, step) for tag in values)
        finally:
            if writer is not None:
                writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=REPO / "logs")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--bind-all", action="store_true", help="Bind to all network interfaces")
    parser.add_argument("--run-filter", default="", help="Exact subject run folder to display (empty = all)")
    parser.add_argument("--include-legacy", action="store_true", help="Also link legacy F01/rsl_rl/pilot runs")
    parser.add_argument("--print-audit", action="store_true", help="Print subject audit table and exit")
    args = parser.parse_args()
    logs = args.logs.resolve()
    run_filter = args.run_filter or None
    if args.print_audit:
        print(format_audit_table(collect_audit_rows(logs, run_filter=run_filter)))
        return
    local = logs / "tensorboard"
    view = local / "runs"
    view.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:  # pythonw.exe under Task Scheduler
        stream = (local / "server.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = stream
    handler = RotatingFileHandler(local / "monitor.log", maxBytes=1_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(handler)
    LOGGER.propagate = False
    evaluations = HeldOutMetrics(logs) if args.include_legacy else None
    audits = AuditMetrics(logs, run_filter=run_filter)
    if evaluations is not None:
        evaluations.sync()
    audits.sync()
    sync_run_names(logs, view, run_filter=run_filter, include_legacy=args.include_legacy)
    tb = program.TensorBoard()
    bind_args = ["--bind_all"] if args.bind_all else ["--host", "127.0.0.1"]
    tb.configure(argv=[None, "--logdir", str(view), *bind_args, "--port", str(args.port),
                       "--load_fast=false", "--reload_interval=10", "--reload_multifile=true",
                       "--window_title", "ShoeMimic Training"])
    LOGGER.info("TensorBoard listening at %s", tb.launch())
    while True:
        time.sleep(10)
        if evaluations is not None:
            evaluations.sync()
        audits.sync()
        sync_run_names(logs, view, run_filter=run_filter, include_legacy=args.include_legacy)


if __name__ == "__main__":
    main()
