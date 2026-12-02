"""Serve live ShoeMimic training and held-out metrics on local TensorBoard."""

import argparse
import csv
import io
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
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


def sync_run_names(logs, view):
    """Give TensorBoard short run names while trainers keep writing to their own event files."""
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
    args = parser.parse_args()
    logs = args.logs.resolve()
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
    evaluations = HeldOutMetrics(logs)
    evaluations.sync()
    sync_run_names(logs, view)
    tb = program.TensorBoard()
    tb.configure(argv=[None, "--logdir", str(view), "--host", "127.0.0.1", "--port", str(args.port),
                       "--load_fast=false", "--reload_interval=10", "--reload_multifile=true",
                       "--window_title", "ShoeMimic Training"])
    LOGGER.info("TensorBoard listening at %s", tb.launch())
    while True:
        time.sleep(10)
        evaluations.sync()
        sync_run_names(logs, view)


if __name__ == "__main__":
    main()
