"""End-to-end subject ingest pipeline: Parvo metabolics, Visual3D export, retargeting, and GRF attachment.

Usage:
    uv run python scripts/ingest_subject.py --subject F16 --out data/subjects/F16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.tracking.scripts.import_visual3d import (
    estimate_subject_scale,
    import_clip,
    read_table,
)
from scripts.prepare_grf_reference import prepare as prepare_grf
DEFAULT_PUMA_ROOT = Path(
    r"C:\Users\jkuzm\OneDrive - University of Massachusetts\HRSL x UMILL-PUMA Fatigue - Fatigue"
)
DEFAULT_V3D_APP = Path(r"C:\Program Files\Visual3D x64\Visual3D.exe")
DEFAULT_PARVO_ZIP = ROOT / "data" / "PrePost.zip"
DEFAULT_CANONICAL_MOUNTS = ROOT / "data" / "canonical_shoes" / "canonical_mounts.json"
DEFAULT_FR3_CAL = ROOT / "logs/fr3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
DEFAULT_DEV3_CAL = ROOT / "logs/dev3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"

MOTION_TARGETS = (
    "LASI+LCAL1+LCAL2+LCAL3+LMT1H+LMT5H+LPSI+LSH1+LSH2+LSH3+LSH4+LTH1+LTH2+LTH3+LTH4+LTOE+"
    "RASI+RCAL1+RCAL2+RCAL3+RMT1H+RMT5H+RPSI+RSH1+RSH2+RSH3+RSH4+RTH1+RTH2+RTH3+RTH4+RTOE"
)
STATIC_TARGETS = MOTION_TARGETS + "+RLFC+RMFC+LLFC+LMFC+RLMAL+RMMAL+LLMAL+LMMAL"
JOINT_CENTERS = "LHIP+LKNEE+LANKLE+RHIP+RKNEE+RANKLE"

REQUIRED_EXPORTS = (
    "motion_time.txt",
    "motion_analog_time.txt",
    "motion_joint_centers.txt",
    "motion_processed_targets.txt",
    "FORCE/motion_FP1_X.txt",
    "FORCE/motion_FP1_Y.txt",
    "FORCE/motion_FP1_Z.txt",
    "COFP/motion_FP1_X.txt",
    "COFP/motion_FP1_Y.txt",
    "model_mass.txt",
    "static_joint_centers.txt",
    "static_all_targets.txt",
)

TRAIN_STARTS_S = (3.5, 9.5, 15.5, 21.5, 33.5, 39.5, 45.5, 51.5)
HELDOUT_STARTS_S = (27.5,)
CLIP_DURATION_S = 6.0

_XL_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _load_sst(xz: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in xz.namelist():
        return []
    root = ET.fromstring(xz.read("xl/sharedStrings.xml"))
    return [
        "".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"))
        for si in root.findall("s:si", _XL_NS)
    ]


def parse_subject_metadata(datasheet_path: Path, subject: str) -> dict:
    """Read subject mass, belt speed, and PRE/POST Parvo bout windows from PUMA_fatigue_datasheet.xlsx."""
    with zipfile.ZipFile(datasheet_path) as xz:
        sst = _load_sst(xz)
        wb = ET.fromstring(xz.read("xl/workbook.xml"))
        rels = ET.fromstring(xz.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target = None
        for sh in wb.findall(".//s:sheet", _XL_NS):
            if sh.attrib["name"].strip().upper() == subject.upper():
                rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                target = "xl/" + rmap[rid].lstrip("/")
                break
        if target is None:
            raise KeyError(f"Subject sheet {subject!r} not found in {datasheet_path}")
        root = ET.fromstring(xz.read(target))
        cells = {}
        for row in root.findall(".//s:sheetData/s:row", _XL_NS):
            for c in row.findall("s:c", _XL_NS):
                v = c.find("s:v", _XL_NS)
                if v is not None:
                    cells[c.attrib["r"]] = sst[int(v.text)] if c.attrib.get("t") == "s" else v.text

    def _bouts(col_shoe: str, col_s: str, col_e: str, rows: tuple[int, ...]) -> list[dict]:
        out = []
        for r in rows:
            shoe, t0, t1 = cells.get(f"{col_shoe}{r}"), cells.get(f"{col_s}{r}"), cells.get(f"{col_e}{r}")
            if shoe and t0 and t1:
                try:
                    s_norm = "FR3" if "FR3" in shoe.upper() else ("Dev3" if "DEV" in shoe.upper() else shoe.strip())
                    out.append({"shoe": s_norm, "start_min": float(t0) * 1440.0, "stop_min": float(t1) * 1440.0})
                except ValueError:
                    pass
        return out

    mass_pre = float(cells["K13"]) if "K13" in cells else float(cells["K4"])
    mass_post = float(cells["K14"]) if "K14" in cells else mass_pre
    speed_mps = float(cells["H5"])
    return {
        "subject": subject.upper(),
        "mass_pre_kg": round(mass_pre, 4),
        "mass_post_kg": round(mass_post, 4),
        "belt_speed_m_s": round(speed_mps, 4),
        "pre_bouts": _bouts("B", "C", "D", (5, 6, 7, 8)),
        "post_bouts": _bouts("O", "P", "Q", (5, 6)),
    }


def _load_parvo_xlsx(xlsx_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as xz:
        sst = _load_sst(xz)
        sheet = sorted(n for n in xz.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))[0]
        root = ET.fromstring(xz.read(sheet))
        t, vo2, vco2, rer = [], [], [], []
        for row in root.findall(".//s:sheetData/s:row", _XL_NS):
            vals = []
            for c in row.findall("s:c", _XL_NS):
                v = c.find("s:v", _XL_NS)
                vals.append(None if v is None else (sst[int(v.text)] if c.attrib.get("t") == "s" else v.text))
            if len(vals) >= 6:
                try:
                    tv, o2v, co2v, rv = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[5])
                    t.append(tv)
                    vo2.append(o2v)
                    vco2.append(co2v)
                    rer.append(rv)
                except (TypeError, ValueError):
                    pass
    return np.asarray(t), np.asarray(vo2), np.asarray(vco2), np.asarray(rer)


def extract_experimental_metabolics(parvo_zip: Path, meta: dict, last_min: float = 2.0) -> dict:
    """Compute time-weighted steady-state experimental metabolic power from PrePost.zip."""
    subj = meta["subject"]
    report: dict = {"subject": subj, "steady_state_window_min": last_min, "sessions": {}}
    if not parvo_zip.is_file():
        return report

    with zipfile.ZipFile(parvo_zip) as zf:
        names = zf.namelist()
        for session, key, bouts, mass in (
            ("PRE", "PRE", meta["pre_bouts"], meta["mass_pre_kg"]),
            ("POST", "POST", meta["post_bouts"], meta["mass_post_kg"]),
        ):
            matches = [
                n for n in names
                if f"/{subj}/" in n.upper() and key in Path(n).stem.upper() and n.lower().endswith(".xlsx")
            ]
            if not matches or not bouts:
                continue
            t, vo2, vco2, rer = _load_parvo_xlsx(zf.read(matches[0]))
            dt = np.clip(np.diff(t, prepend=t[0]), 0.0, 0.2)
            p_pm = (16.89 * (vo2 / 60.0) + 4.84 * (vco2 / 60.0)) * 1000.0 / mass
            p_br = (16.58 * (vo2 / 60.0) + 4.51 * (vco2 / 60.0)) * 1000.0 / mass

            bout_rows = []
            by_shoe: dict[str, list[dict]] = {}
            for idx, b in enumerate(bouts, 1):
                t0, t1 = b["start_min"], b["stop_min"]
                if t1 > t.max() + 5 and t1 / 60.0 <= t.max() + 5:
                    t0, t1 = t0 / 60.0, t1 / 60.0
                mask = (t >= t1 - last_min) & (t <= t1)
                if mask.sum() < 5:
                    continue
                w = dt[mask]
                row = {
                    "bout": idx,
                    "shoe": b["shoe"],
                    "window_min": [round(t1 - last_min, 3), round(t1, 3)],
                    "n_breaths": int(mask.sum()),
                    "power_peronnet_w_kg": float(np.sum(p_pm[mask] * w) / np.sum(w)),
                    "power_brockway_w_kg": float(np.sum(p_br[mask] * w) / np.sum(w)),
                    "vo2_ml_kg_min": float(np.sum(vo2[mask] * w) / np.sum(w) * 1000.0 / mass),
                    "rer": float(np.sum(rer[mask] * w) / np.sum(w)),
                }
                bout_rows.append(row)
                by_shoe.setdefault(b["shoe"], []).append(row)

            summary = {}
            if "FR3" in by_shoe and "Dev3" in by_shoe:
                for field in ("power_peronnet_w_kg", "power_brockway_w_kg", "vo2_ml_kg_min"):
                    fr3_v = float(np.mean([r[field] for r in by_shoe["FR3"]]))
                    dev3_v = float(np.mean([r[field] for r in by_shoe["Dev3"]]))
                    summary[field] = {
                        "FR3": round(fr3_v, 4),
                        "Dev3": round(dev3_v, 4),
                        "pct_dev3_vs_fr3": round(100.0 * (dev3_v - fr3_v) / fr3_v, 3),
                    }
            report["sessions"][session] = {"mass_kg": mass, "bouts": bout_rows, "summary": summary}
    return report


def discover_subject_trials(puma_root: Path, subject: str, trial_nums: tuple[int, ...]) -> tuple[Path, list[dict]]:
    """Locate the subject's .cmz workspace and matched (motion, static) C3D pairs for FR3 and Dev3."""
    ws_root = puma_root / "V3D" / "Workspace"
    cmz_candidates = sorted(ws_root.glob(f"Batch_*/{subject}/{subject}.cmz")) + sorted(
        ws_root.glob(f"Batch_*/{subject}.cmz")
    )
    cmz_direct = ws_root / f"{subject}.cmz"
    if cmz_direct.is_file():
        cmz_candidates.insert(0, cmz_direct)
    if not cmz_candidates:
        raise FileNotFoundError(f"No Visual3D .cmz workspace found for {subject} under {ws_root}")
    cmz_path = cmz_candidates[-1]

    data_dir = puma_root / "Data" / subject
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    c3ds = {p.name.lower(): p for p in data_dir.glob("*.c3d")}

    def _find_c3d(shoe_prefixes: tuple[str, ...], kind: str, num: int) -> Path:
        for pref in shoe_prefixes:
            for pat in (f"{pref}_{kind}{num}.c3d", f"{pref}{kind}{num}.c3d"):
                if pat.lower() in c3ds:
                    return c3ds[pat.lower()]
        raise FileNotFoundError(f"Missing {shoe_prefixes} {kind}{num}.c3d in {data_dir}")

    trials = []
    for shoe, prefixes in (("FR3", ("FR3", "FR")), ("Dev3", ("Dev3", "Dev"))):
        for num in trial_nums:
            motion = _find_c3d(prefixes, "metabolic", num)
            static = _find_c3d(prefixes, "static", num)
            trials.append({"name": f"{shoe}_{num}", "shoe": shoe, "trial_num": num, "motion": motion, "static": static})
    return cmz_path, trials


def _v3s_joint_centers() -> str:
    cmds = []
    for res, seg in (
        ("LHIP", "LTH"), ("LKNEE", "LSK"), ("LANKLE", "LFT"),
        ("RHIP", "RTH"), ("RKNEE", "RSK"), ("RANKLE", "RFT"),
    ):
        cmds.append(
            f"Compute_Model_Based_Data\n/RESULT_NAME={res}\n/FUNCTION=SEG_PROXIMAL_JOINT\n"
            f"/SEGMENT={seg}\n/REFERENCE_SEGMENT=LAB\n/RESOLUTION_COORDINATE_SYSTEM=LAB\n"
            f"/NORMALIZATION=FALSE\n/TREADMILL_DATA=FALSE\n;"
        )
    return "\n".join(cmds)


def export_visual3d_trials(
    v3d_app: Path,
    cmz_path: Path,
    trials: list[dict],
    export_root: Path,
    meta: dict,
    *,
    force: bool = False,
) -> list[Path]:
    """Run Visual3D headless once to export all required ASCII signals for the subject's trials."""
    export_root.mkdir(parents=True, exist_ok=True)
    static_tmp_dir = export_root / "_static_copies"
    static_tmp_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    trial_dirs = []
    for tr in trials:
        tdir = export_root / tr["name"]
        tdir.mkdir(parents=True, exist_ok=True)
        trial_dirs.append(tdir)
        if force or not all((tdir / rel).is_file() and (tdir / rel).stat().st_size > 100 for rel in REQUIRED_EXPORTS):
            todo.append((tr, tdir))

    if todo:
        lines = [
            "Set_View_Processing_Results",
            "/VIEW_PIPELINE_RESULTS=0",
            "/VIEW_BUILDMODEL_RESULTS=0",
            ";",
            "File_New",
            ";",
            "File_Open",
            f"/FILE_NAME={cmz_path}",
            "/ON_FILE_NOT_FOUND=FAIL",
            ";",
        ]
        required_files: list[Path] = []
        for tr, tdir in todo:
            tdir_s = str(tdir.resolve()) + "\\"
            required_files.extend(tdir / rel for rel in REQUIRED_EXPORTS)
            # Dynamic trial exports
            lines.extend([
                "Select_Active_File",
                f"/FILE_NAME={tr['motion']}",
                ";",
                "Metric_Explicit",
                "/RESULT_METRIC_NAME=MASS",
                "/RESULT_METRIC_FOLDER=PROCESSED",
                f"/METRIC_VALUE={meta['mass_pre_kg']}",
                ";",
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}motion_time.txt\n/SIGNAL_TYPES=FRAME_NUMBERS\n/SIGNAL_FOLDER=ORIGINAL\n/SIGNAL_NAMES=TIME\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;",
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}motion_analog_time.txt\n/SIGNAL_TYPES=FRAME_NUMBERS\n/SIGNAL_FOLDER=ORIGINAL\n/SIGNAL_NAMES=ANALOGTIME\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;",
                _v3s_joint_centers(),
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}motion_joint_centers.txt\n/SIGNAL_TYPES=LINK_MODEL_BASED\n/SIGNAL_FOLDER=ORIGINAL\n/SIGNAL_NAMES={JOINT_CENTERS}\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;",
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}motion_processed_targets.txt\n/SIGNAL_TYPES=TARGET\n/SIGNAL_FOLDER=PROCESSED\n/SIGNAL_NAMES={MOTION_TARGETS}\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;",
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}model_mass.txt\n/SIGNAL_TYPES=METRIC\n/SIGNAL_FOLDER=PROCESSED\n/SIGNAL_NAMES=MASS\n/SIGNAL_PRECISION=8\n/CREATE_FOLDER_PATH=TRUE\n;",
            ])
            for sig, axes in (("FORCE", ("X", "Y", "Z")), ("COFP", ("X", "Y"))):
                for ax in axes:
                    lines.append(
                        f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}{sig}\\motion_FP1_{ax}.txt\n"
                        f"/SIGNAL_TYPES={sig}\n/SIGNAL_FOLDER=ORIGINAL\n/SIGNAL_NAMES=FP1\n"
                        f"/COMPONENT_SEQUENCE={ax}\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n"
                        f"/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;"
                    )
            # Static trial exports via copied C3D opened as motion file
            static_copy = (static_tmp_dir / f"{tr['name']}_static_copy.c3d").resolve()
            shutil.copy2(tr["static"], static_copy)
            lines.extend([
                f"File_Open\n/FILE_NAME={static_copy}\n/ON_FILE_NOT_FOUND=FAIL\n;",
                f"Assign_Model_File\n/CALIBRATION_FILE={tr['static']}\n/MOTION_FILE_NAMES={static_copy}\n;",
                f"Select_Active_File\n/FILE_NAME={static_copy}\n;",
                _v3s_joint_centers(),
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}static_joint_centers.txt\n/SIGNAL_TYPES=LINK_MODEL_BASED\n/SIGNAL_FOLDER=ORIGINAL\n/SIGNAL_NAMES={JOINT_CENTERS}\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;",
                f"Export_Data_To_Ascii_File\n/FILE_NAME={tdir_s}static_all_targets.txt\n/SIGNAL_TYPES=TARGET\n/SIGNAL_FOLDER=ORIGINAL\n/SIGNAL_NAMES={STATIC_TARGETS}\n/SIGNAL_PRECISION=8\n/USE_POINT_RATE=FALSE\n/NORMALIZE_DATA=FALSE\n/EXPORT_NAN=TRUE\n/CREATE_FOLDER_PATH=TRUE\n;",
            ])

        pipeline_path = export_root / f"export_{meta['subject']}.v3s"
        pipeline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        proc = subprocess.Popen(
            [str(v3d_app), "-s", str(pipeline_path)],
            startupinfo=startup,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        print(f"[Visual3D] Launched headless export pid={proc.pid} for {len(todo)} trials...", flush=True)
        last_sizes = None
        unchanged = 0
        try:
            for _ in range(300):
                sizes = tuple(p.stat().st_size if p.is_file() else 0 for p in required_files)
                if all(s > 100 for s in sizes) and sizes == last_sizes:
                    unchanged += 1
                    if unchanged >= 3:
                        break
                else:
                    unchanged = 0
                if proc.poll() is not None and not all(s > 100 for s in sizes):
                    missing = [str(p) for p, s in zip(required_files, sizes) if s <= 100]
                    raise RuntimeError(f"Visual3D exited early; missing exports: {missing[:10]}")
                last_sizes = sizes
                time.sleep(1.0)
            else:
                missing = [str(p) for p, s in zip(required_files, last_sizes or ()) if s <= 100]
                raise RuntimeError(f"Timed out waiting for Visual3D exports; missing: {missing[:10]}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
        print(f"[Visual3D] Exported {len(required_files)} files cleanly.", flush=True)

    # Write visual3d_manifest.json per trial
    for tr, tdir in zip(trials, trial_dirs):
        _, pt = read_table(tdir / "motion_time.txt", ("TIME",), ("0",), "FRAME_NUMBERS", "ORIGINAL")
        _, at = read_table(tdir / "motion_analog_time.txt", ("ANALOGTIME",), ("0",), "FRAME_NUMBERS", "ORIGINAL")
        point_hz = round(float(1.0 / np.median(np.diff(pt[:, 0, 0]))), 2)
        analog_hz = round(float(1.0 / np.median(np.diff(at[:, 0, 0]))), 2)
        manifest = {
            "schema": "visual3d_export_manifest_1",
            "subject": meta["subject"],
            "trial": tr["name"],
            "shoe": tr["shoe"],
            "point_rate_hz": point_hz,
            "analog_rate_hz": analog_hz,
            "marker_units": "m",
            "force_units": "N",
            "moment_units": "N*m",
            "cop_units": "m",
            "marker_time_file": "motion_time.txt",
            "analog_time_file": "motion_analog_time.txt",
            "time_units": "s",
            "up_axis": "+Z",
            "forward_axis": "+Y",
            "belt_speed_m_s": meta["belt_speed_m_s"],
            "force_side": "right",
        }
        (tdir / "visual3d_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return trial_dirs


def compute_consensus_scale(trial_dirs: list[Path], mass_kg: float, *, scale_feet: bool = True) -> dict:
    """Average SubjectScale across all static trials for robust subject-level anthropometry."""
    scales = [estimate_subject_scale(td) for td in trial_dirs]
    return {
        "mass_kg": round(mass_kg, 4),
        "pelvis_width_scale": round(float(np.mean([s.pelvis_width_scale for s in scales])), 5),
        "femur_scale": [
            round(float(np.mean([s.femur_scale[0] for s in scales])), 5),
            round(float(np.mean([s.femur_scale[1] for s in scales])), 5),
        ],
        "tibia_scale": [
            round(float(np.mean([s.tibia_scale[0] for s in scales])), 5),
            round(float(np.mean([s.tibia_scale[1] for s in scales])), 5),
        ],
        "foot_scale": (
            [
                round(float(np.mean([s.foot_scale[0] for s in scales])), 5),
                round(float(np.mean([s.foot_scale[1] for s in scales])), 5),
            ]
            if scale_feet
            else [1.0, 1.0]
        ),
    }


def _shoe_artifacts_from_cal(cal_path: Path) -> tuple[Path, Path]:
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    mount = cal["shoe_mount"]
    return Path(mount["right_artifact"]), Path(mount["left_artifact"])


def _ogden_pressure(stretch: np.ndarray, mu: float, a: float, beta: float, om2nu: float) -> np.ndarray:
    """Vectorized Ogden-Hill equilibrium pressure [Pa] matching shoe_contact._ogden_p_and_dp."""
    if abs(a) < 1e-3:
        return (2.0 * mu / stretch) * ((-beta * om2nu - 1.0) * np.log(stretch))
    ab = a * beta * om2nu
    return (2.0 * mu / (a * stretch)) * (np.power(stretch, -ab) - np.power(stretch, a))


def _foot_kinematics_from_clips(model, clips: list[Path], stride: int = 2) -> dict:
    """Precompute calcn_r/calcn_l world poses and measured GRF/CoP across clips once."""
    import mujoco

    info = ModelInfo(model)
    data = mujoco.MjData(model)
    foot_ids = [model.body("calcn_r").id, model.body("calcn_l").id]
    pfs, rfs, fzs, fz_valids, cops, cop_valids = [], [], [], [], [], []
    for clip_path in clips:
        with np.load(clip_path, allow_pickle=False) as d:
            rp = d["root_pos"][::stride]
            rq = d["root_quat"][::stride]
            jp_raw = d["joint_pos"][::stride]
            jnames = [str(x) for x in d["joint_names"]]
            jp = np.zeros((len(rp), len(info.indep_names)), dtype=np.float64)
            name_to_col = {n: idx for idx, n in enumerate(info.indep_names)}
            for src_i, jn in enumerate(jnames):
                if jn in name_to_col:
                    jp[:, name_to_col[jn]] = jp_raw[:, src_i]
            fz = d["grf_z_n"][::stride]
            fzv = d["grf_z_valid"][::stride].astype(bool)
            cop = d["cop_xy_m"][::stride] if "cop_xy_m" in d else np.zeros((len(rp), 2, 2))
            copv = d["cop_valid"][::stride].astype(bool) if "cop_valid" in d else np.zeros((len(rp), 2), dtype=bool)
        full_jp = info.full_joint_pos(jp)[0]
        n = len(rp)
        pf = np.empty((n, 2, 3), dtype=np.float64)
        rf = np.empty((n, 2, 3, 3), dtype=np.float64)
        q0_root = model.qpos0[3:7].copy()
        q_buf = np.empty(4, dtype=np.float64)
        for i in range(n):
            data.qpos[:3] = rp[i]
            mujoco.mju_mulQuat(q_buf, rq[i], q0_root)
            data.qpos[3:7] = q_buf
            data.qpos[7:] = full_jp[i]
            mujoco.mj_kinematics(model, data)
            for s, bid in enumerate(foot_ids):
                pf[i, s] = data.xpos[bid]
                rf[i, s] = data.xmat[bid].reshape(3, 3)
        pfs.append(pf)
        rfs.append(rf)
        fzs.append(fz)
        fz_valids.append(fzv)
        cops.append(cop)
        cop_valids.append(copv)
    return {
        "pf": np.concatenate(pfs, axis=0),
        "rf": np.concatenate(rfs, axis=0),
        "fz": np.concatenate(fzs, axis=0),
        "fz_valid": np.concatenate(fz_valids, axis=0),
        "cop": np.concatenate(cops, axis=0),
        "cop_valid": np.concatenate(cop_valids, axis=0),
    }


def _foot_cluster_rms_mm(clip_path: Path) -> float:
    """Return max(R, L) foot cluster median RMS [mm] from companion .qc.json (0.0 if unavailable)."""
    candidates = [clip_path.with_suffix(".qc.json")]
    parts = list(clip_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "calibrated":
            alt = Path(*parts[:idx], "retargeted", *parts[idx + 1 :]).with_suffix(".qc.json")
            candidates.append(alt)
            break
    for qc_path in candidates:
        if qc_path.is_file():
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
            rms = qc.get("cluster_median_rms_mm_pelvis_r_thigh_shank_foot_l_thigh_shank_foot")
            if rms and len(rms) >= 7:
                return float(max(rms[3], rms[6]))
    return 0.0


def _select_calibration_clips(train_clips: list[Path], max_clips: int = 4) -> list[Path]:
    """Pick clean bilateral clips balanced across trials (_1, _2) so both feet have strong stance coverage."""
    by_trial: dict[str, list[dict]] = {}
    for p in train_clips:
        with np.load(p, allow_pickle=False) as d:
            fz = d["grf_z_n"]
            fv = d["grf_z_valid"].astype(bool)
            n_r = int((fv[:, 0] & (fz[:, 0] > 100.0)).sum())
            n_l = int((fv[:, 1] & (fz[:, 1] > 100.0)).sum())
            r_ok = n_r > 0 and float(fz[fv[:, 0], 0].max()) > 500.0
            l_ok = n_l > 0 and float(fz[fv[:, 1], 1].max()) > 500.0
        by_trial.setdefault(p.stem, []).append(
            {
                "path": p,
                "trial": p.stem,
                "n_r": n_r,
                "n_l": n_l,
                "bilateral": r_ok and l_ok,
                "foot_rms_mm": _foot_cluster_rms_mm(p),
            }
        )

    if not by_trial:
        return []

    # Prefer trials with clean foot marker tracking (median foot RMS <= 6 mm) when they have bilateral clips.
    clean_trials = {
        tr: rows
        for tr, rows in by_trial.items()
        if float(np.median([r["foot_rms_mm"] for r in rows])) <= 6.0 and any(r["bilateral"] for r in rows)
    }
    pool = clean_trials or {tr: rows for tr, rows in by_trial.items() if any(r["bilateral"] for r in rows)} or by_trial

    ordered_queues: list[list[dict]] = []
    for tr in sorted(pool):
        rows = [r for r in pool[tr] if r["bilateral"]] or pool[tr]
        rows.sort(key=lambda r: (round(r["foot_rms_mm"], 2), -min(r["n_r"], r["n_l"]), r["path"].as_posix()))
        ordered_queues.append(rows)

    chosen: list[dict] = []
    chosen_paths: set[Path] = set()
    idx = 0
    while len(chosen) < max_clips and any(idx < len(q) for q in ordered_queues):
        for q in ordered_queues:
            if idx < len(q) and len(chosen) < max_clips:
                row = q[idx]
                chosen.append(row)
                chosen_paths.add(row["path"])
        idx += 1

    # Ensure both feet have >= 60 valid stance frames (adds extra clean clips for asymmetric split-belt trials).
    all_rows = [r for rows in pool.values() for r in rows if r["path"] not in chosen_paths]
    for side_key in ("n_r", "n_l"):
        while sum(r[side_key] for r in chosen) < 60 and len(chosen) < max_clips + 2:
            cands = [r for r in all_rows if r[side_key] > 0 and r["path"] not in chosen_paths]
            if not cands:
                break
            cands.sort(key=lambda r: (round(r["foot_rms_mm"], 2), -r[side_key], r["path"].as_posix()))
            best = cands[0]
            chosen.append(best)
            chosen_paths.add(best["path"])

    return [r["path"] for r in chosen]


def _stance_fit_mask(
    rf: np.ndarray,
    ref_fz: np.ndarray,
    valid: np.ndarray,
    foot_up_z: np.ndarray,
) -> np.ndarray:
    """Adaptive early/midstance mask excluding late rigid-toe push-off, safe for heel and forefoot strikers."""
    nose_down_deg = np.rad2deg(np.arcsin(np.clip(-rf[:, 2, 0], -1.0, 1.0)))
    st = valid & (ref_fz > 50.0)
    if not np.any(st):
        return valid & (foot_up_z > 0.75) & (nose_down_deg <= 20.0)

    pk_thresh = 0.5 * float(ref_fz[st].max())
    pk = valid & (ref_fz >= pk_thresh)
    p10_nd = float(np.percentile(nose_down_deg[st], 10))
    med_pk_nd = float(np.median(nose_down_deg[pk])) if np.any(pk) else float(np.median(nose_down_deg[st]))
    max_nd = float(np.clip(max(11.5, med_pk_nd + 5.0, p10_nd + 14.0), 11.5, 20.0))

    # Exclude late-stance unloading / toe-off after each stance peak where the real MTP hinge dorsiflexes.
    late_pushoff = np.zeros(len(ref_fz), dtype=bool)
    in_stance = valid & (ref_fz > 30.0)
    edges = np.flatnonzero(np.diff(np.r_[False, in_stance, False].astype(np.int8)))
    for a, b in zip(edges[0::2], edges[1::2], strict=True):
        pk_i = a + int(np.argmax(ref_fz[a:b]))
        pk_fz = float(ref_fz[pk_i])
        if pk_i + 1 < b:
            tail = slice(pk_i + 1, b)
            late_pushoff[tail] = (ref_fz[tail] < 0.65 * pk_fz) & (nose_down_deg[tail] > med_pk_nd + 2.5)

    fit_valid = valid & (foot_up_z > 0.75) & (nose_down_deg <= max_nd) & ~late_pushoff
    if fit_valid.sum() >= 25:
        return fit_valid
    fit_valid = valid & (foot_up_z > 0.75) & (nose_down_deg <= 22.0) & ~late_pushoff
    if fit_valid.sum() >= 25:
        return fit_valid
    fit_valid = valid & (foot_up_z > 0.75) & (nose_down_deg <= 28.0)
    if fit_valid.sum() >= 10:
        return fit_valid
    return valid & (foot_up_z > 0.75)


def _compute_live_plantar_gaps(
    model,
    neutral,
    shoe,
    side: str,
    patch_verts: np.ndarray,
    patch_faces: np.ndarray,
    axis_local: np.ndarray,
    offset_m: tuple[float, float, float],
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
    toe_rest_deg: float,
) -> np.ndarray:
    """Compute exact Warp plantar column gaps for a shared canonical plantar mesh and scaled shoe."""
    import trimesh
    import warp as wp
    from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M, TOP_FREE, TOP_PRESSED, _raycast_plantar
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        _moving_plantar_rays,
        _ToeSurface,
        foot_scale_from_model,
        mounted_anchors,
    )

    wp.init()
    s_foot = foot_scale_from_model(model, side)
    anchors = mounted_anchors(shoe, side, offset_m, pitch_deg, roll_deg, yaw_deg, model=model)
    rl = shoe.column_bed.rest_length_m.astype(np.float32)
    n = len(anchors)

    toe_joint = model.joint(f"mtp_angle_{side}").id
    heel_body = model.body(f"calcn_{side}").id
    heel_basis = neutral.xmat[heel_body].reshape(3, 3)
    pivot = (neutral.xanchor[toe_joint] - neutral.xpos[heel_body]) @ heel_basis
    axis = neutral.xaxis[toe_joint] @ heel_basis
    up = np.asarray(axis_local, dtype=np.float64)
    normal = np.cross(axis, up)
    verts = patch_verts * s_foot if abs(s_foot - 1.0) >= 1e-3 else patch_verts
    heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(verts, patch_faces, -normal, pivot)
    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, patch_faces, normal, pivot)

    dev = "cpu"
    hv32 = np.ascontiguousarray(heel_v, dtype=np.float32)
    tv32 = np.ascontiguousarray(toe_v, dtype=np.float32)
    h_mesh = wp.Mesh(points=wp.array(hv32, dtype=wp.vec3, device=dev), indices=wp.array(heel_f.astype(np.int32).ravel(), device=dev))
    t_mesh = wp.Mesh(points=wp.array(tv32, dtype=wp.vec3, device=dev), indices=wp.array(toe_f.astype(np.int32).ravel(), device=dev))
    h_ctr = 0.5 * (hv32.max(0) + hv32.min(0))
    h_rad = float(np.linalg.norm(hv32 - h_ctr, axis=1).max() + 0.001)
    anc_wp = wp.array(anchors.astype(np.float32), dtype=wp.vec3, device=dev)
    rl_wp = wp.array(rl, dtype=wp.float32, device=dev)
    h_conn = wp.empty(n, dtype=wp.int32, device=dev)
    h_gap = wp.empty(n, dtype=wp.float32, device=dev)
    wp.launch(_raycast_plantar, n, inputs=[h_mesh.id, wp.vec3(*h_ctr), h_rad, wp.vec3(*up), anc_wp, rl_wp], outputs=[h_conn, h_gap], device=dev)

    t_ctr = 0.5 * (tv32.max(0) + tv32.min(0))
    t_rad = float(np.linalg.norm(tv32 - t_ctr, axis=1).max() + 0.001)
    mtp = _ToeSurface()
    mtp.mesh = t_mesh.id
    mtp.center = wp.vec3(*t_ctr)
    mtp.radius = t_rad
    mtp.pivot = wp.vec3(*pivot)
    mtp.axis = wp.vec3(*axis)
    mtp.qadr = 0
    mtp.q0 = 0.0
    mtp.cutoff = float(PLANTAR_RAY_MAX_GAP_M)
    mtp.free = int(TOP_FREE)
    mtp.pressed = int(TOP_PRESSED)

    q_arr = wp.array(np.array([[np.deg2rad(toe_rest_deg)]], dtype=np.float32), dtype=wp.float32, device=dev)
    env_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=dev)
    c_out = wp.empty(n, dtype=wp.int32, device=dev)
    g_out = wp.empty(n, dtype=wp.float32, device=dev)
    ot_out = wp.empty(n, dtype=wp.bool, device=dev)
    wp.launch(_moving_plantar_rays, (1, n), inputs=[env_wp, mtp, q_arr, wp.vec3(*up), n, anc_wp, rl_wp, h_conn, h_gap], outputs=[c_out, g_out, ot_out], device=dev)
    return np.where(c_out.numpy() == int(TOP_PRESSED), g_out.numpy(), np.nan).astype(np.float64)


def _prepare_side_contact_model(
    model,
    neutral,
    shoe,
    side: str,
    plantar_path: str | None,
    base_mount: dict,
    prefix: str,
) -> dict:
    """Precompute foot-local anchors, signed plantar gaps (<=15 mm), and Ogden constants matching ColumnBed."""
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import mount_rotation

    bed = shoe.column_bed
    mat = shoe.material
    foot_id = model.body(f"calcn_{side}").id
    heel_id = model.geom(f"calcn_skin_1_{side}").id
    toe_id = model.geom(f"toes_skin_2_{side}").id
    bonded = bed.anchor_bottom_m[bed.top_bonded]
    heel_rows = bonded[:, 0] <= np.quantile(bonded[:, 0], 0.25)
    insole_z = float(np.median(bonded[heel_rows, 2] + bed.rest_length_m[bed.top_bonded][heel_rows]))
    x0 = (neutral.geom_xpos[heel_id, 0] + neutral.geom_xpos[toe_id, 0] - bonded[:, 0].min() - bonded[:, 0].max()) / 2.0
    y0 = neutral.geom_xpos[heel_id, 1] - float(np.median(bonded[heel_rows, 1]))
    heel_depth = model.geom_size[heel_id, 0] + model.geom_size[heel_id, 1] * abs(neutral.geom_xmat[heel_id, 8])
    z0 = neutral.geom_xpos[heel_id, 2] - heel_depth - insole_z
    trans0 = np.array([x0, y0, z0]) - neutral.xpos[foot_id]
    base_pts = bed.anchor_bottom_m + trans0
    foot_r0 = neutral.xmat[foot_id].reshape(3, 3)

    rest = np.asarray(bed.rest_length_m, dtype=np.float64)
    area = np.broadcast_to(np.asarray(bed.area_m2, dtype=np.float64), rest.shape).copy()
    gap0 = np.zeros_like(rest)
    p_axis_base = np.array([0.0, 0.0, 1.0])
    tilted = False
    if plantar_path and Path(plantar_path).is_file():
        with np.load(plantar_path, allow_pickle=False) as pm:
            p_axis_base = np.asarray(pm["axis_local"], dtype=np.float64)
            if "neutral_gap_m" in pm.files:
                ng = np.asarray(pm["neutral_gap_m"], dtype=np.float64)
            else:
                ng = _compute_live_plantar_gaps(
                    model, neutral, shoe, side,
                    np.asarray(pm["vertices_m"], dtype=np.float32),
                    np.asarray(pm["triangles"], dtype=np.int32),
                    p_axis_base,
                    tuple(float(v) for v in base_mount.get(f"{prefix}_offset_m", (0.0, 0.0, 0.0))),
                    float(base_mount.get(f"{prefix}_pitch_deg", 0.0)),
                    float(base_mount.get(f"{prefix}_roll_deg", 0.0)),
                    float(base_mount.get(f"{prefix}_yaw_deg", 0.0)),
                    float(base_mount.get(f"{prefix}_toe_rest_deg", 0.0)),
                )
            # Match ColumnBed's PLANTAR_RAY_MAX_GAP_M (0.015 m) and signed top_bound = -top_gap.
            active = np.isfinite(ng) & (ng >= -0.02) & (ng <= 0.015)
            gap0 = np.where(active, ng, 0.0)
            area = np.where(active, area, 0.0)
            tilted = True
    else:
        area = np.where(bed.top_bonded, area, 0.0)

    keep = area > 0.0
    g_eq = (
        float(mat.equilibrium_shear_modulus_override_pa)
        if mat.equilibrium_shear_modulus_override_pa > 0.0
        else float(mat.instantaneous_shear_modulus_pa * mat.equilibrium_fraction)
    )
    nu = float(mat.effective_poisson_ratio)
    om2nu = 1.0 - 2.0 * nu
    r_base = mount_rotation(
        float(base_mount.get(f"{prefix}_pitch_deg", 0.0)),
        float(base_mount.get(f"{prefix}_roll_deg", 0.0)),
        float(base_mount.get(f"{prefix}_yaw_deg", 0.0)),
    )
    return {
        "base_pts": base_pts[keep],
        "foot_r0": foot_r0,
        "rest": rest[keep],
        "area": area[keep],
        "gap0": gap0[keep],
        "p_axis_base": p_axis_base,
        "tilted": tilted,
        "r_base": r_base,
        "g_eq": g_eq,
        "alpha": float(mat.hyperfoam_exponent),
        "g_eq2": float(mat.instantaneous_shear_modulus_2_pa * mat.equilibrium_fraction),
        "alpha2": float(mat.hyperfoam_exponent_2),
        "beta": nu / om2nu,
        "om2nu": om2nu,
    }


def _eval_side_mount(
    cm: dict,
    pf: np.ndarray,
    rf: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    pitch: float,
    roll: float = 0.0,
    yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized equilibrium vertical force [N] for one foot mount matching ColumnBed."""
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import mount_rotation

    rot = mount_rotation(pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw)
    foot_r0 = cm["foot_r0"]
    anc = (cm["base_pts"] @ rot.T + np.array([dx, dy, dz])) @ foot_r0
    if cm["tilted"]:
        r_delta = rot @ cm["r_base"].T
        p_axis = ((cm["p_axis_base"] @ foot_r0.T) @ r_delta.T) @ foot_r0
        p_axis = p_axis / max(float(np.linalg.norm(p_axis)), 1e-12)
        up_z = (rf @ p_axis)[:, 2]
        t_up = np.clip((up_z - 0.10) / 0.35, 0.0, 1.0)
        w_up = np.where(up_z > 0.10, t_up * t_up * (3.0 - 2.0 * t_up), 0.0)
        inv_cos = np.where(up_z > 0.10, 1.0 / np.maximum(up_z, 0.45), 0.0)
        scale_t = w_up * inv_cos
    else:
        inv_cos = np.ones(len(pf), dtype=np.float64)
        scale_t = np.ones(len(pf), dtype=np.float64)

    zc = pf[:, 2:3] + rf[:, 2, :] @ anc.T
    pen = (-zc) * inv_cos[:, None] - cm["gap0"][None, :]
    active_m = pen > 0.0
    fn = np.zeros_like(pen)
    if np.any(active_m):
        s_floor = 0.08
        rest = cm["rest"]
        strain = pen[active_m] / np.broadcast_to(rest[None, :], pen.shape)[active_m]
        stretch = np.maximum(1.0 - strain, s_floor)
        p = _ogden_pressure(stretch, cm["g_eq"], cm["alpha"], cm["beta"], cm["om2nu"]) + _ogden_pressure(
            stretch, cm["g_eq2"], cm["alpha2"], cm["beta"], cm["om2nu"]
        )
        over = strain > (1.0 - s_floor)
        if np.any(over):
            p = np.where(over, p + 2.0e7 * (strain - (1.0 - s_floor)), p)
        ar_b = np.broadcast_to(cm["area"][None, :], pen.shape)[active_m]
        sc_b = np.broadcast_to(scale_t[:, None], pen.shape)[active_m]
        fn[active_m] = p * ar_b * sc_b
    return fn.sum(axis=1), fn


def _write_subject_plantar_mesh(
    base_plantar_path: str | None,
    out_path: Path,
    model,
    neutral,
    shoe,
    side: str,
    base_offset_m: tuple[float, float, float],
    base_angles_deg: tuple[float, float, float],
    subj_offset_m: tuple[float, float, float],
    subj_angles_deg: tuple[float, float, float],
    s_foot: float = 1.0,
) -> Path | None:
    """Rigidly co-move the registered plantar mesh with the subject's calibrated shoe mount."""
    if not base_plantar_path or not Path(base_plantar_path).is_file():
        return None
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import mount_rotation, mounted_anchors

    foot_id = model.body(f"calcn_{side}").id
    foot_r0 = neutral.xmat[foot_id].reshape(3, 3)
    r_base = mount_rotation(*base_angles_deg)
    r_subj = mount_rotation(*subj_angles_deg)
    r_delta = r_subj @ r_base.T
    off_base = np.asarray(base_offset_m, dtype=np.float64)
    off_subj = np.asarray(subj_offset_m, dtype=np.float64)

    def _xform_pts(pts_local: np.ndarray) -> np.ndarray:
        pts_scaled = pts_local.astype(np.float64) * (s_foot if abs(s_foot - 1.0) >= 1e-3 else 1.0)
        work = (pts_scaled @ foot_r0.T - off_base) @ r_delta.T + off_subj
        out_local = work @ foot_r0
        if abs(s_foot - 1.0) >= 1e-3:
            out_local = out_local / s_foot
        return out_local.astype(np.float32)

    with np.load(base_plantar_path, allow_pickle=False) as pm:
        payload = {k: pm[k] for k in pm.files}

    payload["vertices_m"] = _xform_pts(payload["vertices_m"])
    if "hull_vertices_m" in payload:
        payload["hull_vertices_m"] = _xform_pts(payload["hull_vertices_m"])
    up_base = np.asarray(payload["axis_local"], dtype=np.float64)
    up_new = ((up_base @ foot_r0.T) @ r_delta.T) @ foot_r0
    up_new = up_new / max(float(np.linalg.norm(up_new)), 1e-12)
    payload["axis_local"] = up_new.astype(np.float32)
    anc_subj = mounted_anchors(shoe, side, subj_offset_m, *subj_angles_deg, model=model)
    payload["column_anchor_neutral_m"] = (anc_subj @ foot_r0.T).astype(np.float64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return out_path


def _fit_toe_rest_deg(
    model_mtp,
    neutral_mtp,
    shoe,
    side: str,
    plantar_path: str | None,
    offset_m: tuple[float, float, float],
    pitch_deg: float,
    roll_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> tuple[float, float, dict]:
    """Find per-shoe passive MTP rest angle in [-15, 0] deg (negative = toe-up) matching ShoeContact raycast."""
    empty_diag = {"heel_min_gap_mm": 0.0, "heel_median_gap_mm": 0.0, "toe_min_gap_mm": 0.0, "cols_below_neg10mm": 0}
    if not plantar_path or not Path(plantar_path).is_file():
        return 0.0, 0.0, empty_diag
    import trimesh
    import warp as wp
    from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M, TOP_FREE, TOP_PRESSED, _raycast_plantar
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        _moving_plantar_rays,
        _ToeSurface,
        foot_scale_from_model,
        mounted_anchors,
    )

    wp.init()
    dev = "cpu"
    anc = mounted_anchors(shoe, side, offset_m, pitch_deg, roll_deg, yaw_deg, model=model_mtp)
    rest = shoe.column_bed.rest_length_m
    s_foot = foot_scale_from_model(model_mtp, side)
    with np.load(plantar_path, allow_pickle=False) as pm:
        verts = pm["vertices_m"] * s_foot if abs(s_foot - 1.0) >= 1e-3 else pm["vertices_m"]
        faces = pm["triangles"]
        up = np.asarray(pm["axis_local"], dtype=np.float64)
    toe_joint = model_mtp.joint(f"mtp_angle_{side}").id
    heel = model_mtp.body(f"calcn_{side}").id
    heel_basis = neutral_mtp.xmat[heel].reshape(3, 3)
    pivot = (neutral_mtp.xanchor[toe_joint] - neutral_mtp.xpos[heel]) @ heel_basis
    axis = neutral_mtp.xaxis[toe_joint] @ heel_basis
    normal = np.cross(axis, up)
    heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, -normal, pivot)
    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, normal, pivot)
    if not len(toe_f) or not len(heel_f):
        return 0.0, 0.0, empty_diag

    n = len(anc)
    anc_wp = wp.array(anc.astype(np.float32), dtype=wp.vec3, device=dev)
    rest_wp = wp.array(rest.astype(np.float32), dtype=float, device=dev)

    heel_v32 = heel_v.astype(np.float32)
    hcenter = (heel_v32.max(axis=0) + heel_v32.min(axis=0)) * 0.5
    hradius = float(np.linalg.norm(heel_v32 - hcenter, axis=1).max() + 0.001)
    hmesh_wp = wp.Mesh(
        points=wp.array(heel_v32, dtype=wp.vec3, device=dev),
        indices=wp.array(heel_f.astype(np.int32).ravel(), device=dev),
    )
    hconn = wp.empty(n, dtype=int, device=dev)
    hgap = wp.empty(n, dtype=float, device=dev)
    wp.launch(
        _raycast_plantar,
        n,
        inputs=[hmesh_wp.id, wp.vec3(*hcenter), hradius, wp.vec3(*up), anc_wp, rest_wp],
        outputs=[hconn, hgap],
        device=dev,
    )

    toe_v32 = toe_v.astype(np.float32)
    center = (toe_v32.max(axis=0) + toe_v32.min(axis=0)) * 0.5
    radius = float(np.linalg.norm(toe_v32 - center, axis=1).max() + 0.001)
    mesh_wp = wp.Mesh(
        points=wp.array(toe_v32, dtype=wp.vec3, device=dev),
        indices=wp.array(toe_f.astype(np.int32).ravel(), device=dev),
    )
    mtp = _ToeSurface()
    mtp.mesh = mesh_wp.id
    mtp.center = wp.vec3(*center)
    mtp.radius = radius
    mtp.pivot = wp.vec3(*pivot)
    mtp.axis = wp.vec3(*axis)
    mtp.qadr = 0
    mtp.q0 = 0.0
    mtp.cutoff = float(PLANTAR_RAY_MAX_GAP_M)
    mtp.free = int(TOP_FREE)
    mtp.pressed = int(TOP_PRESSED)
    conn = wp.empty(n, dtype=int, device=dev)
    gap = wp.empty(n, dtype=float, device=dev)
    on_toe = wp.empty(n, dtype=wp.bool, device=dev)
    env0 = wp.zeros(1, dtype=wp.int32, device=dev)

    hc_np, hg_np = hconn.numpy(), hgap.numpy()
    heel_act = hc_np == TOP_PRESSED
    heel_min_mm = float(hg_np[heel_act].min() * 1e3) if heel_act.any() else 0.0
    heel_med_mm = float(np.median(hg_np[heel_act]) * 1e3) if heel_act.any() else 0.0

    best_abs_med, best_deg, best_med_mm = 1e9, 0.0, 0.0
    best_toe_min_mm, best_below_neg10 = 0.0, 0
    for deg in np.linspace(-15.0, 0.0, 31):
        qpos = wp.full((1, 1), float(np.deg2rad(deg)), dtype=float, device=dev)
        wp.launch(
            _moving_plantar_rays,
            (1, n),
            inputs=[env0, mtp, qpos, wp.vec3(*up), n, anc_wp, rest_wp, hconn, hgap],
            outputs=[conn, gap, on_toe],
            device=dev,
        )
        ot = on_toe.numpy()
        if ot.sum() < 10:
            continue
        g_np = gap.numpy()
        c_np = conn.numpy()
        med_mm = float(np.median(g_np[ot]) * 1e3)
        if abs(med_mm) < best_abs_med:
            best_abs_med, best_deg, best_med_mm = abs(med_mm), float(deg), med_mm
            best_toe_min_mm = float(g_np[ot].min() * 1e3)
            act_all = c_np == TOP_PRESSED
            best_below_neg10 = int((g_np[act_all] < -0.010).sum())

    diag = {
        "heel_min_gap_mm": round(heel_min_mm, 2),
        "heel_median_gap_mm": round(heel_med_mm, 2),
        "toe_min_gap_mm": round(best_toe_min_mm, 2),
        "cols_below_neg10mm": best_below_neg10,
    }
    return round(best_deg, 2), round(best_med_mm, 2), diag


def calibrate_subject_shoe_mounts(
    scale_dict: dict,
    base_cal_path: Path,
    shoe_name: str,
    train_clips: list[Path],
    out_path: Path,
    *,
    max_clips: int = 4,
) -> dict:
    """Fast vectorized per-subject calibration of shoe mount [dx, dy, dz, pitch_deg, toe_rest_deg] and plantar mesh."""
    import mujoco
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_mshuman700_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        foot_scale_from_model,
        load_foot_shoe,
        mount_rotation,
        scale_shoe_footprint,
    )

    t_start = time.perf_counter()
    base_cal = json.loads(base_cal_path.read_text(encoding="utf-8"))
    base_mount = dict(base_cal["shoe_mount"])
    clips = _select_calibration_clips(train_clips, max_clips=max_clips)
    if not clips:
        raise ValueError(f"No training clips available to calibrate {shoe_name}")

    model = mshuman700.compiled_model(locomotion=True, subject_scale=scale_dict)
    model_mtp = get_mshuman700_cfg(
        locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=scale_dict
    ).spec_fn().compile()
    neutral_mtp = mujoco.MjData(model_mtp)
    mujoco.mj_forward(model_mtp, neutral_mtp)
    kin = _foot_kinematics_from_clips(model, clips, stride=2)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)

    sides_ctx: dict[str, dict] = {}
    for side_idx, (side, prefix) in enumerate((("r", "right"), ("l", "left"))):
        s_foot = foot_scale_from_model(model, side)
        shoe = scale_shoe_footprint(load_foot_shoe(base_mount[f"{prefix}_artifact"], side), s_foot)
        plantar_path = base_mount.get(f"{prefix}_plantar_mesh")
        cm = _prepare_side_contact_model(model, neutral, shoe, side, plantar_path, base_mount, prefix)

        pf = kin["pf"][:, side_idx]
        rf = kin["rf"][:, side_idx]
        ref_fz = kin["fz"][:, side_idx]
        valid = kin["fz_valid"][:, side_idx]
        ref_cop = kin["cop"][:, side_idx]
        cop_valid = kin["cop_valid"][:, side_idx] & valid & (ref_fz > 100.0)
        foot_up_z = (rf @ cm["p_axis_base"])[:, 2] if cm["tilted"] else rf[:, 2, 2]
        fit_valid = _stance_fit_mask(rf, ref_fz, valid, foot_up_z)

        init_off = tuple(float(v) for v in base_mount[f"{prefix}_offset_m"])
        init_angles = (
            float(base_mount.get(f"{prefix}_pitch_deg", 0.0)),
            float(base_mount.get(f"{prefix}_roll_deg", 0.0)),
            float(base_mount.get(f"{prefix}_yaw_deg", 0.0)),
        )
        fz_before, _ = _eval_side_mount(cm, pf[fit_valid], rf[fit_valid], *init_off, *init_angles)
        before_rmse = float(np.sqrt(np.mean((fz_before - ref_fz[fit_valid]) ** 2))) if fit_valid.any() else 0.0

        sides_ctx[prefix] = {
            "side": side,
            "s_foot": s_foot,
            "shoe": shoe,
            "plantar_path": plantar_path,
            "cm": cm,
            "pf": pf,
            "rf": rf,
            "ref_fz": ref_fz,
            "ref_cop": ref_cop,
            "cop_valid": cop_valid,
            "fit_valid": fit_valid,
            "init_off": init_off,
            "init_angles": init_angles,
            "before_rmse": before_rmse,
        }

    def _side_rmse(prefix: str, dx: float, dy: float, dz: float, pitch: float) -> float:
        ctx = sides_ctx[prefix]
        fv = ctx["fit_valid"]
        if not fv.any():
            return 0.0
        _, roll0, yaw0 = ctx["init_angles"]
        fz_p, _ = _eval_side_mount(ctx["cm"], ctx["pf"][fv], ctx["rf"][fv], dx, dy, dz, pitch, roll0, yaw0)
        err = fz_p - ctx["ref_fz"][fv]
        return float(np.sqrt(np.mean(err * err)))

    # Stage A1: Global coarse grid over shared (dz_mm, pitch_deg) in [-34..+20] mm x [-8..+8] deg
    dz_lo, dz_hi = -35.0, 20.0
    p_lo, p_hi = -8.0, 8.0
    p_base_r = sides_ctx["right"]["init_angles"][0]
    p_base_l = sides_ctx["left"]["init_angles"][0]
    p_base_mid = 0.5 * (p_base_r + p_base_l)

    best_grid = (1e12, 0.0, 0.0)
    for dz_mm in range(-34, 21, 2):
        for pitch_d in range(-8, 9, 2):
            rr = _side_rmse("right", 0.0, 0.0, dz_mm * 1e-3, float(pitch_d))
            rl = _side_rmse("left", 0.0, 0.0, dz_mm * 1e-3, float(pitch_d))
            score = 0.5 * (rr + rl) + 0.25 * (float(pitch_d) - p_base_mid) ** 2
            if score < best_grid[0]:
                best_grid = (score, float(dz_mm), float(pitch_d))

    # Stage A2: Joint L/R polish with smooth L2 symmetry regularization (breaks dz/pitch valley collinearity)
    def _joint_loss(x: np.ndarray) -> float:
        dz_r, p_r, dz_l, p_l = (float(v) for v in x)
        if not (dz_lo <= dz_r <= dz_hi and dz_lo <= dz_l <= dz_hi and p_lo <= p_r <= p_hi and p_lo <= p_l <= p_hi):
            return 1e9
        rr = _side_rmse("right", 0.0, 0.0, dz_r * 1e-3, p_r)
        rl = _side_rmse("left", 0.0, 0.0, dz_l * 1e-3, p_l)
        sym = 2.0 * (dz_r - dz_l) ** 2 + 8.0 * (p_r - p_l) ** 2
        prior = 0.25 * ((p_r - p_base_r) ** 2 + (p_l - p_base_l) ** 2)
        return 0.5 * (rr + rl) + sym + prior

    x0_joint = np.array([best_grid[1], best_grid[2], best_grid[1], best_grid[2]], dtype=np.float64)
    simplex_joint = np.tile(x0_joint, (5, 1))
    simplex_joint[1, 0] += 2.0
    simplex_joint[2, 1] += 1.5
    simplex_joint[3, 2] += 2.0
    simplex_joint[4, 3] += 1.5
    res_joint = minimize(
        _joint_loss,
        x0_joint,
        method="Nelder-Mead",
        options={"initial_simplex": simplex_joint, "xatol": 0.2, "fatol": 0.5, "maxiter": 180},
    )
    best_params: dict[str, list[float]] = {
        "right": [0.0, 0.0, float(np.clip(res_joint.x[0], dz_lo, dz_hi)) * 1e-3, float(np.clip(res_joint.x[1], p_lo, p_hi))],
        "left": [0.0, 0.0, float(np.clip(res_joint.x[2], dz_lo, dz_hi)) * 1e-3, float(np.clip(res_joint.x[3], p_lo, p_hi))],
    }

    # Stage B: Refine (dx_mm, dy_mm) against CoP XY per side when available (keep only if Fz RMSE stays clean)
    for prefix in ("right", "left"):
        ctx = sides_ctx[prefix]
        cop_valid = ctx["cop_valid"]
        if cop_valid.sum() < 40:
            continue
        other = "left" if prefix == "right" else "right"
        _, _, best_dz, best_pitch = best_params[prefix]
        _, _, other_dz, other_pitch = best_params[other]
        best_rmse = _side_rmse(prefix, 0.0, 0.0, best_dz, best_pitch)
        _, roll0, yaw0 = ctx["init_angles"]
        rot_b = mount_rotation(pitch_deg=best_pitch, roll_deg=roll0, yaw_deg=yaw0)
        cm = ctx["cm"]
        pf_c = ctx["pf"][cop_valid]
        rf_c = ctx["rf"][cop_valid]
        rcop_c = ctx["ref_cop"][cop_valid]

        def loss_xy(x: np.ndarray) -> float:
            dx_mm, dy_mm = float(x[0]), float(x[1])
            dx, dy = dx_mm * 1e-3, dy_mm * 1e-3
            if not (-0.012 <= dx <= 0.012 and -0.012 <= dy <= 0.012):
                return 1e6
            fz_p, fn_p = _eval_side_mount(cm, pf_c, rf_c, dx, dy, best_dz, best_pitch, roll0, yaw0)
            fz_c = np.maximum(fz_p, 1e-3)
            anc = (cm["base_pts"] @ rot_b.T + np.array([dx, dy, best_dz])) @ cm["foot_r0"]
            xy_w = pf_c[:, None, :2] + np.einsum("tij,cj->tci", rf_c[:, :2, :], anc)
            cop_pred = np.einsum("tc,tci->ti", fn_p, xy_w) / fz_c[:, None]
            return float(np.sqrt(np.mean((cop_pred - rcop_c) ** 2))) + 2e-5 * (dx_mm * dx_mm + dy_mm * dy_mm)

        simplex_xy = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]], dtype=np.float64)
        res_xy = minimize(
            loss_xy,
            np.array([0.0, 0.0]),
            method="Nelder-Mead",
            options={"initial_simplex": simplex_xy, "xatol": 0.5, "fatol": 1e-4, "maxiter": 40},
        )
        cand_dx = float(np.clip(res_xy.x[0], -12.0, 12.0)) * 1e-3
        cand_dy = float(np.clip(res_xy.x[1], -12.0, 12.0)) * 1e-3
        x0_zp2 = np.array([best_dz * 1e3, best_pitch], dtype=np.float64)
        simplex_zp2 = np.array([x0_zp2, x0_zp2 + [1.5, 0.0], x0_zp2 + [0.0, 1.0]], dtype=np.float64)
        res_zp2 = minimize(
            lambda x: _side_rmse(prefix, cand_dx, cand_dy, float(x[0]) * 1e-3, float(x[1]))
            + 2.0 * (float(x[0]) - other_dz * 1e3) ** 2
            + 8.0 * (float(x[1]) - other_pitch) ** 2
            if (dz_lo <= x[0] <= dz_hi and p_lo <= x[1] <= p_hi)
            else 1e9,
            x0_zp2,
            method="Nelder-Mead",
            options={"initial_simplex": simplex_zp2, "xatol": 0.25, "fatol": 0.5, "maxiter": 40},
        )
        cand_dz = float(np.clip(res_zp2.x[0], dz_lo, dz_hi)) * 1e-3
        cand_pitch = float(np.clip(res_zp2.x[1], p_lo, p_hi))
        cand_rmse = _side_rmse(prefix, cand_dx, cand_dy, cand_dz, cand_pitch)
        if cand_rmse <= best_rmse * 1.01:
            best_params[prefix] = [cand_dx, cand_dy, cand_dz, cand_pitch]

    cal_mount = dict(base_mount)
    metrics: dict[str, dict] = {}
    for prefix in ("right", "left"):
        ctx = sides_ctx[prefix]
        best_dx, best_dy, best_dz, best_pitch = best_params[prefix]
        _, roll0, yaw0 = ctx["init_angles"]
        after_rmse = _side_rmse(prefix, best_dx, best_dy, best_dz, best_pitch)
        subj_plantar = _write_subject_plantar_mesh(
            ctx["plantar_path"],
            out_path.parent / f"{shoe_name}_{prefix}_plantar.npz",
            model,
            neutral,
            ctx["shoe"],
            ctx["side"],
            ctx["init_off"],
            ctx["init_angles"],
            (best_dx, best_dy, best_dz),
            (best_pitch, roll0, yaw0),
            s_foot=ctx["s_foot"],
        )
        eff_plantar = str(subj_plantar.resolve()) if subj_plantar is not None else ctx["plantar_path"]
        if subj_plantar is not None:
            cal_mount[f"{prefix}_plantar_mesh"] = eff_plantar

        toe_rest_deg, toe_med_gap_mm, gap_diag = _fit_toe_rest_deg(
            model_mtp,
            neutral_mtp,
            ctx["shoe"],
            ctx["side"],
            eff_plantar,
            (best_dx, best_dy, best_dz),
            best_pitch,
            roll0,
            yaw0,
        )
        cal_mount[f"{prefix}_offset_m"] = [round(best_dx, 5), round(best_dy, 5), round(best_dz, 5)]
        cal_mount[f"{prefix}_pitch_deg"] = round(best_pitch, 3)
        cal_mount[f"{prefix}_toe_rest_deg"] = toe_rest_deg
        metrics[prefix] = {
            "fz_rmse_before_n": round(ctx["before_rmse"], 2),
            "fz_rmse_after_n": round(after_rmse, 2),
            "offset_m": cal_mount[f"{prefix}_offset_m"],
            "pitch_deg": cal_mount[f"{prefix}_pitch_deg"],
            "toe_rest_deg": toe_rest_deg,
            "toe_median_gap_mm": toe_med_gap_mm,
            **gap_diag,
            "n_fit_frames": int(ctx["fit_valid"].sum()),
        }

    elapsed = time.perf_counter() - t_start
    summary = {
        "subject_scale": scale_dict,
        "shoe_name": shoe_name,
        "base_calibration": str(base_cal_path.resolve()),
        "fit_clips": [str(p.resolve()) for p in clips],
        "shoe_mount": cal_mount,
        "prescribed_replay_metrics": metrics,
        "elapsed_s": round(elapsed, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Calibrate {shoe_name}] {elapsed:.2f}s | "
        f"R: {metrics['right']['fz_rmse_before_n']}->{metrics['right']['fz_rmse_after_n']} N "
        f"(off={metrics['right']['offset_m']}, pitch={metrics['right']['pitch_deg']}°, toe={metrics['right']['toe_rest_deg']}°, "
        f"gap={metrics['right']['toe_median_gap_mm']}mm, <-10mm={metrics['right']['cols_below_neg10mm']}) | "
        f"L: {metrics['left']['fz_rmse_before_n']}->{metrics['left']['fz_rmse_after_n']} N "
        f"(off={metrics['left']['offset_m']}, pitch={metrics['left']['pitch_deg']}°, toe={metrics['left']['toe_rest_deg']}°, "
        f"gap={metrics['left']['toe_median_gap_mm']}mm, <-10mm={metrics['left']['cols_below_neg10mm']})",
        flush=True,
    )
    return summary


def _resolve_canonical_mount(canonical_shoe: dict) -> dict:
    """Resolve relative paths in canonical_mounts.json into a complete, zero-warp shoe_mount dict."""
    mount = {}
    for k, v in canonical_shoe.items():
        if k in ("right_artifact", "left_artifact", "right_plantar_mesh", "left_plantar_mesh"):
            p = Path(v)
            mount[k] = str((p if p.is_absolute() else ROOT / p).resolve())
        elif k in (
            "right_offset_m", "left_offset_m",
            "right_pitch_deg", "left_pitch_deg",
            "right_roll_deg", "left_roll_deg",
            "right_yaw_deg", "left_yaw_deg",
            "right_mass_kg", "left_mass_kg",
            "right_toe_rest_deg", "left_toe_rest_deg",
            "right_mtp_stiffness_nm_rad", "left_mtp_stiffness_nm_rad",
            "friction", "normal_damping", "bristle_shear_fraction", "bristle_damping_time_s",
        ):
            mount[k] = v
    return mount


def _apply_clip_root_z_shift(clip_path: Path, target_shift_m: float) -> None:
    """Idempotently set a calibrated clip's constant canonical_root_z_shift_m on root_pos[:, 2]."""
    with np.load(clip_path, allow_pickle=True) as data:
        payload = {k: data[k].copy() for k in data.files}
    prev_shift = float(payload.get("canonical_root_z_shift_m", 0.0))
    delta = float(target_shift_m) - prev_shift
    if abs(delta) < 1e-7 and "canonical_root_z_shift_m" in payload:
        return
    rp = payload["root_pos"].astype(np.float64, copy=True)
    rp[:, 2] += delta
    payload["root_pos"] = rp.astype(payload["root_pos"].dtype)
    payload["canonical_root_z_shift_m"] = np.asarray(float(target_shift_m), dtype=np.float32)
    tmp_path = clip_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(clip_path)


def align_canonical_shoe_motion(
    scale_dict: dict,
    canonical_shoe: dict,
    shoe_name: str,
    train_clips: list[Path],
    all_clips: list[Path],
    out_summary: Path,
    *,
    max_fit_clips: int = 4,
) -> dict:
    """Keep the physical shoe mount 100% canonical (zero-warp) and align ONLY a 1-DOF constant motion root_z datum."""
    import mujoco
    from scipy.optimize import minimize_scalar
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        foot_scale_from_model,
        load_foot_shoe,
        scale_shoe_footprint,
    )

    t0 = time.perf_counter()
    mount = _resolve_canonical_mount(canonical_shoe)
    model = mshuman700.compiled_model(locomotion=True, subject_scale=scale_dict)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)

    # Group clips by trial (e.g. FR3_1, FR3_2): each trial has its own Visual3D static calibration & floor datum.
    trial_groups: dict[str, list[Path]] = {}
    for cp in all_clips:
        trial_groups.setdefault(cp.stem, []).append(cp)

    side_models = []
    for side, prefix in (("r", "right"), ("l", "left")):
        s_foot = foot_scale_from_model(model, side)
        shoe = scale_shoe_footprint(load_foot_shoe(mount[f"{prefix}_artifact"], side), s_foot)
        cm = _prepare_side_contact_model(model, neutral, shoe, side, mount[f"{prefix}_plantar_mesh"], mount, prefix)
        side_models.append((prefix, cm))

    train_set = {p.resolve() for p in train_clips}
    trial_shifts: dict[str, float] = {}
    used_fit_clips: list[Path] = []
    all_before: dict[str, list[np.ndarray]] = {"right": [], "left": []}
    all_after: dict[str, list[np.ndarray]] = {"right": [], "left": []}
    all_ref: dict[str, list[np.ndarray]] = {"right": [], "left": []}

    for trial_name, trial_all in sorted(trial_groups.items()):
        trial_train = [p for p in trial_all if p.resolve() in train_set] or trial_all
        fit_clips = _select_calibration_clips(trial_train, max_clips=max(2, max_fit_clips // max(len(trial_groups), 1)))
        used_fit_clips.extend(fit_clips)
        for cp in fit_clips:
            _apply_clip_root_z_shift(cp, 0.0)
        kin = _foot_kinematics_from_clips(model, fit_clips, stride=2)
        side_fit_data = []
        for s_idx, (prefix, cm) in enumerate(side_models):
            pf, rf, ref_fz, valid = kin["pf"][:, s_idx], kin["rf"][:, s_idx], kin["fz"][:, s_idx], kin["fz_valid"][:, s_idx]
            foot_up_z = (rf @ cm["p_axis_base"])[:, 2] if cm["tilted"] else rf[:, 2, 2]
            fm = _stance_fit_mask(rf, ref_fz, valid, foot_up_z)
            if fm.sum() >= 5:
                side_fit_data.append((prefix, cm, pf[fm], rf[fm], ref_fz[fm]))

        if side_fit_data:
            def _obj_joint(dz_m: float) -> float:
                errs = []
                for _, cm, p, r, fz_ref in side_fit_data:
                    ps = p.copy()
                    ps[:, 2] += dz_m
                    fzp, _ = _eval_side_mount(cm, ps, r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    errs.append((fzp - fz_ref) ** 2)
                return float(np.sqrt(np.mean(np.concatenate(errs))))

            res_z = minimize_scalar(_obj_joint, bounds=(-0.020, 0.010), method="bounded")
            dz_trial = float(res_z.x)
        else:
            dz_trial = 0.0
        trial_shifts[trial_name] = round(dz_trial, 6)
        for cp in trial_all:
            _apply_clip_root_z_shift(cp, dz_trial)
        for prefix, cm, p, r, fz_ref in side_fit_data:
            fz_b, _ = _eval_side_mount(cm, p, r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            ps = p.copy()
            ps[:, 2] += dz_trial
            fz_a, _ = _eval_side_mount(cm, ps, r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            all_before[prefix].append(fz_b)
            all_after[prefix].append(fz_a)
            all_ref[prefix].append(fz_ref)

    root_z_shift_m = float(np.mean(list(trial_shifts.values()))) if trial_shifts else 0.0
    fit_clips = used_fit_clips
    metrics = {}
    for prefix, cm in side_models:
        if not all_ref[prefix]:
            continue
        fz_before = np.concatenate(all_before[prefix])
        fz_after = np.concatenate(all_after[prefix])
        fz_ref = np.concatenate(all_ref[prefix])
        gap_mm = cm["gap0"] * 1e3
        metrics[prefix] = {
            "fz_rmse_before_n": round(float(np.sqrt(np.mean((fz_before - fz_ref) ** 2))), 2),
            "fz_rmse_after_n": round(float(np.sqrt(np.mean((fz_after - fz_ref) ** 2))), 2),
            "offset_m": [0.0, 0.0, 0.0],
            "pitch_deg": 0.0,
            "toe_rest_deg": float(mount[f"{prefix}_toe_rest_deg"]),
            "min_gap_mm": round(float(gap_mm.min()), 2),
            "cols_below_neg10mm": int((gap_mm < -10.0).sum()),
            "n_fit_frames": int(len(fz_ref)),
        }

    elapsed = time.perf_counter() - t0
    summary = {
        "attachment_mode": "canonical_zero_warp",
        "subject_scale": scale_dict,
        "shoe_name": shoe_name,
        "motion_root_z_shift_m": round(root_z_shift_m, 6),
        "motion_root_z_shift_by_trial_m": trial_shifts,
        "fit_clips": [str(p.resolve()) for p in fit_clips],
        "shoe_mount": mount,
        "prescribed_replay_metrics": metrics,
        "elapsed_s": round(elapsed, 2),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    r_m = metrics.get("right", {})
    l_m = metrics.get("left", {})
    print(
        f"[Canonical {shoe_name}] {elapsed:.2f}s | mount=ZERO-WARP (toe={mount['right_toe_rest_deg']:+.2f}°) | "
        f"motion root_z={root_z_shift_m*1e3:+.2f}mm | "
        f"R: {r_m.get('fz_rmse_before_n')}->{r_m.get('fz_rmse_after_n')} N (<-10mm={r_m.get('cols_below_neg10mm')}) | "
        f"L: {l_m.get('fz_rmse_before_n')}->{l_m.get('fz_rmse_after_n')} N (<-10mm={l_m.get('cols_below_neg10mm')})",
        flush=True,
    )
    return summary


def _prescribed_replay_clip_qc(
    scale_dict: dict,
    cal_summary: dict,
    clips: list[Path],
    *,
    max_fz_rmse_n: float = 350.0,
    max_peak_fz_bw: float = 4.5,
) -> dict[Path, dict]:
    """Evaluate per-clip midstance prescribed-replay Fz RMSE and peak Fz against the calibrated shoe mount."""
    if not clips:
        return {}
    import mujoco
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        foot_scale_from_model,
        load_foot_shoe,
        scale_shoe_footprint,
    )

    model = mshuman700.compiled_model(locomotion=True, subject_scale=scale_dict)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)
    bw_n = float(model.body_mass.sum() * abs(model.opt.gravity[2]))

    mount = cal_summary["shoe_mount"]
    side_models = []
    for side, prefix in (("r", "right"), ("l", "left")):
        s_foot = foot_scale_from_model(model, side)
        shoe = scale_shoe_footprint(load_foot_shoe(mount[f"{prefix}_artifact"], side), s_foot)
        # Note: cal_summary's plantar_mesh is already rigidly transformed to mount, so base_mount == mount.
        cm = _prepare_side_contact_model(model, neutral, shoe, side, mount.get(f"{prefix}_plantar_mesh"), mount, prefix)
        off = tuple(float(v) for v in mount[f"{prefix}_offset_m"])
        angles = (
            float(mount.get(f"{prefix}_pitch_deg", 0.0)),
            float(mount.get(f"{prefix}_roll_deg", 0.0)),
            float(mount.get(f"{prefix}_yaw_deg", 0.0)),
        )
        side_models.append((cm, off, angles))

    results: dict[Path, dict] = {}
    for clip_path in clips:
        kin = _foot_kinematics_from_clips(model, [clip_path], stride=2)
        rmses: list[float] = []
        peaks_n: list[float] = []
        for s_idx, (cm, off, angles) in enumerate(side_models):
            pf = kin["pf"][:, s_idx]
            rf = kin["rf"][:, s_idx]
            ref_fz = kin["fz"][:, s_idx]
            valid = kin["fz_valid"][:, s_idx]
            foot_up_z = (rf @ cm["p_axis_base"])[:, 2] if cm["tilted"] else rf[:, 2, 2]
            fit_mask = _stance_fit_mask(rf, ref_fz, valid, foot_up_z)
            if fit_mask.sum() < 5:
                continue
            fz_p, _ = _eval_side_mount(cm, pf[fit_mask], rf[fit_mask], *off, *angles)
            rmses.append(float(np.sqrt(np.mean((fz_p - ref_fz[fit_mask]) ** 2))))
            peaks_n.append(float(fz_p.max()))
        max_rmse = max(rmses) if rmses else 0.0
        max_peak = max(peaks_n) if peaks_n else 0.0
        peak_bw = max_peak / max(bw_n, 1.0)
        passed = (max_rmse <= max_fz_rmse_n) and (peak_bw <= max_peak_fz_bw)
        results[clip_path] = {
            "passed": passed,
            "max_fz_rmse_n": round(max_rmse, 1),
            "max_peak_fz_n": round(max_peak, 1),
            "max_peak_fz_bw": round(peak_bw, 2),
        }
    return results


def _init_clip_worker() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _process_one_clip(task: dict) -> dict:
    """Retarget, run kinematic QC, and attach GRF for a single clip window (safe for multiprocessing)."""
    out = Path(task["out"])
    tdir = Path(task["tdir"])
    raw_clip = Path(task["raw_clip"])
    grf_clip = Path(task["grf_clip"])
    rel = str(grf_clip.relative_to(out))
    tag_desc = f"{task['trial_name']} {task['split']} {task['tag']}"

    if task["force_retarget"]:
        for p in (raw_clip, raw_clip.with_suffix(".qc.json"), grf_clip, grf_clip.with_suffix(".grf.json")):
            if p.exists():
                p.unlink()

    if not raw_clip.is_file():
        try:
            rep = import_clip(
                tdir,
                raw_clip,
                start=task["sf"],
                frames=task["clip_frames"],
                speed=None,
                shoe_artifacts=(Path(task["shoe_right"]), Path(task["shoe_left"])),
                zero_slip=True,
                subject_scale=task["scale_path"],
                shoe_toe_rest_deg=tuple(task["shoe_toe_rest_deg"]) if task.get("shoe_toe_rest_deg") is not None else None,
            )
        except ValueError as exc:
            return {
                "idx": task["idx"],
                "status": "rejected",
                "reject": {"clip": rel, "reason": str(exc)},
                "log": f"[SKIP WINDOW] {tag_desc}: {exc}",
            }
    else:
        rep = json.loads(raw_clip.with_suffix(".qc.json").read_text(encoding="utf-8"))

    seg_err = rep.get("pre_projection_qc", {}).get("segment_median_error_deg")
    jc_err = rep.get("pre_projection_qc", {}).get("joint_center_p95_error_mm_hip_knee_ankle_right_then_left")
    max_seg = float(np.max(seg_err)) if seg_err is not None else 0.0
    if max_seg > task["max_seg_err_deg"]:
        return {
            "idx": task["idx"],
            "status": "rejected",
            "reject": {"clip": rel, "max_seg_deg": round(max_seg, 2), "seg_deg": seg_err},
            "log": f"[QC REJECT] {tag_desc}: max_seg_med={max_seg:.1f} deg > {task['max_seg_err_deg']}",
        }

    rms = rep.get("cluster_median_rms_mm_pelvis_r_thigh_shank_foot_l_thigh_shank_foot")
    foot_rms_mm = float(max(rms[3], rms[6])) if rms and len(rms) >= 7 else 0.0
    if foot_rms_mm > task["max_foot_rms_mm"]:
        return {
            "idx": task["idx"],
            "status": "rejected",
            "reject": {"clip": rel, "max_foot_rms_mm": round(foot_rms_mm, 2)},
            "log": f"[QC REJECT] {tag_desc}: foot_med_rms={foot_rms_mm:.1f} mm > {task['max_foot_rms_mm']}",
        }

    with np.load(raw_clip, allow_pickle=True) as clip_data:
        clip_fps = float(clip_data["fps"])
        max_rv = float((np.linalg.norm(np.diff(clip_data["root_pos"], axis=0), axis=1) * clip_fps).max())
        max_dq = float(np.rad2deg(np.abs(np.diff(clip_data["joint_pos"], axis=0)) * clip_fps).max())
    if max_rv > task["max_root_vel_mps"] or max_dq > task["max_joint_vel_dps"]:
        return {
            "idx": task["idx"],
            "status": "rejected",
            "reject": {"clip": rel, "max_root_vel_mps": round(max_rv, 2), "max_joint_vel_dps": round(max_dq, 1)},
            "log": f"[QC REJECT] {tag_desc}: max_rv={max_rv:.1f} m/s, max_dq={max_dq:.0f} deg/s",
        }

    if not grf_clip.is_file():
        grf_clip.parent.mkdir(parents=True, exist_ok=True)
        try:
            prepare_grf(raw_clip, grf_clip, full_contact=True)
        except ValueError as exc:
            return {
                "idx": task["idx"],
                "status": "rejected",
                "reject": {"clip": rel, "reason": str(exc)},
                "log": f"[SKIP GRF] {tag_desc}: {exc}",
            }

    return {
        "idx": task["idx"],
        "status": "ok",
        "split": task["split"],
        "grf_clip": str(grf_clip),
        "qc": {
            "clip": rel,
            "max_seg_deg": round(max_seg, 2),
            "foot_rms_mm": round(foot_rms_mm, 2),
            "max_rv": round(max_rv, 2),
            "max_dq": round(max_dq, 1),
            "jc_mm": jc_err,
        },
        "log": None,
    }


def _fmt_sec(sec: float) -> str:
    return f"{sec:04.1f}s".replace(".", "p")


def main() -> None:
    default_workers = min(12, max(1, (os.cpu_count() or 4) // 2))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. F16")
    parser.add_argument("--out", type=Path, required=True, help="Output subject dataset directory")
    parser.add_argument("--puma-root", type=Path, default=DEFAULT_PUMA_ROOT)
    parser.add_argument("--parvo-zip", type=Path, default=DEFAULT_PARVO_ZIP)
    parser.add_argument("--v3d-app", type=Path, default=DEFAULT_V3D_APP)
    parser.add_argument("--canonical-mounts", type=Path, default=DEFAULT_CANONICAL_MOUNTS,
                        help="Canonical zero-warp shoe manifest (ONE plantar surface + fixed FR3/Dev3 mounts)")
    parser.add_argument("--legacy-warp-mounts", action="store_true",
                        help="Use legacy per-subject (dz, pitch) shoe-mount warping instead of canonical mounts")
    parser.add_argument("--fr3-calibration", type=Path, default=DEFAULT_FR3_CAL)
    parser.add_argument("--dev3-calibration", type=Path, default=DEFAULT_DEV3_CAL)
    parser.add_argument("--trials", type=int, nargs="+", default=[1, 2], help="Trial numbers to ingest (default: 1 2)")
    parser.add_argument("--workers", type=int, default=default_workers, help="Parallel worker processes for clip retargeting")
    parser.add_argument("--max-seg-err-deg", type=float, default=30.0, help="Reject clips with median segment error above this (catches marker swaps)")
    parser.add_argument("--max-foot-rms-mm", type=float, default=10.0, help="Reject clips with foot cluster median RMS above this [mm]")
    parser.add_argument("--max-root-vel-mps", type=float, default=12.0, help="Reject clips with single-frame root speed above this [m/s]")
    parser.add_argument("--max-joint-vel-dps", type=float, default=2500.0, help="Reject clips with single-frame joint speed above this [deg/s]")
    parser.add_argument("--max-fz-rmse-n", type=float, default=None, help="Reject clips with post-align midstance prescribed-replay Fz RMSE above this [N]")
    parser.add_argument("--max-peak-fz-bw", type=float, default=None, help="Reject clips with post-align midstance peak Fz above this multiple of body weight")
    parser.add_argument("--force-export", action="store_true", help="Re-run Visual3D export even if files exist")
    parser.add_argument("--force-retarget", action="store_true", help="Re-run retargeting and GRF attachment")
    parser.add_argument("--force-calibrate", action="store_true", help="Re-run motion datum alignment / shoe calibration")
    parser.add_argument("--skip-calibrate", action="store_true", help="Skip motion datum alignment / shoe calibration")
    args = parser.parse_args()
    use_canonical = not args.legacy_warp_mounts
    max_fz_rmse_n = float(args.max_fz_rmse_n) if args.max_fz_rmse_n is not None else (900.0 if use_canonical else 350.0)
    max_peak_fz_bw = float(args.max_peak_fz_bw) if args.max_peak_fz_bw is not None else (6.5 if use_canonical else 4.5)
    canonical_manifest = json.loads(args.canonical_mounts.read_text(encoding="utf-8")) if use_canonical else None

    subject = args.subject.upper()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Metadata + experimental Parvo metabolics
    datasheet = args.puma_root / "Metadata" / "PUMA_fatigue_datasheet.xlsx"
    meta = parse_subject_metadata(datasheet, subject)
    exp_metab = extract_experimental_metabolics(args.parvo_zip, meta)
    (out / "experimental_metabolics.json").write_text(json.dumps(exp_metab, indent=2) + "\n", encoding="utf-8")
    pre_sum = exp_metab.get("sessions", {}).get("PRE", {}).get("summary", {}).get("power_peronnet_w_kg", {})
    print(
        f"[Meta] {subject}: mass={meta['mass_pre_kg']} kg, speed={meta['belt_speed_m_s']} m/s | "
        f"PRE Parvo P-M: FR3={pre_sum.get('FR3')} vs Dev3={pre_sum.get('Dev3')} W/kg ({pre_sum.get('pct_dev3_vs_fr3')}%)",
        flush=True,
    )

    # 2. Discover C3Ds + Visual3D headless export
    cmz_path, trials = discover_subject_trials(args.puma_root, subject, tuple(args.trials))
    trial_dirs = export_visual3d_trials(
        args.v3d_app, cmz_path, trials, out / "v3d_exports", meta, force=args.force_export
    )
    req_centers = ("LHIP", "RHIP", "LKNEE", "RKNEE", "LANKLE", "RANKLE")
    valid_trials, valid_dirs = [], []
    for tr, tdir in zip(trials, trial_dirs):
        missing = []
        for fname in ("static_joint_centers.txt", "motion_joint_centers.txt"):
            fpath = tdir / fname
            if not fpath.is_file():
                missing.append(fname)
                continue
            with fpath.open(encoding="utf-8", errors="ignore") as fh:
                _ = fh.readline()
                hdr = fh.readline()
            for c in req_centers:
                if c not in hdr:
                    missing.append(f"{fname}:{c}")
        if missing:
            print(f"[Skip Trial] {tr['name']}: incomplete V3D export ({', '.join(missing[:4])})", flush=True)
            continue
        valid_trials.append(tr)
        valid_dirs.append(tdir)
    if not {tr["shoe"] for tr in valid_trials} >= {"FR3", "Dev3"}:
        raise RuntimeError(f"{subject}: need at least one complete FR3 and Dev3 trial after V3D QC")
    trials, trial_dirs = valid_trials, valid_dirs

    # 3. Consensus SubjectScale
    scale_dict = compute_consensus_scale(trial_dirs, meta["mass_pre_kg"])
    scale_path = out / "subject_scale.json"
    scale_path.write_text(json.dumps(scale_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[Scale] {scale_dict}", flush=True)

    # 4. Shod retargeting + full-contact GRF attachment (parallelized across clips)
    if use_canonical:
        shoe_artifacts = {
            name: (
                Path(_resolve_canonical_mount(canonical_manifest["shoes"][name])["right_artifact"]),
                Path(_resolve_canonical_mount(canonical_manifest["shoes"][name])["left_artifact"]),
            )
            for name in ("FR3", "Dev3")
        }
        shoe_toe_rests = {
            name: (
                float(canonical_manifest["shoes"][name].get("right_toe_rest_deg", 0.0)),
                float(canonical_manifest["shoes"][name].get("left_toe_rest_deg", 0.0)),
            )
            for name in ("FR3", "Dev3")
        }
    else:
        shoe_artifacts = {
            "FR3": _shoe_artifacts_from_cal(args.fr3_calibration),
            "Dev3": _shoe_artifacts_from_cal(args.dev3_calibration),
        }
        shoe_toe_rests = {"FR3": None, "Dev3": None}
    clip_tasks: list[dict] = []
    for tr, tdir in zip(trials, trial_dirs):
        manifest = json.loads((tdir / "visual3d_manifest.json").read_text(encoding="utf-8"))
        point_hz = float(manifest["point_rate_hz"])
        _, pt = read_table(tdir / "motion_time.txt", ("TIME",), ("0",), "FRAME_NUMBERS", "ORIGINAL")
        n_total = len(pt)
        clip_frames = int(round(CLIP_DURATION_S * point_hz))
        shoe_r, shoe_l = shoe_artifacts[tr["shoe"]]

        for split, starts in (("train", TRAIN_STARTS_S), ("held-out", HELDOUT_STARTS_S)):
            for start_s in starts:
                sf = int(round(start_s * point_hz))
                if sf + clip_frames > n_total:
                    continue
                tag = _fmt_sec(start_s)
                raw_clip = out / "retargeted" / tr["shoe"] / split / tag / f"{tr['name']}.npz"
                grf_clip = out / "calibrated" / tr["shoe"] / split / tag / f"{tr['name']}.npz"
                clip_tasks.append(
                    {
                        "idx": len(clip_tasks),
                        "out": str(out),
                        "tdir": str(tdir),
                        "trial_name": tr["name"],
                        "split": split,
                        "tag": tag,
                        "sf": sf,
                        "clip_frames": clip_frames,
                        "raw_clip": str(raw_clip),
                        "grf_clip": str(grf_clip),
                        "shoe_right": str(shoe_r),
                        "shoe_left": str(shoe_l),
                        "shoe_toe_rest_deg": shoe_toe_rests[tr["shoe"]],
                        "scale_path": str(scale_path),
                        "force_retarget": bool(args.force_retarget),
                        "max_seg_err_deg": float(args.max_seg_err_deg),
                        "max_foot_rms_mm": float(args.max_foot_rms_mm),
                        "max_root_vel_mps": float(args.max_root_vel_mps),
                        "max_joint_vel_dps": float(args.max_joint_vel_dps),
                    }
                )

    t_clips = time.perf_counter()
    needs_work = sum(
        1 for t in clip_tasks if t["force_retarget"] or not Path(t["raw_clip"]).is_file() or not Path(t["grf_clip"]).is_file()
    )
    workers = max(1, int(args.workers))
    if workers > 1 and needs_work > 1:
        print(f"[Retarget] Processing {len(clip_tasks)} clips ({needs_work} uncached) with {min(workers, needs_work)} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=min(workers, needs_work), initializer=_init_clip_worker) as pool:
            results = list(pool.map(_process_one_clip, clip_tasks))
    else:
        results = [_process_one_clip(t) for t in clip_tasks]

    results.sort(key=lambda r: r["idx"])
    train_clips: list[Path] = []
    held_clips: list[Path] = []
    qc_summary: list[dict] = []
    rejected_clips: list[dict] = []
    for r in results:
        if r.get("log"):
            print(r["log"], flush=True)
        if r["status"] == "ok":
            qc_summary.append(r["qc"])
            (train_clips if r["split"] == "train" else held_clips).append(Path(r["grf_clip"]))
        else:
            rejected_clips.append(r["reject"])
    print(
        f"[Retarget] {len(train_clips)} train, {len(held_clips)} held-out, {len(rejected_clips)} rejected "
        f"in {time.perf_counter() - t_clips:.1f}s.",
        flush=True,
    )

    # 5. Canonical zero-warp shoe attachment + 1-DOF motion root_z alignment (or legacy warped calibration) + replay QC
    shoe_cal_paths: dict[str, str] = {}
    shoe_cal_metrics: dict[str, dict] = {}
    qc_by_rel = {row["clip"]: row for row in qc_summary}
    if not args.skip_calibrate:
        cal_dir = out / "shoe_calibrations"
        for shoe_name, base_cal in (("FR3", args.fr3_calibration), ("Dev3", args.dev3_calibration)):
            shoe_tag = f"/{shoe_name.lower()}/"
            shoe_train = [p for p in train_clips if shoe_tag in str(p).replace("\\", "/").lower()]
            shoe_held = [p for p in held_clips if shoe_tag in str(p).replace("\\", "/").lower()]
            if not shoe_train:
                continue
            cal_out = cal_dir / f"{shoe_name}_summary.json"
            existing = json.loads(cal_out.read_text(encoding="utf-8")) if cal_out.is_file() else None
            if use_canonical:
                canon_shoe = canonical_manifest["shoes"][shoe_name]
                needs_align = (
                    args.force_calibrate
                    or args.force_retarget
                    or existing is None
                    or existing.get("attachment_mode") != "canonical_zero_warp"
                )
                if needs_align:
                    cal_summary = align_canonical_shoe_motion(
                        scale_dict, canon_shoe, shoe_name, shoe_train, shoe_train + shoe_held, cal_out
                    )
                else:
                    cal_summary = existing
            else:
                if args.force_calibrate or existing is None:
                    cal_summary = calibrate_subject_shoe_mounts(
                        scale_dict, base_cal, shoe_name, shoe_train, cal_out
                    )
                else:
                    cal_summary = existing

            replay_qc = _prescribed_replay_clip_qc(
                scale_dict,
                cal_summary,
                shoe_train + shoe_held,
                max_fz_rmse_n=max_fz_rmse_n,
                max_peak_fz_bw=max_peak_fz_bw,
            )
            bad_clips = {p for p, r in replay_qc.items() if not r["passed"]}
            # If any calibration fit clip failed replay QC and enough clean clips remain, re-align without them.
            fit_set = {Path(p).resolve() for p in cal_summary.get("fit_clips", [])}
            clean_train = [p for p in shoe_train if p not in bad_clips]
            if bad_clips and any(p.resolve() in fit_set for p in bad_clips) and len(clean_train) >= 2:
                print(f"[Calibrate {shoe_name}] Re-aligning after excluding {len(bad_clips)} spike clip(s)...", flush=True)
                if use_canonical:
                    cal_summary = align_canonical_shoe_motion(
                        scale_dict, canonical_manifest["shoes"][shoe_name], shoe_name, clean_train, shoe_train + shoe_held, cal_out
                    )
                else:
                    cal_summary = calibrate_subject_shoe_mounts(
                        scale_dict, base_cal, shoe_name, clean_train, cal_out
                    )
                replay_qc = _prescribed_replay_clip_qc(
                    scale_dict,
                    cal_summary,
                    shoe_train + shoe_held,
                    max_fz_rmse_n=max_fz_rmse_n,
                    max_peak_fz_bw=max_peak_fz_bw,
                )
                bad_clips = {p for p, r in replay_qc.items() if not r["passed"]}

            for p, rep_q in replay_qc.items():
                rel = str(p.relative_to(out))
                if rep_q["passed"]:
                    if rel in qc_by_rel:
                        qc_by_rel[rel]["fz_rmse_n"] = rep_q["max_fz_rmse_n"]
                        qc_by_rel[rel]["peak_fz_bw"] = rep_q["max_peak_fz_bw"]
                else:
                    rejected_clips.append(
                        {
                            "clip": rel,
                            "reason": "prescribed_replay_spike",
                            "fz_rmse_n": rep_q["max_fz_rmse_n"],
                            "peak_fz_n": rep_q["max_peak_fz_n"],
                            "peak_fz_bw": rep_q["max_peak_fz_bw"],
                        }
                    )
                    print(
                        f"[QC REJECT REPLAY] {rel}: fz_rmse={rep_q['max_fz_rmse_n']} N, "
                        f"peak_fz={rep_q['max_peak_fz_n']} N ({rep_q['max_peak_fz_bw']} BW)",
                        flush=True,
                    )
            if bad_clips:
                train_clips = [p for p in train_clips if p not in bad_clips]
                held_clips = [p for p in held_clips if p not in bad_clips]
                bad_rels = {str(p.relative_to(out)) for p in bad_clips}
                qc_summary = [row for row in qc_summary if row["clip"] not in bad_rels]

            shoe_cal_paths[shoe_name] = str(cal_out.resolve())
            shoe_cal_metrics[shoe_name] = cal_summary.get("prescribed_replay_metrics", {})

    (out / "multi-train.txt").write_text("\n".join(str(p.resolve()) for p in train_clips) + "\n", encoding="utf-8")
    (out / "multi-held-out.txt").write_text("\n".join(str(p.resolve()) for p in held_clips) + "\n", encoding="utf-8")

    dataset_manifest = {
        "subject": subject,
        "cmz": str(cmz_path),
        "metadata": meta,
        "subject_scale": scale_dict,
        "n_train_clips": len(train_clips),
        "n_held_out_clips": len(held_clips),
        "n_rejected_clips": len(rejected_clips),
        "train_list": str((out / "multi-train.txt").resolve()),
        "held_out_list": str((out / "multi-held-out.txt").resolve()),
        "experimental_metabolics": str((out / "experimental_metabolics.json").resolve()),
        "shoe_calibrations": shoe_cal_paths,
        "shoe_calibration_metrics": shoe_cal_metrics,
        "retarget_qc": qc_summary,
        "rejected_clips": rejected_clips,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Done] {subject}: {len(train_clips)} train clips, {len(held_clips)} held-out clips "
        f"({len(rejected_clips)} rejected by QC) -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
