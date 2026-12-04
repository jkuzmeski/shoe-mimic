"""End-to-end subject ingest pipeline: Parvo metabolics, Visual3D export, retargeting, and GRF attachment.

Usage:
    uv run python scripts/ingest_subject.py --subject F16 --out data/subjects/F16
"""

from __future__ import annotations

import argparse
import io
import json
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
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
    foot_scale_from_model,
    load_foot_shoe,
    mount_rotation,
    scale_shoe_footprint,
)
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


def compute_consensus_scale(trial_dirs: list[Path], mass_kg: float, *, scale_feet: bool = False) -> dict:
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
) -> tuple[float, float]:
    """Find per-shoe passive MTP rest angle in [-12, 0] deg (negative = toe-up) minimizing |median toe gap|."""
    if not plantar_path or not Path(plantar_path).is_file():
        return 0.0, 0.0
    import trimesh
    import warp as wp
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        _moving_plantar_rays,
        _ToeSurface,
        mounted_anchors,
    )

    wp.init()
    dev = "cuda" if wp.is_cuda_available() else "cpu"
    anc = mounted_anchors(shoe, side, offset_m, pitch_deg, roll_deg, yaw_deg, model=model_mtp)
    rest = shoe.column_bed.rest_length_m
    with np.load(plantar_path, allow_pickle=False) as pm:
        verts, faces = pm["vertices_m"], pm["triangles"]
        up = np.asarray(pm["axis_local"], dtype=np.float64)
    toe_joint = model_mtp.joint(f"mtp_angle_{side}").id
    heel = model_mtp.body(f"calcn_{side}").id
    heel_basis = neutral_mtp.xmat[heel].reshape(3, 3)
    pivot = (neutral_mtp.xanchor[toe_joint] - neutral_mtp.xpos[heel]) @ heel_basis
    axis = neutral_mtp.xaxis[toe_joint] @ heel_basis
    normal = np.cross(axis, up)
    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, normal, pivot)
    if not len(toe_f):
        return 0.0, 0.0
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
    mtp.cutoff = 0.05
    mtp.free = 0
    mtp.pressed = 2
    n = len(anc)
    anc_wp = wp.array(anc.astype(np.float32), dtype=wp.vec3, device=dev)
    rest_wp = wp.array(rest.astype(np.float32), dtype=float, device=dev)
    hconn = wp.zeros(n, dtype=int, device=dev)
    hgap = wp.full(n, 1e9, dtype=float, device=dev)
    conn = wp.empty(n, dtype=int, device=dev)
    gap = wp.empty(n, dtype=float, device=dev)
    on_toe = wp.empty(n, dtype=wp.bool, device=dev)
    env0 = wp.zeros(1, dtype=wp.int32, device=dev)

    best_abs_med, best_deg, best_med_mm = 1e9, 0.0, 0.0
    for deg in np.linspace(-12.0, 0.0, 25):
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
        med_mm = float(np.median(gap.numpy()[ot]) * 1e3)
        if abs(med_mm) < best_abs_med:
            best_abs_med, best_deg, best_med_mm = abs(med_mm), float(deg), med_mm
    return round(best_deg, 2), round(best_med_mm, 2)


def calibrate_subject_shoe_mounts(
    scale_dict: dict,
    base_cal_path: Path,
    shoe_name: str,
    train_clips: list[Path],
    out_path: Path,
    *,
    max_clips: int = 3,
) -> dict:
    """Fast vectorized per-subject calibration of shoe mount [dx, dy, dz, pitch_deg, toe_rest_deg] per foot."""
    import mujoco
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_mshuman700_cfg

    t_start = time.perf_counter()
    base_cal = json.loads(base_cal_path.read_text(encoding="utf-8"))
    base_mount = dict(base_cal["shoe_mount"])
    bilateral_clips: list[Path] = []
    for p in train_clips:
        with np.load(p, allow_pickle=False) as d:
            fz, fv = d["grf_z_n"], d["grf_z_valid"].astype(bool)
            r_ok = fv[:, 0].any() and float(fz[fv[:, 0], 0].max()) > 500.0
            l_ok = fv[:, 1].any() and float(fz[fv[:, 1], 1].max()) > 500.0
            if r_ok and l_ok:
                bilateral_clips.append(p)
        if len(bilateral_clips) >= max_clips:
            break
    clips = bilateral_clips or train_clips[:max_clips]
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

    cal_mount = dict(base_mount)
    metrics: dict[str, dict] = {}
    for side_idx, (side, prefix) in enumerate((("r", "right"), ("l", "left"))):
        s_foot = foot_scale_from_model(model, side)
        shoe = scale_shoe_footprint(load_foot_shoe(base_mount[f"{prefix}_artifact"], side), s_foot)
        bed = shoe.column_bed
        mat = shoe.material

        # Precompute neutral anchor base (matching shoe_contact.mounted_anchors)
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
        p_axis = np.array([0.0, 0.0, 1.0])
        tilted = False
        plantar_path = base_mount.get(f"{prefix}_plantar_mesh")
        if plantar_path and Path(plantar_path).is_file():
            with np.load(plantar_path, allow_pickle=False) as pm:
                ng = np.asarray(pm["neutral_gap_m"], dtype=np.float64)
                active = np.isfinite(ng) & (ng >= -0.02) & (ng <= 0.03)
                gap0 = np.where(active, np.maximum(ng, 0.0), 0.0)
                area = np.where(active, area, 0.0)
                p_axis = np.asarray(pm["axis_local"], dtype=np.float64)
                tilted = True
        else:
            area = np.where(bed.top_bonded, area, 0.0)

        keep = area > 0.0
        base_pts = base_pts[keep]
        rest = rest[keep]
        area = area[keep]
        gap0 = gap0[keep]

        g_eq = (
            float(mat.equilibrium_shear_modulus_override_pa)
            if mat.equilibrium_shear_modulus_override_pa > 0.0
            else float(mat.instantaneous_shear_modulus_pa * mat.equilibrium_fraction)
        )
        alpha = float(mat.hyperfoam_exponent)
        g_eq2 = float(mat.instantaneous_shear_modulus_2_pa * mat.equilibrium_fraction)
        alpha2 = float(mat.hyperfoam_exponent_2)
        nu = float(mat.effective_poisson_ratio)
        om2nu = 1.0 - 2.0 * nu
        beta = nu / om2nu
        s_floor = 0.08
        solid_pa = 2.0e7

        pf = kin["pf"][:, side_idx]  # (T, 3)
        rf = kin["rf"][:, side_idx]  # (T, 3, 3)
        ref_fz = kin["fz"][:, side_idx]
        valid = kin["fz_valid"][:, side_idx]
        ref_cop = kin["cop"][:, side_idx]
        cop_valid = kin["cop_valid"][:, side_idx] & valid & (ref_fz > 100.0)

        if tilted:
            up_z = (rf @ p_axis)[:, 2]
            t_up = np.clip((up_z - 0.10) / 0.35, 0.0, 1.0)
            w_up = np.where(up_z > 0.10, t_up * t_up * (3.0 - 2.0 * t_up), 0.0)
            inv_cos = np.where(up_z > 0.10, 1.0 / np.maximum(up_z, 0.45), 0.0)
            scale_t = w_up * inv_cos
        else:
            inv_cos = np.ones(len(pf), dtype=np.float64)
            scale_t = np.ones(len(pf), dtype=np.float64)

        def eval_mount(dx: float, dy: float, dz: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
            rot = mount_rotation(pitch_deg=pitch)
            anc = (base_pts @ rot.T + np.array([dx, dy, dz])) @ foot_r0  # (C, 3)
            zc = pf[:, 2:3] + rf[:, 2, :] @ anc.T  # (T, C)
            pen = (-zc) * inv_cos[:, None] - gap0[None, :]
            active_m = pen > 0.0
            fn = np.zeros_like(pen)
            if np.any(active_m):
                strain = pen[active_m] / np.broadcast_to(rest[None, :], pen.shape)[active_m]
                stretch = np.maximum(1.0 - strain, s_floor)
                p = _ogden_pressure(stretch, g_eq, alpha, beta, om2nu) + _ogden_pressure(
                    stretch, g_eq2, alpha2, beta, om2nu
                )
                over = strain > (1.0 - s_floor)
                if np.any(over):
                    p = np.where(over, p + solid_pa * (strain - (1.0 - s_floor)), p)
                ar_b = np.broadcast_to(area[None, :], pen.shape)[active_m]
                sc_b = np.broadcast_to(scale_t[:, None], pen.shape)[active_m]
                fn[active_m] = p * ar_b * sc_b
            fz_pred = fn.sum(axis=1)
            return fz_pred, fn

        # Exclude late-stance push-off/toe-off frames where locked-MTP reference clips pitch the
        # foot nose-down (>11.5 deg, rf[:,2,0] < -0.20) or lift the heel while dipping the rigid toe.
        x_mid = float(0.5 * (base_pts[:, 0].min() + base_pts[:, 0].max()))
        heel_mask = base_pts[:, 0] <= x_mid
        anc0 = base_pts @ foot_r0
        heel_z0 = (pf[:, 2:3] + rf[:, 2, :] @ anc0[heel_mask].T).min(axis=1)
        toe_z0 = (pf[:, 2:3] + rf[:, 2, :] @ anc0[~heel_mask].T).min(axis=1)
        foot_up_z = (rf @ p_axis)[:, 2] if tilted else rf[:, 2, 2]
        fit_valid = (
            valid
            & (foot_up_z > 0.75)
            & (rf[:, 2, 0] > -0.20)
            & ~((heel_z0 > 0.015) & (toe_z0 < 0.005))
        )
        if fit_valid.sum() < 25:
            fit_valid = valid & (foot_up_z > 0.75)
        if fit_valid.sum() < 25:
            fit_valid = valid

        def fz_rmse(dx: float, dy: float, dz: float, pitch: float) -> float:
            fz_pred, _ = eval_mount(dx, dy, dz, pitch)
            err = fz_pred[fit_valid] - ref_fz[fit_valid]
            return float(np.sqrt(np.mean(err * err)))

        init_off = list(base_mount[f"{prefix}_offset_m"])
        init_pitch = float(base_mount[f"{prefix}_pitch_deg"])
        before_rmse = fz_rmse(init_off[0], init_off[1], init_off[2], init_pitch)

        # Stage A: Global coarse grid over (dz_mm, pitch_deg) + Nelder-Mead polish
        best_grid = (1e12, 0.0, 0.0)
        for dz_mm in range(-32, 15, 2):
            for pitch_d in range(-6, 5, 2):
                r = fz_rmse(0.0, 0.0, dz_mm * 1e-3, float(pitch_d))
                if r < best_grid[0]:
                    best_grid = (r, float(dz_mm), float(pitch_d))

        res_zp = minimize(
            lambda x: fz_rmse(0.0, 0.0, float(x[0]) * 1e-3, float(x[1]))
            if (-35.0 <= x[0] <= 15.0 and -6.0 <= x[1] <= 4.0)
            else 1e9,
            np.array([best_grid[1], best_grid[2]]),
            method="Nelder-Mead",
            options={"xatol": 0.25, "fatol": 0.5, "maxiter": 60},
        )
        best_dz = float(np.clip(res_zp.x[0], -35.0, 15.0)) * 1e-3
        best_pitch = float(np.clip(res_zp.x[1], -6.0, 4.0))
        best_dx, best_dy = 0.0, 0.0
        best_rmse = fz_rmse(best_dx, best_dy, best_dz, best_pitch)

        # Stage B: Refine (dx_mm, dy_mm) against CoP XY when available (keep only if Fz RMSE stays good)
        if cop_valid.sum() >= 20:
            rot_b = mount_rotation(pitch_deg=best_pitch)
            pf_c = pf[cop_valid]
            rf_c = rf[cop_valid]
            rcop_c = ref_cop[cop_valid]

            def loss_xy(x: np.ndarray) -> float:
                dx, dy = float(x[0]) * 1e-3, float(x[1]) * 1e-3
                if not (-0.025 <= dx <= 0.025 and -0.020 <= dy <= 0.020):
                    return 1e6
                fz_p, fn_p = eval_mount(dx, dy, best_dz, best_pitch)
                fn_c = fn_p[cop_valid]
                fz_c = np.maximum(fz_p[cop_valid], 1e-3)
                anc = (base_pts @ rot_b.T + np.array([dx, dy, best_dz])) @ foot_r0
                xy_w = pf_c[:, None, :2] + np.einsum("tij,cj->tci", rf_c[:, :2, :], anc)
                cop_pred = np.einsum("tc,tci->ti", fn_c, xy_w) / fz_c[:, None]
                return float(np.sqrt(np.mean((cop_pred - rcop_c) ** 2)))

            res_xy = minimize(
                loss_xy,
                np.array([0.0, 0.0]),
                method="Nelder-Mead",
                options={"xatol": 0.5, "fatol": 1e-4, "maxiter": 40},
            )
            cand_dx = float(np.clip(res_xy.x[0], -25.0, 25.0)) * 1e-3
            cand_dy = float(np.clip(res_xy.x[1], -20.0, 20.0)) * 1e-3
            res_zp2 = minimize(
                lambda x: fz_rmse(cand_dx, cand_dy, float(x[0]) * 1e-3, float(x[1]))
                if (-35.0 <= x[0] <= 15.0 and -6.0 <= x[1] <= 4.0)
                else 1e9,
                np.array([best_dz * 1e3, best_pitch]),
                method="Nelder-Mead",
                options={"xatol": 0.25, "fatol": 0.5, "maxiter": 40},
            )
            cand_dz = float(np.clip(res_zp2.x[0], -35.0, 15.0)) * 1e-3
            cand_pitch = float(np.clip(res_zp2.x[1], -6.0, 4.0))
            cand_rmse = fz_rmse(cand_dx, cand_dy, cand_dz, cand_pitch)
            if cand_rmse <= best_rmse * 1.05:
                best_dx, best_dy, best_dz, best_pitch, best_rmse = cand_dx, cand_dy, cand_dz, cand_pitch, cand_rmse

        after_rmse = best_rmse
        toe_rest_deg, toe_med_gap_mm = _fit_toe_rest_deg(
            model_mtp,
            neutral_mtp,
            shoe,
            side,
            plantar_path,
            (best_dx, best_dy, best_dz),
            best_pitch,
            float(base_mount.get(f"{prefix}_roll_deg", 0.0)),
            float(base_mount.get(f"{prefix}_yaw_deg", 0.0)),
        )
        cal_mount[f"{prefix}_offset_m"] = [round(best_dx, 5), round(best_dy, 5), round(best_dz, 5)]
        cal_mount[f"{prefix}_pitch_deg"] = round(best_pitch, 3)
        cal_mount[f"{prefix}_toe_rest_deg"] = toe_rest_deg
        metrics[prefix] = {
            "fz_rmse_before_n": round(before_rmse, 2),
            "fz_rmse_after_n": round(after_rmse, 2),
            "offset_m": cal_mount[f"{prefix}_offset_m"],
            "pitch_deg": cal_mount[f"{prefix}_pitch_deg"],
            "toe_rest_deg": toe_rest_deg,
            "toe_median_gap_mm": toe_med_gap_mm,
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
        f"(off={metrics['right']['offset_m']}, pitch={metrics['right']['pitch_deg']}°, toe={metrics['right']['toe_rest_deg']}°) | "
        f"L: {metrics['left']['fz_rmse_before_n']}->{metrics['left']['fz_rmse_after_n']} N "
        f"(off={metrics['left']['offset_m']}, pitch={metrics['left']['pitch_deg']}°, toe={metrics['left']['toe_rest_deg']}°)",
        flush=True,
    )
    return summary


def _fmt_sec(sec: float) -> str:
    return f"{sec:04.1f}s".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. F16")
    parser.add_argument("--out", type=Path, required=True, help="Output subject dataset directory")
    parser.add_argument("--puma-root", type=Path, default=DEFAULT_PUMA_ROOT)
    parser.add_argument("--parvo-zip", type=Path, default=DEFAULT_PARVO_ZIP)
    parser.add_argument("--v3d-app", type=Path, default=DEFAULT_V3D_APP)
    parser.add_argument("--fr3-calibration", type=Path, default=DEFAULT_FR3_CAL)
    parser.add_argument("--dev3-calibration", type=Path, default=DEFAULT_DEV3_CAL)
    parser.add_argument("--trials", type=int, nargs="+", default=[1, 2], help="Trial numbers to ingest (default: 1 2)")
    parser.add_argument("--max-seg-err-deg", type=float, default=30.0, help="Reject clips with median segment error above this (catches marker swaps)")
    parser.add_argument("--max-root-vel-mps", type=float, default=12.0, help="Reject clips with single-frame root speed above this [m/s]")
    parser.add_argument("--max-joint-vel-dps", type=float, default=2500.0, help="Reject clips with single-frame joint speed above this [deg/s]")
    parser.add_argument("--force-export", action="store_true", help="Re-run Visual3D export even if files exist")
    parser.add_argument("--force-retarget", action="store_true", help="Re-run retargeting and GRF attachment")
    parser.add_argument("--force-calibrate", action="store_true", help="Re-run per-subject shoe mount calibration")
    parser.add_argument("--skip-calibrate", action="store_true", help="Skip per-subject shoe mount calibration")
    args = parser.parse_args()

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

    # 3. Consensus SubjectScale
    scale_dict = compute_consensus_scale(trial_dirs, meta["mass_pre_kg"])
    scale_path = out / "subject_scale.json"
    scale_path.write_text(json.dumps(scale_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[Scale] {scale_dict}", flush=True)

    # 4. Shod retargeting + full-contact GRF attachment
    shoe_artifacts = {
        "FR3": _shoe_artifacts_from_cal(args.fr3_calibration),
        "Dev3": _shoe_artifacts_from_cal(args.dev3_calibration),
    }
    train_clips: list[Path] = []
    held_clips: list[Path] = []
    qc_summary: list[dict] = []
    rejected_clips: list[dict] = []

    for tr, tdir in zip(trials, trial_dirs):
        manifest = json.loads((tdir / "visual3d_manifest.json").read_text(encoding="utf-8"))
        point_hz = float(manifest["point_rate_hz"])
        _, pt = read_table(tdir / "motion_time.txt", ("TIME",), ("0",), "FRAME_NUMBERS", "ORIGINAL")
        n_total = len(pt)
        clip_frames = int(round(CLIP_DURATION_S * point_hz))

        for split, starts in (("train", TRAIN_STARTS_S), ("held-out", HELDOUT_STARTS_S)):
            for start_s in starts:
                sf = int(round(start_s * point_hz))
                if sf + clip_frames > n_total:
                    continue
                tag = _fmt_sec(start_s)
                raw_clip = out / "retargeted" / tr["shoe"] / split / tag / f"{tr['name']}.npz"
                grf_clip = out / "calibrated" / tr["shoe"] / split / tag / f"{tr['name']}.npz"
                if args.force_retarget:
                    for p in (raw_clip, raw_clip.with_suffix(".qc.json"), grf_clip, grf_clip.with_suffix(".grf.json")):
                        if p.exists():
                            p.unlink()
                if not raw_clip.is_file():
                    try:
                        rep = import_clip(
                            tdir,
                            raw_clip,
                            start=sf,
                            frames=clip_frames,
                            speed=None,
                            shoe_artifacts=shoe_artifacts[tr["shoe"]],
                            zero_slip=True,
                            subject_scale=str(scale_path),
                        )
                    except ValueError as exc:
                        rejected_clips.append({"clip": str(grf_clip.relative_to(out)), "reason": str(exc)})
                        print(f"[SKIP WINDOW] {tr['name']} {split} {tag}: {exc}", flush=True)
                        continue
                else:
                    rep = json.loads(raw_clip.with_suffix(".qc.json").read_text(encoding="utf-8"))
                seg_err = rep.get("pre_projection_qc", {}).get("segment_median_error_deg")
                jc_err = rep.get("pre_projection_qc", {}).get("joint_center_p95_error_mm_hip_knee_ankle_right_then_left")
                max_seg = float(np.max(seg_err)) if seg_err is not None else 0.0
                if max_seg > args.max_seg_err_deg:
                    rejected_clips.append(
                        {"clip": str(grf_clip.relative_to(out)), "max_seg_deg": round(max_seg, 2), "seg_deg": seg_err}
                    )
                    print(f"[QC REJECT] {tr['name']} {split} {tag}: max_seg_med={max_seg:.1f} deg > {args.max_seg_err_deg}", flush=True)
                    continue
                with np.load(raw_clip, allow_pickle=True) as clip_data:
                    clip_fps = float(clip_data["fps"])
                    max_rv = float((np.linalg.norm(np.diff(clip_data["root_pos"], axis=0), axis=1) * clip_fps).max())
                    max_dq = float(np.rad2deg(np.abs(np.diff(clip_data["joint_pos"], axis=0)) * clip_fps).max())
                if max_rv > args.max_root_vel_mps or max_dq > args.max_joint_vel_dps:
                    rejected_clips.append(
                        {"clip": str(grf_clip.relative_to(out)), "max_root_vel_mps": round(max_rv, 2), "max_joint_vel_dps": round(max_dq, 1)}
                    )
                    print(
                        f"[QC REJECT] {tr['name']} {split} {tag}: max_rv={max_rv:.1f} m/s, max_dq={max_dq:.0f} deg/s",
                        flush=True,
                    )
                    continue
                qc_summary.append(
                    {"clip": str(grf_clip.relative_to(out)), "max_seg_deg": round(max_seg, 2), "max_rv": round(max_rv, 2), "max_dq": round(max_dq, 1), "jc_mm": jc_err}
                )
                if not grf_clip.is_file():
                    grf_clip.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        prepare_grf(raw_clip, grf_clip, full_contact=True)
                    except ValueError as exc:
                        rejected_clips.append({"clip": str(grf_clip.relative_to(out)), "reason": str(exc)})
                        print(f"[SKIP GRF] {tr['name']} {split} {tag}: {exc}", flush=True)
                        continue
                (train_clips if split == "train" else held_clips).append(grf_clip)

    (out / "multi-train.txt").write_text("\n".join(str(p.resolve()) for p in train_clips) + "\n", encoding="utf-8")
    (out / "multi-held-out.txt").write_text("\n".join(str(p.resolve()) for p in held_clips) + "\n", encoding="utf-8")

    # 5. Fast per-subject shoe-mount calibration
    shoe_cal_paths: dict[str, str] = {}
    shoe_cal_metrics: dict[str, dict] = {}
    if not args.skip_calibrate:
        cal_dir = out / "shoe_calibrations"
        for shoe_name, base_cal in (("FR3", args.fr3_calibration), ("Dev3", args.dev3_calibration)):
            shoe_train = [p for p in train_clips if f"/{shoe_name.lower()}/" in str(p).replace("\\", "/").lower()]
            if not shoe_train:
                continue
            cal_out = cal_dir / f"{shoe_name}_summary.json"
            if args.force_calibrate or not cal_out.is_file():
                cal_summary = calibrate_subject_shoe_mounts(
                    scale_dict, base_cal, shoe_name, shoe_train, cal_out
                )
            else:
                cal_summary = json.loads(cal_out.read_text(encoding="utf-8"))
            shoe_cal_paths[shoe_name] = str(cal_out.resolve())
            shoe_cal_metrics[shoe_name] = cal_summary.get("prescribed_replay_metrics", {})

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
