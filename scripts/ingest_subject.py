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


def compute_consensus_scale(trial_dirs: list[Path], mass_kg: float) -> dict:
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
        "foot_scale": [1.0, 1.0],
    }


def _shoe_artifacts_from_cal(cal_path: Path) -> tuple[Path, Path]:
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    mount = cal["shoe_mount"]
    return Path(mount["right_artifact"]), Path(mount["left_artifact"])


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
    parser.add_argument("--force-export", action="store_true", help="Re-run Visual3D export even if files exist")
    parser.add_argument("--force-retarget", action="store_true", help="Re-run retargeting and GRF attachment")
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
                qc_summary.append({"clip": str(grf_clip.relative_to(out)), "max_seg_deg": round(max_seg, 2), "jc_mm": jc_err})
                if not grf_clip.is_file():
                    grf_clip.parent.mkdir(parents=True, exist_ok=True)
                    prepare_grf(raw_clip, grf_clip, full_contact=True)
                (train_clips if split == "train" else held_clips).append(grf_clip)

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
