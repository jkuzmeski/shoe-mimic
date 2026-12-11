"""Focused tests for scripts/autolabel_c3d.py (C3D I/O, rigid-cluster labeling, collinear gap-fill)."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import autolabel_c3d as al  # noqa: E402


def _make_minimal_c3d(
    path: Path,
    labels: list[str],
    xyz: np.ndarray,
    w: np.ndarray,
    analog: np.ndarray,
    rate: float = 200.0,
) -> None:
    """Create a spec-compliant float32 C3D file (supports >255 markers via LABELS2)."""
    n_frames, n_pts, _ = xyz.shape
    n_analog_pf = analog.shape[1]
    scale = -0.05

    def _rec(nlen: int, gid: int, name: bytes, payload: bytes) -> bytes:
        return struct.pack("<bb", nlen, gid) + name + struct.pack("<h", 2 + len(payload)) + payload

    def _param(gid: int, name: str, dtype: int, dims: list[int], data: bytes) -> bytes:
        nb = name.encode("ascii")
        payload = struct.pack("<bB", dtype, len(dims)) + bytes(dims) + data + b"\x00"
        return _rec(len(nb), gid, nb, payload)

    def _build_params(data_start_block: int) -> bytes:
        chunks = [bytearray(b"\x00\x00\x00\x54")]
        # Group 1: POINT
        chunks.append(_rec(5, -1, b"POINT", b"\x00"))
        chunks.append(_param(1, "USED", 2, [], struct.pack("<h", n_pts)))
        chunks.append(_param(1, "FRAMES", 2, [], struct.pack("<h", n_frames)))
        chunks.append(_param(1, "SCALE", 4, [], struct.pack("<f", scale)))
        chunks.append(_param(1, "RATE", 4, [], struct.pack("<f", rate)))
        chunks.append(_param(1, "DATA_START", 2, [], struct.pack("<h", data_start_block)))
        # Split labels into chunks of <=255 (LABELS, LABELS2, ...)
        clen = 20
        for idx_chunk, off in enumerate(range(0, n_pts, 255)):
            sub = labels[off : off + 255]
            pname = "LABELS" if idx_chunk == 0 else f"LABELS{idx_chunk + 1}"
            raw_l = b"".join(s[:clen].ljust(clen).encode("ascii") for s in sub)
            chunks.append(_param(1, pname, -1, [clen, len(sub)], raw_l))
        # Group 2: ANALOG
        chunks.append(_rec(6, -2, b"ANALOG", b"\x00"))
        chunks.append(_param(2, "USED", 2, [], struct.pack("<h", n_analog_pf)))
        chunks.append(b"\x00\x00")
        body = b"".join(chunks)
        n_pb = max(1, math.ceil(len(body) / 512))
        padded = bytearray(body.ljust(n_pb * 512, b"\x00"))
        padded[2] = n_pb
        return bytes(padded)

    probe = _build_params(2)
    n_pb = len(probe) // 512
    data_start = 2 + n_pb
    param_bytes = _build_params(data_start)

    hdr = bytearray(512)
    hdr[0] = 2
    hdr[1] = 0x50
    struct.pack_into("<HHHHH", hdr, 2, n_pts, n_analog_pf, 1, n_frames, 10)
    struct.pack_into("<fHHf", hdr, 12, scale, data_start, 1, rate)

    stride = n_pts * 4 + n_analog_pf
    arr = np.zeros((n_frames, stride), dtype="<f4")
    pts4 = np.zeros((n_frames, n_pts, 4), dtype="<f4")
    valid = (w >= 0) & np.all(np.isfinite(xyz), axis=-1)
    pts4[:, :, :3] = np.where(valid[:, :, None], xyz, 0.0).astype("<f4")
    pts4[:, :, 3] = np.where(valid, w, -1.0).astype("<f4")
    arr[:, : n_pts * 4] = pts4.reshape(n_frames, n_pts * 4)
    arr[:, n_pts * 4 :] = analog.astype("<f4")
    data_bytes = arr.tobytes()
    if len(data_bytes) % 512:
        data_bytes += b"\x00" * (512 - len(data_bytes) % 512)
    path.write_bytes(bytes(hdr) + param_bytes + data_bytes)


def _synthetic_static_markers() -> dict[str, np.ndarray]:
    """Realistic 34-marker lower-body static layout with collinear 1-2-3 shells (matching lab shells)."""
    return {
        # Pelvis (z ~ 970)
        "RASI": np.array([120.0, 90.0, 960.0]),
        "LASI": np.array([-120.0, 90.0, 960.0]),
        "RPSI": np.array([50.0, -90.0, 980.0]),
        "LPSI": np.array([-50.0, -90.0, 980.0]),
        "RIC": np.array([145.0, 10.0, 1020.0]),
        "LIC": np.array([-145.0, 10.0, 1020.0]),
        # Right thigh (collinear 1-2-3 spine + offset 4)
        "RTH1": np.array([150.0, 20.0, 720.0]),
        "RTH2": np.array([152.0, 18.0, 665.0]),
        "RTH3": np.array([150.0, 21.0, 610.0]),
        "RTH4": np.array([148.0, -35.0, 660.0]),
        # Right shank (collinear 1-2-3 spine + offset 4)
        "RSH1": np.array([140.0, -10.0, 350.0]),
        "RSH2": np.array([141.0, -12.0, 300.0]),
        "RSH3": np.array([140.0, -10.0, 248.0]),
        "RSH4": np.array([138.0, -60.0, 305.0]),
        # Right foot (6 markers)
        "RCAL1": np.array([105.0, -80.0, 65.0]),
        "RCAL2": np.array([105.0, -82.0, 22.0]),
        "RCAL3": np.array([135.0, -55.0, 38.0]),
        "RMT1H": np.array([65.0, 95.0, 28.0]),
        "RTOE": np.array([105.0, 155.0, 22.0]),
        "RMT5H": np.array([145.0, 80.0, 25.0]),
        # Left thigh
        "LTH1": np.array([-150.0, 20.0, 720.0]),
        "LTH2": np.array([-152.0, 19.0, 666.0]),
        "LTH3": np.array([-150.0, 21.0, 612.0]),
        "LTH4": np.array([-148.0, -36.0, 658.0]),
        # Left shank
        "LSH1": np.array([-140.0, -10.0, 350.0]),
        "LSH2": np.array([-141.0, -11.0, 300.0]),
        "LSH3": np.array([-140.0, -10.0, 250.0]),
        "LSH4": np.array([-138.0, -58.0, 302.0]),
        # Left foot
        "LCAL1": np.array([-105.0, -80.0, 65.0]),
        "LCAL2": np.array([-105.0, -82.0, 22.0]),
        "LCAL3": np.array([-135.0, -55.0, 38.0]),
        "LMT1H": np.array([-65.0, 95.0, 28.0]),
        "LTOE": np.array([-105.0, 155.0, 22.0]),
        "LMT5H": np.array([-145.0, 80.0, 25.0]),
        # Static anatomical landmarks
        "RLFC": np.array([150.0, 0.0, 500.0]),
        "RMFC": np.array([50.0, 0.0, 500.0]),
        "LLFC": np.array([-150.0, 0.0, 500.0]),
        "LMFC": np.array([-50.0, 0.0, 500.0]),
        "RLMAL": np.array([140.0, -10.0, 85.0]),
        "RMMAL": np.array([75.0, -10.0, 85.0]),
        "LLMAL": np.array([-140.0, -10.0, 85.0]),
        "LMMAL": np.array([-75.0, -10.0, 85.0]),
    }


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_autolabel_scrambled_swapped_collinear_and_over255_labels(tmp_path: Path) -> None:
    static_map = _synthetic_static_markers()
    s_labels = list(static_map.keys())
    s_xyz = np.tile(np.array([static_map[k] for k in s_labels])[None, :, :], (10, 1, 1))
    s_w = np.full((10, len(s_labels)), 32520.0, dtype=np.float32)
    s_analog = np.zeros((10, 4), dtype=np.float32)
    static_p = tmp_path / "static.c3d"
    _make_minimal_c3d(static_p, s_labels, s_xyz, s_w, s_analog)

    # Generate 240-frame running-like articulated motion.
    T = 240
    dyn_labels = list(al.CANONICAL_OUTPUT_ORDER)
    M = len(dyn_labels)
    gt_xyz = np.zeros((T, M, 3), dtype=np.float64)
    gt_w = np.full((T, M), 32520.0, dtype=np.float32)
    analog = np.random.default_rng(7).normal(size=(T, 6)).astype(np.float32)

    r_hip = np.array([100.0, 0.0, 890.0])
    l_hip = np.array([-100.0, 0.0, 890.0])
    r_knee_0 = 0.5 * (static_map["RLFC"] + static_map["RMFC"])
    l_knee_0 = 0.5 * (static_map["LLFC"] + static_map["LMFC"])
    r_ank_0 = 0.5 * (static_map["RLMAL"] + static_map["RMMAL"])
    l_ank_0 = 0.5 * (static_map["LLMAL"] + static_map["LMMAL"])

    for t in range(T):
        ph = 2.0 * math.pi * t / 120.0
        pelv_t = np.array([5.0 * math.sin(ph), 15.0 * math.cos(ph), 25.0 * math.sin(2.0 * ph)])
        R_p = _rot_x(0.05 * math.sin(ph))

        def _articulate(side: str, phase: float, hip0: np.ndarray, knee0: np.ndarray, ank0: np.ndarray) -> dict:
            R_th = R_p @ _rot_x(0.45 * math.sin(phase))
            hip_w = R_p @ hip0 + pelv_t
            t_th = hip_w - R_th @ hip0

            R_sh = R_th @ _rot_x(-0.6 * (0.5 + 0.5 * math.cos(phase)))
            knee_w = R_th @ knee0 + t_th
            t_sh = knee_w - R_sh @ knee0

            R_ft = R_sh @ _rot_x(0.25 * math.sin(phase + 0.4))
            ank_w = R_sh @ ank0 + t_sh
            t_ft = ank_w - R_ft @ ank0
            return {f"{side}_thigh": (R_th, t_th), f"{side}_shank": (R_sh, t_sh), f"{side}_foot": (R_ft, t_ft)}

        seg_poses = {"pelvis": (R_p, pelv_t)}
        seg_poses.update(_articulate("r", ph, r_hip, r_knee_0, r_ank_0))
        seg_poses.update(_articulate("l", ph + math.pi, l_hip, l_knee_0, l_ank_0))

        for m_i, mname in enumerate(dyn_labels):
            cname = next(c for c, ms in al.CLUSTER_DEFS.items() if mname in ms)
            R, tr = seg_poses[cname]
            gt_xyz[t, m_i] = R @ static_map[mname] + tr

    # Build a messy raw C3D with 280 unidentified trajectories (>255 -> tests LABELS2!),
    # swaps, collinear marker-4 occlusion (RSH4 missing 25 frames), cluster blackout, and ghosts.
    rng = np.random.default_rng(123)
    work_xyz = gt_xyz.copy()
    work_w = gt_w.copy()
    mi = {l: i for i, l in enumerate(dyn_labels)}

    # Occlude RSH4 (leaves collinear RSH1-3!) on frames 60..85.
    work_xyz[60:85, mi["RSH4"]] = np.nan
    work_w[60:85, mi["RSH4"]] = -1.0
    # Total r_thigh blackout on frames 130..150 (re-acquisition test).
    for m in al.CLUSTER_DEFS["r_thigh"]:
        work_xyz[130:150, mi[m]] = np.nan
        work_w[130:150, mi[m]] = -1.0
    # Mid-trial swaps across crossing pairs.
    for a, b, s in [("RCAL1", "RCAL2", 40), ("RTH1", "LTH1", 90), ("RSH2", "RSH3", 170)]:
        ia, ib = mi[a], mi[b]
        tx = work_xyz[s:, ia].copy()
        work_xyz[s:, ia] = work_xyz[s:, ib]
        work_xyz[s:, ib] = tx

    # Scatter into 280 unidentified slots (>255 exercises LABELS2).
    N_SLOTS = 280
    messy_xyz = np.full((T, N_SLOTS, 3), np.nan, dtype=np.float64)
    messy_w = np.full((T, N_SLOTS), -1.0, dtype=np.float32)
    perm = rng.permutation(N_SLOTS)
    for m_i in range(M):
        s1, s2 = perm[2 * m_i], perm[2 * m_i + 1]
        cut = int(rng.integers(80, 160))
        messy_xyz[:cut, s1] = work_xyz[:cut, m_i]
        messy_w[:cut, s1] = work_w[:cut, m_i]
        messy_xyz[cut:, s2] = work_xyz[cut:, m_i]
        messy_w[cut:, s2] = work_w[cut:, m_i]
    # Add 5 ghost reflection trajectories.
    for g in range(5):
        slot = perm[2 * M + g]
        messy_xyz[:, slot] = np.array([250.0 + 30.0 * g, 200.0, 50.0])
        messy_w[:, slot] = 32530.0

    raw_p = tmp_path / "messy_280.c3d"
    out_p = tmp_path / "clean.c3d"
    _make_minimal_c3d(raw_p, [f"Unid_{i:04d}" for i in range(N_SLOTS)], messy_xyz, messy_w, analog)

    qc = al.autolabel_c3d(static_p, raw_p, out_p)
    res = al.read_c3d(out_p)

    assert res.labels == dyn_labels
    assert np.array_equal(res.analog, analog)
    # Collinear RSH4 gap (frames 60..85) must be accurately filled (no 180-deg flip!).
    rsh4_err = np.linalg.norm(res.xyz[60:85, mi["RSH4"]] - gt_xyz[60:85, mi["RSH4"]], axis=-1)
    assert np.all(np.isfinite(rsh4_err))
    assert float(np.max(rsh4_err)) < 5.0
    # Re-acquisition after r_thigh blackout must be exact.
    for m in al.CLUSTER_DEFS["r_thigh"]:
        after_err = np.linalg.norm(res.xyz[150:, mi[m]] - gt_xyz[150:, mi[m]], axis=-1)
        assert float(np.max(after_err)) < 1e-3
    # Zero swaps across all non-blackout frames.
    assert qc["clusters"]["r_foot"]["rmsd_max_mm"] < 2.0
    assert qc["clusters"]["r_shank"]["rmsd_max_mm"] < 2.0
