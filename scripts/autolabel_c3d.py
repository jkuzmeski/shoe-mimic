"""Rigid-cluster C3D auto-labeler and gap-filler for QTM running trials.

Given a subject's clean static calibration C3D and a messy dynamic C3D exported from QTM
with unidentified trajectories included, this script:
  1. Ignores all existing QTM labels and splits input trajectories at velocity/acceleration
     discontinuities (undoing mis-joined crossing tracks).
  2. Globally detects all 7 lower-body rigid clusters (pelvis, R/L thigh, R/L shank, R/L foot)
     using triangle geometric hashing + Kabsch + kinematic joint-coincidence constraints.
  3. Tracks bidirectionally across the full trial with global 1-to-1 Hungarian assignment,
     per-cluster leave-one-out rigid verification, and automatic re-acquisition after blackouts.
  4. Performs boundary-blended rigid-body gap filling directly from each cluster's other markers.
  5. Writes a clean, Visual3D-ready C3D preserving all analog/force-plate channels and non-POINT
     parameter groups bit-for-bit.

Usage:
    uv run python scripts/autolabel_c3d.py ^
        --static FR3_static1.c3d ^
        --input FR3_Metabolic1_raw.c3d ^
        --output FR3_Metabolic1_clean.c3d
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import re
import struct
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


# Canonical lower-body cluster definitions and output order (matches Visual3D / PUMA marker set).
CLUSTER_DEFS: dict[str, tuple[str, ...]] = {
    "pelvis": ("RASI", "LASI", "RPSI", "LPSI", "RIC", "LIC"),
    "r_thigh": ("RTH1", "RTH2", "RTH3", "RTH4"),
    "r_shank": ("RSH1", "RSH2", "RSH3", "RSH4"),
    "r_foot": ("RCAL1", "RCAL2", "RCAL3", "RMT1H", "RTOE", "RMT5H"),
    "l_thigh": ("LTH1", "LTH2", "LTH3", "LTH4"),
    "l_shank": ("LSH1", "LSH2", "LSH3", "LSH4"),
    "l_foot": ("LCAL1", "LCAL2", "LCAL3", "LMT1H", "LTOE", "LMT5H"),
}

CANONICAL_OUTPUT_ORDER: tuple[str, ...] = (
    "RASI", "LASI", "RPSI", "LPSI",
    "RTH1", "RTH2", "RTH3", "RTH4",
    "RSH1", "RSH2", "RSH3", "RSH4",
    "RCAL1", "RCAL2", "RCAL3", "RMT1H", "RTOE", "RMT5H",
    "LTH1", "LTH2", "LTH3", "LTH4",
    "LSH1", "LSH2", "LSH3", "LSH4",
    "LCAL1", "LCAL2", "LCAL3", "LMT1H", "LTOE", "LMT5H",
    "RIC", "LIC",
)

# Per-cluster tolerances (mm): (triangle_edge_tol, rigid_residual_tol, coldstart_min_markers)
CLUSTER_TOLERANCES: dict[str, tuple[float, float, int]] = {
    "pelvis": (24.0, 22.0, 4),
    "r_thigh": (14.0, 12.0, 3),
    "r_shank": (14.0, 12.0, 3),
    "r_foot": (18.0, 18.0, 4),
    "l_thigh": (14.0, 12.0, 3),
    "l_shank": (14.0, 12.0, 3),
    "l_foot": (18.0, 18.0, 4),
}


# ---------------------------------------------------------------------------
# Pure-Python C3D Reader & Bit-for-Bit-Preserving Writer
# ---------------------------------------------------------------------------


@dataclass
class ParamRecord:
    is_group: bool
    name_len_signed: int
    gid: int
    name: str
    name_bytes: bytes
    payload: bytes  # everything after next_offset (dtype/dims/data/desc or group desc)


@dataclass
class C3DData:
    header: bytes
    param_header: bytes
    records: list[ParamRecord]
    groups: dict[int, str]
    labels: list[str]
    xyz: np.ndarray  # (T, M, 3) float64, NaN where invalid
    w: np.ndarray  # (T, M) float32, <0 where invalid
    analog: np.ndarray  # (T, n_analog_pf) float32 or int16 (verbatim from input)
    scale: float
    rate: float
    first_frame: int
    last_frame: int
    analog_per_frame: int


def _parse_param_value(payload: bytes) -> tuple[int, list[int], bytes, bytes]:
    dtype = struct.unpack("<b", payload[0:1])[0]
    ndim = payload[1]
    dims = list(payload[2 : 2 + ndim])
    count = 1
    for d in dims:
        count *= d
    data_len = abs(dtype) * count
    dstart = 2 + ndim
    dend = dstart + data_len
    return dtype, dims, payload[dstart:dend], payload[dend:]


def _encode_param_payload(dtype: int, dims: list[int], raw_data: bytes, desc_tail: bytes = b"\x00") -> bytes:
    header = struct.pack("<bB", dtype, len(dims)) + bytes(dims)
    return header + raw_data + desc_tail


def read_c3d(path: Path | str) -> C3DData:
    raw = Path(path).read_bytes()
    if len(raw) < 512 or raw[1] != 0x50:
        raise ValueError(f"Not a valid C3D file: {path}")

    header = raw[:512]
    p_block = header[0]
    n_pts, n_analog_pf, first_f, last_f, _max_gap = struct.unpack("<HHHHH", header[2:12])
    scale, data_start, apf, rate = struct.unpack("<fHHf", header[12:24])

    poff = (p_block - 1) * 512
    param_header = raw[poff : poff + 4]
    n_pblocks = param_header[2]
    proc = param_header[3]
    if proc != 84:
        raise NotImplementedError(f"Unsupported C3D processor type {proc} (only Intel=84 supported)")

    pos = poff + 4
    pend = poff + n_pblocks * 512
    records: list[ParamRecord] = []
    groups: dict[int, str] = {}
    params_by_name: dict[tuple[str, str], ParamRecord] = {}

    while pos < pend:
        nlen_signed, gid = struct.unpack("<bb", raw[pos : pos + 2])
        if nlen_signed == 0:
            break
        nlen = abs(nlen_signed)
        name_bytes = raw[pos + 2 : pos + 2 + nlen]
        name = name_bytes.decode("ascii", errors="replace").strip().upper()
        nxt_pos = pos + 2 + nlen
        nxt = struct.unpack("<h", raw[nxt_pos : nxt_pos + 2])[0]
        rec_end = nxt_pos + nxt if nxt > 0 else pend
        payload = raw[nxt_pos + 2 : rec_end]
        rec = ParamRecord(
            is_group=(gid < 0),
            name_len_signed=nlen_signed,
            gid=gid,
            name=name,
            name_bytes=name_bytes,
            payload=payload,
        )
        records.append(rec)
        if gid < 0:
            groups[-gid] = name
        else:
            params_by_name[(groups.get(gid, str(gid)), name)] = rec
        if nxt <= 0:
            break
        pos = rec_end

    # Collect LABELS, LABELS2, LABELS3, ... for >255 trajectories (common when unidentified included).
    label_keys = []
    for (g, n), rec in params_by_name.items():
        if g == "POINT" and re.fullmatch(r"LABELS\d*", n):
            suffix = int(n[6:]) if len(n) > 6 else 1
            label_keys.append((suffix, rec))
    label_keys.sort(key=lambda x: x[0])

    labels: list[str] = []
    for _, rec in label_keys:
        dtype, dims, data_bytes, _ = _parse_param_value(rec.payload)
        if dtype == -1 and len(dims) == 2:
            clen, cnt = dims
            for i in range(cnt):
                s = data_bytes[i * clen : (i + 1) * clen].decode("ascii", errors="replace").strip()
                labels.append(s)
    if len(labels) < n_pts:
        labels.extend(f"MARKER_{i}" for i in range(len(labels), n_pts))
    labels = labels[:n_pts]

    # Determine true frame count (handles >65535 frames via POINT:LONG_FRAMES if present).
    n_frames = last_f - first_f + 1
    if ("POINT", "LONG_FRAMES") in params_by_name:
        dt, _, db, _ = _parse_param_value(params_by_name[("POINT", "LONG_FRAMES")].payload)
        if dt == 4 and len(db) >= 4:
            lf = int(round(struct.unpack("<f", db[:4])[0]))
            if lf > n_frames:
                n_frames = lf

    doff = (data_start - 1) * 512
    if scale < 0:
        stride = n_pts * 4 + n_analog_pf
        avail_frames = (len(raw) - doff) // (stride * 4)
        n_frames = min(n_frames, avail_frames)
        arr = np.frombuffer(raw, dtype="<f4", count=n_frames * stride, offset=doff).reshape(n_frames, stride)
        pts4 = arr[:, : n_pts * 4].reshape(n_frames, n_pts, 4)
        xyz = pts4[:, :, :3].astype(np.float64, copy=True)
        w = pts4[:, :, 3].copy()
        analog = arr[:, n_pts * 4 :].copy()
    else:
        stride = n_pts * 4 + n_analog_pf
        avail_frames = (len(raw) - doff) // (stride * 2)
        n_frames = min(n_frames, avail_frames)
        arr = np.frombuffer(raw, dtype="<i2", count=n_frames * stride, offset=doff).reshape(n_frames, stride)
        pts4 = arr[:, : n_pts * 4].reshape(n_frames, n_pts, 4)
        xyz = pts4[:, :, :3].astype(np.float64) * scale
        w = pts4[:, :, 3].astype(np.float32)
        analog = arr[:, n_pts * 4 :].copy()

    invalid = (w < 0) | ~np.all(np.isfinite(xyz), axis=-1) | (np.linalg.norm(xyz, axis=-1) < 1e-3)
    xyz[invalid] = np.nan
    w[invalid] = -1.0

    return C3DData(
        header=header,
        param_header=param_header,
        records=records,
        groups=groups,
        labels=labels,
        xyz=xyz,
        w=w,
        analog=analog,
        scale=scale,
        rate=rate,
        first_frame=first_f,
        last_frame=last_f,
        analog_per_frame=apf,
    )


def write_c3d(
    path: Path | str,
    template_c3d: C3DData,
    out_labels: list[str],
    out_xyz: np.ndarray,
    out_w: np.ndarray,
) -> None:
    """Write a float32 C3D preserving all analog channels and non-POINT parameter groups bit-for-bit."""
    n_frames, n_pts, _ = out_xyz.shape
    assert len(out_labels) == n_pts
    assert out_w.shape == (n_frames, n_pts)
    assert template_c3d.analog.shape[0] == n_frames

    # Identify POINT group id.
    point_gid = None
    for gid, gname in template_c3d.groups.items():
        if gname == "POINT":
            point_gid = gid
            break
    if point_gid is None:
        raise ValueError("Template C3D missing POINT parameter group")

    # Always write float32 output so coordinates have zero int16 quantization loss.
    out_scale = -abs(template_c3d.scale) if template_c3d.scale != 0 else -0.05
    out_analog = template_c3d.analog.astype("<f4", copy=False)
    n_analog_pf = out_analog.shape[1]

    # Build updated parameter records (two passes to determine exact DATA_START block).
    def build_param_bytes(data_start_block: int) -> bytes:
        chunks = [bytearray(template_c3d.param_header)]
        for rec in template_c3d.records:
            # Drop extra LABELS2..N / DESCRIPTIONS2..N from large unidentified exports.
            if not rec.is_group and rec.gid == point_gid:
                if re.fullmatch(r"LABELS\d+", rec.name) or re.fullmatch(r"DESCRIPTIONS\d+", rec.name):
                    continue

            payload = rec.payload
            if not rec.is_group and rec.gid == point_gid:
                if rec.name == "USED":
                    _, _, _, desc = _parse_param_value(rec.payload)
                    payload = _encode_param_payload(2, [], struct.pack("<h", n_pts), desc)
                elif rec.name == "DATA_START":
                    _, _, _, desc = _parse_param_value(rec.payload)
                    payload = _encode_param_payload(2, [], struct.pack("<h", data_start_block), desc)
                elif rec.name == "SCALE":
                    _, _, _, desc = _parse_param_value(rec.payload)
                    payload = _encode_param_payload(4, [], struct.pack("<f", out_scale), desc)
                elif rec.name == "LABELS":
                    _, dims, _, desc = _parse_param_value(rec.payload)
                    clen = dims[0] if len(dims) == 2 and dims[0] >= 16 else 32
                    raw_labs = b"".join(lab[:clen].ljust(clen).encode("ascii") for lab in out_labels)
                    payload = _encode_param_payload(-1, [clen, n_pts], raw_labs, desc)
                elif rec.name == "DESCRIPTIONS":
                    _, dims, _, desc = _parse_param_value(rec.payload)
                    clen = dims[0] if len(dims) == 2 and dims[0] >= 16 else 50
                    raw_desc = b"".join(lab[:clen].ljust(clen).encode("ascii") for lab in out_labels)
                    payload = _encode_param_payload(-1, [clen, n_pts], raw_desc, desc)

            nxt = 2 + len(payload)
            rec_bytes = (
                struct.pack("<bb", rec.name_len_signed, rec.gid)
                + rec.name_bytes
                + struct.pack("<h", nxt)
                + payload
            )
            chunks.append(rec_bytes)

        chunks.append(b"\x00\x00")
        body = b"".join(chunks)
        n_pblocks = max(1, math.ceil(len(body) / 512))
        padded = bytearray(body.ljust(n_pblocks * 512, b"\x00"))
        padded[2] = n_pblocks
        padded[3] = 84  # Intel little-endian
        return bytes(padded)

    p_block = template_c3d.header[0]
    probe = build_param_bytes(2)
    n_pblocks = len(probe) // 512
    data_start_block = p_block + n_pblocks
    param_bytes = build_param_bytes(data_start_block)
    assert len(param_bytes) // 512 == n_pblocks

    # Update 512-byte header.
    hdr = bytearray(template_c3d.header)
    struct.pack_into("<H", hdr, 2, n_pts)
    struct.pack_into("<H", hdr, 4, n_analog_pf)
    struct.pack_into("<f", hdr, 12, out_scale)
    struct.pack_into("<H", hdr, 16, data_start_block)

    # Assemble float32 data block: [pts4 (n_pts*4 floats) | analog (n_analog_pf floats)] per frame.
    stride = n_pts * 4 + n_analog_pf
    out_arr = np.zeros((n_frames, stride), dtype="<f4")
    pts4 = np.zeros((n_frames, n_pts, 4), dtype="<f4")
    valid = (out_w >= 0) & np.all(np.isfinite(out_xyz), axis=-1)
    pts4[:, :, :3] = np.where(valid[:, :, None], out_xyz, 0.0).astype("<f4")
    pts4[:, :, 3] = np.where(valid, out_w, -1.0).astype("<f4")
    out_arr[:, : n_pts * 4] = pts4.reshape(n_frames, n_pts * 4)
    if n_analog_pf > 0:
        out_arr[:, n_pts * 4 :] = out_analog

    data_bytes = out_arr.tobytes()
    # Pad data section to 512-byte block boundary (standard C3D practice).
    rem = len(data_bytes) % 512
    if rem:
        data_bytes += b"\x00" * (512 - rem)

    # Pad between header and param_block if p_block > 2.
    pre_param_pad = b"\x00" * ((p_block - 2) * 512)
    Path(path).write_bytes(bytes(hdr) + pre_param_pad + param_bytes + data_bytes)


# ---------------------------------------------------------------------------
# Rigid-Body Geometry & Static Model
# ---------------------------------------------------------------------------


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Proper rigid transform (det(R) = +1) mapping P -> Q. Returns (R, t, rmsd, per_point_err)."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    Pc = P - cP
    Qc = Q - cQ
    H = Pc.T @ Qc
    U, _S, Vt = np.linalg.svd(H)
    if np.linalg.det(Vt.T @ U.T) < 0.0:
        Vt[-1, :] *= -1.0
    R = Vt.T @ U.T
    t = cQ - R @ cP
    diff = (P @ R.T + t) - Q
    errs = np.linalg.norm(diff, axis=1)
    rmsd = float(np.sqrt(np.mean(errs * errs)))
    return R, t, rmsd, errs


def is_well_conditioned(P: np.ndarray, min_ratio: float = 0.15) -> bool:
    """Return True if point set P has >=3 non-collinear points (singular value ratio s1/s0 >= min_ratio)."""
    if len(P) < 3:
        return False
    s = np.linalg.svd(P - P.mean(axis=0), compute_uv=False)
    return s[0] > 1e-6 and (s[1] / s[0]) >= min_ratio


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic interpolation on SO(3) from R0 (alpha=0) to R1 (alpha=1)."""
    dR = R1 @ R0.T
    tr = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(tr))
    if theta < 1e-6:
        return R0
    s = 2.0 * math.sin(theta)
    if abs(s) < 1e-6:
        return R0 if alpha < 0.5 else R1
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / s
    return _rodrigues(axis, alpha * theta) @ R0


def _align_vectors(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Minimum-angle rotation mapping unit vector v1 -> unit vector v2."""
    c = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    axis = np.cross(v1, v2)
    an = float(np.linalg.norm(axis))
    if an < 1e-9:
        # 180 deg flip: pick any orthogonal axis.
        ortho = np.array([1.0, 0.0, 0.0]) if abs(v1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(v1, ortho)
        axis /= np.linalg.norm(axis)
        return _rodrigues(axis, math.pi)
    return _rodrigues(axis / an, math.acos(c))


def kabsch_with_prior(
    P: np.ndarray,
    Q: np.ndarray,
    R_prior: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact Kabsch when non-collinear; spine-aligned minimal-geodesic rotation from R_prior when collinear/2-pt."""
    if is_well_conditioned(P):
        return kabsch(P, Q)
    if R_prior is None or len(P) < 2:
        return kabsch(P, Q)
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    Pc = P - cP
    Qc = Q - cQ
    # Principal spine directions of template and observed points; fix sign from point correspondences!
    _, _, VtP = np.linalg.svd(Pc, full_matrices=False)
    _, _, VtQ = np.linalg.svd(Qc, full_matrices=False)
    uP = VtP[0]
    uQ = VtQ[0]
    if float(np.sum((Pc @ uP) * (Qc @ uQ))) < 0.0:
        uQ = -uQ
    v1 = R_prior @ uP
    R = _align_vectors(v1, uQ) @ R_prior
    t = cQ - R @ cP
    errs = np.linalg.norm((P @ R.T + t) - Q, axis=1)
    rmsd = float(np.sqrt(np.mean(errs * errs)))
    return R, t, rmsd, errs


def damp_rotation_step(R_prev: np.ndarray, R_prev2: np.ndarray, damping: float = 0.8) -> np.ndarray:
    """Predict next rotation via damped constant angular velocity."""
    dR = R_prev @ R_prev2.T
    tr = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(tr))
    if theta < 1e-6:
        return R_prev
    step = min(theta * damping, math.radians(25.0))
    s = 2.0 * math.sin(theta)
    if abs(s) < 1e-6:
        return R_prev
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / s
    return _rodrigues(axis, step) @ R_prev


@dataclass
class ClusterTemplate:
    name: str
    markers: list[str]
    marker_global_idx: list[int]  # indices into StaticModel.marker_order
    points: np.ndarray  # (K, 3) static lab coordinates
    dists: np.ndarray  # (K, K) pairwise distances
    triples: list[tuple[int, int, int, float, float, float]]  # (i, j, k, d_ij, d_jk, d_ik)
    tol_edge: float
    tol_rigid: float
    cold_min: int


@dataclass
class StaticModel:
    clusters: dict[str, ClusterTemplate]
    marker_order: list[str]
    marker_to_cluster: dict[str, str]
    joints: dict[str, tuple[str, str, np.ndarray]]  # jname -> (parent, child, static_xyz)
    up_axis: np.ndarray
    right_axis: np.ndarray


def build_static_model(static_c3d: C3DData) -> StaticModel:
    idx_map = {lab.upper(): i for i, lab in enumerate(static_c3d.labels)}
    # Median across valid static frames is robust to any single-frame static glitch.
    static_pos: dict[str, np.ndarray] = {}
    for lab, i in idx_map.items():
        pts = static_c3d.xyz[:, i, :]
        ok = np.all(np.isfinite(pts), axis=1)
        if np.any(ok):
            static_pos[lab] = np.median(pts[ok], axis=0)

    # Determine output marker order from canonical list filtered by what exists in static.
    marker_order = [m for m in CANONICAL_OUTPUT_ORDER if m in static_pos]
    m_to_idx = {m: i for i, m in enumerate(marker_order)}

    clusters: dict[str, ClusterTemplate] = {}
    marker_to_cluster: dict[str, str] = {}
    for cname, mlist in CLUSTER_DEFS.items():
        present = [m for m in mlist if m in static_pos]
        if len(present) < 3:
            raise ValueError(f"Static trial missing markers for cluster {cname}: found {present}")
        P = np.array([static_pos[m] for m in present], dtype=np.float64)
        D = cdist(P, P)
        # Pick up to 6 largest-area, well-conditioned triangles (avoids collinear 3-marker subsets).
        tri_scored = []
        for i, j, k in combinations(range(len(present)), 3):
            P_tri = P[[i, j, k]]
            if not is_well_conditioned(P_tri, min_ratio=0.15):
                continue
            area = 0.5 * float(np.linalg.norm(np.cross(P[j] - P[i], P[k] - P[i])))
            min_edge = min(D[i, j], D[j, k], D[i, k])
            if min_edge > 15.0 and area > 100.0:
                tri_scored.append((area, (i, j, k, float(D[i, j]), float(D[j, k]), float(D[i, k]))))
        tri_scored.sort(key=lambda x: -x[0])
        triples = [t for _, t in tri_scored[:6]]

        tol_edge, tol_rigid, cold_min = CLUSTER_TOLERANCES[cname]
        cold_min = min(cold_min, len(present))
        clusters[cname] = ClusterTemplate(
            name=cname,
            markers=present,
            marker_global_idx=[m_to_idx[m] for m in present],
            points=P,
            dists=D,
            triples=triples,
            tol_edge=tol_edge,
            tol_rigid=tol_rigid,
            cold_min=cold_min,
        )
        for m in present:
            marker_to_cluster[m] = cname

    # Derive lab-orientation-independent up and right axes directly from static pose.
    pelvis_c = clusters["pelvis"].points.mean(axis=0)
    feet_c = 0.5 * (clusters["r_foot"].points.mean(axis=0) + clusters["l_foot"].points.mean(axis=0))
    up_axis = pelvis_c - feet_c
    up_axis /= np.linalg.norm(up_axis)

    right_vec = static_pos["RASI"] - static_pos["LASI"]
    # Orthogonalize right_axis against up_axis.
    right_vec = right_vec - np.dot(right_vec, up_axis) * up_axis
    right_axis = right_vec / np.linalg.norm(right_vec)

    # Joint anchor positions in static world coordinates.
    def _mid_or_fallback(a: str, b: str, c1: str, c2: str, w1: float = 0.5) -> np.ndarray:
        if a in static_pos and b in static_pos:
            return 0.5 * (static_pos[a] + static_pos[b])
        return w1 * clusters[c1].points.mean(axis=0) + (1.0 - w1) * clusters[c2].points.mean(axis=0)

    r_knee = _mid_or_fallback("RLFC", "RMFC", "r_thigh", "r_shank")
    l_knee = _mid_or_fallback("LLFC", "LMFC", "l_thigh", "l_shank")
    r_ankle = _mid_or_fallback("RLMAL", "RMMAL", "r_shank", "r_foot", w1=0.35)
    l_ankle = _mid_or_fallback("LLMAL", "LMMAL", "l_shank", "l_foot", w1=0.35)

    # Anthropometric hip estimate from ASIS/PSIS (works regardless of lab axis orientation).
    pw = float(np.linalg.norm(static_pos["RASI"] - static_pos["LASI"]))
    mid_asis = 0.5 * (static_pos["RASI"] + static_pos["LASI"])
    mid_psis = 0.5 * (static_pos["RPSI"] + static_pos["LPSI"])
    pelv_mid = 0.5 * (mid_asis + mid_psis)
    r_hip = pelv_mid + 0.36 * pw * right_axis - 0.30 * pw * up_axis
    l_hip = pelv_mid - 0.36 * pw * right_axis - 0.30 * pw * up_axis

    joints = {
        "r_hip": ("pelvis", "r_thigh", r_hip),
        "l_hip": ("pelvis", "l_thigh", l_hip),
        "r_knee": ("r_thigh", "r_shank", r_knee),
        "l_knee": ("l_thigh", "l_shank", l_knee),
        "r_ankle": ("r_shank", "r_foot", r_ankle),
        "l_ankle": ("l_shank", "l_foot", l_ankle),
    }

    return StaticModel(
        clusters=clusters,
        marker_order=marker_order,
        marker_to_cluster=marker_to_cluster,
        joints=joints,
        up_axis=up_axis,
        right_axis=right_axis,
    )


# ---------------------------------------------------------------------------
# Tracklet Extraction & Discontinuity Splitting
# ---------------------------------------------------------------------------


@dataclass
class FrameCloud:
    pts: list[np.ndarray]  # length T; each (N_t, 3) float64
    w: list[np.ndarray]  # length T; each (N_t,) float32
    tids: list[np.ndarray]  # length T; each (N_t,) int32 tracklet id
    n_input_trajs: int
    n_tracklets: int
    n_splits: int


def extract_tracklets(c3d: C3DData) -> FrameCloud:
    """Ignore all input labels; split trajectories at gaps and velocity/accel discontinuities."""
    T, M, _ = c3d.xyz.shape
    dt_scale = 200.0 / max(c3d.rate, 1.0)
    max_step = 65.0 * dt_scale  # ~13 m/s
    max_accel = 25.0 * (dt_scale ** 2)  # ~1000 m/s^2
    min_step_for_accel = 12.0 * dt_scale

    # Assign tracklet ID per (t, m), -1 where invalid.
    tid_grid = np.full((T, M), -1, dtype=np.int32)
    next_tid = 0
    n_splits = 0

    valid_mask = (c3d.w >= 0) & np.all(np.isfinite(c3d.xyz), axis=-1)

    for m in range(M):
        v = valid_mask[:, m]
        if not np.any(v):
            continue
        # Find contiguous True runs.
        padded = np.concatenate(([False], v, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        traj = c3d.xyz[:, m, :]

        for s, e in zip(starts, ends):
            if e - s == 1:
                tid_grid[s, m] = next_tid
                next_tid += 1
                continue

            seg = traj[s:e]
            steps = np.linalg.norm(np.diff(seg, axis=0), axis=1)
            cut_flags = steps > max_step
            if len(seg) >= 3:
                acc = np.linalg.norm(seg[2:] - 2.0 * seg[1:-1] + seg[:-2], axis=1)
                cut_flags[1:] |= (acc > max_accel) & (steps[1:] > min_step_for_accel)

            cut_idxs = np.flatnonzero(cut_flags) + 1  # local offsets where new tracklet begins
            n_splits += len(cut_idxs)
            prev = 0
            for ci in cut_idxs:
                tid_grid[s + prev : s + ci, m] = next_tid
                next_tid += 1
                prev = int(ci)
            tid_grid[s + prev : e, m] = next_tid
            next_tid += 1

    # Pack into compact per-frame point clouds.
    frame_pts: list[np.ndarray] = []
    frame_w: list[np.ndarray] = []
    frame_tids: list[np.ndarray] = []
    for t in range(T):
        active = np.flatnonzero(tid_grid[t] >= 0)
        if len(active) == 0:
            frame_pts.append(np.empty((0, 3), dtype=np.float64))
            frame_w.append(np.empty((0,), dtype=np.float32))
            frame_tids.append(np.empty((0,), dtype=np.int32))
        else:
            frame_pts.append(c3d.xyz[t, active, :].copy())
            frame_w.append(c3d.w[t, active].copy())
            frame_tids.append(tid_grid[t, active].copy())

    return FrameCloud(
        pts=frame_pts,
        w=frame_w,
        tids=frame_tids,
        n_input_trajs=M,
        n_tracklets=next_tid,
        n_splits=n_splits,
    )


# ---------------------------------------------------------------------------
# Geometry-Only Cluster Candidate Detector (Triangle Hashing + Kabsch)
# ---------------------------------------------------------------------------


@dataclass
class ClusterPose:
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)
    assigned: np.ndarray  # (K,) int32 point indices into frame_pts[f], -1 if missing
    rmsd: float
    n_matched: int


def detect_cluster_candidates(
    tmpl: ClusterTemplate,
    pts: np.ndarray,
    D: np.ndarray,
    allowed_mask: np.ndarray | None = None,
    min_markers: int | None = None,
    max_candidates: int = 24,
) -> list[ClusterPose]:
    """Find all rigid-body candidate poses of tmpl in unlabeled 3D point cloud pts."""
    N = len(pts)
    K = len(tmpl.markers)
    req_min = min_markers if min_markers is not None else tmpl.cold_min
    if N < req_min:
        return []

    if allowed_mask is None:
        allowed_idx = np.arange(N, dtype=np.int32)
    else:
        allowed_idx = np.flatnonzero(allowed_mask)
        if len(allowed_idx) < req_min:
            return []

    D_sub = D[np.ix_(allowed_idx, allowed_idx)]
    pts_sub = pts[allowed_idx]
    M_sub = len(allowed_idx)

    tol_e = tmpl.tol_edge
    tol_r = tmpl.tol_rigid
    seen: dict[tuple[int, ...], ClusterPose] = {}

    for i, j, k, d_ij, d_jk, d_ik in tmpl.triples:
        a_arr, b_arr = np.where(np.abs(D_sub - d_ij) <= tol_e)
        if len(a_arr) == 0:
            continue
        P_tri = tmpl.points[[i, j, k]]

        for a, b in zip(a_arr, b_arr):
            if a == b:
                continue
            # Vectorized 3rd vertex lookup.
            c_mask = (np.abs(D_sub[b] - d_jk) <= tol_e) & (np.abs(D_sub[a] - d_ik) <= tol_e)
            c_mask[a] = False
            c_mask[b] = False
            c_list = np.flatnonzero(c_mask)
            for c in c_list:
                Q_tri = pts_sub[[a, b, c]]
                R, t, tri_rmsd, _ = kabsch(P_tri, Q_tri)
                if tri_rmsd > tol_r:
                    continue

                # Project all K markers and do 1-to-1 greedy nearest matching within tol_r.
                pred = tmpl.points @ R.T + t
                dist_mat = cdist(pred, pts_sub)
                assigned_sub = np.full(K, -1, dtype=np.int32)
                used_sub = np.zeros(M_sub, dtype=bool)
                # Match smallest distances first.
                flat_order = np.argsort(dist_mat, axis=None)
                for flat_i in flat_order:
                    km = int(flat_i // M_sub)
                    js = int(flat_i % M_sub)
                    if dist_mat[km, js] > tol_r:
                        break
                    if assigned_sub[km] < 0 and not used_sub[js]:
                        assigned_sub[km] = js
                        used_sub[js] = True

                m_ok = assigned_sub >= 0
                n_ok = int(np.sum(m_ok))
                if n_ok < req_min:
                    continue

                # Refine Kabsch on all matched markers and re-match once.
                R, t, rmsd, errs = kabsch(tmpl.points[m_ok], pts_sub[assigned_sub[m_ok]])
                if rmsd > tol_r or np.max(errs) > tol_r * 1.25:
                    continue

                # Re-check if any missed marker now falls inside tol_r after refinement.
                if n_ok < K:
                    pred2 = tmpl.points @ R.T + t
                    dist2 = cdist(pred2, pts_sub)
                    for km in np.flatnonzero(~m_ok):
                        best_js = int(np.argmin(dist2[km]))
                        if not used_sub[best_js] and dist2[km, best_js] <= tol_r:
                            assigned_sub[km] = best_js
                            used_sub[best_js] = True
                    m_ok = assigned_sub >= 0
                    n_ok = int(np.sum(m_ok))
                    R, t, rmsd, errs = kabsch(tmpl.points[m_ok], pts_sub[assigned_sub[m_ok]])
                    if rmsd > tol_r:
                        continue

                # Map back to original frame point indices.
                assigned_full = np.full(K, -1, dtype=np.int32)
                assigned_full[m_ok] = allowed_idx[assigned_sub[m_ok]]
                key = tuple(int(x) for x in assigned_full)
                prev = seen.get(key)
                if prev is None or rmsd < prev.rmsd:
                    seen[key] = ClusterPose(R=R, t=t, assigned=assigned_full, rmsd=rmsd, n_matched=n_ok)

    cands = sorted(seen.values(), key=lambda p: (-p.n_matched, p.rmsd))
    return cands[:max_candidates]


# ---------------------------------------------------------------------------
# Whole-Body Cold-Start Frame Solver (Kinematic Tree Assembly)
# ---------------------------------------------------------------------------


def solve_frame_global(
    model: StaticModel,
    pts: np.ndarray,
) -> tuple[dict[str, ClusterPose], float]:
    """Globally identify all 7 rigid clusters on a single unlabeled frame without temporal prior."""
    if len(pts) < 12:
        return {}, -1e9

    D = cdist(pts, pts)
    pelv_cands = detect_cluster_candidates(model.clusters["pelvis"], pts, D, max_candidates=12)
    # Pelvis must be roughly upright in lab frame.
    pelv_cands = [p for p in pelv_cands if float((p.R @ model.up_axis) @ model.up_axis) > 0.45]
    if not pelv_cands:
        return {}, -1e9

    best_poses: dict[str, ClusterPose] = {}
    best_score = -1e9

    for pelv in pelv_cands[:3]:
        poses: dict[str, ClusterPose] = {"pelvis": pelv}
        used = np.zeros(len(pts), dtype=bool)
        used[pelv.assigned[pelv.assigned >= 0]] = True
        pelv_right = pelv.R @ model.right_axis
        pelv_c = pelv.R @ model.clusters["pelvis"].points.mean(axis=0) + pelv.t
        joint_err_sum = 0.0

        def pick_child(
            cname: str,
            jname: str | None,
            anchor_pos: np.ndarray | None,
            max_jerr: float,
            side_sign: float,
        ) -> ClusterPose | None:
            nonlocal joint_err_sum
            tmpl = model.clusters[cname]
            cands = detect_cluster_candidates(tmpl, pts, D, allowed_mask=~used, max_candidates=16)
            best_c = None
            best_c_cost = 1e9
            best_jerr = 0.0
            j_static = model.joints[jname][2] if jname is not None else None

            for c in cands:
                # Lateral orientation sanity: limb mediolateral axis stays aligned with pelvis (+-75 deg).
                if float((c.R @ model.right_axis) @ pelv_right) < 0.15:
                    continue
                jerr = 0.0
                if anchor_pos is not None and j_static is not None:
                    j_pred = c.R @ j_static + c.t
                    jerr = float(np.linalg.norm(j_pred - anchor_pos))
                    if jerr > max_jerr:
                        continue
                else:
                    # Without joint anchor, check coarse lateral side relative to pelvis.
                    seg_c = c.R @ tmpl.points.mean(axis=0) + c.t
                    if float(np.dot(seg_c - pelv_c, pelv_right)) * side_sign < -60.0:
                        continue
                cost = c.rmsd + 0.25 * jerr - 25.0 * c.n_matched
                if cost < best_c_cost:
                    best_c_cost = cost
                    best_c = c
                    best_jerr = jerr

            if best_c is not None:
                poses[cname] = best_c
                used[best_c.assigned[best_c.assigned >= 0]] = True
                joint_err_sum += best_jerr
            return best_c

        for side, sign in (("r", 1.0), ("l", -1.0)):
            hip_j = f"{side}_hip"
            knee_j = f"{side}_knee"
            ankle_j = f"{side}_ankle"
            thigh_name = f"{side}_thigh"
            shank_name = f"{side}_shank"
            foot_name = f"{side}_foot"

            hip_pos = pelv.R @ model.joints[hip_j][2] + pelv.t
            thigh = pick_child(thigh_name, hip_j, hip_pos, max_jerr=140.0, side_sign=sign)

            if thigh is not None:
                knee_pos = thigh.R @ model.joints[knee_j][2] + thigh.t
                shank = pick_child(shank_name, knee_j, knee_pos, max_jerr=120.0, side_sign=sign)
            else:
                shank = None

            if shank is not None:
                ankle_pos = shank.R @ model.joints[ankle_j][2] + shank.t
                pick_child(foot_name, ankle_j, ankle_pos, max_jerr=110.0, side_sign=sign)
            else:
                # Bottom-up recovery: 6-marker feet are chiral and unique!
                foot = pick_child(foot_name, None, None, max_jerr=1e9, side_sign=sign)
                if foot is not None and shank is None:
                    ankle_pos = foot.R @ model.joints[ankle_j][2] + foot.t
                    pick_child(shank_name, ankle_j, ankle_pos, max_jerr=110.0, side_sign=sign)

        total_markers = sum(p.n_matched for p in poses.values())
        total_rmsd = sum(p.rmsd for p in poses.values())
        score = 100.0 * len(poses) + 20.0 * total_markers - total_rmsd - 0.15 * joint_err_sum
        if score > best_score:
            best_score = score
            best_poses = poses

    return best_poses, best_score


# ---------------------------------------------------------------------------
# Bidirectional Tracking + Per-Cluster LOO Verification + Online Re-Acquisition
# ---------------------------------------------------------------------------


def _fit_and_clean_cluster(
    tmpl: ClusterTemplate,
    assigned_in: np.ndarray,
    pts: np.ndarray,
    R_prior: np.ndarray | None = None,
) -> tuple[ClusterPose | None, list[int]]:
    """Verify cluster assignment via Kabsch + LOO outlier rejection. Handles collinear 3-pt and 2-pt subsets."""
    assigned = assigned_in.copy()
    rejected: list[int] = []
    tol = tmpl.tol_rigid

    while True:
        m_ok = np.flatnonzero(assigned >= 0)
        if len(m_ok) < 2:
            return None, rejected
        if len(m_ok) == 2:
            if R_prior is None:
                return None, rejected
            # Verify pairwise distance between the 2 observed markers matches static template.
            i0, i1 = int(m_ok[0]), int(m_ok[1])
            d_obs = float(np.linalg.norm(pts[assigned[i0]] - pts[assigned[i1]]))
            if abs(d_obs - tmpl.dists[i0, i1]) > tol:
                rejected.extend([int(assigned[i0]), int(assigned[i1])])
                return None, rejected
            R, t, rmsd, errs = kabsch_with_prior(tmpl.points[m_ok], pts[assigned[m_ok]], R_prior)
            if np.max(errs) <= tol:
                return ClusterPose(R=R, t=t, assigned=assigned, rmsd=rmsd, n_matched=2), rejected
            rejected.extend([int(assigned[i0]), int(assigned[i1])])
            return None, rejected

        P_ok = tmpl.points[m_ok]
        Q_ok = pts[assigned[m_ok]]
        R, t, rmsd, errs = kabsch_with_prior(P_ok, Q_ok, R_prior)
        if np.max(errs) <= tol and rmsd <= tol:
            return ClusterPose(R=R, t=t, assigned=assigned, rmsd=rmsd, n_matched=len(m_ok)), rejected

        if len(m_ok) == 3:
            # 3-marker fit failed rigidity: try dropping the worst marker if R_prior lets us keep 2.
            if R_prior is None:
                rejected.extend(int(assigned[i]) for i in m_ok)
                return None, rejected
            worst_pos = int(np.argmax(errs))
            drop_m = int(m_ok[worst_pos])
            rejected.append(int(assigned[drop_m]))
            assigned[drop_m] = -1
            continue

        # Leave-One-Out: find the single marker whose removal minimizes remaining RMSD.
        best_drop_pos = -1
        best_sub_rmsd = 1e9
        for idx_pos in range(len(m_ok)):
            keep = np.delete(np.arange(len(m_ok)), idx_pos)
            _, _, sub_rmsd, _ = kabsch_with_prior(P_ok[keep], Q_ok[keep], R_prior)
            if sub_rmsd < best_sub_rmsd:
                best_sub_rmsd = sub_rmsd
                best_drop_pos = idx_pos

        drop_m = int(m_ok[best_drop_pos])
        rejected.append(int(assigned[drop_m]))
        assigned[drop_m] = -1


def _predict_joint_anchor(
    model: StaticModel,
    target_cluster: str,
    active_poses: dict[str, ClusterPose],
) -> tuple[str, np.ndarray, float] | None:
    """Predict a joint anchor for target_cluster from any currently tracked neighbor segment."""
    max_errs = {"hip": 140.0, "knee": 120.0, "ankle": 110.0}
    for jname, (parent, child, j_static) in model.joints.items():
        jkind = jname.split("_")[1]
        if child == target_cluster and parent in active_poses:
            p = active_poses[parent]
            return jname, p.R @ j_static + p.t, max_errs[jkind]
        if parent == target_cluster and child in active_poses:
            p = active_poses[child]
            return jname, p.R @ j_static + p.t, max_errs[jkind]
    return None


def _track_step(
    model: StaticModel,
    pts: np.ndarray,
    tids: np.ndarray,
    prev_poses: dict[str, ClusterPose],
    prev2_poses: dict[str, ClusterPose],
    prev_marker_tids: np.ndarray,
    gate_mm: float,
) -> dict[str, ClusterPose]:
    """Track all clusters by one frame: predict -> global Hungarian -> LOO rigid verify -> re-acquire."""
    N = len(pts)
    if N == 0:
        return {}

    M_out = len(model.marker_order)
    # 1. Predict expected 3D position for every marker belonging to currently tracked clusters.
    pred_pos = np.full((M_out, 3), np.nan, dtype=np.float64)
    pred_rots: dict[str, np.ndarray] = {}
    tracked_cnames = list(prev_poses.keys())

    for cname in tracked_cnames:
        tmpl = model.clusters[cname]
        p1 = prev_poses[cname]
        if cname in prev2_poses:
            p2 = prev2_poses[cname]
            R_pred = damp_rotation_step(p1.R, p2.R, damping=0.8)
            dt = p1.t - p2.t
            # Clamp predicted translation jump to avoid runaway extrapolation.
            dt_norm = float(np.linalg.norm(dt))
            if dt_norm > 60.0:
                dt = dt * (60.0 / dt_norm)
            t_pred = p1.t + 0.8 * dt
        else:
            R_pred, t_pred = p1.R, p1.t

        pred_rots[cname] = R_pred
        pred_c = tmpl.points @ R_pred.T + t_pred
        for k_i, g_idx in enumerate(tmpl.marker_global_idx):
            pred_pos[g_idx] = pred_c[k_i]

    active_m = np.flatnonzero(np.isfinite(pred_pos[:, 0]))
    assigned_global = np.full(M_out, -1, dtype=np.int32)

    # 2. Global 1-to-1 Hungarian assignment across all tracked markers simultaneously.
    if len(active_m) > 0:
        cost = cdist(pred_pos[active_m], pts)
        # Tiny 2mm preference for staying on the same continuous tracklet (never overrides geometry).
        for row_i, g_idx in enumerate(active_m):
            pt_tid = prev_marker_tids[g_idx]
            if pt_tid >= 0:
                same = tids == pt_tid
                if np.any(same):
                    cost[row_i, same] = np.maximum(0.0, cost[row_i, same] - 2.0)

        BIG = 1e6
        gated = np.where(cost <= gate_mm, cost, BIG)
        rows, cols = linear_sum_assignment(gated)
        for r, c in zip(rows, cols):
            if gated[r, c] < BIG * 0.5:
                assigned_global[active_m[r]] = int(c)

    # 3. Per-cluster Kabsch + LOO outlier rejection (prior-stabilized for collinear 3-pt / 2-pt subsets).
    new_poses: dict[str, ClusterPose] = {}
    used_pts = np.zeros(N, dtype=bool)
    for cname in tracked_cnames:
        tmpl = model.clusters[cname]
        c_assigned = np.array([assigned_global[g_idx] for g_idx in tmpl.marker_global_idx], dtype=np.int32)
        pose, _rejected = _fit_and_clean_cluster(tmpl, c_assigned, pts, R_prior=pred_rots[cname])
        if pose is not None:
            new_poses[cname] = pose
            used_pts[pose.assigned[pose.assigned >= 0]] = True

    # 4. Recovery pass: snap any newly reappearing marker of a tracked cluster using verified pose.
    unassigned_pts = np.flatnonzero(~used_pts)
    if len(unassigned_pts) > 0:
        for cname, pose in list(new_poses.items()):
            tmpl = model.clusters[cname]
            missing_k = np.flatnonzero(pose.assigned < 0)
            if len(missing_k) == 0:
                continue
            pred_c = tmpl.points[missing_k] @ pose.R.T + pose.t
            u_pts = pts[unassigned_pts]
            if len(u_pts) == 0:
                break
            dmat = cdist(pred_c, u_pts)
            added = False
            for r_i, km in enumerate(missing_k):
                j_local = int(np.argmin(dmat[r_i]))
                if dmat[r_i, j_local] <= tmpl.tol_rigid:
                    pt_idx = int(unassigned_pts[j_local])
                    if not used_pts[pt_idx]:
                        pose.assigned[km] = pt_idx
                        used_pts[pt_idx] = True
                        added = True
            if added:
                m_ok = pose.assigned >= 0
                R, t, rmsd, _ = kabsch_with_prior(
                    tmpl.points[m_ok], pts[pose.assigned[m_ok]], pred_rots.get(cname)
                )
                new_poses[cname] = ClusterPose(R=R, t=t, assigned=pose.assigned, rmsd=rmsd, n_matched=int(np.sum(m_ok)))
                unassigned_pts = np.flatnonzero(~used_pts)

    # 5. Online re-acquisition for any cluster that is currently lost.
    missing_clusters = [c for c in model.clusters if c not in new_poses]
    if missing_clusters and np.sum(~used_pts) >= 3:
        D = cdist(pts, pts)
        pelv_right = (new_poses["pelvis"].R @ model.right_axis) if "pelvis" in new_poses else None
        # Try in kinematic order (pelvis -> thighs -> shanks -> feet, then reverse if needed).
        order = ["pelvis", "r_thigh", "l_thigh", "r_shank", "l_shank", "r_foot", "l_foot"]
        for cname in order:
            if cname in new_poses:
                continue
            if np.sum(~used_pts) < 3:
                break
            tmpl = model.clusters[cname]
            anchor = _predict_joint_anchor(model, cname, new_poses)
            cands = detect_cluster_candidates(tmpl, pts, D, allowed_mask=~used_pts, min_markers=3, max_candidates=12)
            best_c = None
            best_cost = 1e9
            for c in cands:
                if cname == "pelvis":
                    if float((c.R @ model.up_axis) @ model.up_axis) < 0.45:
                        continue
                elif pelv_right is not None:
                    if float((c.R @ model.right_axis) @ pelv_right) < 0.15:
                        continue

                jerr = 0.0
                if anchor is not None:
                    jname, anchor_pos, max_jerr = anchor
                    j_static = model.joints[jname][2]
                    jerr = float(np.linalg.norm((c.R @ j_static + c.t) - anchor_pos))
                    if jerr > max_jerr:
                        continue
                elif cname != "pelvis":
                    # Without pelvis or joint neighbor, require strong match.
                    if c.n_matched < tmpl.cold_min:
                        continue

                cost = c.rmsd + 0.25 * jerr - 25.0 * c.n_matched
                if cost < best_cost:
                    best_cost = cost
                    best_c = c

            if best_c is not None:
                new_poses[cname] = best_c
                used_pts[best_c.assigned[best_c.assigned >= 0]] = True
                if cname == "pelvis":
                    pelv_right = best_c.R @ model.right_axis

    return new_poses


def _store_frame_assignments(
    model: StaticModel,
    t: int,
    poses: dict[str, ClusterPose],
    cloud: FrameCloud,
    out_xyz: np.ndarray,
    out_w: np.ndarray,
    marker_tids: np.ndarray,
) -> None:
    pts = cloud.pts[t]
    ws = cloud.w[t]
    tids = cloud.tids[t]
    marker_tids.fill(-1)
    for cname, pose in poses.items():
        tmpl = model.clusters[cname]
        for k_i, g_idx in enumerate(tmpl.marker_global_idx):
            pt_idx = int(pose.assigned[k_i])
            if pt_idx >= 0:
                out_xyz[t, g_idx] = pts[pt_idx]
                out_w[t, g_idx] = ws[pt_idx]
                marker_tids[g_idx] = int(tids[pt_idx])


def track_trial(
    model: StaticModel,
    cloud: FrameCloud,
    rate: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Find best cold-start anchor, track forward and backward across all T frames."""
    T = len(cloud.pts)
    M_out = len(model.marker_order)
    dt_scale = 200.0 / max(rate, 1.0)
    gate_mm = 45.0 * dt_scale

    # Probe ~60 evenly spaced frames to pick the cleanest full-body anchor frame.
    n_probes = min(60, T)
    probe_frames = sorted(set(np.linspace(0, T - 1, n_probes, dtype=int).tolist()))
    best_anchor_f = -1
    best_anchor_poses: dict[str, ClusterPose] = {}
    best_anchor_score = -1e9

    for f in probe_frames:
        poses, score = solve_frame_global(model, cloud.pts[f])
        if score > best_anchor_score:
            best_anchor_score = score
            best_anchor_f = f
            best_anchor_poses = poses
        # Early exit if we found an immaculate all-clusters, all-markers anchor with tiny RMSD.
        if len(poses) == len(model.clusters) and sum(p.n_matched for p in poses.values()) == M_out:
            if sum(p.rmsd for p in poses.values()) < 15.0:
                break

    if best_anchor_f < 0 or not best_anchor_poses:
        raise RuntimeError("Cold-start failed: could not detect lower-body clusters on any probed frame.")

    out_xyz = np.full((T, M_out, 3), np.nan, dtype=np.float64)
    out_w = np.full((T, M_out), -1.0, dtype=np.float32)
    out_tids = np.full((T, M_out), -1, dtype=np.int32)

    anchor_tids = np.full(M_out, -1, dtype=np.int32)
    _store_frame_assignments(model, best_anchor_f, best_anchor_poses, cloud, out_xyz, out_w, anchor_tids)
    out_tids[best_anchor_f] = anchor_tids

    # Forward pass: best_anchor_f + 1 -> T - 1.
    prev_poses = best_anchor_poses
    prev2_poses: dict[str, ClusterPose] = {}
    cur_tids = anchor_tids.copy()
    for t in range(best_anchor_f + 1, T):
        poses = _track_step(model, cloud.pts[t], cloud.tids[t], prev_poses, prev2_poses, cur_tids, gate_mm)
        if not poses and len(cloud.pts[t]) >= 12:
            poses, _ = solve_frame_global(model, cloud.pts[t])
        _store_frame_assignments(model, t, poses, cloud, out_xyz, out_w, cur_tids)
        out_tids[t] = cur_tids
        prev2_poses = prev_poses
        prev_poses = poses

    # Backward pass: best_anchor_f - 1 -> 0.
    prev_poses = best_anchor_poses
    prev2_poses = {}
    cur_tids = anchor_tids.copy()
    for t in range(best_anchor_f - 1, -1, -1):
        poses = _track_step(model, cloud.pts[t], cloud.tids[t], prev_poses, prev2_poses, cur_tids, gate_mm)
        if not poses and len(cloud.pts[t]) >= 12:
            poses, _ = solve_frame_global(model, cloud.pts[t])
        _store_frame_assignments(model, t, poses, cloud, out_xyz, out_w, cur_tids)
        out_tids[t] = cur_tids
        prev2_poses = prev_poses
        prev_poses = poses

    # Ghost-tracklet purity filter: reject long stray reflection tracklets that spent >75% of their
    # life unassigned and only briefly drifted near an occluded marker.
    if cloud.n_tracklets > 0:
        tot_counts = np.zeros(cloud.n_tracklets, dtype=np.int32)
        for tids_f in cloud.tids:
            if len(tids_f) > 0:
                np.add.at(tot_counts, tids_f, 1)
        valid_tids = out_tids[out_tids >= 0]
        asgn_counts = np.bincount(valid_tids, minlength=cloud.n_tracklets)
        ghost_mask = (tot_counts >= 40) & (asgn_counts < 0.25 * tot_counts)
        if np.any(ghost_mask):
            drop = (out_tids >= 0) & ghost_mask[np.maximum(out_tids, 0)]
            out_xyz[drop] = np.nan
            out_w[drop] = -1.0

    return out_xyz, out_w, best_anchor_f


# ---------------------------------------------------------------------------
# Dynamic Template Refinement + Boundary-Blended Rigid-Body Gap Filling
# ---------------------------------------------------------------------------


def refine_dynamic_templates(
    model: StaticModel,
    xyz: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute neutral dynamic cluster templates (median aligned to static) for tighter rigid gap-fill."""
    T = xyz.shape[0]
    refined: dict[str, np.ndarray] = {}
    for cname, tmpl in model.clusters.items():
        idxs = tmpl.marker_global_idx
        Q_all = xyz[:, idxs, :]  # (T, K, 3)
        full_ok = np.flatnonzero(np.all(np.isfinite(Q_all[:, :, 0]), axis=1))
        if len(full_ok) < 200:
            refined[cname] = tmpl.points.copy()
            continue

        # Subsample up to 600 clean frames evenly across the trial.
        sample_f = full_ok[np.linspace(0, len(full_ok) - 1, min(600, len(full_ok)), dtype=int)]
        aligned = []
        for f in sample_f:
            R, t, rmsd, _ = kabsch(Q_all[f], tmpl.points)
            if rmsd < tmpl.tol_rigid * 0.75:
                aligned.append(Q_all[f] @ R.T + t)

        if len(aligned) >= 100:
            P_dyn = np.median(np.stack(aligned, axis=0), axis=0)
            # Guard against degenerate drift: only accept if close to static template.
            _, _, shift_rmsd, _ = kabsch(tmpl.points, P_dyn)
            refined[cname] = P_dyn if shift_rmsd < 12.0 else tmpl.points.copy()
        else:
            refined[cname] = tmpl.points.copy()
    return refined


def rigid_gap_fill(
    model: StaticModel,
    xyz_obs: np.ndarray,
    w_obs: np.ndarray,
    dyn_templates: dict[str, np.ndarray],
    max_pchip_gap: int = 15,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fill missing markers via boundary-blended rigid-body reconstruction, plus short PCHIP fallback."""
    T, M_out, _ = xyz_obs.shape
    xyz_out = xyz_obs.copy()
    w_out = w_obs.copy()
    obs_mask = (w_obs >= 0) & np.all(np.isfinite(xyz_obs), axis=-1)

    stats = {"rigid_filled_frames": 0, "pchip_filled_frames": 0, "unfilled_frames": 0}

    for cname, tmpl in model.clusters.items():
        P = dyn_templates[cname]
        K = len(tmpl.markers)
        g_idxs = tmpl.marker_global_idx

        # Pass A: compute exact rigid-body pose on all well-conditioned frames (>=3 non-collinear markers).
        rigid_pred = np.full((T, K, 3), np.nan, dtype=np.float64)
        good_R: list[np.ndarray | None] = [None] * T
        need_prior: list[tuple[int, list[int]]] = []
        for t in range(T):
            ok_k = [k for k, gi in enumerate(g_idxs) if obs_mask[t, gi]]
            if len(ok_k) < 2:
                continue
            if is_well_conditioned(P[ok_k]):
                Q_ok = xyz_obs[t, [g_idxs[k] for k in ok_k], :]
                R, tr, rmsd, _ = kabsch(P[ok_k], Q_ok)
                if rmsd <= tmpl.tol_rigid * 1.2:
                    rigid_pred[t] = P @ R.T + tr
                    good_R[t] = R
            else:
                need_prior.append((t, ok_k))

        # Pass B: fill collinear 3-marker subsets (e.g., RSH1-3 when RSH4 missing) and short 2-marker subsets
        # using SLERP orientation prior between nearest bracketing well-conditioned frames.
        if need_prior:
            good_idx = np.array([t for t in range(T) if good_R[t] is not None], dtype=np.int32)
            if len(good_idx) > 0:
                for t, ok_k in need_prior:
                    is_two_pt = len(ok_k) == 2
                    max_bracket = 50 if is_two_pt else 100
                    max_onesided = 5 if is_two_pt else 15
                    pos = int(np.searchsorted(good_idx, t))
                    t0 = int(good_idx[pos - 1]) if pos > 0 else None
                    t1 = int(good_idx[pos]) if pos < len(good_idx) else None
                    if t0 is not None and t1 is not None and (t1 - t0) <= max_bracket:
                        R_prior = slerp_rot(good_R[t0], good_R[t1], (t - t0) / (t1 - t0))
                    elif t0 is not None and (t - t0) <= max_onesided:
                        R_prior = good_R[t0]
                    elif t1 is not None and (t1 - t) <= max_onesided:
                        R_prior = good_R[t1]
                    else:
                        continue
                    Q_ok = xyz_obs[t, [g_idxs[k] for k in ok_k], :]
                    R, tr, rmsd, _ = kabsch_with_prior(P[ok_k], Q_ok, R_prior)
                    if rmsd <= tmpl.tol_rigid * 1.2:
                        rigid_pred[t] = P @ R.T + tr

        # Boundary-blended rigid fill for each marker in this cluster.
        for k, gi in enumerate(g_idxs):
            missing = ~obs_mask[:, gi]
            if not np.any(missing):
                continue
            padded = np.concatenate(([False], missing, [False]))
            starts = np.flatnonzero(padded[1:] & ~padded[:-1])
            ends = np.flatnonzero(~padded[1:] & padded[:-1])

            for s, e in zip(starts, ends):
                # Check boundary offsets (observed - rigid_pred) for C0-smooth stitching.
                off_s = None
                if s > 0 and obs_mask[s - 1, gi] and np.isfinite(rigid_pred[s - 1, k, 0]):
                    cand = xyz_obs[s - 1, gi] - rigid_pred[s - 1, k]
                    if np.linalg.norm(cand) < 20.0:
                        off_s = cand
                off_e = None
                if e < T and obs_mask[e, gi] and np.isfinite(rigid_pred[e, k, 0]):
                    cand = xyz_obs[e, gi] - rigid_pred[e, k]
                    if np.linalg.norm(cand) < 20.0:
                        off_e = cand

                gap_len = e - s
                for t in range(s, e):
                    if not np.isfinite(rigid_pred[t, k, 0]):
                        continue
                    if off_s is not None and off_e is not None:
                        alpha = 0.5 * (1.0 - math.cos(math.pi * (t - s + 1) / (gap_len + 1)))
                        offset = (1.0 - alpha) * off_s + alpha * off_e
                    elif off_s is not None:
                        offset = off_s
                    elif off_e is not None:
                        offset = off_e
                    else:
                        offset = 0.0
                    xyz_out[t, gi] = rigid_pred[t, k] + offset
                    w_out[t, gi] = 0.0  # Standard C3D gap-filled indicator.
                    stats["rigid_filled_frames"] += 1

    # Short-gap PCHIP fallback only where an entire cluster had <3 markers simultaneously.
    if max_pchip_gap > 0:
        valid_now = (w_out >= 0) & np.all(np.isfinite(xyz_out), axis=-1)
        for gi in range(M_out):
            missing = ~valid_now[:, gi]
            if not np.any(missing):
                continue
            padded = np.concatenate(([False], missing, [False]))
            starts = np.flatnonzero(padded[1:] & ~padded[:-1])
            ends = np.flatnonzero(~padded[1:] & padded[:-1])
            good_t = np.flatnonzero(valid_now[:, gi])
            if len(good_t) < 4:
                continue
            for s, e in zip(starts, ends):
                if s == 0 or e == T or (e - s) > max_pchip_gap:
                    continue
                # Use a local window of valid points around [s, e) for PCHIP.
                lo = max(0, s - 8)
                hi = min(T, e + 8)
                win_t = np.flatnonzero(valid_now[lo:hi, gi]) + lo
                if len(win_t) < 4:
                    continue
                interp = PchipInterpolator(win_t, xyz_out[win_t, gi, :], axis=0)
                fill_t = np.arange(s, e)
                xyz_out[fill_t, gi, :] = interp(fill_t)
                w_out[fill_t, gi] = 0.0
                stats["pchip_filled_frames"] += int(e - s)

    final_valid = (w_out >= 0) & np.all(np.isfinite(xyz_out), axis=-1)
    stats["unfilled_frames"] = int(np.sum(~final_valid))
    return xyz_out, w_out, stats


# ---------------------------------------------------------------------------
# Quality Control Diagnostics
# ---------------------------------------------------------------------------


def compute_qc_report(
    model: StaticModel,
    cloud: FrameCloud,
    xyz_obs: np.ndarray,
    xyz_filled: np.ndarray,
    w_obs: np.ndarray,
    w_filled: np.ndarray,
    fill_stats: dict,
    anchor_frame: int,
    elapsed_s: float,
    rate: float,
) -> dict:
    T, M_out, _ = xyz_filled.shape
    obs_valid = (w_obs >= 0) & np.all(np.isfinite(xyz_obs), axis=-1)
    fill_valid = (w_filled >= 0) & np.all(np.isfinite(xyz_filled), axis=-1)

    cluster_qc: dict[str, dict] = {}
    poses_sample: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {c: {} for c in model.clusters}
    step = max(1, T // 2000)
    sample_frames = range(0, T, step)

    for cname, tmpl in model.clusters.items():
        g_idxs = tmpl.marker_global_idx
        P = tmpl.points
        rmsds = []
        for f in sample_frames:
            ok_k = [k for k, gi in enumerate(g_idxs) if fill_valid[f, gi]]
            if len(ok_k) >= 3:
                Q = xyz_filled[f, [g_idxs[k] for k in ok_k], :]
                R, tr, rmsd, _ = kabsch(P[ok_k], Q)
                rmsds.append(rmsd)
                poses_sample[cname][f] = (R, tr)
        rmsds_arr = np.array(rmsds) if rmsds else np.array([np.nan])
        obs_cov = float(np.mean(obs_valid[:, g_idxs])) * 100.0
        fill_cov = float(np.mean(fill_valid[:, g_idxs])) * 100.0
        cluster_qc[cname] = {
            "observed_pct": round(obs_cov, 2),
            "final_pct": round(fill_cov, 2),
            "rmsd_med_mm": round(float(np.nanmedian(rmsds_arr)), 2),
            "rmsd_p95_mm": round(float(np.nanpercentile(rmsds_arr, 95)), 2),
            "rmsd_max_mm": round(float(np.nanmax(rmsds_arr)), 2),
        }

    joint_qc: dict[str, dict] = {}
    for jname, (c1, c2, j_static) in model.joints.items():
        errs = []
        for f in sample_frames:
            if f in poses_sample[c1] and f in poses_sample[c2]:
                R1, t1 = poses_sample[c1][f]
                R2, t2 = poses_sample[c2][f]
                errs.append(float(np.linalg.norm((R1 @ j_static + t1) - (R2 @ j_static + t2))))
        ea = np.array(errs) if errs else np.array([np.nan])
        joint_qc[jname] = {
            "med_mm": round(float(np.nanmedian(ea)), 1),
            "p95_mm": round(float(np.nanpercentile(ea, 95)), 1),
            "max_mm": round(float(np.nanmax(ea)), 1),
        }

    vel = np.linalg.norm(np.diff(xyz_filled, axis=0), axis=-1)
    max_step_mm = float(np.nanmax(vel)) if np.any(np.isfinite(vel)) else 0.0

    return {
        "n_frames": T,
        "rate_hz": rate,
        "n_input_trajectories": cloud.n_input_trajs,
        "n_tracklets": cloud.n_tracklets,
        "n_discontinuity_splits": cloud.n_splits,
        "n_output_markers": M_out,
        "anchor_frame": anchor_frame,
        "elapsed_s": round(elapsed_s, 2),
        "overall_observed_pct": round(float(np.mean(obs_valid)) * 100.0, 2),
        "overall_final_pct": round(float(np.mean(fill_valid)) * 100.0, 2),
        "max_step_mm_per_frame": round(max_step_mm, 2),
        "gap_fill": fill_stats,
        "clusters": cluster_qc,
        "joints": joint_qc,
    }


def autolabel_c3d(
    static_path: Path | str,
    input_path: Path | str,
    output_path: Path | str,
    max_pchip_gap: int = 15,
    qc_json_path: Path | str | None = None,
) -> dict:
    """End-to-end auto-label + rigid-body gap-fill pipeline."""
    t0 = time.perf_counter()
    static_c3d = read_c3d(static_path)
    raw_c3d = read_c3d(input_path)

    model = build_static_model(static_c3d)
    cloud = extract_tracklets(raw_c3d)
    xyz_obs, w_obs, anchor_f = track_trial(model, cloud, raw_c3d.rate)

    dyn_templates = refine_dynamic_templates(model, xyz_obs)
    xyz_filled, w_filled, fill_stats = rigid_gap_fill(
        model, xyz_obs, w_obs, dyn_templates, max_pchip_gap=max_pchip_gap
    )

    write_c3d(output_path, raw_c3d, model.marker_order, xyz_filled, w_filled)
    elapsed = time.perf_counter() - t0

    qc = compute_qc_report(
        model, cloud, xyz_obs, xyz_filled, w_obs, w_filled, fill_stats, anchor_f, elapsed, raw_c3d.rate
    )
    if qc_json_path is not None:
        Path(qc_json_path).write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return qc


def print_qc_summary(qc: dict) -> None:
    print(
        f"Auto-labeled {qc['n_frames']} frames @ {qc['rate_hz']:.0f} Hz in {qc['elapsed_s']:.2f}s "
        f"(anchor frame {qc['anchor_frame']})"
    )
    print(
        f"  Input: {qc['n_input_trajectories']} trajectories -> {qc['n_tracklets']} tracklets "
        f"({qc['n_discontinuity_splits']} discontinuity splits)"
    )
    print(
        f"  Coverage: {qc['overall_observed_pct']:.2f}% observed -> {qc['overall_final_pct']:.2f}% final "
        f"(rigid-filled: {qc['gap_fill']['rigid_filled_frames']}, "
        f"pchip: {qc['gap_fill']['pchip_filled_frames']}, "
        f"unfilled: {qc['gap_fill']['unfilled_frames']}, "
        f"max step: {qc['max_step_mm_per_frame']:.1f} mm/frame)"
    )
    print("  Clusters (static-template RMSD mm):")
    for cname, s in qc["clusters"].items():
        print(
            f"    {cname:8s}: obs={s['observed_pct']:6.2f}% -> final={s['final_pct']:6.2f}% | "
            f"rmsd med={s['rmsd_med_mm']:4.2f}, p95={s['rmsd_p95_mm']:4.2f}, max={s['rmsd_max_mm']:5.2f}"
        )
    print("  Joint coincidence (mm):")
    for jname, s in qc["joints"].items():
        print(f"    {jname:8s}: med={s['med_mm']:4.1f}, p95={s['p95_mm']:4.1f}, max={s['max_mm']:5.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Rigid-cluster C3D auto-labeler and gap-filler for QTM trials.")
    ap.add_argument("--static", required=True, type=Path, help="Subject static calibration .c3d")
    ap.add_argument("--input", required=True, type=Path, help="Messy/raw dynamic .c3d (with unidentified trajectories)")
    ap.add_argument("--output", required=True, type=Path, help="Clean labeled output .c3d")
    ap.add_argument("--max-pchip-gap", type=int, default=15, help="Max total-cluster blackout frames to PCHIP fill")
    ap.add_argument("--qc-json", type=Path, default=None, help="Optional path to save JSON QC report")
    args = ap.parse_args()

    qc = autolabel_c3d(
        static_path=args.static,
        input_path=args.input,
        output_path=args.output,
        max_pchip_gap=args.max_pchip_gap,
        qc_json_path=args.qc_json,
    )
    print_qc_summary(qc)


if __name__ == "__main__":
    main()
