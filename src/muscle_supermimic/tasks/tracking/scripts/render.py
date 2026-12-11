"""Render studio-quality videos of the musculoskeletal human and Digital Shoes.

* a rollout recorded by ``ms-eval --record`` (MS-Human-700, with or without locked hands, or MyoFullBody, told
  apart by the size of its qpos): the simulated human with anatomical ivory bones and activation-colored muscles
  (``--no-activation`` keeps anatomical crimson), optionally with the reference motion overlaid as a translucent
  ghost (``--ghost``) and sculpted 3D Digital Shoes attached (``--shoe-mount``);
* an MS-Human-700 motion clip (canonical .npz): kinematic replay of the reference alone, as the motion
  library resamples it to 50 Hz, with a foot-ground clearance report (penetration / floating).
  Select the legs model with ``--locomotion``.

Light biomechanical studio look, 50 fps: 8x MSAA, 3-point studio lighting, subtle architectural floor grid with
soft shadows and faint reflection, ivory anatomical bones (collision skin tubes hidden by default), and smooth
dynamically-deforming 3D midsole/outsole meshes + translucent shoe uppers that rotate rigidly with the foot.

  uv run ms-render traj.npz out_dir/ [--clips walk] [--seconds 10] [--ghost] [--camera side]
  uv run ms-render data/mshuman700_kit/314/walking_medium08_poses.npz out_dir/ [--lock-hands]
  uv run ms-render data/f01_dev3_force_fit/calibrated/Dev3_1.npz out_dir/ --locomotion \
      --shoe-mount data/f01_dev3_force_fit/calibrated/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from muscle_supermimic.assets.robots import mshuman700, myofullbody
from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec as mshuman700_spec
from muscle_supermimic.assets.robots.myofullbody.myofullbody_cfg import get_spec as myofullbody_spec
from muscle_supermimic.tasks.tracking.scripts.retarget_myofullbody import geom_half_height
from muscle_supermimic.utils.rotations import mat_to_quat

# Light biomechanical studio palette
GHOST_RGBA = (0.28, 0.54, 0.88, 0.24)
BONE_RGBA = (0.85, 0.79, 0.69, 1.0)
MUSCLE_DEFAULT_RGBA = (0.66, 0.19, 0.18, 0.94)
SHOE_UPPER_RGBA = (0.16, 0.34, 0.52, 0.22)
OUTSOLE_RGB = np.array([34, 40, 50], dtype=np.uint8)
GRF_ARROW_RGBA = np.array([0.04, 0.56, 0.68, 0.94], dtype=np.float32)

SKY_TOP = [0.875, 0.905, 0.942]
SKY_HORIZON = [0.958, 0.966, 0.976]
FLOOR_LIGHT = [0.945, 0.952, 0.962]
FLOOR_GRID = [0.892, 0.905, 0.922]

FPS = 50
COMPRESSION_MAX_MM = 24.0

# Multi-stop muscle activation ramp: pale tendon-grey -> coral -> arterial crimson -> deep ruby
_ACT_STOPS = np.array([0.0, 0.35, 0.72, 1.0])
_ACT_COLORS = np.array([
    [0.78, 0.75, 0.73],
    [0.84, 0.34, 0.26],
    [0.72, 0.06, 0.08],
    [0.50, 0.02, 0.05],
])

# Perceptual compression ramp: steel-slate (0 mm, crisp on light studio) -> cyan -> emerald -> gold -> vermilion
_COMP_STOPS = np.array([0.0, 0.09, 0.28, 0.58, 1.0])
_COMP_PALETTE = np.array([
    [118, 136, 158],
    [24, 168, 224],
    [22, 196, 148],
    [248, 178, 36],
    [234, 54, 36],
], dtype=np.float64)

CAMERA_PRESETS = {
    "three-quarter": {"distance": 3.35, "elevation": -11.0, "az_offset": 28.0, "lookat_z": 0.92},
    "side": {"distance": 3.15, "elevation": -8.0, "az_offset": 90.0, "lookat_z": 0.92},
    "front": {"distance": 3.30, "elevation": -10.0, "az_offset": 0.0, "lookat_z": 0.92},
    "feet": {"distance": 1.35, "elevation": -12.0, "az_offset": 55.0, "lookat_z": 0.22},
}

# entity variants a rollout can come from: (spec, compiled entity model)
VARIANTS = {
    "MS-Human-700": (lambda: mshuman700_spec(), lambda: mshuman700.compiled_model()),
    "MS-Human-700 locked hands": (lambda: mshuman700_spec(lock_hands=True), lambda: mshuman700.compiled_model(lock_hands=True)),
    "MS-Human-700 Locomotion": (lambda: mshuman700_spec(locomotion=True), lambda: mshuman700.compiled_model(locomotion=True)),
    "MS-Human-700 Locomotion Digital Shoes": (
        lambda: mshuman700_spec(locomotion=True, digital_shoes=True),
        lambda: mshuman700.compiled_model(locomotion=True, digital_shoes=True),
    ),
    "MyoFullBody": (lambda: myofullbody_spec(), lambda: myofullbody.compiled_model()),
}
FOOT_BODIES = ("calcn_r", "toes_r", "calcn_l", "toes_l")


def foot_geoms(m: mujoco.MjModel, entity: mujoco.MjModel) -> list[int]:
    """The scene's robot copies of the entity's foot collision geoms."""
    names = [entity.geom(g).name for g in range(entity.ngeom)
             if entity.geom_contype[g] and entity.body(entity.geom_bodyid[g]).name in FOOT_BODIES]  # fmt: skip
    return [m.geom(f"robot/{n}").id for n in names]


def studio_option(*, show_skin: bool = False, show_tendons: bool = True) -> mujoco.MjvOption:
    """Clean biomechanical visualization flags: hide collision skin tubes (group 1) and wrap surfaces (group 3)."""
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 1 if show_skin else 0
    opt.geomgroup[3] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 1 if show_tendons else 0
    return opt


def compression_rgb(compression_m: np.ndarray, max_mm: float = COMPRESSION_MAX_MM) -> np.ndarray:
    """Map column compression [m] to uint8 RGB (N, 3) on the light-PEBA-to-vermilion studio scale."""
    value = np.clip(np.asarray(compression_m, dtype=np.float64) / (max_mm / 1000.0), 0.0, 1.0)
    return np.stack([np.interp(value, _COMP_STOPS, ch) for ch in _COMP_PALETTE.T], axis=-1).astype(np.uint8)


def activation_rgb(act: np.ndarray) -> np.ndarray:
    """(n,) muscle activations in [0, 1] -> (n, 3) anatomical RGB colors."""
    w = np.clip(np.asarray(act, dtype=np.float64), 0.0, 1.0)
    return np.stack([np.interp(w, _ACT_STOPS, ch) for ch in _ACT_COLORS.T], axis=-1)


def resolve_shoe_mount(path: str | Path, shoe_name: str | None = None) -> dict:
    """Load a shoe_mount dict from either a calibration summary.json or canonical_mounts.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if "shoe_mount" in data:
        return data["shoe_mount"]
    if "shoes" in data:
        shoes = data["shoes"]
        key = shoe_name or next(iter(shoes))
        if key not in shoes:
            raise KeyError(f"Shoe {key!r} not found in {path} (available: {sorted(shoes)})")
        return shoes[key]
    return data


def _build_sole_topology(bed) -> dict:
    """Build a watertight, smooth-perimeter 3D midsole+outsole triangle mesh from a Digital Shoe ColumnBed."""
    xy = bed.anchor_bottom_m[:, :2].copy()
    sp = float(bed.spacing_m)
    ix = np.rint((xy[:, 0] - xy[:, 0].min()) / sp).astype(np.int32)
    iy = np.rint((xy[:, 1] - xy[:, 1].min()) / sp).astype(np.int32)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    grid = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(ix, iy, strict=True))}

    # Triangulate the 2D footprint with full quads + 3-corner diagonal bevels to eliminate 90-deg stair-steps
    tris_2d = []
    for x in range(nx - 1):
        for y in range(ny - 1):
            corners = [grid.get((x, y)), grid.get((x + 1, y)), grid.get((x + 1, y + 1)), grid.get((x, y + 1))]
            present = [c for c in corners if c is not None]
            if len(present) == 4:
                c00, c10, c11, c01 = present
                tris_2d.append((c00, c10, c11))
                tris_2d.append((c00, c11, c01))
            elif len(present) == 3:
                tris_2d.append(tuple(present))
    tris_2d = np.asarray(tris_2d, dtype=np.int32)

    # Directed perimeter edges (half-edges whose reverse is absent)
    edge_set = set()
    for a, b, c in tris_2d:
        edge_set.add((int(a), int(b)))
        edge_set.add((int(b), int(c)))
        edge_set.add((int(c), int(a)))
    boundary = [(a, b) for (a, b) in edge_set if (b, a) not in edge_set]

    # Gently smooth perimeter XY coordinates (2 passes) for a clean, sculpted running-shoe contour
    if boundary:
        prev_nb: dict[int, list[int]] = {}
        next_nb: dict[int, list[int]] = {}
        for a, b in boundary:
            next_nb.setdefault(a, []).append(b)
            prev_nb.setdefault(b, []).append(a)
        for _ in range(2):
            xy_next = xy.copy()
            for v, nxt in next_nb.items():
                prv = prev_nb.get(v)
                if len(nxt) == 1 and prv and len(prv) == 1:
                    xy_next[v] = 0.62 * xy[v] + 0.19 * (xy[prv[0]] + xy[nxt[0]])
            xy = xy_next

    n = len(xy)
    # 5 vertex rings (all in calcn body local frame):
    #   0: top insole, 1: bottom outsole, 2: sidewall top, 3: sidewall outsole-lip, 4: sidewall bottom
    # Separate rings give crisp architectural creases between insole, sidewall, and outsole with smooth shading within each.
    top_faces = tris_2d
    bot_faces = tris_2d[:, ::-1] + n
    foam_side, out_side = [], []
    for a, b in boundary:
        foam_side.append((3 * n + a, 3 * n + b, 2 * n + b))
        foam_side.append((3 * n + a, 2 * n + b, 2 * n + a))
        out_side.append((4 * n + a, 4 * n + b, 3 * n + b))
        out_side.append((4 * n + a, 3 * n + b, 3 * n + a))
    foam_side = np.asarray(foam_side, dtype=np.int32)
    out_side = np.asarray(out_side, dtype=np.int32)
    faces = np.vstack((top_faces, bot_faces, foam_side, out_side))

    # UV layout: rows [1..ny] hold the live (nx x ny) compression heatmap (with 1-px border dilation);
    # rows [ny+2..tex_h-1] hold solid dark charcoal rubber for the outsole bottom & sidewall lip.
    tex_w, tex_h = nx + 2, ny + 6
    u_col = (ix.astype(np.float32) + 1.5) / tex_w
    v_col = (iy.astype(np.float32) + 1.5) / tex_h
    uv_foam = np.column_stack((u_col, v_col))
    uv_rubber = np.array([[0.5, (ny + 3.5) / tex_h]], dtype=np.float32)
    texcoords = np.vstack((uv_foam, uv_rubber))
    rubber_tc = n

    tc_top = tris_2d
    tc_bot = np.full_like(bot_faces, rubber_tc)
    tc_foam_side = np.array(
        [[a, b, b] for a, b in boundary] + [[a, b, a] for a, b in boundary],
        dtype=np.int32,
    )
    # Interleave foam_side texcoords to match foam_side triangle order
    tc_foam_side = np.empty_like(foam_side)
    for k, (a, b) in enumerate(boundary):
        tc_foam_side[2 * k] = (a, b, b)
        tc_foam_side[2 * k + 1] = (a, b, a)
    tc_out_side = np.full_like(out_side, rubber_tc)
    face_texcoords = np.vstack((tc_top, tc_bot, tc_foam_side, tc_out_side))

    # Build 1-pixel dilation map for unoccupied texels bordering occupied cells so GPU bilinear filtering never bleeds
    occ = np.zeros((ny + 2, nx + 2), dtype=bool)
    occ[iy + 1, ix + 1] = True
    pad_dst_y, pad_dst_x, pad_src = [], [], []
    for yy in range(ny + 2):
        for xx in range(nx + 2):
            if occ[yy, xx]:
                continue
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                sy, sx = yy + dy, xx + dx
                if 0 <= sy < ny + 2 and 0 <= sx < nx + 2 and occ[sy, sx]:
                    pad_dst_y.append(yy)
                    pad_dst_x.append(xx)
                    pad_src.append(grid[(sx - 1, sy - 1)])
                    break

    return {
        "n": n,
        "xy_smooth": xy,
        "ix": ix,
        "iy": iy,
        "nx": nx,
        "ny": ny,
        "tex_w": tex_w,
        "tex_h": tex_h,
        "faces": faces,
        "texcoords": texcoords,
        "face_texcoords": face_texcoords,
        "pad_dst_y": np.asarray(pad_dst_y, dtype=np.int32),
        "pad_dst_x": np.asarray(pad_dst_x, dtype=np.int32),
        "pad_src": np.asarray(pad_src, dtype=np.int32),
    }


def _pack_sole_verts(top_local: np.ndarray, bot_local: np.ndarray, outsole_frac: float = 0.14) -> np.ndarray:
    lip_local = bot_local + outsole_frac * (top_local - bot_local)
    return np.vstack((top_local, bot_local, top_local, lip_local, bot_local))


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(lens, 1e-8)).astype(np.float32)


def _fill_sole_texture(topo: dict, compression_m: np.ndarray, max_mm: float = COMPRESSION_MAX_MM) -> np.ndarray:
    tex = np.empty((topo["tex_h"], topo["tex_w"], 3), dtype=np.uint8)
    tex[:] = _COMP_PALETTE[0].astype(np.uint8)
    colors = compression_rgb(compression_m, max_mm=max_mm)
    tex[topo["iy"] + 1, topo["ix"] + 1] = colors
    if len(topo["pad_src"]):
        tex[topo["pad_dst_y"], topo["pad_dst_x"]] = colors[topo["pad_src"]]
    tex[topo["ny"] + 2 :] = OUTSOLE_RGB
    return tex


def attach_shoe_meshes(
    spec: mujoco.MjSpec,
    shoe_mount: dict,
    *,
    model: mujoco.MjModel | None = None,
    shoe_style: str = "columns",
    show_upper: bool = True,
    upper_rgba: tuple[float, float, float, float] = SHOE_UPPER_RGBA,
) -> dict[str, dict]:
    """Attach Digital Shoe geometry (column-bed metadata or smooth sole mesh, plus optional translucent uppers)."""
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mount_shoe_points

    if show_upper:
        spec.add_material(
            name="shoe_upper",
            rgba=list(upper_rgba),
            specular=0.26,
            shininess=0.40,
            reflectance=0.0,
            emission=0.0,
        )

    meta: dict[str, dict] = {}
    for side, word in (("r", "right"), ("l", "left")):
        artifact = shoe_mount.get(f"{word}_artifact")
        if not artifact:
            continue
        shoe = load_foot_shoe(artifact, side)
        offset = tuple(shoe_mount.get(f"{word}_offset_m", (0.0, 0.0, 0.0)))
        angles = tuple(shoe_mount.get(f"{word}_{axis}_deg", 0.0) for axis in ("pitch", "roll", "yaw"))
        body = spec.body(f"calcn_{side}")

        bed = shoe.column_bed
        bot_shoe_raw = bed.anchor_bottom_m
        top_shoe_raw = np.column_stack((bed.anchor_bottom_m[:, :2], bed.anchor_bottom_m[:, 2] + bed.rest_length_m))
        bot_rest = mount_shoe_points(bot_shoe_raw, shoe, side, offset, *angles, model=model)
        top_rest = mount_shoe_points(top_shoe_raw, shoe, side, offset, *angles, model=model)

        side_meta: dict = {
            "style": shoe_style,
            "bot_rest": bot_rest,
            "top_rest": top_rest,
            "body_name": f"robot/calcn_{side}",
        }

        if shoe_style == "mesh":
            topo = _build_sole_topology(bed)
            bot_shoe = np.column_stack((topo["xy_smooth"], bed.anchor_bottom_m[:, 2]))
            top_shoe = np.column_stack((topo["xy_smooth"], bed.anchor_bottom_m[:, 2] + bed.rest_length_m))
            bot_rest_m = mount_shoe_points(bot_shoe, shoe, side, offset, *angles, model=model)
            top_rest_m = mount_shoe_points(top_shoe, shoe, side, offset, *angles, model=model)
            rest_verts = _pack_sole_verts(top_rest_m, bot_rest_m)

            tex_name = f"shoe_sole_tex_{side}"
            mat_name = f"shoe_sole_mat_{side}"
            mesh_name = f"shoe_sole_{side}"

            init_tex = _fill_sole_texture(topo, np.zeros(topo["n"], dtype=np.float64))
            tex = spec.add_texture(
                name=tex_name,
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                width=topo["tex_w"],
                height=topo["tex_h"],
            )
            tex.data = init_tex.tobytes()

            mat = spec.add_material(
                name=mat_name,
                rgba=[1.0, 1.0, 1.0, 1.0],
                specular=0.18,
                shininess=0.24,
                reflectance=0.0,
                emission=0.0,
            )
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name

            sole_mesh = spec.add_mesh(name=mesh_name)
            sole_mesh.uservert = np.ascontiguousarray(rest_verts, dtype=np.float32).ravel()
            sole_mesh.userface = np.ascontiguousarray(topo["faces"], dtype=np.int32).ravel()
            sole_mesh.usertexcoord = np.ascontiguousarray(topo["texcoords"], dtype=np.float32).ravel()
            sole_mesh.userfacetexcoord = np.ascontiguousarray(topo["face_texcoords"], dtype=np.int32).ravel()
            sole_mesh.smoothnormal = True

            body.add_geom(
                name=mesh_name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                material=mat_name,
                rgba=[1.0, 1.0, 1.0, 1.0],
                group=0,
                contype=0,
                conaffinity=0,
            )
            side_meta.update({
                "topo": topo,
                "bot_rest": bot_rest_m,
                "top_rest": top_rest_m,
                "mesh_name": f"robot/{mesh_name}",
                "tex_name": f"robot/{tex_name}",
            })
        meta[side] = side_meta

        # Translucent shoe upper (fullfoot_last)
        meshes = shoe.visual_meshes or {}
        if show_upper and "fullfoot_last" in meshes:
            vm = meshes["fullfoot_last"]
            verts = mount_shoe_points(vm.vertices_m, shoe, side, offset, *angles, model=model)
            up_name = f"shoe_upper_{side}"
            mesh = spec.add_mesh(name=up_name)
            mesh.uservert = np.ascontiguousarray(verts, dtype=np.float32).ravel()
            mesh.userface = np.ascontiguousarray(vm.triangles, dtype=np.int32).ravel()
            mesh.smoothnormal = True
            body.add_geom(
                name=up_name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=up_name,
                material="shoe_upper",
                rgba=list(upper_rgba),
                group=0,
                contype=0,
                conaffinity=0,
            )
    return meta


def bind_shoe_handles(m: mujoco.MjModel, shoe_meta: dict[str, dict]) -> dict[str, dict]:
    """Resolve compiled MuJoCo IDs and transforms for fast per-frame shoe rendering."""
    handles: dict[str, dict] = {}
    for side, info in shoe_meta.items():
        bid = m.body(info["body_name"]).id
        h = {**info, "bid": bid}
        if info["style"] == "mesh":
            mid = m.mesh(info["mesh_name"]).id
            tid = m.texture(info["tex_name"]).id
            rmat = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, m.mesh_quat[mid])
            h.update({
                "mid": mid,
                "tid": tid,
                "mesh_pos": m.mesh_pos[mid].copy(),
                "mesh_rot": rmat.reshape(3, 3),
                "v_adr": int(m.mesh_vertadr[mid]),
                "v_num": int(m.mesh_vertnum[mid]),
                "n_adr": int(m.mesh_normaladr[mid]),
                "n_num": int(m.mesh_normalnum[mid]),
                "t_adr": int(m.tex_adr[tid]),
                "t_len": int(info["topo"]["tex_w"] * info["topo"]["tex_h"] * 3),
            })
        handles[side] = h
    return handles


def foot_column_endpoints(
    handle: dict,
    foot_pos: np.ndarray,
    foot_rot: np.ndarray,
    top_disp: np.ndarray | None = None,
    bot_disp: np.ndarray | None = None,
    compression: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute rigidly-rotated foot-frame and world-frame column endpoints + compression [m]."""
    world_down_in_foot = foot_rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if top_disp is None or bot_disp is None or compression is None:
        bot_world_z = (handle["bot_rest"] @ foot_rot.T + foot_pos)[:, 2]
        pen = np.maximum(0.0, -bot_world_z)
        top_local = handle["top_rest"]
        bot_local = handle["bot_rest"] - pen[:, None] * world_down_in_foot[None, :]
        compression = pen
    else:
        top_local = handle["top_rest"] + top_disp[:, None] * world_down_in_foot[None, :]
        bot_local = handle["bot_rest"] + bot_disp[:, None] * world_down_in_foot[None, :]
    bottom_world = bot_local @ foot_rot.T + foot_pos
    top_world = top_local @ foot_rot.T + foot_pos
    return bottom_world, top_world, compression, bot_local, top_local


def add_shoe_columns(
    scene: mujoco.MjvScene,
    bottom_world: np.ndarray,
    top_world: np.ndarray,
    compression: np.ndarray,
    *,
    radius_m: float = 0.0011,
    max_mm: float = COMPRESSION_MAX_MM,
) -> None:
    """Append thin, high-contrast cylindrical filament lines for every shoe column so deformation is visible."""
    colors = compression_rgb(compression, max_mm=max_mm).astype(np.float32) / 255.0
    load_frac = np.clip(compression / (max_mm / 1000.0), 0.0, 1.0)
    radii = radius_m * (1.0 + 0.35 * load_frac)
    max_g = scene.maxgeom
    cap_type = mujoco.mjtGeom.mjGEOM_CAPSULE
    zeros = np.zeros(3, dtype=np.float64)
    eye = np.eye(3, dtype=np.float64).ravel()
    rgba = np.ones(4, dtype=np.float32)

    for i in range(len(bottom_world)):
        if scene.ngeom >= max_g:
            break
        geom = scene.geoms[scene.ngeom]
        rgba[:3] = colors[i]
        mujoco.mjv_initGeom(geom, cap_type, zeros, zeros, eye, rgba)
        mujoco.mjv_connector(geom, cap_type, float(radii[i]), bottom_world[i], top_world[i])
        geom.specular = 0.20
        geom.shininess = 0.28
        scene.ngeom += 1


def update_shoe_mesh(
    m: mujoco.MjModel,
    renderers: list[mujoco.Renderer],
    handle: dict,
    foot_pos: np.ndarray,
    foot_rot: np.ndarray,
    top_disp: np.ndarray | None = None,
    bot_disp: np.ndarray | None = None,
    compression: np.ndarray | None = None,
    *,
    max_mm: float = COMPRESSION_MAX_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update a shoe's deformed endpoints (and GPU mesh/texture if ``style == 'mesh'``)."""
    bottom_world, top_world, comp, bot_local, top_local = foot_column_endpoints(
        handle, foot_pos, foot_rot, top_disp, bot_disp, compression
    )
    if handle["style"] == "mesh":
        verts_body = _pack_sole_verts(top_local, bot_local)
        verts_mesh = ((verts_body - handle["mesh_pos"]) @ handle["mesh_rot"]).astype(np.float32)
        normals_mesh = _compute_smooth_normals(verts_mesh, handle["topo"]["faces"])

        v0, vn = handle["v_adr"], handle["v_num"]
        n0, nn = handle["n_adr"], handle["n_num"]
        m.mesh_vert[v0 : v0 + vn] = verts_mesh
        if nn == vn:
            m.mesh_normal[n0 : n0 + nn] = normals_mesh

        tex = _fill_sole_texture(handle["topo"], comp, max_mm=max_mm)
        t0, tl = handle["t_adr"], handle["t_len"]
        m.tex_data[t0 : t0 + tl] = tex.ravel()

        for r in renderers:
            r._gl_context.make_current()
            mujoco.mjr_uploadMesh(m, r._mjr_context, handle["mid"])
            mujoco.mjr_uploadTexture(m, r._mjr_context, handle["tid"])

    return bottom_world, top_world, comp


def add_grf_arrow(scene: mujoco.MjvScene, bottom_world: np.ndarray, compression: np.ndarray, force_n: float) -> None:
    """Append a sleek 3D vertical GRF vector arrow rising from the shoe's compression-weighted center of pressure."""
    if force_n <= 25.0 or scene.ngeom >= scene.maxgeom:
        return
    weights = np.maximum(compression, 0.0)
    w_sum = float(weights.sum())
    cop = (bottom_world * weights[:, None]).sum(axis=0) / w_sum if w_sum > 1e-9 else bottom_world.mean(axis=0)
    start = np.array([cop[0], cop[1], max(0.0, float(cop[2]))], dtype=np.float64)
    length = float(np.clip(force_n / 4200.0, 0.035, 0.30))
    end = start + np.array([0.0, 0.0, length], dtype=np.float64)
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), GRF_ARROW_RGBA)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.0055, start, end)
    geom.specular = 0.25
    geom.shininess = 0.35
    scene.ngeom += 1


def _style_skeleton_spec(spec: mujoco.MjSpec, *, is_ghost: bool) -> None:
    """Apply clean anatomical ivory bone and crimson muscle materials to a robot spec."""
    if not is_ghost:
        spec.add_material(
            name="bone",
            rgba=list(BONE_RGBA),
            specular=0.22,
            shininess=0.28,
            reflectance=0.0,
            emission=0.0,
        )
    for geom in spec.geoms:
        geom.contype = geom.conaffinity = 0
        if is_ghost:
            geom.rgba = GHOST_RGBA
        elif geom.group == 0 and geom.type == mujoco.mjtGeom.mjGEOM_MESH and not geom.name.startswith("shoe_"):
            geom.material = "bone"
            geom.rgba = BONE_RGBA
    for tendon in spec.tendons:
        tendon.rgba = [0, 0, 0, 0] if is_ghost else list(MUSCLE_DEFAULT_RGBA)


def build_scene(
    spec_fn,
    ghost: bool = False,
    *,
    shoe_mount: dict | None = None,
    shoe_style: str = "columns",
    show_upper: bool = True,
    upper_rgba: tuple[float, float, float, float] = SHOE_UPPER_RGBA,
    shadowsize: int = 8192,
    offsamples: int = 8,
    offwidth: int = 1920,
    offheight: int = 1080,
    return_shoe_handles: bool = False,
):
    """Build a Light Studio MuJoCo scene with 8x MSAA, 3-point lighting, subtle floor grid, and ivory bones."""
    scene = mujoco.MjSpec()
    v = scene.visual
    v.global_.offwidth, v.global_.offheight = offwidth, offheight
    v.quality.offsamples = offsamples
    v.quality.shadowsize = shadowsize
    v.quality.numslices = 32
    v.quality.numstacks = 24
    v.headlight.ambient = [0.20, 0.21, 0.23]
    v.headlight.diffuse = [0.20, 0.20, 0.20]
    v.headlight.specular = [0.05, 0.05, 0.05]
    v.rgba.fog = v.rgba.haze = SKY_HORIZON + [1.0]
    v.map.fogstart, v.map.fogend = 5.0, 14.0

    scene.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=SKY_TOP,
        rgb2=SKY_HORIZON,
        width=512,
        height=3072,
    )
    scene.add_texture(
        name="floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=FLOOR_LIGHT,
        rgb2=FLOOR_GRID,
        width=512,
        height=512,
    )
    floor_mat = scene.add_material(
        name="floor",
        rgba=[1.0, 1.0, 1.0, 1.0],
        emission=0.0,
        reflectance=0.04,
        specular=0.10,
        shininess=0.18,
        texrepeat=[2.0, 2.0],
        texuniform=True,
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor")

    # 3-point studio lighting tracking the body COM so shadows and highlights stay consistent along the runway
    scene.worldbody.add_light(
        pos=[1.8, -2.2, 4.8],
        dir=[-0.32, 0.38, -0.87],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
        diffuse=[0.68, 0.66, 0.63],
        specular=[0.24, 0.24, 0.22],
        castshadow=True,
    )
    scene.worldbody.add_light(
        pos=[-2.5, 2.0, 2.6],
        dir=[0.60, -0.50, -0.55],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
        diffuse=[0.26, 0.31, 0.38],
        specular=[0.06, 0.08, 0.10],
        castshadow=False,
    )
    scene.worldbody.add_light(
        pos=[-1.5, -2.5, 2.8],
        dir=[0.40, 0.70, -0.60],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
        diffuse=[0.24, 0.26, 0.30],
        specular=[0.22, 0.24, 0.26],
        castshadow=False,
    )

    shoe_meta: dict[str, dict] = {}
    for prefix, is_ghost in (("robot/", False), ("ref/", True))[: 2 if ghost else 1]:
        spec = spec_fn()
        if not is_ghost and shoe_mount is not None:
            shoe_meta = attach_shoe_meshes(
                spec, shoe_mount, shoe_style=shoe_style, show_upper=show_upper, upper_rgba=upper_rgba
            )
        _style_skeleton_spec(spec, is_ghost=is_ghost)
        scene.attach(spec, prefix=prefix, frame=scene.worldbody.add_frame())
    m = scene.compile()
    if return_shoe_handles:
        return m, bind_shoe_handles(m, shoe_meta)
    return m


def muscle_tendons(m: mujoco.MjModel, entity: mujoco.MjModel) -> np.ndarray:
    """The tendons the robot's muscles pull on, in its actuator order (the robot is attached first)."""
    n = entity.nu
    assert (m.actuator_trntype[:n] == mujoco.mjtTrn.mjTRN_TENDON).all()
    return m.actuator_trnid[:n, 0]


def render(
    m: mujoco.MjModel,
    entity: mujoco.MjModel,
    qpos: np.ndarray,
    width: int,
    height: int,
    feet: list[int],
    act: np.ndarray | None = None,
    *,
    camera: str = "three-quarter",
    show_skin: bool = False,
    shoe_handles: dict[str, dict] | None = None,
) -> tuple[list, np.ndarray]:
    """Frames of a qpos sequence (T, m.nq) at 50 fps in the Light Studio scene.

    Also returns the lowest point of the robot's foot collision geoms ``feet`` per frame [m]. With ``act``
    (T, entity.nu), each muscle is colored by its activation. With ``shoe_handles``, deforms the smooth 3D
    midsole/outsole meshes and live compression textures on GPU.
    """
    data = mujoco.MjData(m)
    tendons = muscle_tendons(m, entity) if act is not None else None
    root = m.body(f"robot/{ModelInfo(entity).root_name}").id
    renderer = mujoco.Renderer(m, height, width, max_geom=8000 if shoe_handles else 4000)
    data.qpos[:] = qpos[0]
    mujoco.mj_kinematics(m, data)
    front = (data.xmat[root].reshape(3, 3) @ root_offset(entity))[:, 0]  # the canonical root frame's x: forward
    preset = CAMERA_PRESETS[camera]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = preset["distance"]
    cam.elevation = preset["elevation"]
    cam.azimuth = np.degrees(np.arctan2(front[1], front[0])) + 180.0 + preset["az_offset"]
    opt = studio_option(show_skin=show_skin)
    frames, foot_z, lookat = [], [], None
    try:
        for i, x in enumerate(qpos):
            data.qpos[:] = x
            if act is not None:
                m.tendon_rgba[tendons, :3] = activation_rgb(act[i])
            mujoco.mj_forward(m, data)
            col_draws = []
            if shoe_handles:
                for handle in shoe_handles.values():
                    bid = handle["bid"]
                    bw, tw, comp = update_shoe_mesh(m, [renderer], handle, data.xpos[bid], data.xmat[bid].reshape(3, 3))
                    if handle["style"] == "columns":
                        col_draws.append((bw, tw, comp))
            foot_z.append(min((data.geom_xpos[g, 2] - geom_half_height(m, data, g) for g in feet), default=0.0))
            target = data.xpos[root].copy()
            lookat = target if lookat is None else 0.92 * lookat + 0.08 * target
            cam.lookat[:] = (lookat[0], lookat[1], preset["lookat_z"])
            renderer.update_scene(data, cam, opt)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
            for bw, tw, comp in col_draws:
                add_shoe_columns(renderer.scene, bw, tw, comp)
            frames.append(renderer.render())
    finally:
        renderer.close()
    return frames, np.array(foot_z)


def replay_motion(
    path: str,
    out_dir: str,
    lock_hands: bool,
    seconds: float | None,
    width: int,
    height: int,
    locomotion: bool = False,
    camera: str = "three-quarter",
    show_skin: bool = False,
    shoe_mount: dict | None = None,
    shoe_style: str = "columns",
    show_upper: bool = True,
):
    import mediapy

    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib

    digital_shoes = bool(locomotion and shoe_mount is not None)
    entity = mshuman700.compiled_model(lock_hands=lock_hands, locomotion=locomotion, digital_shoes=digital_shoes)
    kin = SkeletonKinematics(("pelvis",), "cpu", entity)
    mot = MotionLib.from_path(path, kin, 0.02, "cpu")
    q_full, _ = kin.full_joint_state(mot.q, mot.qd)
    qpos = torch_cat(mot.root_p, mat_to_quat(mot.root_R @ kin.R_off.T), q_full)
    m, shoe_handles = build_scene(
        lambda: mshuman700_spec(lock_hands=lock_hands, locomotion=locomotion, digital_shoes=digital_shoes),
        shoe_mount=shoe_mount,
        shoe_style=shoe_style,
        show_upper=show_upper,
        offwidth=width,
        offheight=height,
        return_shoe_handles=True,
    )
    for c, name in enumerate(mot.names):
        s, n = int(mot.clip_start[c]), int(mot.clip_len[c])
        n = min(n, int(seconds * FPS)) if seconds else n
        frames, foot_z = render(
            m,
            entity,
            qpos[s : s + n],
            width,
            height,
            foot_geoms(m, entity),
            camera=camera,
            show_skin=show_skin,
            shoe_handles=shoe_handles,
        )
        out = os.path.join(out_dir, f"{name}_reference.mp4")  # clip names can hold subfolders
        os.makedirs(os.path.dirname(out), exist_ok=True)
        mediapy.write_video(out, frames, fps=FPS)
        lo, med, hi = np.percentile(foot_z, [1, 50, 99])
        print(f"{out}: {n} frames ({n / FPS:.1f} s); lowest foot point per frame [m]: 1% {lo:+.3f}, median {med:+.3f}, "
              f"99% {hi:+.3f}; below -1 cm in {np.mean(foot_z < -0.01) * 100:.0f}% of frames, above +3 cm in "
              f"{np.mean(foot_z > 0.03) * 100:.0f}%")  # fmt: skip


def torch_cat(*xs) -> np.ndarray:
    import torch

    return torch.cat(xs, -1).double().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="a trajectory from ms-eval --record, or a motion clip")
    ap.add_argument("out_dir")
    variant = ap.add_mutually_exclusive_group()
    variant.add_argument("--lock-hands", action="store_true", help="motion replay on the locked-hands model")
    variant.add_argument("--locomotion", action="store_true", help="motion replay on the MS-Human-700 legs model")
    ap.add_argument("--clips", nargs="*", default=None, help="clip names (default: all)")
    ap.add_argument("--seconds", type=float, default=None, help="render at most this long per clip")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--camera", choices=tuple(CAMERA_PRESETS), default="three-quarter")
    ap.add_argument("--ghost", action="store_true", help="overlay the reference motion as a translucent ghost")
    ap.add_argument("--no-activation", action="store_true", help="keep the muscles' own color, not their activation")
    ap.add_argument("--show-skin", action="store_true", help="show translucent collision skin capsules (hidden by default)")
    ap.add_argument("--shoe-mount", default=None, help="JSON with shoe_mount (summary.json or canonical_mounts.json)")
    ap.add_argument("--shoe-name", default=None, help="shoe key when --shoe-mount points to canonical_mounts.json")
    ap.add_argument("--shoe-style", choices=("columns", "mesh"), default="columns", help="thin column filaments or smooth mesh")
    ap.add_argument("--no-upper", action="store_true", help="hide the translucent shoe upper mesh")
    args = ap.parse_args()
    import mediapy

    os.makedirs(args.out_dir, exist_ok=True)
    shoe_mount = resolve_shoe_mount(args.shoe_mount, args.shoe_name) if args.shoe_mount else None
    d = np.load(args.input)
    if "ref_qpos" not in d.files:
        return replay_motion(
            args.input,
            args.out_dir,
            args.lock_hands,
            args.seconds,
            args.width,
            args.height,
            args.locomotion,
            camera=args.camera,
            show_skin=args.show_skin,
            shoe_mount=shoe_mount,
            shoe_style=args.shoe_style,
            show_upper=not args.no_upper,
        )
    qpos, f, alive, ref = d["qpos"], d["f"], d["alive"], d["ref_qpos"]
    fps = float(d["fps"]) if "fps" in d.files else 50.0  # control rate of the rollout
    every = max(1, round(fps / FPS))  # rendered every this many control steps
    nq = qpos.shape[-1]
    variant = next(k for k, (_, model) in VARIANTS.items() if model().nq == nq)
    spec_fn, entity = VARIANTS[variant][0], VARIANTS[variant][1]()
    m, shoe_handles = build_scene(
        spec_fn,
        ghost=args.ghost,
        shoe_mount=shoe_mount,
        shoe_style=args.shoe_style,
        show_upper=not args.no_upper,
        offwidth=args.width,
        offheight=args.height,
        return_shoe_handles=True,
    )
    assert m.nq == (2 if args.ghost else 1) * nq
    print(f"{variant} rollout")
    for c, name in enumerate(d["names"]):
        if args.clips and name not in args.clips:
            continue
        steps = np.nonzero(alive[:, c])[0]
        fell = len(steps) < (d["clip_len"][c] - 1) and not args.seconds
        if args.seconds:
            steps = steps[: int(args.seconds * fps)]
        steps = steps[::every]
        q = np.concatenate((qpos[steps, c], ref[f[steps, c]]), -1) if args.ghost else qpos[steps, c]
        act = d["act"][steps, c] if "act" in d.files and not args.no_activation else None
        frames, _ = render(
            m,
            entity,
            q,
            args.width,
            args.height,
            foot_geoms(m, entity),
            act,
            camera=args.camera,
            show_skin=args.show_skin,
            shoe_handles=shoe_handles,
        )
        out = os.path.join(args.out_dir, f"{name}.mp4")  # clip names can hold subfolders
        os.makedirs(os.path.dirname(out), exist_ok=True)
        mediapy.write_video(out, frames, fps=fps / every)
        print(f"{out}: {len(frames)} frames ({len(frames) * every / fps:.1f} s){' -- fell' if fell else ''}")


if __name__ == "__main__":
    main()
