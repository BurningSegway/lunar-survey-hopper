"""Fly-over figure for a landscape page: side view of a hop that passes over
its target (cubes coloured by what attitude control does, the belly camera's
line of sight at each numbered transition), and the belly camera's picture at
every transition.

usage (from Sim_MuJoCo):
    MUJOCO_GL=egl python report_figures/simulation/scripts/render_camera_figure.py HOP.pkl OUT.png
HOP.pkl from record_hop.py (a recording with the target's pose); also writes OUT.pdf.
"""
import math
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, ".")
from hop_events import events, mode  # noqa: E402
from jumper_sim.camera import CameraRenderer  # noqa: E402

rec = pickle.load(open(sys.argv[1], "rb"))
OUT = Path(sys.argv[2])
log = rec["log"]
G = rec["gravity"]
FS = 13.5  # base font size [pt]

MODES = {
    "off": ("Control off", (0.30, 0.30, 0.30)),
    "hold": ("Holds the pre-jump attitude", (0.78, 0.78, 0.78)),
    "target": ("Body $-z$ tracks the target", (1.00, 0.45, 0.00)),
    "level": ("Level (no plane yet)", (0.00, 0.62, 0.45)),
    "plane": ("Aligns with the landing plane", (0.00, 0.45, 0.70)),
}
SIGHT = (0.80, 0.10, 0.45)  # the camera's line of sight
TEXT = {
    "jump": "Jump command",
    "cutoff": "Cutoff: off the ground",
    "ascent": "0.5 m up: ASCENT",
    "control": "Cutoff + 60 ms:\ncontrol on, arc latched",
    "latch": "Cutoff + 60 ms: arc latched",
    "apex": "Apex: spot and plane\nfits start",
    "swap": "Turn to the landing\nplane due",
    "near": "Touchdown near: LANDING",
    "impact": "Impact: control off",
    "bounce": "Bounce: control on",
    "settle": "Settling: small hops",
    "ground": "Still for 0.5 s: GROUND",
}

# ------------------------------------------------------------ the transitions
raw = events(log)
cutoff_i = next(i for i, k, _ in raw if k == "cutoff")
control_i = {i for i, k, _ in raw if k == "control"}
raw_impacts = [i for i, k, _ in raw if k == "impact"]
raw_bounces = [i for i, k, _ in raw if k == "bounce"]
EV = []
for i, k, _ in raw:
    if k == "fit":
        continue  # the first fit is on the apex sample
    if k == "latch" and (i > cutoff_i + 200 or i in control_i):
        continue  # a bounce's arc latches on its control-on sample; so does the jump's
    if len(raw_impacts) > 1 and i > raw_impacts[1] and k in ("bounce", "impact", "latch"):
        if not EV or EV[-1][1] != "settle":  # after the bounce has landed: one entry
            EV.append((i, "settle"))
        continue
    EV.append((i, k))
numbered = list(enumerate(EV, 1))
first_impact = next(i for i, k in EV if k == "impact")
last_impact = raw_impacts[-1]

# --------------------------------------------------- view: along start -> target
pos = np.array([e["pos"] for e in log])
target = rec["target"]
target_pos, target_quat = rec["target_pose"]
start_xy = pos[0][:2]
u = target[:2] - start_xy
target_s = float(np.linalg.norm(u))
u = u / target_s
S = (pos[:, :2] - start_xy) @ u  # along-track coordinate
Zp = pos[:, 2]
X0, X1 = -1.6, float(S.max()) + 1.4
Z0, Z1 = -0.8, float(Zp.max()) + 1.3

H = 4000
W = int(round(H * (X1 - X0) / (Z1 - Z0)))
model = mujoco.MjModel.from_xml_path("build/Jumping_Robot.xml")
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
model.vis.global_.orthographic = 1  # (MuJoCo 3.2.3 ignores MjvCamera.orthographic)
model.vis.global_.fovy = Z1 - Z0  # orthographic: the view height in m
model.vis.quality.shadowsize = 0
data = mujoco.MjData(model)
box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body_box")
target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
model.geom_pos[target_geom], model.geom_quat[target_geom] = target_pos, target_quat
camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "belly_camera")

# Copies: every ~0.75 m along the path in flight (0.45 m in the bounce),
# plus one per transition unless one is already close by.
keep, travelled = [], 0.0
event_idx = {i for i, _ in EV}
for i in range(1, len(log)):
    travelled += float(np.linalg.norm(pos[i] - pos[i - 1]))
    spacing = 0.75 if i < first_impact else 0.45
    if i in event_idx or not log[i]["airborne"] or i >= last_impact:
        continue
    if travelled >= spacing:
        keep.append(i)
        travelled = 0.0
for i, k in EV:
    if not any(np.linalg.norm(pos[i] - pos[j]) < 0.4 for j, _ in EV if j in keep):
        keep = [j for j in keep if np.linalg.norm(pos[i] - pos[j]) > 0.35]
        keep.append(i)
keep.sort()

heading = math.degrees(math.atan2(u[1], u[0]))
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = (*(start_xy + 0.5 * (X0 + X1) * u), 0.5 * (Z0 + Z1))
cam.distance, cam.azimuth, cam.elevation = 40.0, heading + 90.0, 0.0
opt = mujoco.MjvOption()
opt.geomgroup[2] = 0  # no terrain: the ground is drawn as a profile
renderer = mujoco.Renderer(model, H, W)


def load(i, d):
    d.qpos[:] = log[i]["qpos"]
    mujoco.mj_forward(model, d)


load(keep[0], data)
renderer.update_scene(data, cam, opt)
scene = renderer.scene
for i in keep[1:]:
    d = mujoco.MjData(model)
    load(i, d)
    mujoco.mjv_addGeoms(model, d, opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
n = 0
for g in scene.geoms[: scene.ngeom]:
    if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == box:
        g.rgba[:] = (*MODES[mode(log[keep[n]])][1], 1.0)
        n += 1
assert n == len(keep)
rgb = renderer.render()
renderer.enable_depth_rendering()  # background = the far plane (transparent)
depth = renderer.render()
renderer.disable_depth_rendering()
rgba = np.dstack([rgb, np.where(depth < 0.999 * depth.max(), 255, 0).astype(np.uint8)])
renderer.close()

# Ground profile along the view line (start -> target), and the camera's
# line of sight at each airborne transition, to where it meets the ground.
d = mujoco.MjData(model)
mujoco.mj_forward(model, d)
groups = np.zeros(6, np.uint8)
groups[2] = 1
gid = np.zeros(1, np.int32)
ss = np.linspace(X0, X1, 800)
ground = []
for s in ss:
    xy = start_xy + s * u
    dist = mujoco.mj_ray(model, d, np.array([xy[0], xy[1], 50.0]), np.array([0.0, 0.0, -1.0]),
                         groups, 1, -1, gid)
    ground.append(50.0 - dist if dist >= 0 else np.nan)
ground = np.array(ground)
sights = {}
for i, k in EV:
    if not log[i]["airborne"]:
        continue
    load(i, d)
    origin = d.cam_xpos[camera_id].copy()
    axis = -d.cam_xmat[camera_id].reshape(3, 3)[:, 2]  # a MuJoCo camera looks along its -z
    hit = np.zeros(3)
    for geoms in (groups, None):  # the ground, else anything (the target)
        dist = mujoco.mj_ray(model, d, origin, axis, geoms, 1, -1, gid)
        if dist >= 0:
            hit = origin + dist * axis
            break
    sights[i] = ((origin[:2] - start_xy) @ u, origin[2], (hit[:2] - start_xy) @ u, hit[2])


def arc_points(latch_i, end_i):
    t_arc, pa, va = log[latch_i]["arc"]
    ts = np.linspace(t_arc, log[end_i]["t"], 300) - t_arc
    p = pa[None, :] + va[None, :] * ts[:, None] - 0.5 * G * ts[:, None] ** 2 * np.array([0, 0, 1.0])
    return (p[:, :2] - start_xy) @ u, p[:, 2]


# arcs: the jump's and each long bounce's, to their impacts; the predicted
# spot and plane: the last fit before those impacts
jump_latch = next(i for i in range(cutoff_i, len(log)) if log[i]["arc"] is not None)
arcs = [arc_points(jump_latch, first_impact)]
flights_ends = [first_impact]
for b in raw_bounces:
    end = next((i for i in raw_impacts if i > b), None)
    if end is not None and log[end]["t"] - log[b]["t"] > 1.0:
        arcs.append(arc_points(next(j for j in range(b, end) if log[j]["arc"] is not None), end))
        flights_ends.append(end)
spots = []
for end in flights_ends:
    if log[end - 1]["spot"] is None:
        continue
    anchor, normal, _ = log[end - 1]["spot"]
    spots.append((float((anchor[:2] - start_xy) @ u), float(anchor[2]),
                  float(normal[:2] @ u), float(normal[2])))

# The belly camera's picture at each transition.
camera_model = mujoco.MjModel.from_xml_path("build/Jumping_Robot.xml")
camera_model.geom_pos[target_geom], camera_model.geom_quat[target_geom] = target_pos, target_quat
camera = CameraRenderer(camera_model)
pictures = [camera.render(log[i]["qpos"]) for i, _ in EV]
camera.close()

# ---------------------------------------------------------------- drawing
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "axes.linewidth": 0.9})


def badge(axis, x, y, number, size=FS - 1.5, **kw):
    axis.text(x, y, str(number), ha="center", va="center", fontsize=size, fontweight="bold",
              bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="k", lw=1.0), zorder=8, **kw)


def leader(axis, i, xl, zl, n):
    axis.plot([S[i], xl], [Zp[i], zl], color="k", lw=0.7, zorder=6)
    axis.plot(S[i], Zp[i], "o", color="k", ms=3, zorder=6)
    badge(axis, xl, zl, n)


fig = plt.figure(figsize=(11.0, 7.2))
FW, FH = fig.get_size_inches()
main_b, main_h = 0.255, 0.72
main_w = main_h * FH / FW * (X1 - X0) / (Z1 - Z0)
ax = fig.add_axes([0.075, main_b, main_w, main_h])
ax.fill_between(ss, ground, Z0 - 5, color=(0.87, 0.85, 0.80), lw=0, zorder=0)
ax.plot(ss, ground, color=(0.55, 0.52, 0.45), lw=1.0, zorder=0)
ax.plot(S[: last_impact + 1], Zp[: last_impact + 1], color="0.45", lw=0.9, zorder=1)
for a_s, a_z in arcs:
    ax.plot(a_s, a_z, color="k", lw=1.1, ls=(0, (3, 3)), zorder=3)
for s0, z0, s1, z1 in sights.values():
    ax.plot([s0, s1], [z0, z1], color=SIGHT, lw=1.3, ls=(0, (1, 1.5)), zorder=1.5)
ax.imshow(rgba, extent=(X0, X1, Z0, Z1), interpolation="lanczos", zorder=2)
for s, z, ns, nz in spots:
    t = np.array([nz, -ns]) / math.hypot(ns, nz)
    pts = np.array([(s, z) - 0.9 * t, (s, z) + 0.9 * t])
    ax.plot(pts[:, 0], pts[:, 1], color=MODES["plane"][1], lw=3.0, zorder=3, solid_capstyle="butt")
    ax.plot(s, z, "x", color=MODES["plane"][1], ms=8, mew=2.2, zorder=3)
ax.set_aspect("equal")
ax.set_xlim(X0, X1)
ax.set_ylim(Z0, Z1)
ax.set_xlabel("distance towards the target [m]")
ax.set_ylabel("height [m]")
ax.spines[["top", "right"]].set_visible(False)
target_z = float(np.interp(target_s, ss, ground))
ax.annotate("Target", xy=(target_s, target_z + 0.4), xytext=(target_s, target_z + 2.6),
            ha="center", color=MODES["target"][1], fontsize=FS - 0.5,
            arrowprops=dict(arrowstyle="-|>", color=MODES["target"][1], lw=1.0, mutation_scale=10))

# take-off cluster: a stack on the left; apex and swap: single labels;
# touchdown and the bounce's landing: stacks above them
take_off = [(n, i) for n, (i, k) in numbered if k in ("jump", "cutoff", "ascent", "control", "latch")]
for slot, (n, i) in enumerate(sorted(take_off, key=lambda g: (Zp[g[1]], g[0]))):
    leader(ax, i, -0.95, 1.4 + slot * 1.25, n)
for n, (i, k) in numbered:
    if k == "apex":
        leader(ax, i, S[i], Zp[i] + 0.0001, n)  # on the apex itself
    elif k == "swap":
        leader(ax, i, S[i] - 1.7, Zp[i] - 0.6, n)
landing_ev = [(n, i) for n, (i, k) in numbered if k in ("near", "impact", "bounce", "settle", "ground")]
first_bounce = next(i for i, k in EV if k == "bounce")
near_group = [(n, i) for n, i in landing_ev if i <= first_bounce]
end_group = [(n, i) for n, i in landing_ev if i > first_bounce]
for group, xl, z_from in ((near_group, S[first_impact] + 1.3, 3.2),
                          (end_group, S[last_impact] + 0.6, 2.6)):
    for slot, (n, i) in enumerate(sorted(group, key=lambda g: (Zp[g[1]], g[0]))):
        leader(ax, i, xl, z_from + slot * 1.25, n)

# Legend under the side view.
used = [m for m in MODES if m in {mode(e) for e in log}]
handles = [plt.Rectangle((0, 0), 1, 1, fc=MODES[m][1], ec="k", lw=0.6) for m in used]
labels = [MODES[m][0] for m in used]
handles += [plt.Line2D([], [], color=SIGHT, lw=1.5, ls=(0, (1, 1.5))),
            plt.Line2D([], [], color="0.45", lw=1.2), plt.Line2D([], [], color="k", lw=1.2, ls=(0, (3, 3))),
            plt.Line2D([], [], color=MODES["plane"][1], lw=3, marker="x", ms=8, mew=2)]
labels += ["Camera line of sight", "True path", "Latched arc", "Predicted spot and plane"]
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.175), ncol=2, frameon=False,
           fontsize=FS - 3, handlelength=1.6, columnspacing=1.0, handletextpad=0.5)

# The pictures: a grid right of the side view, in transition order.
columns = 3
rows = math.ceil(len(EV) / columns)
gx0 = 0.075 + main_w + 0.025
cell_w = (0.995 - gx0) / columns
tile_w = cell_w - 0.008
tile_h = tile_w * FW / FH * pictures[0].shape[0] / pictures[0].shape[1]
cell_h = tile_h + 0.075  # the caption below each picture
fig.text(gx0, 0.99, "Belly camera at each transition", fontweight="bold", va="top", fontsize=FS)
for slot, ((n, (i, k)), image) in enumerate(zip(numbered, pictures)):
    r, c = divmod(slot, columns)
    x0 = gx0 + c * cell_w
    top = 0.945 - r * cell_h
    tile = fig.add_axes([x0, top - tile_h, tile_w, tile_h])
    tile.imshow(image, interpolation="lanczos")
    tile.set_xticks([])
    tile.set_yticks([])
    for spine in tile.spines.values():
        spine.set_color((*MODES[mode(log[i])][1], 1.0))
        spine.set_linewidth(2.2)
    badge(tile, 0.075, 0.86, n, size=FS - 3.5, transform=tile.transAxes)
    t = log[i]["t"]
    tile.text(0.97, 0.9, f"{t:.3f} s" if t < 1 else f"{t:.2f} s", transform=tile.transAxes, ha="right",
              va="center", fontsize=FS - 4, color="white",
              bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.45), lw=0))
    fig.text(x0, top - tile_h - 0.006, TEXT[k], va="top", fontsize=FS - 4.5, linespacing=1.05)

fig.savefig(OUT, dpi=300)
fig.savefig(OUT.with_suffix(".pdf"), dpi=300)
print("saved", OUT, "copies", len(keep))
for n, (i, k) in numbered:
    print(n, k, round(log[i]["t"], 3), round(S[i], 2), round(Zp[i], 2))
