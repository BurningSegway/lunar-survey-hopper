"""How the reference attitude R_d is built from the wanted body z axis z_d and
the held heading h (jumper_sim.landing_reference.tilted_reference_quaternion,
used by target tracking up to the 60 deg heading tilt and by the landing plane):
(a) the construction in 3D, (b) the same in the plane spanned by h and z_d.
Saves OUT_DIR/reference_frame.png and .pdf.
usage: plot_reference_frame.py OUT_DIR   (run from Sim_MuJoCo)"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, ".")
from jumper_sim.landing_reference import quaternion_to_matrix, tilted_reference_quaternion  # noqa: E402

out_dir = Path(sys.argv[1])

# Example: heading 20 deg, body z tilted 45 deg towards an azimuth 40 deg off the heading.
PSI = math.radians(20.0)
TILT, AZ = math.radians(45.0), PSI + math.radians(40.0)
z_d = np.array([math.sin(TILT) * math.cos(AZ), math.sin(TILT) * math.sin(AZ), math.cos(TILT)])
h = np.array([math.cos(PSI), math.sin(PSI), 0.0])

R = quaternion_to_matrix(tilted_reference_quaternion(z_d, PSI))  # the sim's own construction
x_d, y_d = R[:, 0], R[:, 1]
along = (h @ z_d) * z_d
shadow = h - along
# the figure shows the formulas: check they are what the code does
assert np.allclose(x_d, shadow / np.linalg.norm(shadow)) and np.allclose(y_d, np.cross(z_d, x_d))
assert np.allclose(R[:, 2], z_d) and np.isclose(np.linalg.det(R), 1.0)

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#c9c8c3", "#fcfcfb"
FS = 11  # base font size [pt]; drawn at the printed size, 16 cm = \textwidth
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "mathtext.fontset": "cm"})
H, ZD, XD, YD = r"$\hat{\mathbf{h}}$", r"$\hat{\mathbf{z}}_d$", r"$\hat{\mathbf{x}}_d$", r"$\hat{\mathbf{y}}_d$"
ALONG = r"$(\hat{\mathbf{h}}\cdot\hat{\mathbf{z}}_d)\,\hat{\mathbf{z}}_d$"
SHADOW = r"$\hat{\mathbf{h}}-(\hat{\mathbf{h}}\cdot\hat{\mathbf{z}}_d)\,\hat{\mathbf{z}}_d$"

fig = plt.figure(figsize=(6.3, 3.3), facecolor=SURFACE)

# ---------------------------------------------------------------- (a) 3D view
ax = fig.add_axes((-0.08, -0.12, 0.66, 1.24), projection="3d", computed_zorder=False)
ax.set_facecolor(SURFACE)
ax.view_init(elev=22, azim=120)
ax.set_box_aspect((1, 1, 1))
L = 1.05
ax.set_xlim(-L, L), ax.set_ylim(-L, L), ax.set_zlim(-0.75, 1.35)
ax.set_axis_off()

# horizontal plane through the body origin (h lies in it)
g = np.linspace(-1.0, 1.0, 5)
for v in g:
    ax.plot([v, v], [-1, 1], [0, 0], color=GRID, lw=0.6, zorder=0)
    ax.plot([-1, 1], [v, v], [0, 0], color=GRID, lw=0.6, zorder=0)
ax.text(-0.2, -1.0, 0.0, "horizontal", color=INK2, fontsize=FS - 2, zorder=1, ha="left", va="bottom")

# plane perpendicular to z_d, the disc x_d and y_d lie in
t = np.linspace(0, 2 * np.pi, 120)
r = 1.0
disc = np.outer(np.cos(t), x_d) * r + np.outer(np.sin(t), y_d) * r
ax.add_collection3d(Poly3DCollection([disc], facecolor=BLUE, alpha=0.10, edgecolor=BLUE, lw=0.6, zorder=1))
ax.text(*(-0.75 * x_d - 0.75 * y_d), r"plane $\perp\ \hat{\mathbf{z}}_d$", color=BLUE, fontsize=FS - 2,
        zorder=6, ha="center", va="top")


def arrow3(vec, colour, lw=2.2, ls="-", start=(0, 0, 0), ratio=0.12):
    s = np.asarray(start, float)
    ax.quiver(*s, *vec, color=colour, lw=lw, linestyle=ls, arrow_length_ratio=ratio, zorder=5)


arrow3(h, YELLOW)
arrow3(along, INK2, lw=1.4, ratio=0.18)
ax.plot(*np.column_stack([h, shadow]), color=INK2, lw=1.0, ls=(0, (2, 2)), zorder=5)  # drop to the plane
arrow3(z_d, BLUE)
arrow3(x_d, ORANGE)
arrow3(y_d, AQUA)
ax.plot(*np.column_stack([[0, 0, 0], -0.7 * z_d]), color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=4)
ax.scatter(*(-0.7 * z_d), color=INK2, s=14, zorder=4)
ax.text(*(-0.7 * z_d + np.array([0.06, 0, -0.04])), "to target", color=INK2, fontsize=FS - 2, va="top")

ax.text(*(1.16 * h), H, color=INK, fontsize=FS + 3, ha="center", va="center")
ax.text(*(1.14 * z_d + [0, 0, 0.03]), ZD, color=BLUE, fontsize=FS + 3, ha="center", va="bottom")
ax.text(*(1.17 * x_d), XD, color=ORANGE, fontsize=FS + 3, ha="center", va="center")
ax.text(*(1.17 * y_d), YD, color=AQUA, fontsize=FS + 3, ha="center", va="center")
ax.scatter(0, 0, 0, color=INK, s=10, zorder=6)
fig.text(0.02, 0.92, "(a)", fontsize=FS + 1, fontweight="bold")

# ------------------------------------------- (b) in the plane of h and z_d
bx = fig.add_axes((0.535, 0.05, 0.46, 0.85))
bx.set_facecolor(SURFACE)
bx.set_aspect("equal")
bx.set_axis_off()
a, b = float(h @ z_d), float(np.linalg.norm(shadow))  # h = a z_d + b x_d in this plane
bx.set_xlim(-0.62, 1.28), bx.set_ylim(-0.22, 1.16)

bx.fill_between([-0.60, 1.25], -0.045, 0.0, color=BLUE, alpha=0.10, lw=0)
bx.plot([-0.60, 1.25], [0, 0], color=BLUE, lw=0.8)
bx.text(-0.60, -0.065, r"plane $\perp\ \hat{\mathbf{z}}_d$", color=BLUE, fontsize=FS - 2, va="top")
bx.add_patch(Arc((0, 0), 2, 2, theta1=-8, theta2=98, color=GRID, lw=0.9, ls=(0, (3, 2))))
bx.text(math.cos(math.radians(58)) * 1.06, math.sin(math.radians(58)) * 1.06, "length 1",
        color=INK2, fontsize=FS - 3, rotation=-32, ha="left", va="bottom")


def arrow2(p0, p1, colour, lw=2.2, ls="-", z=4):
    bx.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13, color=colour, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))


arrow2((0, 0), (0, 1), BLUE)
arrow2((0, 0), (b, a), YELLOW)
arrow2((0, 0), (0, a), INK2, lw=1.4, z=5)
bx.plot([b, b], [a, 0], color=INK2, lw=1.0, ls=(0, (2, 2)), zorder=3)
arrow2((0, 0), (1, 0), ORANGE, z=3)
arrow2((0, 0), (b, 0), YELLOW, lw=2.0, ls=(0, (3, 1.5)), z=4)
# y_d = z_d x x_d points into the page here (up x right)
bx.add_patch(Circle((0, 0), 0.055, facecolor=SURFACE, edgecolor=AQUA, lw=1.6, zorder=6))
bx.plot([-0.035, 0.035], [-0.035, 0.035], color=AQUA, lw=1.5, zorder=7)
bx.plot([-0.035, 0.035], [0.035, -0.035], color=AQUA, lw=1.5, zorder=7)

bx.text(0.05, 0.98, ZD, color=BLUE, fontsize=FS + 3, ha="left", va="center")
bx.text(b + 0.04, a + 0.03, H, color=INK, fontsize=FS + 3, ha="left", va="bottom")
bx.text(-0.05, a, ALONG, color=INK2, fontsize=FS - 1, ha="right", va="center")
bx.text(b / 2 + 0.06, -0.065, SHADOW, color="#9a6a00", fontsize=FS - 1, ha="center", va="top")
bx.text(1.04, 0.04, XD, color=ORANGE, fontsize=FS + 3, ha="left", va="bottom")
bx.text(-0.08, 0.06, YD + " (into page)", color=AQUA, fontsize=FS - 1, ha="right", va="bottom")
fig.text(0.545, 0.92, "(b)", fontsize=FS + 1, fontweight="bold")

out_dir.mkdir(parents=True, exist_ok=True)
path = out_dir / "reference_frame.png"
fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
fig.savefig(path.with_suffix(".pdf"), facecolor=fig.get_facecolor())
print("saved", path, f"h.z_d = {a:.3f}, |shadow| = {b:.3f}")
