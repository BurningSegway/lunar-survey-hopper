"""Turn time and seconds per degree against the step angle (flight gain, z),
with the switch's formula and single s/deg values for comparison, as two
separate figures: OUT_DIR/turn_time and OUT_DIR/seconds_per_degree (.png, .pdf).
usage: plot_turn_time.py SWEEP.json OUT_DIR   (run from Sim_MuJoCo)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, ".")
from jumper_sim.flight_reference import FlightReferenceConfig  # noqa: E402

rows = [r for r in json.load(open(sys.argv[1])) if r["gain"] == "design"]
out_dir = Path(sys.argv[2])
KEY = "time_within_2deg_s"
LO, HI, XMAX = 10.0, 80.0, 120.0  # fitted range; plot range
config = FlightReferenceConfig()
a, k = config.turn_time_base, config.turn_time_per_degree  # the switch's formula

steps = np.array([r["step_deg"] for r in rows])
theta = np.abs(steps)
t = np.array([r[KEY] for r in rows])
keep = theta <= XMAX
theta, t, steps = theta[keep], t[keep], steps[keep]
# single s/deg values: the slower direction's time over the angle
singles = {th: t[theta == th].max() / th for th in (10.0, 20.0, 60.0)}
measured = ("measured (both directions)" if (steps < 0).any() and (steps > 0).any()
            else "measured")

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID, SURFACE, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f0efec"
STYLES = {10.0: (AQUA, (0, (5, 3))), 20.0: (YELLOW, (0, (1.5, 2.5))), 60.0: (MAGENTA, (0, (6, 2, 1.5, 2)))}
# Portrait page: drawn at its printed size (16 cm = the text width, include it at
# width=\textwidth), so the fonts are their printed point sizes, larger than the
# landscape hop figure's (~12 pt base after scaling).
FS = 13  # base font size [pt]
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
xs = np.linspace(1.5, XMAX, 400)


def figure(ylabel):
    fig, ax = plt.subplots(figsize=(6.3, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axvspan(LO, HI, color=BAND, lw=0, zorder=0)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(0, XMAX)
    ax.set_xticks(np.arange(0, XMAX + 1, 20))
    ax.set_xlabel("attitude error to turn away [deg]")
    ax.set_ylabel(ylabel)
    return fig, ax


def save(fig, ax, name):
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color=BAND, lw=0))
    labels.append(f"range the formula was fitted to ({LO:.0f}-{HI:.0f} deg)")
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=False, fontsize=FS - 1.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.32, 1, 1))
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(path.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    print("saved", path)


def lines(ax, formula, single):
    ax.plot(xs, formula, color=ORANGE, lw=2, zorder=3,
            label=f"switch formula: t = {a:.2f} s + {k * 1000:.1f} ms/deg × angle\n"
                  f"(s/deg = {k * 1000:.1f} ms + {a:.2f} s / angle)")
    for th, s in singles.items():
        colour, style = STYLES[th]
        ax.plot(xs, single(s), color=colour, lw=2, ls=style, zorder=3,
                label=f"single value from {th:.0f} deg: {s:.4f} s/deg")


# Time to within 2 deg
fig, ax = figure("time to within 2 deg [s]")
ax.plot(theta, t, "o", color=BLUE, ms=7, mec=SURFACE, mew=1.3, zorder=4, label=measured)
lines(ax, a + k * xs, lambda s: s * xs)
ax.set_ylim(0, 1.6)
save(fig, ax, "turn_time")

# Seconds per degree
fig, ax = figure("seconds per degree")
ax.plot(theta, t / theta, "o", color=BLUE, ms=7, mec=SURFACE, mew=1.3, zorder=4, label=measured)
lines(ax, k + a / xs, lambda s: np.full_like(xs, s))
ax.set_ylim(0, 0.12)
save(fig, ax, "seconds_per_degree")
print({th: round(s, 4) for th, s in singles.items()})
