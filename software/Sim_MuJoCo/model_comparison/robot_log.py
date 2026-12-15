"""The real robot's log of a test, drawn like the comparison's SDI panels.

The log is the robot's CSV (e.g. ``robot/feed_forward.csv``, a feed-forward
drop, 2026-12-15): per sample ``FF-t`` (time since the feed-forward torque
started [s]), ``FF-active``, ``FF-tau-x/y/z`` (the commanded wheel motor
torque [N*m]), ``GyroX/Y/Z`` (body rates [rad/s]), ``odrv0/1/2-vel`` (wheel
speeds [turns/s], the ODrives' unit) and ``q-w, q-x, q-y, q-z`` (attitude,
scalar first). As the report's states x_1..x_10 = [q1 q2 q3 q4 wx wy wz Ox Oy
Oz]: the quaternion reordered scalar last, and the wheel speeds in rad/s
(x 2 pi) about the body axes. The firmware logs each ODrive's raw
``Vel_Estimate`` in its own positive direction, and its torque in the
model's frame; it maps the axes to the ODrives with ``ODRIVE_FOR_AXIS`` and
``WHEEL_TORQUE_SIGN`` (``teensy-firmware/teensy-lqr-feedforward/src/main.cpp``,
origin/main 2026-12-14: odrv0 = z, odrv1 = x, odrv2 = y; wheels mounted
along -x, +y, -z), so Omega_axis = sign x 2 pi x vel[ODrive for the axis]
(``ODRIVE_FOR_AXIS``/``WHEEL_SIGN`` here, overridable).

Only the samples with the feed-forward on are used. The figure is one column
of the comparison's SDI figure (``compare.plot_sdi``): the torque on top, the
states below, same size per panel, lettering, colours and legend, so it can
be set beside the Simulink and MuJoCo panels.

With ``--simulink FILE`` (a Simulink run of the same test: the Data
Inspector's Excel export, columns ``time, x_val(1)..x_val(10)``, or a CSV
from ``matlab/export_states.m``; x_4 = q_w, scalar last), a second figure in
the comparison's own layout (``plot_sdi``): the torque, Simulink's states,
the robot's, and the error robot - Simulink (at Simulink's samples, the robot
interpolated). Simulink starts from the robot's first sample, so its time
is shifted by that sample's ``FF-t``: both run on the time since the
feed-forward started, up to the robot's last sample. ``--odrive-for-axis``
and ``--wheel-signs`` override the firmware's wheel mapping.

Usage:
    python -m model_comparison.robot_log model_comparison/robot/feed_forward.csv \\
        --label feed_forward_robot --simulink model_comparison/robot/feed_forward_simulink.xlsx
Writes model_comparison/results/<label>_sdi.png (300 dpi) and .pdf, and with
--simulink <label>_vs_simulink_sdi.png/.pdf and <label>_vs_simulink.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .compare import (
    MATLAB_COLORS, RESULTS_DIR, SDI_COLORS, SDI_STYLE, STATE_NAMES, Reference, load_matlab,
    plot_sdi, sample_rate_label,
)

_XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# The feed-forward firmware's wheel mapping (teensy-lqr-feedforward main.cpp):
# the ODrive driving the x, y, z wheel, and the direction of that ODrive's
# positive rotation along the body axis.
ODRIVE_FOR_AXIS = (1, 2, 0)
WHEEL_SIGN = (-1.0, 1.0, -1.0)

# One column of the SDI figure, its torque and one states row (12 cm wide,
# the panels as tall as the 16 cm figure's).
ROBOT_SIZE = (12.0 / 2.54, 9.0 / 2.54)  # [in]


def load_robot_log(path, odrive_for_axis=ODRIVE_FOR_AXIS, wheel_sign=WHEEL_SIGN
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t, tau, states)`` of the samples with the feed-forward on: time
    since it started [s], commanded torque (n x 3) [N*m], states x_1..x_10
    (n x 10), the wheels mapped to the body axes with the firmware's
    ``odrive_for_axis`` and ``wheel_sign``."""
    data = np.genfromtxt(path, delimiter=",", names=True, deletechars="")
    on = data["FF-active"] > 0.5
    column = lambda *names: np.column_stack([data[name][on] for name in names])
    quaternion = column("q-x", "q-y", "q-z", "q-w")  # scalar last
    rates = column("GyroX", "GyroY", "GyroZ")
    odrives = 2.0 * math.pi * column("odrv0-vel", "odrv1-vel", "odrv2-vel")  # turns/s -> rad/s
    wheels = odrives[:, list(odrive_for_axis)] * np.asarray(wheel_sign, dtype=float)
    tau = column("FF-tau-x", "FF-tau-y", "FF-tau-z")
    return data["FF-t"][on], tau, np.hstack([quaternion, rates, wheels])


def read_xlsx_columns(path) -> dict[str, np.ndarray]:
    """The first sheet of an .xlsx file as ``{header: column}`` (numbers;
    the first row is the header). Standard library only."""
    with zipfile.ZipFile(path) as book:
        names = sorted(n for n in book.namelist() if n.startswith("xl/worksheets/sheet"))
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")).iter(f"{_XLSX}si"):
                shared.append("".join(t.text or "" for t in item.iter(f"{_XLSX}t")))
        rows = ET.fromstring(book.read(names[0])).iter(f"{_XLSX}row")
        table = []
        for row in rows:
            values = []
            for cell in row.iter(f"{_XLSX}c"):
                value = cell.find(f"{_XLSX}v")
                text = None if value is None else value.text
                if cell.get("t") == "s" and text is not None:
                    text = shared[int(text)]
                values.append(text)
            table.append(values)
    header, body = table[0], table[1:]
    return {name: np.array([float(r[i]) for r in body]) for i, name in enumerate(header)}


def load_simulink(path) -> tuple[np.ndarray, np.ndarray]:
    """A Simulink run's ``(t, states)``: the Data Inspector's Excel export
    (``time, x_val(1)..x_val(10)``) or ``export_states.m``'s CSV."""
    if Path(path).suffix.lower() == ".xlsx":
        columns = read_xlsx_columns(path)
        return columns["time"], np.column_stack([columns[f"x_val({i})"] for i in range(1, 11)])
    return load_matlab(path)


def write_comparison_csv(path, t_ref, ref, t, robot) -> None:
    """On Simulink's samples: its states, the robot's (interpolated) and robot - Simulink."""
    at = np.column_stack([np.interp(t_ref, t, robot[:, i]) for i in range(10)])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t"] + [f"simulink_{n}" for n in STATE_NAMES]
                        + [f"robot_{n}" for n in STATE_NAMES]
                        + [f"error_{n}" for n in STATE_NAMES])
        for row in np.column_stack([t_ref, ref, at, at - ref]):
            writer.writerow([f"{v:.10g}" for v in row])


def plot_robot_sdi(path, t, states, tau, title: str) -> None:
    """The torque command and the states x_1..x_10, SDI style; ``title``
    heads the states panel. Written as ``path`` (PNG, 300 dpi) and as PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    with plt.rc_context(SDI_STYLE):
        fig, (torque_ax, ax) = plt.subplots(2, 1, figsize=ROBOT_SIZE, sharex=True,
                                            layout="constrained",
                                            gridspec_kw={"height_ratios": (1.4, 2.6)})
        # The torque from the feed-forward's start (t = 0), held between samples.
        t_tau = np.concatenate([[0.0], t])
        tau = np.vstack([tau[:1], tau])
        for i, (color, axis) in enumerate(zip(MATLAB_COLORS, "xyz")):
            torque_ax.plot(t_tau, tau[:, i], color=color, drawstyle="steps-post",
                           label=f"$\\tau_{axis}$")
        torque_ax.set_title("Torque profile", fontweight="bold", loc="left")
        torque_ax.set_ylabel(r"$\tau$ [N$\cdot$m]")
        peak = float(np.abs(tau).max()) or 1.0
        torque_ax.set_ylim(-1.5 * peak, 1.5 * peak)
        torque_ax.set_yticks((-peak, 0.0, peak))
        torque_ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3,
                         frameon=False, borderpad=0.0, borderaxespad=0.15,
                         handlelength=1.2, columnspacing=0.8)
        for i, color in enumerate(SDI_COLORS):
            ax.plot(t, states[:, i], color=color, label=f"$x_{{{i + 1}}}$")
        ax.set_title(title, fontweight="bold", loc="left")
        ax.set_ylabel(r"$x_i$ [$-$, rad/s]")
        ax.set_xlabel("Time [s]")
        for a in (torque_ax, ax):
            a.grid(True)
            a.set_xlim(0.0, t[-1])
            a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=(1, 2, 5, 10)))
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside left center", ncol=1, frameon=False,
                   handlelength=1.4, labelspacing=0.5)
        fig.align_ylabels((torque_ax, ax))
        fig.savefig(path, dpi=300)
        fig.savefig(Path(path).with_suffix(".pdf"))
        plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log", type=Path, help="the robot's CSV log")
    parser.add_argument("--label", required=True)
    parser.add_argument("--title", default=None,
                        help='states panel title (default: "Robot: <sample rate>")')
    parser.add_argument("--simulink", type=Path, default=None, metavar="FILE",
                        help="a Simulink run of the same test (.xlsx from the Data Inspector, "
                        "or export_states.m's CSV): also the comparison figure with the error")
    parser.add_argument("--simulink-solver", default=None, metavar="NAME",
                        help="the Simulink run's solver, for its panel title")
    parser.add_argument("--odrive-for-axis", type=int, nargs=3, default=ODRIVE_FOR_AXIS,
                        metavar=("X", "Y", "Z"),
                        help="the ODrive (0-2) driving the x, y, z wheel (default: the "
                        "feed-forward firmware's, 1 2 0)")
    parser.add_argument("--wheel-signs", type=float, nargs=3, default=WHEEL_SIGN,
                        metavar=("SX", "SY", "SZ"),
                        help="each wheel's positive ODrive direction along its body axis "
                        "(default: the firmware's, -1 1 -1)")
    args = parser.parse_args(argv)
    t, tau, states = load_robot_log(args.log, args.odrive_for_axis, args.wheel_signs)
    rate = sample_rate_label(t)
    title = args.title or f"Robot: {rate}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.label}_sdi.png"
    plot_robot_sdi(path, t, states, tau, title)
    print(f"{len(t)} samples, {t[0]:.2f}-{t[-1]:.2f} s; saved {path} and .pdf")
    if args.simulink is None:
        return
    t_ref, ref = load_simulink(args.simulink)
    t_ref = t_ref + t[0]  # Simulink starts from the robot's first sample
    keep = t_ref <= t[-1] + 1e-9
    t_ref, ref = t_ref[keep], ref[keep]
    info = ", ".join(v for v in (args.simulink_solver, sample_rate_label(t_ref)) if v)
    path = RESULTS_DIR / f"{args.label}_vs_simulink_sdi.png"
    plot_sdi(path, t, states, [Reference(t_ref, ref, "Simulink", info)], tau=tau,
             sim_info=rate, sim_label="Robot")
    write_comparison_csv(RESULTS_DIR / f"{args.label}_vs_simulink.csv", t_ref, ref, t, states)
    error = np.column_stack([np.interp(t_ref, t, states[:, i]) for i in range(10)]) - ref
    print(f"saved {path} and .pdf; largest robot - Simulink: "
          + ", ".join(f"{n} {v:.3g}" for n, v in zip(STATE_NAMES, np.abs(error).max(axis=0))))


if __name__ == "__main__":
    main()
