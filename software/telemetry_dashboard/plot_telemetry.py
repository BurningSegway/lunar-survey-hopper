#!/usr/bin/env python3
"""Plot telemetry CSV files from the dashboard with matplotlib, with Vicon aligned to the estimator.

Reads both CSV formats the dashboard writes:
  * Export CSV button:  wide,  timestamp_s,<name1>,<name2>,...  (blank cells = no sample)
  * Record button:      long,  timestamp_s,name,value             (name 'log' = console lines, ignored)

Time on the plots is seconds since the first row of the file.

Vicon alignment
---------------
The trajectory estimate (PosE/N/U, VelE/N/U, Pred*) is in ENU with the launch point as origin,
and the attitude q-w..q-z rotates body -> ENU (Xsens frame). Vicon gives ViconX/Y/Z in its own
world frame (Z up) and ViconQw..Qz, segment -> Vicon world. As in the dashboard, the two frames
differ by a rotation about the vertical plus the origin:

    p_ENU = Rz(offset) * (p_vicon - p_vicon(origin))
    q_ENU = qz(offset) (x) q_vicon                     (attitude: segment -> ENU)

This assumes the Vicon object's local axes are defined along the IMU body axes (see
software/vicon_bridge/README.md). The IMU heading drifts and can be reset by the firmware,
so by default the offset is found again for every hop (--align hop):
  * origin: the Vicon position where the hopper was last at rest before the launch
    (same rule as the dashboard: <5 mm of motion over 0.15 s, searched up to 2 s back);
  * offset: the heading of q_IMU (x) q_vicon^-1 averaged over 0.3 s at that resting moment,
    so the Vicon heading equals the IMU heading at launch.
Each hop's alignment holds from 2.5 s before its launch until 2.5 s before the next launch.
When the IMU heading jumps (a firmware heading reset, >10 deg in one sample), the heading offset
is estimated again just after the jump, keeping the hop's origin.

Vicon timestamps: the Pi stamps each Vicon frame when it arrives over UDP. By default the script
subtracts ViconLatencyMs, which puts frames that arrived in a burst back at their real spacing
(--raw-vicon-time keeps the arrival times).

The derived Vicon columns added to the data are:
  ViconE, ViconN, ViconU          aligned position [m]
  ViconVelE, ViconVelN, ViconVelU velocity from the aligned position [m/s]
  Vicon-q-w .. Vicon-q-z          attitude, segment -> ENU
  ViconRoll, ViconPitch, ViconYaw Z-Y-X Euler angles [deg], same convention as Roll/Pitch/Yaw
  ViconYawOffset                  the heading offset in use [deg]
  AttErr                          angle between IMU and Vicon attitude [deg]
  AttErrRoll/Pitch/Yaw            IMU vs Vicon error as Euler angles [deg]

LQR error quaternion: the firmware prints only the vector part of q_e = conj(q_ref) (x) q (scalar >= 0).
The script rebuilds the scalar part, recovers q_ref = q (x) conj(q_e), and adds:
  QeRoll, QePitch, QeYaw          q_e as Z-Y-X Euler angles [deg] (attitude relative to the reference);
                                  blank while the controller is off (the firmware then repeats the last q_e;
                                  detected because q (x) conj(q_e) is then no longer the level q_ref)
  TrackErrRoll/Pitch/Yaw          tracking error conj(q_ref (x) r) (x) q [deg]; ViconTrackErr* the same from Vicon
                                  (q_ref from the qref-w..z columns when the firmware prints them)
  RefRoll, RefPitch, RefYaw       the commanded attitude q_ref (x) r as Euler angles [deg], r from the
                                  r-x..z columns (lqr_ref channel) if recorded, else r = 0 (q_ref itself)
  ViconQeRoll/Pitch/Yaw           the same error with the aligned Vicon attitude in place of the IMU's

Examples
--------
  python plot_telemetry.py telemetry.csv                      # overview: position, velocity, attitude, trajectories
  python plot_telemetry.py telemetry.csv --list               # columns and the hops that were found
  python plot_telemetry.py telemetry.csv --hop 2              # the same figures for hop 2 only
  python plot_telemetry.py telemetry.csv -c PosU,PredU,ViconU -c Roll,ViconRoll -c BusVoltage
  python plot_telemetry.py telemetry.csv -c "Vicon*" --t0 300 --t1 320
  python plot_telemetry.py telemetry.csv --align global --yaw-offset 30 --align-at 290
  python plot_telemetry.py telemetry.csv --hop 1 --save plots   # write PNGs instead of opening windows
  python plot_telemetry.py test.csv --figs tracking            # attitude vs reference + tracking error only
  python plot_telemetry.py test.csv --figs tracking --axes yaw
  python plot_telemetry.py ff.csv --figs feedforward --run 2  # feedforward firmware: torque profile run 2

Needs numpy and matplotlib:  pip install numpy matplotlib
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
Series = dict[str, tuple[np.ndarray, np.ndarray]]   # name -> (t [s], value)


def load_csv(path: Path) -> tuple[Series, float]:
    """Return {name: (t, v)} with t relative to the first timestamp, and that first timestamp."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if [h.strip() for h in header] == ["timestamp_s", "name", "value"]:
            raw = _load_long(reader)
        else:
            raw = _load_wide(header, reader)
    if not raw:
        sys.exit(f"{path}: no numeric data")
    raw = close_clock_jumps(raw)
    t0 = min(t[0] for t, _ in raw.values())
    return {n: (t - t0, v) for n, (t, v) in raw.items()}, t0


CLOCK_JUMP_S = 3600.0


def close_clock_jumps(raw: Series) -> Series:
    """The Pi has no RTC: if its clock is set (NTP) during a recording, the timestamps jump by days.
    Close every gap longer than CLOCK_JUMP_S to one median sample interval."""
    times = np.unique(np.concatenate([t for t, _ in raw.values()]))
    if len(times) < 2:
        return raw
    gaps = np.diff(times)
    big = np.flatnonzero(gaps > CLOCK_JUMP_S)
    if not len(big):
        return raw
    dt = float(np.median(gaps[gaps <= CLOCK_JUMP_S])) if (gaps <= CLOCK_JUMP_S).any() else 0.02
    # shift everything before each jump forward by (gap - dt)
    edges = times[big + 1]
    shifts = gaps[big] - dt
    for e, sh in zip(edges, shifts):
        print(f"clock jump of {sh / 86400:.1f} days in the timestamps (Pi clock set during the recording?): "
              f"closed it to {dt * 1000:.0f} ms", file=sys.stderr)

    def fix(t):
        add = np.zeros_like(t)
        for e, sh in zip(edges, shifts):
            add[t < e] += sh
        return t + add

    return {n: (fix(t), v) for n, (t, v) in raw.items()}


def _load_wide(header, reader) -> Series:
    names = [h.strip() for h in header[1:]]
    ts: list[list[float]] = [[] for _ in names]
    vs: list[list[float]] = [[] for _ in names]
    for row in reader:
        if not row:
            continue
        try:
            t = float(row[0])
        except ValueError:
            continue
        for i, cell in enumerate(row[1:len(names) + 1]):
            if cell:
                try:
                    vs[i].append(float(cell))
                    ts[i].append(t)
                except ValueError:
                    pass
    return {n: _sorted(ts[i], vs[i]) for i, n in enumerate(names) if ts[i]}


def _load_long(reader) -> Series:
    ts: dict[str, list[float]] = {}
    vs: dict[str, list[float]] = {}
    for row in reader:
        if len(row) < 3 or row[1] == "log":
            continue
        try:
            t, v = float(row[0]), float(row[2])
        except ValueError:
            continue
        ts.setdefault(row[1], []).append(t)
        vs.setdefault(row[1], []).append(v)
    return {n: _sorted(ts[n], vs[n]) for n in ts}


def _sorted(t, v):
    t, v = np.asarray(t, float), np.asarray(v, float)
    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def joint(s: Series, *names: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Samples where all the named series have a value at the same timestamp: (t, N x k)."""
    if any(n not in s for n in names):
        return None
    t = s[names[0]][0]
    for n in names[1:]:
        t = np.intersect1d(t, s[n][0])
    if not len(t):
        return None
    cols = [s[n][1][np.searchsorted(s[n][0], t)] for n in names]
    return t, np.column_stack(cols)


# --------------------------------------------------------------------------- #
# Quaternions (scalar first, [w, x, y, z]), arrays of shape (N, 4)
# --------------------------------------------------------------------------- #
def qnorm(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qconj(q):
    return q * np.array([1, -1, -1, -1])


def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def qyaw(psi):
    psi = np.asarray(psi, float)
    return np.stack([np.cos(psi / 2), 0 * psi, 0 * psi, np.sin(psi / 2)], axis=-1)


def q_to_euler_deg(q):
    """Z-Y-X roll, pitch, yaw in degrees (as quatToEulerDeg in the dashboard / the firmware)."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees(np.stack([roll, pitch, yaw], axis=-1))


def rot_z(points, psi):
    """Rotate (N, 3) points about Z by psi (scalar or (N,)) radians."""
    c, s = np.cos(psi), np.sin(psi)
    x, y, z = points.T
    return np.column_stack([c * x - s * y, s * x + c * y, z])


def wrap_deg(a):
    return (np.asarray(a) + 180) % 360 - 180


# --------------------------------------------------------------------------- #
# Hops (from the estimator)
# --------------------------------------------------------------------------- #
@dataclass
class Hop:
    index: int
    t_launch: float     # first sample of the burn (PosE/N/U leaves 0)
    t_cutoff: float     # Airborne 0 -> 1
    flight_time: float  # predicted, from FlightTime (nan if missing)

    @property
    def t_end(self):
        ft = self.flight_time if np.isfinite(self.flight_time) else 1.0
        return self.t_cutoff + ft


@dataclass
class FFRun:
    """One play of the feedforward torque profile (teensy-lqr-feedforward firmware)."""
    index: int
    t_start: float      # profile t = 0 (freefall confirmed), from t - FF-t while active
    t_stop: float       # first FF-active = 0 sample after the start
    t_land: float       # Airborne 1 -> 0 after the start (nan if not recorded)
    duration: float     # torque-on time, FF-t held by the firmware after control stops (nan if unknown)


def nearest(s: Series, name: str, t: np.ndarray) -> np.ndarray:
    """Value of series `name` at the sample nearest in time to each t (lines of one print block
    can carry slightly different host timestamps, so exact matching is not used)."""
    ts, v = s[name]
    k = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    k -= (t - ts[k - 1]) < (ts[k] - t)
    return v[k]


def find_ff_runs(s: Series) -> list[FFRun]:
    if "FF-active" not in s or "FF-t" not in s or len(s["FF-t"][0]) < 2:
        return []
    ta, a = s["FF-active"]
    on = a >= 0.5
    rises = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
    runs = []
    for k in rises:
        off = np.flatnonzero(~on[k:])
        j = k + off[0] if len(off) else len(ta)
        t_act = ta[k:j]
        t_start = float(np.median(t_act - nearest(s, "FF-t", t_act)))
        t_stop = float(ta[j]) if j < len(ta) else float(ta[-1])
        duration = float(nearest(s, "FF-t", ta[j:j + 1])[0]) if j < len(ta) else np.nan
        t_land = np.nan
        if "Airborne" in s:
            tb, b = s["Airborne"]
            fall = np.flatnonzero((tb > t_start) & (b < 0.5))
            if len(fall):
                t_land = float(tb[fall[0]])
        runs.append(FFRun(len(runs) + 1, t_start, t_stop, t_land, duration))
    return runs


def add_euler_columns(s: Series):
    """Roll/Pitch/Yaw [deg] from q-w..q-z when the firmware did not print the euler channel."""
    if "Roll" in s:
        return
    if any(n not in s or not len(s[n][0]) for n in ("q-w", "q-x", "q-y", "q-z")):
        return
    tq = s["q-w"][0]
    Q = np.column_stack([s["q-w"][1]] + [nearest(s, n, tq) for n in ("q-x", "q-y", "q-z")])
    e = q_to_euler_deg(qnorm(Q))
    for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
        s[n] = (tq, e[:, i])


def find_hops(s: Series) -> list[Hop]:
    pos = joint(s, "PosE", "PosN", "PosU")
    if pos is None or "Airborne" not in s:
        return []
    tp, P = pos
    zero = np.linalg.norm(P, axis=1) < 1e-6
    ta, a = s["Airborne"]
    rises = np.flatnonzero((a[:-1] < 0.5) & (a[1:] >= 0.5)) + 1
    hops = []
    for k in rises:
        tc = ta[k]
        before = np.flatnonzero(zero & (tp < tc))
        if not len(before):
            continue
        i = before[-1] + 1                     # first sample after the last resting one
        if i >= len(tp) or tc - tp[i] > 2.0:   # no burn found just before the cutoff
            continue
        ft = np.nan
        if "FlightTime" in s:
            tf, vf = s["FlightTime"]
            j = np.searchsorted(tf, tc + 0.05)
            if j < len(tf) and tf[j] - tc < 0.5:
                ft = vf[j]
        hops.append(Hop(len(hops) + 1, tp[i], tc, ft))
    return hops


# --------------------------------------------------------------------------- #
# Vicon alignment
# --------------------------------------------------------------------------- #
REST_WINDOW_S = 0.15
REST_TOL_M = 0.005
REST_SEARCH_S = 2.0
OFFSET_AVG_S = 0.3
SEGMENT_PRE_S = 2.5
YAW_RESET_DEG = 10.0
REF_LEVEL_TOL_DEG = 0.5   # q_e counts as live when the q_ref it implies is this close to level


def vicon_rest_before(tv, pv, tL) -> int:
    """Last Vicon frame at or before tL that has been still for REST_WINDOW_S (dashboard rule)."""
    iL = np.searchsorted(tv, tL, side="right") - 1
    if iL < 0:
        return 0
    k = iL
    while k >= 0 and tv[iL] - tv[k] <= REST_SEARCH_S:
        if k < iL and tv[k + 1] - tv[k] > 0.25:
            break
        j0 = np.searchsorted(tv, tv[k] - REST_WINDOW_S)
        win = slice(j0, k + 1)
        if j0 > 0 and np.all(np.diff(tv[win]) <= 0.25) and \
                np.all(np.linalg.norm(pv[win] - pv[k], axis=1) <= REST_TOL_M):
            return k
        k -= 1
    return iL


@dataclass
class Alignment:
    t_start: float           # valid from this time (inclusive)
    origin: np.ndarray       # Vicon position subtracted [m]
    q_off: np.ndarray        # Vicon world -> ENU rotation (quaternion)
    yaw_off_deg: float
    label: str


def heading_offset(s: Series, t_a: float, t_b: float) -> tuple[np.ndarray, float] | None:
    """Mean rotation q_IMU (x) q_vicon^-1 over [t_a, t_b]: full quaternion and its heading [deg]."""
    qi = joint(s, "q-w", "q-x", "q-y", "q-z")
    qv = joint(s, "ViconQw", "ViconQx", "ViconQy", "ViconQz")
    if qi is None or qv is None:
        return None
    ti, Qi = qi
    tv, Qv = qv
    m = (ti >= t_a) & (ti <= t_b)
    if m.sum() < 1:   # widen to the nearest IMU sample
        m = np.zeros_like(ti, bool)
        m[np.argmin(np.abs(ti - t_b))] = True
    ti, Qi = ti[m], qnorm(Qi[m])
    j = np.clip(np.searchsorted(tv, ti), 1, len(tv) - 1)
    j -= (ti - tv[j - 1]) < (tv[j] - ti)
    ok = np.abs(tv[j] - ti) < 0.05
    if not ok.any():
        return None
    D = qmul(Qi[ok], qconj(qnorm(Qv[j[ok]])))
    D *= np.where(D[:, :1] < 0, -1, 1)   # same hemisphere before averaging
    D = qnorm(D.mean(axis=0, keepdims=True))[0]
    return D, float(q_to_euler_deg(D)[2])


def build_alignments(s: Series, hops: list[Hop], args) -> list[Alignment]:
    tv, pv = joint(s, "ViconX", "ViconY", "ViconZ")
    fixed = args.yaw_offset

    def make(t_start, t_ref, label):
        i0 = vicon_rest_before(tv, pv, t_ref)
        origin = pv[i0]
        if fixed is not None:
            yaw = fixed
            q_off = qyaw(np.radians(yaw))
        else:
            h = heading_offset(s, tv[i0] - OFFSET_AVG_S, tv[i0])
            if h is None:
                print(f"{label}: no IMU + Vicon attitude at t={tv[i0]:.2f}, using heading offset 0", file=sys.stderr)
                yaw, q_off = 0.0, qyaw(0.0)
            else:
                q_full, yaw = h
                q_off = q_full if args.att_align == "full" else qyaw(np.radians(yaw))
        return Alignment(t_start, origin, q_off, yaw, label)

    if args.align == "none":
        return [Alignment(-np.inf, np.zeros(3), qyaw(0.0), 0.0, "none")]
    if args.align == "global" or not hops:
        if args.align == "hop":
            print("no hops found, aligning once (--align global)", file=sys.stderr)
        t_ref = args.align_at
        if t_ref is None:   # first moment with both Vicon and IMU attitude
            t_ref = tv[0]
            if "q-w" in s:
                t_ref = max(tv[0], s["q-w"][0][0]) + OFFSET_AVG_S
        return [make(-np.inf, t_ref, f"global @ {t_ref:.2f} s")]

    out = []
    for k, h in enumerate(hops):
        if h.t_launch < tv[0] - 0.25 or h.t_launch > tv[-1]:
            continue   # no Vicon at this launch
        t_start = -np.inf if not out else h.t_launch - SEGMENT_PRE_S
        out.append(make(t_start, h.t_launch, f"hop {h.index}"))
    if not out:
        print("no hop has Vicon data at its launch, aligning once (--align global)", file=sys.stderr)
        return [make(-np.inf, tv[0] + OFFSET_AVG_S, "global")]
    return add_heading_resets(s, out, fixed is None, args.att_align)


def add_heading_resets(s: Series, aligns: list[Alignment], estimate: bool, att_align: str) -> list[Alignment]:
    """The firmware can reset the IMU heading (Yaw jumps by more than YAW_RESET_DEG between two
    samples). Re-estimate the heading offset just after each reset; the position origin stays."""
    if not estimate or "Yaw" not in s:
        return aligns
    ty, y = s["Yaw"]
    k = np.flatnonzero((np.abs(wrap_deg(np.diff(y))) > YAW_RESET_DEG) & (np.diff(ty) < 0.1)) + 1
    out = list(aligns)
    for tj in ty[k]:
        cur = max((a for a in out if a.t_start <= tj), key=lambda a: a.t_start, default=out[0])
        h = heading_offset(s, tj + 0.05, tj + 0.05 + OFFSET_AVG_S)
        if h is None:
            continue
        q_full, yaw = h
        q_off = q_full if att_align == "full" else qyaw(np.radians(yaw))
        out.append(Alignment(tj, cur.origin, q_off, yaw, f"{cur.label.split(' +')[0]} + IMU heading reset"))
    return sorted(out, key=lambda a: a.t_start)


def apply_vicon_latency(s: Series):
    """Move every Vicon* sample back by ViconLatencyMs: the Pi stamps UDP frames on arrival, and
    frames that Vicon delivers late arrive in bursts 1-2 ms apart. Minus the latency they are evenly spaced."""
    if "ViconLatencyMs" not in s:
        return
    tl, lat = s["ViconLatencyMs"]
    for n in [n for n in s if n.startswith("Vicon")]:
        t, v = s[n]
        t = t - np.interp(t, tl, lat) / 1000.0
        s[n] = _sorted(t, v)


def local_slope(t, p, width):
    """d p / d t by a least-squares line over +-width/2 around each sample (not across gaps > 0.1 s).

    The timestamps are taken on the Pi, so some jitter remains even after the latency correction;
    a fit over a time window is much less noisy than sample-to-sample differences."""
    run = np.cumsum(np.r_[0, np.diff(t) > 0.1])            # run id per sample
    lo = np.searchsorted(t, t - width / 2)
    hi = np.searchsorted(t, t + width / 2, side="right")
    run_start = np.searchsorted(run, run, side="left")
    run_end = np.searchsorted(run, run, side="right")
    lo, hi = np.maximum(lo, run_start), np.minimum(hi, run_end)
    tc = t - t[0]

    def csum(x):
        return np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])

    S1 = (hi - lo).astype(float)
    St, Stt = csum(tc), csum(tc * tc)
    St, Stt = St[hi] - St[lo], Stt[hi] - Stt[lo]
    Sp, Stp = csum(p), csum(tc[:, None] * p)
    Sp, Stp = Sp[hi] - Sp[lo], Stp[hi] - Stp[lo]
    den = S1 * Stt - St * St
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (S1[:, None] * Stp - St[:, None] * Sp) / den[:, None]
    v[(S1 < 3) | (den <= 1e-12)] = np.nan
    return v


def add_vicon_columns(s: Series, aligns: list[Alignment], vel_window: float):
    pos = joint(s, "ViconX", "ViconY", "ViconZ")
    if pos is None:
        return
    tv, pv = pos
    starts = np.array([a.t_start for a in aligns])
    seg = np.clip(np.searchsorted(starts, tv, side="right") - 1, 0, len(aligns) - 1)
    origin = np.array([a.origin for a in aligns])[seg]
    q_off = np.array([a.q_off for a in aligns])[seg]
    yaw = np.radians([a.yaw_off_deg for a in aligns])[seg]

    p = rot_z(pv - origin, yaw)
    for i, n in enumerate("ENU"):
        s[f"Vicon{n}"] = (tv, p[:, i])
    s["ViconYawOffset"] = (tv, np.degrees(yaw))

    # velocity: differentiate in the Vicon frame (continuous across alignment changes), then rotate
    v = rot_z(local_slope(tv, pv, vel_window), yaw)
    for i, n in enumerate("ENU"):
        s[f"ViconVel{n}"] = (tv, v[:, i])

    att = joint(s, "ViconQw", "ViconQx", "ViconQy", "ViconQz")
    if att is None:
        return
    ta, qv = att
    seg = np.clip(np.searchsorted(starts, ta, side="right") - 1, 0, len(aligns) - 1)
    qe = qnorm(qmul(np.array([a.q_off for a in aligns])[seg], qnorm(qv)))
    # q and -q are the same rotation: use the sign of the IMU quaternion closest in time, so the
    # components can be compared on one plot
    imu = joint(s, "q-w", "q-x", "q-y", "q-z")
    if imu is not None:
        ti, qi = imu
        k = np.clip(np.searchsorted(ti, ta), 0, len(ti) - 1)
        qe *= np.where(np.sum(qe * qi[k], axis=1, keepdims=True) < 0, -1, 1)
    else:
        qe *= np.where(qe[:, :1] < 0, -1, 1)
    for i, n in enumerate("wxyz"):
        s[f"Vicon-q-{n}"] = (ta, qe[:, i])
    e = q_to_euler_deg(qe)
    for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
        s[f"Vicon{n}"] = (ta, e[:, i])

    imu = joint(s, "q-w", "q-x", "q-y", "q-z")
    if imu is None:
        return
    ti, qi = imu
    j = np.clip(np.searchsorted(ta, ti), 1, len(ta) - 1)
    j -= (ti - ta[j - 1]) < (ta[j] - ti)
    ok = (np.abs(ta[j] - ti) < 0.05) & (ti >= ta[0]) & (ti <= ta[-1])
    if not ok.any():
        return
    err = qmul(qconj(qe[j[ok]]), qnorm(qi[ok]))   # Vicon -> IMU body rotation
    err *= np.where(err[:, :1] < 0, -1, 1)
    s["AttErr"] = (ti[ok], np.degrees(2 * np.arccos(np.clip(err[:, 0], -1, 1))))
    ee = q_to_euler_deg(err)
    for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
        s[f"AttErr{n}"] = (ti[ok], ee[:, i])


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def add_qe_columns(s: Series):
    """Euler angles of the LQR error quaternion q_e = conj(q_ref) (x) q, and of q_ref itself."""
    qe = joint(s, "qe-x", "qe-y", "qe-z")
    if qe is None:
        return
    te, v = qe
    w = np.sqrt(np.clip(1 - np.sum(v * v, axis=1), 0, 1))[:, None]
    Qe = qnorm(np.hstack([w, v]))

    # The firmware only updates q_e while the controller runs (controlActive) and otherwise keeps
    # printing the last value. A sample is live when q = q_ref (x) q_e holds:
    #  * newer firmware prints q_ref (qref-w..z): check that directly;
    #  * otherwise rebuild q_ref = q (x) conj(q_e). q_ref is always level (yaw only,
    #    captureReferenceAttitude()), so it is level for a live sample and tilted for a held q_e.
    imu = joint(s, "q-w", "q-x", "q-y", "q-z")
    live = np.ones(len(te), bool)
    t = qref = q_at = None
    if imu is not None:
        ti, qi = imu
        logged = joint(s, "qref-w", "qref-x", "qref-y", "qref-z")
        if logged is not None:
            tr, qr_log = logged
            common = np.intersect1d(np.intersect1d(te, ti), tr)
            qr = qnorm(qr_log[np.searchsorted(tr, common)])
        else:
            common = np.intersect1d(te, ti)    # printed in the same telemetry line
        ie, ii = np.searchsorted(te, common), np.searchsorted(ti, common)
        q_c = qnorm(qi[ii])
        if logged is not None:
            d = np.abs(np.sum(qmul(qr, Qe[ie]) * q_c, axis=1))
            ok = np.degrees(2 * np.arccos(np.clip(d, -1, 1))) < REF_LEVEL_TOL_DEG
        else:
            qr = qnorm(qmul(q_c, qconj(Qe[ie])))
            ok = np.degrees(2 * np.arcsin(np.clip(np.hypot(qr[:, 1], qr[:, 2]), 0, 1))) < REF_LEVEL_TOL_DEG
        # The firmware commands exactly zero torque while the controller is off, so with the torque
        # logged, a held q_e can't pass for live while the robot happens to sit still.
        tau = joint(s, "LQR-tau-x", "LQR-tau-y", "LQR-tau-z")
        if tau is not None:
            tt, tv = tau
            k = np.clip(np.searchsorted(tt, common), 0, len(tt) - 1)
            ok &= (tt[k] == common) & np.any(tv[k] != 0, axis=1)
        qr *= np.where(qr[:, :1] < 0, -1, 1)
        live = np.zeros(len(te), bool)
        live[ie[ok]] = True
        t, qref, q_at = common[ok], qr[ok], q_c[ok]

    e = q_to_euler_deg(Qe)
    e[~live] = np.nan
    for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
        s[f"Qe{n}"] = (te, e[:, i])
    if t is None or not len(t):
        return
    # Commanded attitude: q_cmd = q_ref (x) r, with r = [r-x, r-y, r-z] the reference for q_e (lqr_ref
    # channel, reference-tracker firmware). Without those columns r = 0, i.e. q_ref itself.
    qcmd = qref
    rr = joint(s, "r-x", "r-y", "r-z")
    if rr is not None:
        tr, rv = rr
        j = np.searchsorted(tr, t, side="right") - 1          # last r printed at or before t
        r = np.where((j >= 0)[:, None], rv[np.maximum(j, 0)], 0.0)
        rq = np.hstack([np.sqrt(np.clip(1 - np.sum(r * r, axis=1), 0, 1))[:, None], r])
        qcmd = qnorm(qmul(qref, rq))
    e = q_to_euler_deg(qcmd)
    for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
        s[f"Ref{n}"] = (t, e[:, i])
    # Tracking error: attitude relative to the commanded one, conj(q_cmd) (x) q (body axes)
    err = qmul(qconj(qcmd), q_at)
    err *= np.where(err[:, :1] < 0, -1, 1)
    e = q_to_euler_deg(err)
    for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
        s[f"TrackErr{n}"] = (t, e[:, i])

    vic = joint(s, "Vicon-q-w", "Vicon-q-x", "Vicon-q-y", "Vicon-q-z")
    if vic is None:
        return
    tv, qv = vic
    k = np.clip(np.searchsorted(t, tv, side="right") - 1, 0, len(t) - 1)   # latest q_ref
    k1 = np.minimum(k + 1, len(t) - 1)
    jump = np.abs(qmul(qconj(qref[k]), qref[k1])[:, 0]) < np.cos(np.radians(1.0) / 2)
    # only while the controller is running, and not across a q_ref change (IMU heading reset)
    ok = (tv >= t[0]) & (tv - t[k] < 0.05) & ~jump
    if not ok.any():
        return
    for name, base in (("ViconQe", qref), ("ViconTrackErr", qcmd)):
        qve = qmul(qconj(base[k[ok]]), qv[ok])
        qve *= np.where(qve[:, :1] < 0, -1, 1)
        e = q_to_euler_deg(qve)
        for i, n in enumerate(["Roll", "Pitch", "Yaw"]):
            s[f"{name}{n}"] = (tv[ok], e[:, i])


# Reaction wheels (firmware ODRIVE_FOR_AXIS / WHEEL_TORQUE_SIGN): body axis -> (ODrive, sign of its
# positive rotation along that axis). ODrive velocity is in turns/s.
WHEEL_FOR_AXIS = {"x": ("odrv1", -1.0), "y": ("odrv2", 1.0), "z": ("odrv0", -1.0)}


def add_wheel_columns(s: Series):
    """WheelX/Y/Z: reaction wheel speed about each body axis [rpm], from odrvN-vel [turns/s]."""
    for a, (od, sign) in WHEEL_FOR_AXIS.items():
        if f"{od}-vel" in s:
            t, v = s[f"{od}-vel"]
            s[f"Wheel{a.upper()}"] = (t, sign * 60.0 * v)


def add_body_rate_columns(s: Series):
    """Body rates [deg/s]: BodyRateX/Y/Z from the gyro, QBodyRateX/Y/Z from the attitude quaternion.

    Newer firmware prints the live gyro as GyroX..Z [rad/s] at all times; that is used when present.

    Older firmware prints omega-x..z from the LQR state, which it only updates while the controller
    runs: gyro samples outside control (torque exactly zero) that repeat the previous value exactly
    are stale and hidden. A live gyro never repeats on all three axes, so firmware that always
    prints the gyro keeps its full trace.
    The quaternion rate, w = 2 vec(conj(q_k) (x) q_k+1) / dt, covers the whole recording; IMU
    samples that repeat the previous attitude (frozen output) are skipped."""
    gyro = joint(s, "GyroX", "GyroY", "GyroZ")
    w = gyro if gyro is not None else joint(s, "omega-x", "omega-y", "omega-z")
    if w is not None:
        tw, wv = w
        wv = np.degrees(wv)
        tau = joint(s, "LQR-tau-x", "LQR-tau-y", "LQR-tau-z")
        if tau is not None and gyro is None:
            tt, tv = tau
            k = np.clip(np.searchsorted(tt, tw), 0, len(tt) - 1)
            off = ~((tt[k] == tw) & np.any(tv[k] != 0, axis=1))
            held = np.concatenate([[True], np.all(np.diff(wv, axis=0) == 0, axis=1)])
            wv[off & held] = np.nan
        for i, a in enumerate("XYZ"):
            s[f"BodyRate{a}"] = (tw, wv[:, i])
    q = joint(s, "q-w", "q-x", "q-y", "q-z")
    if q is not None and len(q[0]) > 2:
        tq, Q = q[0], qnorm(q[1])
        keep = np.concatenate([[True], np.any(np.diff(Q, axis=0) != 0, axis=1)])
        tq, Q = tq[keep], Q[keep]
        d = qmul(qconj(Q[:-1]), Q[1:])
        d *= np.where(d[:, :1] < 0, -1, 1)
        dt = np.diff(tq)
        ok = dt > 0
        rate = np.degrees(2 * d[ok, 1:] / dt[ok, None])
        tm = 0.5 * (tq[:-1] + tq[1:])[ok]
        for i, a in enumerate("XYZ"):
            s[f"QBodyRate{a}"] = (tm, rate[:, i])


def controlled_axes(s: Series) -> list[str]:
    """Axes the controller acted on: non-zero reference r or torque. All three if that cannot be told."""
    axes = []
    for ax, (r, tau) in zip(["Roll", "Pitch", "Yaw"], [("r-x", "LQR-tau-x"), ("r-y", "LQR-tau-y"), ("r-z", "LQR-tau-z")]):
        vals = [s[n][1] for n in (r, tau) if n in s]
        if not vals or any(np.nanmax(np.abs(v)) > 0 for v in vals):
            axes.append(ax)
    return axes or ["Roll", "Pitch", "Yaw"]


def resolve(s: Series, pattern: str) -> list[str]:
    pattern = pattern.strip()
    if pattern in s:
        return [pattern]
    hits = [n for n in s if fnmatch.fnmatchcase(n, pattern)]
    if not hits:   # tolerate missing hyphens (q-w / qw, omega-x / omegax) and case
        key = pattern.replace("-", "").lower()
        hits = [n for n in s if fnmatch.fnmatchcase(n.replace("-", "").lower(), key)]
    return hits


def window(t, v, t0, t1):
    m = (t >= t0) & (t <= t1)
    return t[m], v[m]


def plot_line(ax, s, name, t0, t1, **kw):
    if name not in s:
        return False
    t, v = window(*s[name], t0, t1)
    if not len(t):
        return False
    # break the line at gaps so separated data is not joined
    gap = np.flatnonzero(np.diff(t) > 0.5)
    if len(gap):
        t = np.insert(t, gap + 1, np.nan)
        v = np.insert(v, gap + 1, np.nan)
    ax.plot(t, v, label=name, **kw)
    return True


STYLE = {   # estimator solid, Vicon dashed in a matching colour family
    "est": dict(lw=1.4),
    "pred": dict(lw=1.2, ls=":"),
    "ref": dict(lw=1.6, ls="-.", alpha=0.9),
    "vicon": dict(lw=1.2, ls="--"),
}


def mark_hops(ax, hops, t0, t1):
    for h in hops:
        if t0 <= h.t_launch <= t1:
            ax.axvline(h.t_launch, color="0.6", lw=0.8, ls=":")
        if t0 <= h.t_cutoff <= t1:
            ax.axvspan(h.t_cutoff, min(h.t_end, t1), color="C7", alpha=0.08, lw=0)


TICK_S = None   # set from --tick
TAU_MAX_NM = 0.49   # torque limit in the firmware (TAU_MAX_NM), set from --tau-max


def set_time_ticks(ax, t0, t1):
    """1 s ticks on the time axis; for long windows a coarser 'nice' step with at most ~60 ticks,
    for windows under 5 s a finer one (0.1 s for a ~1 s window)."""
    from matplotlib.ticker import MultipleLocator
    step = TICK_S or 1.0
    if TICK_S is None and t1 - t0 > 60:
        step = niceish_step((t1 - t0) / 60)
    elif TICK_S is None and t1 - t0 < 5:
        step = niceish_step((t1 - t0) / 15)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    n = (t1 - t0) / step
    if n > 30:
        ax.tick_params(axis="x", labelsize=7)


def niceish_step(raw):
    mag = 10 ** np.floor(np.log10(raw))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)


def finish_axes(fig, axes, title, hops, t0, t1):
    for ax in axes:
        mark_hops(ax, hops, t0, t1)
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8, ncol=3, framealpha=0.7)
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(t0, t1)
    set_time_ticks(axes[-1], t0, t1)
    fig.suptitle(title)
    fig.align_ylabels(axes)


def fig_columns(plt, s, groups, t0, t1, hops, title):
    fig, axes = plt.subplots(len(groups), 1, sharex=True, squeeze=False, figsize=(12, 2.4 * len(groups) + 1))
    axes = axes[:, 0]
    for ax, names in zip(axes, groups):
        for n in names:
            kw = STYLE["vicon"] if n.startswith("Vicon") else STYLE["pred"] if n.startswith("Pred") else STYLE["est"]
            plot_line(ax, s, n, t0, t1, **kw)
    finish_axes(fig, axes, title, hops, t0, t1)
    fig.tight_layout()
    return fig


def fig_triplet(plt, s, rows, ylabel, t0, t1, hops, title):
    """rows: list of (axis name, [(column, style, colour)][, options]); options may hold
    'unit' (replaces ylabel for that row) and 'hlines' (values drawn as dashed limit lines)."""
    fig, axes = plt.subplots(len(rows), 1, sharex=True, squeeze=False,
                             figsize=(12, 7.5 if len(rows) == 3 else 1.2 + 2.3 * len(rows)))
    axes = axes[:, 0]
    for ax, row in zip(axes, rows):
        axname, cols = row[0], row[1]
        opt = row[2] if len(row) > 2 else {}
        for n, style, color in cols:
            plot_line(ax, s, n, t0, t1, color=color, **STYLE[style])
        for i, h in enumerate(opt.get("hlines", [])):
            ax.axhline(h, color="0.4", lw=1, ls="--", label=opt.get("hline_label") if i == 0 else None)
        ax.set_ylabel(f"{axname} {opt.get('unit', ylabel)}")
    finish_axes(fig, axes, title, hops, t0, t1)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))   # room for the title
    return fig


def fig_trajectory(plt, s, hops, t0, t1, title):
    """Per hop: launch -> landing, estimator (burn + prediction) vs Vicon, in 3D and top view."""
    shown = [h for h in hops if h.t_end >= t0 and h.t_launch <= t1]
    if not shown:
        return None
    fig = plt.figure(figsize=(13, 6))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    for k, h in enumerate(shown):
        c = f"C{k % 10}"
        a, b = h.t_launch - 0.05, h.t_end + 0.6
        lab = f"hop {h.index}"
        pos = joint(s, "PosE", "PosN", "PosU")
        pred = joint(s, "PredE", "PredN", "PredU")
        est = []
        if pos is not None:
            t, P = pos
            m = (t >= a) & (t <= h.t_cutoff)
            est.append(P[m])
        if pred is not None:
            t, P = pred
            m = (t >= h.t_cutoff) & (t <= h.t_end)
            if m.any():
                P = P[m]
                P = P[np.r_[True, P[1:, 2] >= 0]]   # stop at the ground
                est.append(P)
        if est:
            E = np.vstack([np.zeros((1, 3))] + est)
            ax3.plot(*E.T, color=c, lw=1.6, label=f"{lab} estimate")
            ax2.plot(E[:, 0], E[:, 1], color=c, lw=1.6, label=f"{lab} estimate")
            ax2.plot(E[-1, 0], E[-1, 1], "x", color=c, ms=8)
        vic = joint(s, "ViconE", "ViconN", "ViconU")
        if vic is not None:
            t, V = vic
            m = (t >= a - 0.5) & (t <= b)
            if m.any():
                V = V[m]
                ax3.plot(*V.T, color=c, lw=1.2, ls="--", label=f"{lab} Vicon")
                ax2.plot(V[:, 0], V[:, 1], color=c, lw=1.2, ls="--", label=f"{lab} Vicon")
                ax2.plot(V[-1, 0], V[-1, 1], "o", color=c, ms=4, mfc="none")
    ax3.set_xlabel("E [m]"); ax3.set_ylabel("N [m]"); ax3.set_zlabel("U [m]")
    _equal_3d(ax3)
    ax2.set_xlabel("E [m]"); ax2.set_ylabel("N [m]")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, alpha=0.3)
    ax2.plot(0, 0, "k+", ms=10)
    ax2.legend(fontsize=8, loc="best")
    ax2.set_title("top view (x: predicted landing, o: Vicon end)", fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _equal_3d(ax):
    lims = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    c, r = lims.mean(axis=1), (lims[:, 1] - lims[:, 0]).max() / 2
    ax.set_xlim3d(c[0] - r, c[0] + r)
    ax.set_ylim3d(c[1] - r, c[1] + r)
    ax.set_zlim3d(max(lims[2, 0], c[2] - r), max(lims[2, 0], c[2] - r) + 2 * r)


def mark_control(fig, tr, hops, t0, t1):
    """Shade the control span (green) and the propulsion phases (orange) when the window is wider."""
    if not len(tr) or not (t0 < tr[0] or t1 > tr[-1]):
        return
    burns = [h for h in hops if h.t_cutoff > t0 and h.t_launch < t1]
    for i, ax in enumerate(fig.axes):
        ax.axvspan(tr[0], tr[-1], color="C2", alpha=0.08, lw=0, label="control active" if i == 0 else None)
        for j, h in enumerate(burns):          # propulsion: launch to cutoff
            ax.axvspan(h.t_launch, h.t_cutoff, color="C1", alpha=0.12, lw=0,
                       label="propulsion" if i == 0 and j == 0 else None)
    fig.axes[0].legend(loc="upper left", fontsize=8, ncol=4, framealpha=0.7)


FIGURES = ["feedforward", "ff-states", "tracking", "tracking-all", "position", "velocity", "attitude", "reference", "qe",
           "trajectory"]


def fig_feedforward(plt, s, runs, t0, t1, title):
    """Open-loop response: commanded torque, body rate, wheel speed and attitude, one colour per
    body axis; the profile span shaded green, freefall until landing grey."""
    col = {"x": "C0", "y": "C3", "z": "C4"}
    rows = [("torque", [(f"FF-tau-{a}", "est", col[a]) for a in "xyz"],
             {"unit": "[Nm]", "hlines": [TAU_MAX_NM, -TAU_MAX_NM], "hline_label": f"limit ±{TAU_MAX_NM:g} Nm"})]
    if any(f"BodyRate{a.upper()}" in s for a in "xyz"):
        rows.append(("body rate", [(f"BodyRate{a.upper()}", "est", col[a]) for a in "xyz"], {"unit": "[deg/s]"}))
    if any(f"Wheel{a.upper()}" in s for a in "xyz"):
        rows.append(("wheel speed", [(f"Wheel{a.upper()}", "est", col[a]) for a in "xyz"], {"unit": "[rpm]"}))
    if "Roll" in s:
        rows.append(("attitude", [(n, "est", col[a]) for n, a in zip(["Roll", "Pitch", "Yaw"], "xyz")],
                     {"unit": "[deg]"}))
    fig = fig_triplet(plt, s, rows, "", t0, t1, [], title)
    for i, ax in enumerate(fig.axes):
        for j, r in enumerate(runs):
            if r.t_stop < t0 or r.t_start > t1:
                continue
            ax.axvspan(r.t_start, r.t_stop, color="C2", alpha=0.12, lw=0,
                       label="profile" if i == 0 and j == 0 else None)
            if np.isfinite(r.t_land):
                ax.axvspan(r.t_stop, r.t_land, color="C7", alpha=0.10, lw=0,
                           label="freefall, no torque" if i == 0 and j == 0 and r.t_land > r.t_stop else None)
                ax.axvline(r.t_land, color="0.4", lw=0.8, ls=":")
    fig.axes[0].legend(loc="upper left", fontsize=8, ncol=5, framealpha=0.7)
    return fig


def fig_ff_states(plt, s, runs, t0, t1, title):
    """Commanded torque on top, then the 10 model states one per panel: attitude quaternion
    q = [w, x, y, z], body rate omega [rad/s] (gyro) and wheel speed [rad/s] about the body axes."""
    s = dict(s)
    for a in "XYZ":
        if f"Wheel{a}" in s:
            t, v = s[f"Wheel{a}"]
            s[f"WheelRate{a}"] = (t, v * 2 * np.pi / 60)
    col = {"x": "C0", "y": "C3", "z": "C4"}
    rows = [("torque [Nm]", [(f"FF-tau-{a}", col[a], f"τ_{a}") for a in "xyz"])]
    rows += [(f"q_{c}", [(f"q-{c}", "C1" if c == "w" else col[c], None)]) for c in "wxyz"]
    rows += [(f"ω_{a} [rad/s]", [(f"Gyro{a.upper()}", col[a], None)]) for a in "xyz"]
    rows += [(f"Ω_{a} [rad/s]", [(f"WheelRate{a.upper()}", col[a], None)]) for a in "xyz"]
    rows = [r for r in rows if any(n in s for n, _, _ in r[1])]
    t1 = min(t1, max(s[n][0][-1] for r in rows for n, _, _ in r[1] if n in s))   # no empty tail
    fig, axes = plt.subplots(len(rows), 1, sharex=True, squeeze=False, figsize=(10, 1.0 + 1.45 * len(rows)))
    axes = axes[:, 0]
    for ax, (label, cols) in zip(axes, rows):
        for n, color, lab in cols:
            plot_line(ax, s, n, t0, t1, color=color, **STYLE["est"])
            if lab:
                ax.lines[-1].set_label(lab)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(True, alpha=0.3)
        for j, r in enumerate(runs):
            if r.t_stop < t0 or r.t_start > t1:
                continue
            if r.t_start <= t0 + 0.02 and r.t_stop >= t1 - 0.02:   # torque on the whole window
                continue
            ax.axvspan(r.t_start, r.t_stop, color="C2", alpha=0.12, lw=0,
                       label="torque on" if ax is axes[0] and j == 0 else None)
    axes[0].axhline(TAU_MAX_NM, color="0.4", lw=1, ls="--", label=f"limit ±{TAU_MAX_NM:g} Nm")
    axes[0].axhline(-TAU_MAX_NM, color="0.4", lw=1, ls="--")
    axes[0].legend(loc="upper left", fontsize=8, ncol=5, framealpha=0.7)
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(t0, t1)
    set_time_ticks(axes[-1], t0, t1)
    fig.suptitle(title)
    fig.align_ylabels(axes)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    return fig


def overview(plt, s, hops, t0, t1, tag, which=None, axes=None, runs=()):
    """The standard figures; which: names from FIGURES to draw (None = all that have data)."""
    want = (lambda n: True) if not which else (lambda n: n in which)
    rpy = ["Roll", "Pitch", "Yaw"]
    figs = []
    if want("feedforward") and any(f"FF-tau-{a}" in s for a in "xyz"):
        figs.append(("feedforward", fig_feedforward(plt, s, runs, t0, t1,
                                                    f"Feedforward torque profile, open-loop response{tag}")))
    if want("ff-states") and any(f"FF-tau-{a}" in s for a in "xyz"):
        figs.append(("ff_states", fig_ff_states(plt, s, runs, t0, t1,
                                                f"Feedforward torque profile and the 10 states{tag}")))
    if want("tracking") and "RefRoll" in s:
        axes = axes or controlled_axes(s)
        tr = s["RefYaw"][0]
        for n in axes:                          # one figure per axis
            a = "xyz"[rpy.index(n)]
            rows = [(n, [(n, "est", "C0"), (f"Vicon{n}", "vicon", "C3"), (f"Ref{n}", "ref", "k")]),
                    (f"{n} error", [(f"TrackErr{n}", "est", "C0"), (f"ViconTrackErr{n}", "vicon", "C3")])]
            A = a.upper()
            if f"BodyRate{A}" in s or f"QBodyRate{A}" in s:   # gyro (control only) + from attitude
                rows.append((f"body rate {a}", [(f"BodyRate{A}", "est", "C0")], {"unit": "[deg/s]"}))
            if f"LQR-tau-{a}" in s:
                rows.append((f"{n} torque", [(f"LQR-tau-{a}", "est", "C2")],
                             {"unit": "[Nm]", "hlines": [TAU_MAX_NM, -TAU_MAX_NM],
                              "hline_label": f"limit ±{TAU_MAX_NM:g} Nm"}))
            if f"Wheel{A}" in s:
                rows.append((f"wheel {a}", [(f"Wheel{A}", "est", "C5")], {"unit": "[rpm]"}))
            fig = fig_triplet(plt, s, rows, "[deg]", t0, t1, [],   # no hop shading
                              f"Reference tracking, {n.lower()}: attitude vs q_ref*r, error = conj(q_ref*r) q{tag}")
            mark_control(fig, tr, hops, t0, t1)
            figs.append((f"tracking_{n.lower()}", fig))
    if want("tracking-all") and "RefRoll" in s:
        # All axes in one figure: one row per quantity, one colour per axis (reference dash-dotted)
        axes = axes or ["Roll", "Pitch", "Yaw"]
        col = {"Roll": "C0", "Pitch": "C3", "Yaw": "C4"}
        xyz = {n: "xyz"[rpy.index(n)] for n in axes}
        rows = [("attitude", [c for n in axes for c in ((n, "est", col[n]), (f"Ref{n}", "ref", col[n]))]),
                ("error", [(f"TrackErr{n}", "est", col[n]) for n in axes])]
        if any(f"BodyRate{xyz[n].upper()}" in s for n in axes):
            rows.append(("body rate", [(f"BodyRate{xyz[n].upper()}", "est", col[n]) for n in axes],
                         {"unit": "[deg/s]"}))
        if any(f"LQR-tau-{xyz[n]}" in s for n in axes):
            rows.append(("torque", [(f"LQR-tau-{xyz[n]}", "est", col[n]) for n in axes],
                         {"unit": "[Nm]", "hlines": [TAU_MAX_NM, -TAU_MAX_NM],
                          "hline_label": f"limit ±{TAU_MAX_NM:g} Nm"}))
        if any(f"Wheel{xyz[n].upper()}" in s for n in axes):
            rows.append(("wheel speed", [(f"Wheel{xyz[n].upper()}", "est", col[n]) for n in axes],
                         {"unit": "[rpm]"}))
        fig = fig_triplet(plt, s, rows, "[deg]", t0, t1, [],
                          f"Reference tracking, {', '.join(a.lower() for a in axes)}{tag}")
        mark_control(fig, s["RefYaw"][0], hops, t0, t1)
        figs.append(("tracking_all", fig))
    if want("position") and "PosE" in s:
        rows = [(n, [(f"Pos{n}", "est", "C0"), (f"Pred{n}", "pred", "C1"), (f"Vicon{n}", "vicon", "C3")]) for n in "ENU"]
        figs.append(("position", fig_triplet(plt, s, rows, "[m]", t0, t1, hops, f"Position, ENU from launch{tag}")))
    if want("velocity") and "VelE" in s:
        rows = [(n, [(f"Vel{n}", "est", "C0"), (f"ViconVel{n}", "vicon", "C3")]) for n in "ENU"]
        figs.append(("velocity", fig_triplet(plt, s, rows, "[m/s]", t0, t1, hops, f"Velocity{tag}")))
    if want("attitude") and "Roll" in s:
        rows = [(n, [(n, "est", "C0"), (f"Vicon{n}", "vicon", "C3"), (f"AttErr{n}", "pred", "C2")]) for n in rpy]
        figs.append(("attitude", fig_triplet(plt, s, rows, "[deg]", t0, t1, hops,
                                             f"Attitude (Z-Y-X Euler, body -> ENU){tag}")))
    if want("reference") and "RefRoll" in s:
        r = "r-x..z" if "r-x" in s else "r = 0 (r-x..z not recorded)"
        rows = [(n, [(n, "est", "C0"), (f"Vicon{n}", "vicon", "C3"), (f"Ref{n}", "ref", "k")]) for n in rpy]
        figs.append(("reference", fig_triplet(plt, s, rows, "[deg]", t0, t1, hops,
                                              f"Attitude vs reference q_ref*r, {r}; reference shown while the controller runs{tag}")))
    if want("qe") and "QeRoll" in s:
        rows = [(n, [(f"Qe{n}", "est", "C0"), (f"ViconQe{n}", "vicon", "C3")]) for n in rpy]
        figs.append(("qe", fig_triplet(plt, s, rows, "[deg]", t0, t1, hops,
                                       f"Error to the reference attitude, q_e = conj(q_ref) q (Z-Y-X Euler){tag}")))
    if want("trajectory"):
        f = fig_trajectory(plt, s, hops, t0, t1, f"Trajectories{tag}")
        if f is not None:
            figs.append(("trajectory", f))
    return figs


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="CSV from the dashboard (Export CSV or a recording)")
    ap.add_argument("-c", "--cols", action="append", metavar="A,B,...",
                    help="one subplot with these columns overlaid (wildcards allowed, e.g. 'Vicon*'); repeat for more subplots")
    ap.add_argument("--list", action="store_true", help="list the columns and hops, then exit")
    ap.add_argument("--run", type=int, metavar="N",
                    help="feedforward firmware: show profile run N (default 1); t = 0 at its start")
    ap.add_argument("--hop", type=int, help="only show hop N (1-based, see --list)")
    ap.add_argument("--t0", type=float, help="start time [s since file start]")
    ap.add_argument("--t1", type=float, help="end time [s since file start]")
    ap.add_argument("--file-time", action="store_true",
                    help="time from the start of the file; default when the file has a reference: t = 0 at the "
                         "reference start, and the plots end where the reference ends")
    ap.add_argument("--tau-max", type=float, default=0.49, metavar="NM",
                    help="torque limit drawn on the torque plots (firmware TAU_MAX_NM, default 0.49)")
    ap.add_argument("--pad", type=float, default=0.0, metavar="S",
                    help="with the reference / feedforward run window: also show S seconds before and after it")
    ap.add_argument("--trim-end", type=float, default=0.0, metavar="S",
                    help="with the reference window: end it S seconds earlier (e.g. control still on after landing)")
    ap.add_argument("--from-launch", action="store_true",
                    help="with the reference window: start it where the propulsion starts (hop launch)")
    ap.add_argument("--tick", type=float, metavar="S",
                    help="time axis tick spacing [s] (default 1 s, coarser for windows over 60 s)")
    ap.add_argument("--align", choices=["hop", "global", "none"], default="hop",
                    help="Vicon -> ENU alignment: per hop at launch (default), once, or raw Vicon frame")
    ap.add_argument("--yaw-offset", type=float, metavar="DEG",
                    help="use this heading offset instead of estimating it from the attitudes")
    ap.add_argument("--align-at", type=float, metavar="T",
                    help="with --align global: time [s] of the alignment (origin + heading); default: start of Vicon data")
    ap.add_argument("--att-align", choices=["yaw", "full"], default="yaw",
                    help="attitude alignment: heading only (default), or full rotation so attitudes match exactly at the alignment moment")
    ap.add_argument("--vel-window", type=float, default=0.05, metavar="S",
                    help="Vicon velocity: fit a line over this many seconds around each frame (default 0.05)")
    ap.add_argument("--raw-vicon-time", action="store_true",
                    help="keep the Pi arrival times of the Vicon frames (default: subtract ViconLatencyMs)")
    ap.add_argument("--figs", metavar="A,B,...",
                    help=f"which standard figures to draw, from: {', '.join(FIGURES)} (default: all that have data)")
    ap.add_argument("--axes", metavar="A,B,...",
                    help="axes in the tracking figure: roll,pitch,yaw (default: the ones the controller acted on)")
    ap.add_argument("--title", metavar="TEXT",
                    help="figure title instead of the default; {axis} (Roll/Pitch/Yaw), {fig} and {file} are "
                         "filled in per figure, e.g. \"Hop 7, {axis}\"; \"\" for no title")
    ap.add_argument("--save", type=Path, metavar="DIR", help="save PNGs to DIR instead of showing windows")
    args = ap.parse_args(argv)

    s, t_first = load_csv(args.csv)
    if not args.raw_vicon_time:
        apply_vicon_latency(s)
    hops = find_hops(s)
    aligns = []
    if joint(s, "ViconX", "ViconY", "ViconZ") is not None:
        aligns = build_alignments(s, hops, args)
        add_vicon_columns(s, aligns, args.vel_window)
    add_qe_columns(s)
    add_body_rate_columns(s)
    add_wheel_columns(s)
    runs = find_ff_runs(s)
    if runs:
        add_euler_columns(s)   # attitude row from q when the euler channel was off

    # Time axis: t = 0 where the reference starts (controller engaged), unless --file-time
    ref_span = None
    if not args.file_time and "RefYaw" in s and len(s["RefYaw"][0]):
        tr = s["RefYaw"][0]
        shift = tr[0]
        s = {n: (t - shift, v) for n, (t, v) in s.items()}
        for h in hops:
            h.t_launch -= shift
            h.t_cutoff -= shift
        for a in aligns:
            a.t_start -= shift
        ref_span = (0.0, tr[-1] - shift)
        print(f"t = 0 at the reference start ({shift:.2f} s into the file); --file-time to use file time",
              file=sys.stderr)

    # Feedforward firmware: t = 0 at the start of the selected profile run
    run = None
    if runs:
        n = args.run or 1
        if not 1 <= n <= len(runs):
            sys.exit(f"no run {n}; there are {len(runs)} (see --list)")
        run = runs[n - 1]
        if not args.file_time and ref_span is None:
            shift = run.t_start
            s = {k: (t - shift, v) for k, (t, v) in s.items()}
            for r in runs:
                r.t_start -= shift
                r.t_stop -= shift
                r.t_land -= shift
            print(f"t = 0 at the start of feedforward run {n} ({shift:.2f} s into the file); "
                  f"--file-time to use file time", file=sys.stderr)
    elif args.run is not None:
        sys.exit("no feedforward runs in this file (needs FF-active and FF-t)")

    if args.list:
        print(f"{args.csv}  (t = 0 at unix time {t_first:.3f})\n")
        print(f"{'column':24s} {'samples':>8s} {'from':>9s} {'to':>9s} {'min':>10s} {'max':>10s}")
        for n in sorted(s, key=str.lower):
            t, v = s[n]
            if np.isnan(v).all():
                print(f"{n:24s} {len(t):8d} {t[0]:9.2f} {t[-1]:9.2f} {'-':>10s} {'-':>10s}")
            else:
                print(f"{n:24s} {len(t):8d} {t[0]:9.2f} {t[-1]:9.2f} {np.nanmin(v):10.4g} {np.nanmax(v):10.4g}")
        print("\nhops:" if hops else "\nno hops found (needs PosE/N/U and Airborne)")
        for h in hops:
            print(f"  {h.index}: launch {h.t_launch:8.2f} s  cutoff {h.t_cutoff:8.2f} s  flight {h.flight_time:.3f} s")
        if runs:
            print("\nfeedforward runs:")
            for r in runs:
                land = f"landing {r.t_land:8.2f} s" if np.isfinite(r.t_land) else "no landing recorded"
                dur = f"torque on {r.duration:.3f} s" if np.isfinite(r.duration) else "still on at end of file"
                print(f"  {r.index}: start {r.t_start:8.2f} s  torque off {r.t_stop:8.2f} s  {land}  {dur}")
        if aligns:
            print("\nVicon alignment:")
            for a in aligns:
                print(f"  {a.label:16s} from {a.t_start:9.2f} s  heading offset {a.yaw_off_deg:8.2f} deg  "
                      f"origin {np.round(a.origin, 3)}")
        return

    if args.hop is not None:
        match = [h for h in hops if h.index == args.hop]
        if not match:
            sys.exit(f"no hop {args.hop}; there are {len(hops)} (see --list)")
        h = match[0]
        t0, t1 = h.t_launch - 1.0, h.t_end + 1.5
        tag = f" - hop {h.index}"
        hops_shown = [h]
    elif run is not None and ref_span is None:
        end = max(run.t_stop, run.t_land) if np.isfinite(run.t_land) else run.t_stop
        t0, t1 = run.t_start - 0.5 - args.pad, end + 1.0 + args.pad
        tag = f" - run {run.index}" if len(runs) > 1 else ""
        hops_shown = hops
    elif ref_span is not None:
        t0, t1 = ref_span[0] - args.pad, ref_span[1] + args.pad - args.trim_end   # reference window
        if args.from_launch:                                      # start where the propulsion starts
            near = [h for h in hops if abs(h.t_cutoff - ref_span[0]) < 2.0]
            if near:
                t0 = min(near, key=lambda h: abs(h.t_cutoff - ref_span[0])).t_launch
            else:
                print("--from-launch: no launch found just before the control start", file=sys.stderr)
        tag, hops_shown = "", hops
    else:
        t_all = np.concatenate([t for t, _ in s.values()])
        t0, t1 = t_all.min(), t_all.max()
        tag, hops_shown = "", hops
    t0 = args.t0 if args.t0 is not None else t0
    t1 = args.t1 if args.t1 is not None else t1

    global TICK_S, TAU_MAX_NM
    TICK_S = args.tick
    TAU_MAX_NM = args.tau_max
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.cols:
        groups = []
        for spec in args.cols:
            names = [n for p in spec.split(",") if p.strip() for n in resolve(s, p)]
            missing = [p for p in spec.split(",") if p.strip() and not resolve(s, p)]
            if missing:
                print(f"not found: {', '.join(missing)} (see --list)", file=sys.stderr)
            if names:
                groups.append(names)
        if not groups:
            sys.exit("nothing to plot")
        figs = [("columns", fig_columns(plt, s, groups, t0, t1, hops_shown, f"{args.csv.name}{tag}"))]
    else:
        which = [f.strip() for f in args.figs.split(",")] if args.figs else None
        bad = [f for f in which or [] if f not in FIGURES]
        if bad:
            sys.exit(f"unknown figure(s): {', '.join(bad)}; choose from {', '.join(FIGURES)}")
        axes = [a.strip().capitalize() for a in args.axes.split(",")] if args.axes else None
        if axes and any(a not in ("Roll", "Pitch", "Yaw") for a in axes):
            sys.exit("--axes takes roll, pitch and/or yaw")
        figs = overview(plt, s, hops_shown, t0, t1, tag, which, axes, runs)
        if not figs:
            hint = ""
            if which and "tracking" in which and "qe-x" in s and "RefRoll" not in s:
                hint = ": the controller never ran in this recording (qe-x..z hold one value, so there is no reference)"
            sys.exit(f"none of the requested figures has data{hint} (see --list)")

    if args.title is not None:   # own title; {axis}, {fig} and {file} are filled in per figure
        for name, fig in figs:
            axis = name.split("_", 1)[1].capitalize() if name.startswith("tracking_") and name != "tracking_all" else ""
            title = (args.title.replace("{axis}", axis).replace("{fig}", name)
                     .replace("{file}", args.csv.stem))
            fig.suptitle(title)

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        stem = args.csv.stem + (f"_hop{args.hop}" if args.hop is not None else "") + \
            (f"_run{args.run}" if args.run is not None else "")
        for name, fig in figs:
            out = args.save / f"{stem}_{name}.png"
            fig.savefig(out, dpi=130)
            print(out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
