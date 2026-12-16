"""Headless video of a hop: a chase view, the belly camera and what the robot is doing.

Runs one hop in simulated time (no window, no wall-clock pacing) and renders
a frame every 1 / ``fps`` simulated seconds, so the video is smooth whatever
a step costs (the viewer stutters when lidar batches run late on a CPU).
Each frame has:

* the chase view: a free camera centred on the robot, by default looking
  across the jump from slightly behind, with the viewer's overlays
  (``visualization.py``: landing plane, target, lidar sample, height label,
  and with ``--show-landing-map`` the ground map and the walked arc);
* the belly camera (``camera.CameraRenderer``) as a picture-in-picture,
  top right, framed (``--no-camera`` leaves it out);
* an information panel (HUD), top left: the hop phase, simulated time
  (and the slow-motion factor), height above the last ground contact,
  whether attitude control is on, what the reference is (hold, -z at the
  target, level, the landing plane), the attitude error to it, the
  predicted time to impact and the wheel speeds;
* notes right under the panel: before the jump (and with ``--hops`` before
  each next one, while the legs lean it towards the target again), how far
  away the target is and how far the body leans towards it
  (``target_note``); when the
  robot decides to turn to the landing plane, that event
  (``CAPTION_EVENTS``), until the touchdown.

``--slow-descent [RATE]`` slows the video from the apex to the impact (as
the viewer's option of that name: ``app.time_rate``).

Usage:
    python -m jumper_sim.film --label hop_camera
    python -m jumper_sim.film --label re_aim --hops 3 --track-target 24 12 --max-time 60
    python -m jumper_sim.film --label landing_map --slow-descent --show-landing-map --no-camera \
        --elevation -60 --distance 8
Writes videos/<label>.mp4 (H.264, the system ffmpeg).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import math
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import camera
from .app import MODEL_PATH, SLOW_DESCENT_RATE, time_rate
from .flight_phase import FlightPhase
from .flight_reference import attitude_angle
from .gpu_ray_caster import gpu_available
from .lidar import LIVOX_MID360
from .pointcloud import PointCloudRecorder
from .simulation import JumperSimulation
from .visualization import (
    _add_geom, draw_flight_target, draw_height_label, draw_landing_map, draw_landing_plane,
    draw_target_scan,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "videos"
WIDTH, HEIGHT = 1920, 1080
FPS = 30.0
JUMP_AT = 2.0  # s of sim time: the legs have leaned towards the target by then
AFTER_SETTLE = 1.5  # s of sim time filmed after the robot is back in GROUND
MAX_TIME = 40.0  # s of sim time
# Several hops (--hops): the next jump comes AIM_PAUSE s after the jump aim
# reports the lean towards the target, or AIM_TIMEOUT s after the landing.
AIM_EVENT = "[AIM]"
AIM_PAUSE = 1.0  # s of sim time
AIM_TIMEOUT = 6.0  # s of sim time
CAMERA_SCALE = 0.35  # belly camera width / frame width
CAPTION_EVENTS = ("[FLIGHT] Turning to the landing plane",)  # flight events shown
CHASE_DISTANCE = 4.0  # m
CHASE_ELEVATION = -20.0  # deg (the viewer's)
CHASE_AZIMUTH_FROM_HEADING = 60.0  # deg: across the jump (90), a little from behind
# --compare-draw-back: the same hop with the full and the smallest spring
# draw-back side by side, from a fixed camera looking at the jump from the side.
SIDE_DISTANCE = 27.0  # m
SIDE_ELEVATION = -5.0  # deg
SIDE_LOOKAT_HEIGHT = 9.5  # m above the spawn (the full hop peaks ~18 m up)
TRAIL_RADIUS = 0.06  # m
SCENE_GEOMS = 20000  # model geoms + overlays (the landing map draws thousands of tiles)

PHASE_COLOURS = {
    FlightPhase.GROUND: (150, 150, 150),
    FlightPhase.TAKEOFF: (255, 160, 40),
    FlightPhase.ASCENT: (70, 160, 255),
    FlightPhase.DESCENT: (190, 110, 255),
    FlightPhase.LANDING: (90, 220, 110),
}
_FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(_FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default(size)


class FrameClock:
    """Simulated times at which frames are due: one every ``rate / fps``
    simulated seconds, ``rate`` the sim seconds per video second at the
    previous frame (1, or the slow-motion rate)."""

    def __init__(self, fps: float, start: float = 0.0) -> None:
        self.fps = fps
        self.due = start
        self.frames = 0

    @property
    def video_time(self) -> float:
        return self.frames / self.fps

    def advance(self, rate: float) -> None:
        self.frames += 1
        self.due += rate / self.fps


class Captions:
    """The robot's event messages (``JumperSimulation.flight_events``) that
    start with one of ``events``, without their ``[TAG]``, shown until
    ``clear`` (``film_hop`` clears them at each touchdown)."""

    def __init__(self, keep: int = 3, events: Sequence[str] = CAPTION_EVENTS) -> None:
        self.keep, self.events = keep, tuple(events)
        self.items: list[str] = []

    def add(self, message: str | None) -> None:
        if not message or not message.startswith(self.events):
            return
        self.items.append(
            message.split("] ", 1)[1] if message.startswith("[") and "] " in message else message)

    def current(self) -> list[str]:
        return self.items[-self.keep:]

    def clear(self) -> None:
        self.items = []


def lean_text(simulation: JumperSimulation) -> str | None:
    """On the ground (also while the spawn settles): how far the body axis
    leans towards the target and the lean the legs aim for (``JumpAim``),
    or None (no target, airborne)."""
    sim = simulation
    target = None if sim.flight_reference is None else sim.flight_reference.target_setting
    if sim.jump_aim is None or target is None or sim.estimated_airborne:
        return None
    body = sim.model.jnt_bodyid[sim.ids.root_joint]
    lean = sim.jump_aim.lean_towards(sim.data.xmat[body].reshape(3, 3), sim.data.xpos[body], target)
    text = f"leaning {math.degrees(lean):.1f} deg towards it"
    if sim.jump_aim.desired > 0.0:
        text += f" (aim {math.degrees(sim.jump_aim.desired):.1f})"
    return text


def hud_lines(simulation: JumperSimulation, rate: float = 1.0) -> list[tuple[str, str]]:
    """The information panel's rows below the phase: (name, value)."""
    sim, data = simulation, simulation.data
    base = sim.model.jnt_bodyid[sim.ids.root_joint]
    time = f"{float(data.time):.2f} s"
    if rate < 1.0:
        time += f"   ({rate:g}x slow motion)"
    rows = [("Time", time)]
    height = sim.height_above_last_ground
    if height is not None:
        rows.append(("Height", f"{0.0 if abs(height) < 0.005 else height:.2f} m"))  # no -0.00
    controller = sim.controller_name.upper()
    if sim.control_active:
        control = f"{controller} on"
    elif sim.estimated_airborne:
        control = f"{controller} starting (free fall)"
    else:
        control = "off (on the ground)"
    rows.append(("Attitude control", control))
    if sim.control_active:
        reference = sim.flight_reference
        phase = sim.phase
        if reference is None:
            what = "level"
        elif phase is FlightPhase.TAKEOFF:
            what = "hold the jump attitude"
        elif reference.tracking_target(phase):
            what = "bottom (-z) at the target"
        elif sim.landing_reference is not None and sim.landing_reference.plane.accepted > 0:
            what = "landing plane"
        else:
            what = "level"
        rows.append(("Reference", what))
        attitude = tuple(float(v) for v in data.xquat[base])
        rows.append(("Attitude error", f"{attitude_angle(attitude, sim.reference_quaternion()):.1f} deg"))
    if sim.estimated_airborne:
        left = sim.time_to_impact()
        if left is not None and left > 0.0:
            rows.append(("Impact in", f"{left:.2f} s"))
    rows.append(("Spring", f"compressed {sim.draw_back * 1000:.0f} of "
                           f"{sim.full_draw_back * 1000:.0f} mm"))
    w = sim.read_wheel_speeds()
    rows.append(("Wheels", "  ".join(f"{a} {v / (2.0 * math.pi):+5.1f}"
                                      for a, v in zip("xyz", (w.x, w.y, w.z))) + " rev/s"))
    return rows


def target_note(simulation: JumperSimulation) -> str | None:
    """How far the target is from the robot (ground distance) and, on the
    ground, how far the body leans towards it; None without a target."""
    target = simulation.track_target_point
    if target is None:
        return None
    base = simulation.data.xpos[simulation.model.jnt_bodyid[simulation.ids.root_joint]]
    note = f"Target is {math.hypot(target[0] - base[0], target[1] - base[1]):.1f} m away"
    lean = lean_text(simulation)
    return note if lean is None else f"{note}, {lean}"


def draw_hud(image: Image.Image, phase: FlightPhase, rows: list[tuple[str, str]],
             captions: list[str], scale: float = 1.0) -> None:
    """The panel (top left) and the notes right under it, in place."""
    draw = ImageDraw.Draw(image, "RGBA")
    s = lambda v: int(round(v * scale))
    big, label, value = font(s(40), bold=True), font(s(22)), font(s(22), bold=True)
    margin, pad, line = s(24), s(18), s(32)
    name_width = max(draw.textlength(name, font=label) for name, _ in rows) + s(18)
    value_width = max(draw.textlength(text, font=value) for _, text in rows)
    width = int(max(name_width + value_width, draw.textlength(phase.name, font=big) + s(30))) + 2 * pad
    height = pad + s(54) + line * len(rows) + pad
    draw.rounded_rectangle((margin, margin, margin + width, margin + height), s(14),
                           fill=(0, 0, 0, 165))
    colour = PHASE_COLOURS.get(phase, (255, 255, 255))
    x, y = margin + pad, margin + pad
    draw.ellipse((x, y + s(12), x + s(20), y + s(32)), fill=colour)
    draw.text((x + s(30), y), phase.name, font=big, fill=colour)
    y += s(54)
    for name, text in rows:
        draw.text((x, y), name, font=label, fill=(200, 200, 200))
        draw.text((x + name_width, y), text, font=value, fill=(255, 255, 255))
        y += line
    y = margin + height + s(10)
    for text in captions:
        w = draw.textlength(text, font=value)
        draw.rounded_rectangle((margin, y, margin + w + 2 * pad, y + s(42)), s(10),
                               fill=(0, 0, 0, 165))
        draw.text((margin + pad, y + s(8)), text, font=value, fill=(255, 255, 255))
        y += s(42) + s(8)


def draw_title(image: Image.Image, text: str, scale: float = 1.0) -> None:
    """A title, bottom centre, in place."""
    draw = ImageDraw.Draw(image, "RGBA")
    s = lambda v: int(round(v * scale))
    title, pad = font(s(30), bold=True), s(16)
    w = draw.textlength(text, font=title)
    x, y = (image.width - w) / 2, image.height - s(24) - s(52)
    draw.rounded_rectangle((x - pad, y, x + w + pad, y + s(52)), s(12), fill=(0, 0, 0, 165))
    draw.text((x, y + s(9)), text, font=title, fill=(255, 255, 255))


def draw_trail(scene: mujoco.MjvScene, points: Sequence[np.ndarray],
               radius: float = TRAIL_RADIUS) -> None:
    """The base's path as small spheres (every other frame's position)."""
    for point in points[::2]:
        if (geom := _add_geom(scene)) is None:
            return
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0]),
                            np.asarray(point, dtype=float), np.eye(3).ravel(),
                            np.array([1.0, 0.85, 0.2, 1.0], dtype=np.float32))


def paste_camera(image: Image.Image, view: np.ndarray, scale: float = 1.0) -> None:
    """The belly camera's picture, top right, framed."""
    margin, border = int(24 * scale), max(2, int(3 * scale))
    picture = Image.fromarray(view)
    x = image.width - margin - picture.width
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle((x - border, margin - border, x + picture.width + border - 1,
                    margin + picture.height + border - 1), fill=(255, 255, 255, 230))
    image.paste(picture, (x, margin))


class VideoWriter:
    """Raw RGB frames piped to ffmpeg (libx264)."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.frames = 0
        self._ffmpeg = subprocess.Popen([
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", f"{fps:g}", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self._ffmpeg.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        self._ffmpeg.stdin.close()
        if self._ffmpeg.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")


def chase_azimuth(start: Sequence[float], target: Sequence[float] | None) -> float:
    """Free camera azimuth [deg] across the jump from start to target, a
    little from behind (the jump runs to the right); 135 without a target."""
    if target is None:
        return 135.0
    heading = math.degrees(math.atan2(target[1] - start[1], target[0] - start[0]))
    return heading + CHASE_AZIMUTH_FROM_HEADING


class Film:
    """Renders frames of a running ``JumperSimulation``."""

    def __init__(self, simulation: JumperSimulation, width: int = WIDTH, height: int = HEIGHT,
                 belly_camera: bool = True, camera_scale: float = CAMERA_SCALE,
                 hud: bool = True, show_landing_map: bool = False,
                 azimuth: float = 135.0, elevation: float = CHASE_ELEVATION,
                 distance: float = CHASE_DISTANCE, lookat: Sequence[float] | None = None,
                 trail: bool = False, title: str | None = None) -> None:
        self.simulation = simulation
        self.lookat = None if lookat is None else np.asarray(lookat, dtype=float)  # None: follow
        self.title = title
        self.trail: list[np.ndarray] | None = [] if trail else None  # base path from the jump
        model = simulation.model
        self.width, self.height = width, height
        self.hud, self.show_landing_map = hud, show_landing_map
        self.scale = height / HEIGHT
        self.belly = None
        if belly_camera:
            w = 2 * round(width * camera_scale / 2)
            h = 2 * round(w * camera.HEIGHT / camera.WIDTH / 2)
            self.belly = camera.CameraRenderer(model, w, h)  # sets the clip planes too
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        self.renderer = mujoco.Renderer(model, height, width, max_geom=SCENE_GEOMS)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth, self.camera.elevation = azimuth, elevation
        self.camera.distance = distance
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.captions = Captions()
        self.jumped = False  # set by film_hop at the jump: the target note goes

    def frame(self, rate: float = 1.0) -> np.ndarray:
        sim = self.simulation
        base = sim.data.xpos[self.base]
        self.camera.lookat[:] = base if self.lookat is None else self.lookat
        self.renderer.update_scene(sim.data, camera=self.camera)
        scene = self.renderer.scene
        if self.trail is not None:
            if self.jumped or self.trail:
                self.trail.append(base.copy())
            draw_trail(scene, self.trail)
        draw_landing_plane(scene, sim)
        draw_flight_target(scene, sim)
        draw_target_scan(scene, sim)
        draw_height_label(scene, sim)
        if self.show_landing_map:
            draw_landing_map(scene, sim)
        image = Image.fromarray(self.renderer.render())
        if self.belly is not None:
            paste_camera(image, self.belly.render(sim.data.qpos), self.scale)
        if self.hud:
            notes = self.captions.current()
            if not self.jumped and (note := target_note(sim)) is not None:
                notes = [note, *notes]
            draw_hud(image, sim.phase, hud_lines(sim, rate), notes, self.scale)
        if self.title is not None:
            draw_title(image, self.title, self.scale)
        return np.asarray(image)

    def close(self) -> None:
        self.renderer.close()
        if self.belly is not None:
            self.belly.close()


class HopRunner:
    """Steps a simulation through its hops for a film: jump at ``jump_at``;
    with ``hops`` > 1, after each landing the legs lean the robot towards
    the target again and it jumps ``aim_pause`` s after they report it (the
    jump aim's "[AIM]" event, or ``AIM_TIMEOUT`` s after the landing
    without one). Passes the flight events to ``film.captions``."""

    def __init__(self, simulation: JumperSimulation, film, jump_at: float = JUMP_AT,
                 hops: int = 1, aim_pause: float = AIM_PAUSE) -> None:
        self.simulation, self.film = simulation, film
        self.hops, self.aim_pause = hops, aim_pause
        self.jumps, self.next_jump, self.flying, self.landed_at = 0, jump_at, False, None

    def advance(self, until: float) -> None:
        """Step until the simulated time reaches ``until``."""
        simulation, film, data = self.simulation, self.film, self.simulation.data
        while data.time < until - 1e-9:
            if self.next_jump is not None and data.time >= self.next_jump:
                self.next_jump, self.landed_at = None, None
                if getattr(simulation, "tipped", False):
                    self.hops = self.jumps  # can't jump while tipped over: film the end
                    self.landed_at = float(data.time)
                else:
                    self.jumps += 1
                    self.flying = film.jumped = True
                    film.captions.add(simulation.handle_key("space"))
            airborne = simulation.estimated_airborne
            simulation.step()
            if airborne and not simulation.estimated_airborne:
                film.captions.clear()  # touchdown: the flight's notes are done
            if self.flying and simulation.phase is FlightPhase.GROUND:
                self.flying, self.landed_at = False, float(data.time)
                if self.jumps < self.hops:
                    film.jumped = False  # the target note again while it re-aims
            for event in simulation.flight_events:
                if (event.startswith(AIM_EVENT) and self.landed_at is not None
                        and self.jumps < self.hops and self.next_jump is None):
                    self.next_jump = float(data.time) + self.aim_pause
                film.captions.add(event)
            simulation.flight_events.clear()
            if (self.landed_at is not None and self.jumps < self.hops
                    and self.next_jump is None and data.time - self.landed_at >= AIM_TIMEOUT):
                self.next_jump = float(data.time)

    def settled(self, after_settle: float) -> bool:
        """All hops done and ``after_settle`` s back in GROUND since the last."""
        return (self.landed_at is not None and self.jumps >= self.hops
                and self.simulation.data.time - self.landed_at >= after_settle)


def film_hop(simulation: JumperSimulation, film: Film, writer, fps: float = FPS,
             jump_at: float = JUMP_AT, after_settle: float = AFTER_SETTLE,
             max_time: float = MAX_TIME, slow_descent: float | None = None,
             hops: int = 1, aim_pause: float = AIM_PAUSE) -> None:
    """Film ``hops`` jumps (``HopRunner``) until ``after_settle`` s after the
    last landing (back in GROUND) or ``max_time``, a frame every
    ``rate / fps`` simulated seconds; ``writer.write`` gets each frame."""
    data = simulation.data
    clock = FrameClock(fps, float(data.time))
    runner = HopRunner(simulation, film, jump_at, hops, aim_pause)
    while True:
        runner.advance(clock.due)
        rate = 1.0 if slow_descent is None else time_rate(simulation, slow_descent)
        writer.write(film.frame(rate))
        clock.advance(rate)
        if runner.settled(after_settle) or data.time >= max_time:
            return


def film_side_by_side(simulations: Sequence[JumperSimulation], films: Sequence[Film], writer,
                      fps: float = FPS, jump_at: float = JUMP_AT,
                      after_settle: float = AFTER_SETTLE, max_time: float = MAX_TIME) -> None:
    """The same hop in several simulations, in step: each frame is their
    films' frames side by side, until all have settled (or ``max_time``)."""
    start = float(simulations[0].data.time)
    clock = FrameClock(fps, start)
    runners = [HopRunner(sim, film, jump_at) for sim, film in zip(simulations, films, strict=True)]
    while True:
        for runner in runners:
            runner.advance(clock.due)
        writer.write(np.hstack([film.frame() for film in films]))
        clock.advance(1.0)
        if all(r.settled(after_settle) for r in runners) or clock.due - 1.0 / fps >= max_time:
            return


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m jumper_sim.film",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--label", required=True, help="video name: videos/<label>.mp4")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="output folder")
    parser.add_argument("--controller", choices=("pid", "lqr"), default="lqr")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--track-target", type=float, nargs=2, metavar=("X", "Y"),
                        default=(10.0, 5.0), help="target (default: 10 5)")
    target.add_argument("--no-target", action="store_true")
    parser.add_argument("--earth", action="store_true", help="Earth gravity (default: Moon)")
    parser.add_argument("--jump-at", type=float, default=JUMP_AT, metavar="S",
                        help=f"jump at this sim time (default {JUMP_AT:g} s)")
    parser.add_argument("--after-settle", type=float, default=AFTER_SETTLE, metavar="S")
    parser.add_argument("--hops", type=int, default=1, metavar="N",
                        help="jump N times: after each landing the legs lean the robot "
                        "towards the target again before the next jump (default 1)")
    parser.add_argument("--aim-pause", type=float, default=AIM_PAUSE, metavar="S",
                        help="jump this long after the legs report the lean (default "
                        f"{AIM_PAUSE:g} s)")
    parser.add_argument("--max-time", type=float, default=MAX_TIME, metavar="S")
    parser.add_argument("--fps", type=float, default=FPS)
    parser.add_argument("--size", type=int, nargs=2, default=(WIDTH, HEIGHT),
                        metavar=("W", "H"))
    parser.add_argument("--draw-back", type=float, default=None, metavar="MM",
                        help="spring draw-back in mm (default: the full stroke)")
    parser.add_argument("--compare-draw-back", action="store_true",
                        help="the same hop with the full and the smallest draw-back side by "
                        "side, from a fixed camera at the side of the jump")
    parser.add_argument("--slow-descent", type=float, nargs="?", const=SLOW_DESCENT_RATE,
                        default=None, metavar="RATE",
                        help=f"video at RATE x real time from the apex to the impact "
                        f"(default {SLOW_DESCENT_RATE:g})")
    parser.add_argument("--show-landing-map", action="store_true",
                        help="draw the ground map, the walked arc and the spot")
    parser.add_argument("--no-camera", action="store_true", help="no belly camera picture")
    parser.add_argument("--camera-scale", type=float, default=CAMERA_SCALE,
                        help=f"belly camera width / frame width (default {CAMERA_SCALE:g})")
    parser.add_argument("--no-hud", action="store_true", help="no information panel or notes")
    parser.add_argument("--azimuth", type=float, default=None, metavar="DEG",
                        help="chase camera azimuth (default: across the jump, a little "
                        "from behind)")
    parser.add_argument("--elevation", type=float, default=CHASE_ELEVATION, metavar="DEG")
    parser.add_argument("--distance", type=float, default=CHASE_DISTANCE, metavar="M")
    parser.add_argument("--lidar-fraction", type=float, default=None, metavar="F",
                        help="fraction of the lidar's point rate (default: 1 with a GPU, "
                        "0.1 without)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    width, height = args.size
    if width % 2 or height % 2:
        parser.error("--size must be even (H.264)")
    if args.hops < 1:
        parser.error("--hops must be at least 1")
    if args.slow_descent is not None and not 0.0 < args.slow_descent <= 1.0:
        parser.error("--slow-descent must be in (0, 1]")
    if args.compare_draw_back and args.slow_descent is not None:
        parser.error("--compare-draw-back has no slow motion")
    if args.compare_draw_back and width % 4:
        parser.error("--compare-draw-back needs a --size width divisible by 4 (two even panels)")
    fraction = args.lidar_fraction
    if fraction is None:
        fraction = 1.0 if gpu_available() else 0.1
    target = None if args.no_target else tuple(args.track_target)
    path = args.out / f"{args.label}.mp4"
    with tempfile.TemporaryDirectory() as scratch:
        def simulation_for(name: str, draw_back: float | None) -> JumperSimulation:
            model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))  # own model: the latch stop
            scan = PointCloudRecorder(Path(scratch) / f"{name}.ply")  # for the lidar sample overlay
            simulation = JumperSimulation(model, mujoco.MjData(model),
                                          args.controller, track_target=target, target_scan=scan,
                                          lidar=replace(LIVOX_MID360, point_fraction=fraction),
                                          draw_back=draw_back)
            scan.start_run()
            if args.earth:
                simulation.handle_key("backspace")
            return simulation

        films: list[Film] = []
        try:
            if args.compare_draw_back:
                full = simulation_for("full", None)
                smallest = simulation_for("smallest", full.min_draw_back)
                simulations = [full, smallest]
                root = full.model.jnt_qposadr[full.ids.root_joint]
                start = full.data.qpos[root : root + 3].copy()
                heading = 0.0 if target is None else math.atan2(target[1] - start[1],
                                                                 target[0] - start[0])
                reach = 5.0 if target is None else 0.5 * math.hypot(target[0] - start[0],
                                                                     target[1] - start[1])
                lookat = (start[0] + reach * math.cos(heading), start[1] + reach * math.sin(heading),
                          start[2] + SIDE_LOOKAT_HEIGHT)
                azimuth = args.azimuth if args.azimuth is not None else math.degrees(heading) + 90.0
                for sim, title in ((full, "Full spring compression"),
                                   (smallest, "Smallest spring compression")):
                    films.append(Film(sim, width // 2, height, belly_camera=False,
                                      hud=not args.no_hud, azimuth=azimuth,
                                      elevation=SIDE_ELEVATION, distance=SIDE_DISTANCE,
                                      lookat=lookat, trail=True,
                                      title=f"{title}: {sim.draw_back * 1000:.0f} mm"))
            else:
                draw_back = None if args.draw_back is None else args.draw_back / 1000.0
                simulations = [simulation_for("hop", draw_back)]
                sim = simulations[0]
                root = sim.model.jnt_qposadr[sim.ids.root_joint]
                start = sim.data.qpos[root : root + 2]
                azimuth = args.azimuth if args.azimuth is not None else chase_azimuth(start, target)
                films.append(Film(sim, width, height, belly_camera=not args.no_camera,
                                  camera_scale=args.camera_scale, hud=not args.no_hud,
                                  show_landing_map=args.show_landing_map, azimuth=azimuth,
                                  elevation=args.elevation, distance=args.distance))
            writer = VideoWriter(path, width, height, args.fps)
            try:
                if args.compare_draw_back:
                    film_side_by_side(simulations, films, writer, args.fps, args.jump_at,
                                      args.after_settle, args.max_time)
                else:
                    film_hop(simulations[0], films[0], writer, args.fps, args.jump_at,
                             args.after_settle, args.max_time, args.slow_descent, args.hops,
                             args.aim_pause)
            finally:
                writer.close()
        finally:
            for film in films:
                film.close()
    data = simulations[0].data
    print(f"{writer.frames} frames ({writer.frames / args.fps:.1f} s of video, "
          f"{float(data.time):.1f} s simulated) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
