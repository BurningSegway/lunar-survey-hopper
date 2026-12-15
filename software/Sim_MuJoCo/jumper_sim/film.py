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
* notes right under the panel: before the jump, how far away the target
  is and how far the body leans towards it (``target_note``); when the
  robot decides to turn to the landing plane, that event
  (``CAPTION_EVENTS``), until the touchdown.

``--slow-descent [RATE]`` slows the video from the apex to the impact (as
the viewer's option of that name: ``app.time_rate``).

Usage:
    python -m jumper_sim.film --label hop_camera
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
    draw_flight_target, draw_height_label, draw_landing_map, draw_landing_plane,
    draw_target_scan,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "videos"
WIDTH, HEIGHT = 1920, 1080
FPS = 30.0
JUMP_AT = 2.0  # s of sim time: the legs have leaned towards the target by then
AFTER_SETTLE = 1.5  # s of sim time filmed after the robot is back in GROUND
MAX_TIME = 40.0  # s of sim time
CAMERA_SCALE = 0.35  # belly camera width / frame width
CAPTION_EVENTS = ("[FLIGHT] Turning to the landing plane",)  # flight events shown
CHASE_DISTANCE = 4.0  # m
CHASE_ELEVATION = -20.0  # deg (the viewer's)
CHASE_AZIMUTH_FROM_HEADING = 60.0  # deg: across the jump (90), a little from behind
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
                 distance: float = CHASE_DISTANCE) -> None:
        self.simulation = simulation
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
        self.camera.lookat[:] = sim.data.xpos[self.base]
        self.renderer.update_scene(sim.data, camera=self.camera)
        scene = self.renderer.scene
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
        return np.asarray(image)

    def close(self) -> None:
        self.renderer.close()
        if self.belly is not None:
            self.belly.close()


def film_hop(simulation: JumperSimulation, film: Film, writer, fps: float = FPS,
             jump_at: float = JUMP_AT, after_settle: float = AFTER_SETTLE,
             max_time: float = MAX_TIME, slow_descent: float | None = None) -> None:
    """Jump at ``jump_at`` and film until ``after_settle`` s after the robot
    is back in GROUND (or ``max_time``), a frame every ``rate / fps``
    simulated seconds; ``writer.write`` gets each frame."""
    data = simulation.data
    clock = FrameClock(fps, float(data.time))
    jumped, flew, ground_since = False, False, None
    while True:
        while data.time < clock.due - 1e-9:
            if not jumped and data.time >= jump_at:
                jumped = film.jumped = True
                film.captions.add(simulation.handle_key("space"))
            airborne = simulation.estimated_airborne
            simulation.step()
            if airborne and not simulation.estimated_airborne:
                film.captions.clear()  # touchdown: the flight's notes are done
            for event in simulation.flight_events:
                film.captions.add(event)
            simulation.flight_events.clear()
        rate = 1.0 if slow_descent is None else time_rate(simulation, slow_descent)
        writer.write(film.frame(rate))
        clock.advance(rate)
        if jumped and simulation.phase is not FlightPhase.GROUND:
            flew, ground_since = True, None
        elif flew and ground_since is None:
            ground_since = float(data.time)
        if ground_since is not None and data.time - ground_since >= after_settle:
            return
        if data.time >= max_time:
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
    parser.add_argument("--max-time", type=float, default=MAX_TIME, metavar="S")
    parser.add_argument("--fps", type=float, default=FPS)
    parser.add_argument("--size", type=int, nargs=2, default=(WIDTH, HEIGHT),
                        metavar=("W", "H"))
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
    if args.slow_descent is not None and not 0.0 < args.slow_descent <= 1.0:
        parser.error("--slow-descent must be in (0, 1]")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    fraction = args.lidar_fraction
    if fraction is None:
        fraction = 1.0 if gpu_available() else 0.1
    target = None if args.no_target else tuple(args.track_target)
    with tempfile.TemporaryDirectory() as scratch:
        scan = PointCloudRecorder(Path(scratch) / "scan.ply")  # for the lidar sample overlay
        simulation = JumperSimulation(model, data, args.controller, track_target=target,
                                      target_scan=scan,
                                      lidar=replace(LIVOX_MID360, point_fraction=fraction))
        scan.start_run()
        if args.earth:
            simulation.handle_key("backspace")
        root = model.jnt_qposadr[simulation.ids.root_joint]
        start = data.qpos[root : root + 2]
        azimuth = args.azimuth if args.azimuth is not None else chase_azimuth(start, target)
        film = Film(simulation, width, height, belly_camera=not args.no_camera,
                    camera_scale=args.camera_scale, hud=not args.no_hud,
                    show_landing_map=args.show_landing_map, azimuth=azimuth,
                    elevation=args.elevation, distance=args.distance)
        path = args.out / f"{args.label}.mp4"
        writer = VideoWriter(path, width, height, args.fps)
        try:
            film_hop(simulation, film, writer, args.fps, args.jump_at, args.after_settle,
                     args.max_time, args.slow_descent)
        finally:
            writer.close()
            film.close()
    print(f"{writer.frames} frames ({writer.frames / args.fps:.1f} s of video, "
          f"{float(data.time):.1f} s simulated) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
