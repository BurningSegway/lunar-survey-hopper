"""Belly camera: a downward camera under the cube, its live view and recordings.

The camera (``belly_camera`` in the MJCF) sits on the bottom face, 10 cm off
centre on the side opposite the lidar (-x), looking straight down (body -z).
Its lens is a telephoto: the target (the 0.37 m bunny, its largest dimension)
fills ``TARGET_FRACTION`` = 20 % of the frame height at ``TARGET_DISTANCE`` =
15 m (user's request), so the vertical field of view is
``2 atan(0.37 / 0.2 / 2 / 15)`` = 7.08 deg (12.5 deg horizontal at 16:9).

Rendering happens in its own process (``python -m jumper_sim.camera_window``,
started by the viewer app), never in the simulation's: the MuJoCo viewer
draws from its own thread with GLFW, and the sim loop is paced to the wall
clock. The simulation side (:class:`CameraFeed`) only decides, in simulated
time, which states are due and sends them down a pipe:

* live frames at ``LIVE_FPS``, always;
* video frames at the video rate during a jump (from the jump command until
  the robot has settled, phase GROUND), written to ``<dir>/jump.mp4``;
* stills every ``interval`` s during a jump, saved to ``<dir>/frames/`` and
  tiled into ``<dir>/collage.png``.

Each new jump's video, stills and collage replace the previous ones (they
are written next to them first and moved over when the jump ends). Videos
are encoded by the system ``ffmpeg`` (libx264) from raw RGB frames.

Record protocol (little-endian, one record per message):

* ``F`` frame: time (f8), flags (u1: 1 live, 2 video, 4 still), n (u2),
  qpos (n x f8);
* ``J`` jump start: jump number (u4);
* ``E`` jump end: no payload.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import threading

import mujoco
import numpy as np

from .flight_phase import FlightPhase

CAMERA_NAME = "belly_camera"
WIDTH, HEIGHT = 1280, 720  # px (user's choice; ~12 ms per frame to render)
TARGET_SIZE = 0.371  # m, the bunny's largest dimension (its height)
TARGET_DISTANCE = 15.0  # m
TARGET_FRACTION = 0.2  # of the frame height
# Clip planes [m]. MuJoCo sets them relative to the model's extent, which
# the 100 m terrain makes large: the ground 15 cm below the standing camera
# was clipped (black frames on the ground).
NEAR, FAR = 0.05, 300.0
LIVE_FPS = 20.0  # live window frames per simulated second
VIDEO_FPS = 30.0  # default video rate (frames per simulated second)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "camera"
VIDEO_NAME = "jump.mp4"
FRAMES_NAME = "frames"
COLLAGE_NAME = "collage.png"
COLLAGE_TILE_WIDTH = 320  # px per still in the collage
COLLAGE_COLUMNS = 6

LIVE, VIDEO, STILL = 1, 2, 4
_FRAME_HEADER = struct.Struct("<cdBH")
_JUMP = struct.Struct("<cI")


def design_fovy() -> float:
    """Vertical field of view [deg] that makes the target fill
    ``TARGET_FRACTION`` of the frame height at ``TARGET_DISTANCE``."""
    half_height = 0.5 * TARGET_SIZE / TARGET_FRACTION
    return math.degrees(2.0 * math.atan(half_height / TARGET_DISTANCE))


# --- protocol ---------------------------------------------------------------

def encode_frame(time: float, flags: int, qpos: np.ndarray) -> bytes:
    qpos = np.asarray(qpos, dtype="<f8")
    return _FRAME_HEADER.pack(b"F", time, flags, qpos.size) + qpos.tobytes()


def encode_jump_start(jump: int) -> bytes:
    return _JUMP.pack(b"J", jump)


def encode_jump_end() -> bytes:
    return b"E"


@dataclass
class Record:
    kind: str  # "frame", "jump", "end"
    time: float = 0.0
    flags: int = 0
    qpos: np.ndarray | None = None
    jump: int = 0


def read_record(stream) -> Record | None:
    """One record from a binary stream; None at its end."""
    kind = stream.read(1)
    if not kind:
        return None
    if kind == b"F":
        rest = stream.read(_FRAME_HEADER.size - 1)
        if len(rest) < _FRAME_HEADER.size - 1:
            return None
        _, time, flags, n = _FRAME_HEADER.unpack(kind + rest)
        payload = stream.read(8 * n)
        if len(payload) < 8 * n:
            return None
        return Record("frame", time, flags, np.frombuffer(payload, dtype="<f8").copy())
    if kind == b"J":
        rest = stream.read(_JUMP.size - 1)
        if len(rest) < _JUMP.size - 1:
            return None
        return Record("jump", jump=_JUMP.unpack(kind + rest)[1])
    if kind == b"E":
        return Record("end")
    raise ValueError(f"unknown camera record {kind!r}")


# --- simulation side ----------------------------------------------------------

class CameraFeed:
    """Decides which states the camera needs, in simulated time, and sends
    them (``sink`` gets each encoded record; see :func:`threaded_sink`).

    Call :meth:`after_step` after every simulation step. A jump is recorded
    from its jump command (phase TAKEOFF) until the robot has settled
    (GROUND), or until a reset (time going back) ends it early.
    """

    def __init__(self, sink: Callable[[bytes], None], live: bool = True,
                 video_fps: float | None = None, still_interval: float | None = None,
                 live_fps: float = LIVE_FPS) -> None:
        self.sink = sink
        self.live_period = 1.0 / live_fps if live else None
        self.video_period = None if video_fps is None else 1.0 / video_fps
        self.still_interval = still_interval
        self.recording = False
        self.jumps = 0
        self._next_live = 0.0
        self._next_video = 0.0
        self._next_still = 0.0
        self._last_time = -math.inf

    @property
    def records_jumps(self) -> bool:
        return self.video_period is not None or self.still_interval is not None

    def after_step(self, simulation) -> None:
        time = float(simulation.data.time)
        if time < self._last_time - 1e-9:  # a reset
            self._end_jump()
            self._next_live = time
        self._last_time = time
        phase = simulation.phase
        if self.records_jumps:
            if not self.recording and phase is FlightPhase.TAKEOFF:
                self.recording = True
                self.jumps += 1
                self.sink(encode_jump_start(self.jumps))
                self._next_video = self._next_still = time
            elif self.recording and phase is FlightPhase.GROUND:
                self._end_jump()
        flags = 0
        if self.live_period is not None and time >= self._next_live - 1e-9:
            flags |= LIVE
            self._next_live = max(self._next_live + self.live_period, time)
        if self.recording and self.video_period is not None and time >= self._next_video - 1e-9:
            flags |= VIDEO
            self._next_video += self.video_period
        if self.recording and self.still_interval is not None and time >= self._next_still - 1e-9:
            flags |= STILL
            self._next_still += self.still_interval
        if flags:
            self.sink(encode_frame(time, flags, simulation.data.qpos))

    def close(self) -> None:
        self._end_jump()

    def _end_jump(self) -> None:
        if self.recording:
            self.recording = False
            self.sink(encode_jump_end())


def threaded_sink(stream) -> tuple[Callable[[bytes], None], Callable[[], None]]:
    """A sink that writes to ``stream`` from its own thread, so the
    simulation never waits for the camera process; returns (sink, close).
    If the process goes away (its window closed), records are dropped."""
    pending: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
    state = {"open": True}

    def writer() -> None:
        while (record := pending.get()) is not None:
            if not state["open"]:
                continue
            try:
                stream.write(record)
                stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                state["open"] = False
        try:
            stream.close()
        except (BrokenPipeError, OSError, ValueError):
            pass

    thread = threading.Thread(target=writer, name="camera-feed", daemon=True)
    thread.start()

    def close() -> None:
        pending.put(None)
        thread.join(timeout=5.0)

    return pending.put, close


# --- camera side --------------------------------------------------------------

class CameraRenderer:
    """Renders the belly camera from a robot state (``qpos``)."""

    def __init__(self, model: mujoco.MjModel, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME)
        if self.camera < 0:
            raise ValueError(f"model has no camera {CAMERA_NAME!r}")
        model.vis.map.znear = NEAR / model.stat.extent
        model.vis.map.zfar = FAR / model.stat.extent
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        self.renderer = mujoco.Renderer(model, height, width)

    def render(self, qpos: np.ndarray) -> np.ndarray:
        """RGB image (height x width x 3, uint8, top row first)."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()


class JumpRecorder:
    """Writes one jump's video (``VIDEO_NAME``) and stills (``FRAMES_NAME``
    plus ``COLLAGE_NAME``) into ``directory``, replacing the last jump's
    when this one ends."""

    def __init__(self, directory: Path, video_fps: float = VIDEO_FPS,
                 width: int = WIDTH, height: int = HEIGHT) -> None:
        self.directory = Path(directory)
        self.video_fps = video_fps
        self.width, self.height = width, height
        self.active = False
        self._ffmpeg: subprocess.Popen | None = None
        self._stills: list[tuple[float, np.ndarray]] = []
        self._start_time: float | None = None
        self.video_frames = 0

    @property
    def _video_part(self) -> Path:
        return self.directory / (VIDEO_NAME + ".part.mp4")

    @property
    def _frames_part(self) -> Path:
        return self.directory / (FRAMES_NAME + ".part")

    def start(self) -> None:
        self.finish()  # an unfinished jump (should not happen) is finished first
        self.directory.mkdir(parents=True, exist_ok=True)
        self.active = True
        self._stills = []
        self._start_time = None
        self.video_frames = 0
        shutil.rmtree(self._frames_part, ignore_errors=True)

    def add(self, time: float, flags: int, image: np.ndarray) -> None:
        if not self.active:
            return
        if self._start_time is None:
            self._start_time = time
        if flags & VIDEO:
            if self._ffmpeg is None:
                self._ffmpeg = self._open_ffmpeg()
            if self._ffmpeg is not None and self._ffmpeg.stdin is not None:
                try:
                    self._ffmpeg.stdin.write(np.ascontiguousarray(image).tobytes())
                    self.video_frames += 1
                except (BrokenPipeError, OSError):
                    self._ffmpeg = None
        if flags & STILL:
            from PIL import Image

            self._frames_part.mkdir(parents=True, exist_ok=True)
            relative = time - self._start_time
            Image.fromarray(image).save(self._frames_part / f"t{relative:08.3f}s.png")
            self._stills.append((relative, image))

    def finish(self) -> None:
        """End the jump: move its video and stills over the last jump's."""
        if not self.active:
            return
        self.active = False
        if self._ffmpeg is not None:
            ffmpeg, self._ffmpeg = self._ffmpeg, None
            ffmpeg.stdin.close()
            if ffmpeg.wait(timeout=120) == 0 and self.video_frames > 0:
                self._video_part.replace(self.directory / VIDEO_NAME)
            else:
                print(f"[CAMERA] ffmpeg failed; {VIDEO_NAME} not updated")
                self._video_part.unlink(missing_ok=True)
        if self._stills:
            frames = self.directory / FRAMES_NAME
            shutil.rmtree(frames, ignore_errors=True)
            self._frames_part.replace(frames)
            make_collage(self._stills).save(self.directory / COLLAGE_NAME)
        self._stills = []

    def _open_ffmpeg(self) -> subprocess.Popen | None:
        command = [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
            "-r", f"{self.video_fps:g}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(self._video_part),
        ]
        try:
            return subprocess.Popen(command, stdin=subprocess.PIPE)
        except OSError as error:
            print(f"[CAMERA] Cannot start ffmpeg ({error}); no video")
            return None


def make_collage(stills: list[tuple[float, np.ndarray]]):
    """Tile the stills (time since the jump command, image) into one image,
    each labelled with its time."""
    from PIL import Image, ImageDraw

    first = stills[0][1]
    tile_w = COLLAGE_TILE_WIDTH
    tile_h = round(first.shape[0] * tile_w / first.shape[1])
    columns = min(COLLAGE_COLUMNS, len(stills))
    rows = math.ceil(len(stills) / columns)
    collage = Image.new("RGB", (columns * tile_w, rows * tile_h), (0, 0, 0))
    draw = ImageDraw.Draw(collage)
    for k, (time, image) in enumerate(stills):
        x, y = (k % columns) * tile_w, (k // columns) * tile_h
        collage.paste(Image.fromarray(image).resize((tile_w, tile_h)), (x, y))
        draw.text((x + 6, y + 4), f"t = {time:.2f} s", fill=(255, 255, 0))
    return collage
