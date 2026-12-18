"""The belly camera's process: live POV window and jump recordings.

Started by the viewer app (see :mod:`jumper_sim.camera`), which sends it
robot states on stdin. It loads the same model, places the target where the
simulation did (``--target``), renders the belly camera and

* shows the newest live frame in a window (``--no-display``: no window;
  closing the window keeps any recording going);
* records each jump: its video frames to ``<out>/jump.mp4``, its stills to
  ``<out>/frames/`` and ``<out>/collage.png``, replacing the last jump's.

Video and still frames are always rendered; live-only frames are skipped
when newer ones are already waiting, so the window never lags behind.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import queue
import signal
import sys
import threading

import glfw
import mujoco
import numpy as np

from .camera import (
    HEIGHT, LIVE, OUTPUT_DIR, STILL, VIDEO, VIDEO_FPS, WIDTH,
    CameraRenderer, JumpRecorder, read_record,
)

WINDOW_SCALE = 0.5  # the window starts at half the camera's resolution


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m jumper_sim.camera_window")
    parser.add_argument("model", type=Path)
    parser.add_argument("--target", type=float, nargs=7, default=None,
                        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
                        help="target_object geom pose as the simulation placed it")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--video-fps", type=float, default=VIDEO_FPS)
    parser.add_argument("--no-display", action="store_true")
    return parser


class LiveWindow:
    """A GLFW window showing RGB frames, scaled to fit."""

    def __init__(self, title: str) -> None:
        self.title = title
        # Window hints are global GLFW state: mujoco.Renderer's offscreen
        # context sets VISIBLE off, which this window inherited (it drew,
        # but never showed up). Reset them first.
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self.window = glfw.create_window(round(WIDTH * WINDOW_SCALE), round(HEIGHT * WINDOW_SCALE),
                                         title, None, None)
        if not self.window:
            raise RuntimeError("cannot open the camera window")
        glfw.show_window(self.window)

    @property
    def open(self) -> bool:
        return self.window is not None and not glfw.window_should_close(self.window)

    def show(self, image: np.ndarray, caption: str) -> None:
        from OpenGL import GL

        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        scale = min(width / image.shape[1], height / image.shape[0])
        x0 = (width - scale * image.shape[1]) / 2
        y0 = (height + scale * image.shape[0]) / 2  # top edge: rows go down from it
        GL.glWindowPos2f(x0, y0)
        GL.glPixelZoom(scale, -scale)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glDrawPixels(image.shape[1], image.shape[0], GL.GL_RGB, GL.GL_UNSIGNED_BYTE,
                        np.ascontiguousarray(image))
        glfw.swap_buffers(self.window)
        glfw.set_window_title(self.window, f"{self.title} - {caption}")

    def close(self) -> None:
        if self.window is not None:
            glfw.destroy_window(self.window)
            self.window = None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    # Ctrl+C in the terminal reaches this process too. Its life is the
    # viewer's: it ends when the record pipe closes, after saving a jump
    # being recorded. Interrupted instead, the main thread quit while the
    # reader thread blocked on stdin, and Python aborted at shutdown
    # ("could not acquire lock for <stdin>").
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    if args.target is not None:
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
        if geom >= 0:
            model.geom_pos[geom] = args.target[:3]
            model.geom_quat[geom] = args.target[3:]
    if not glfw.init():
        print("[CAMERA] GLFW cannot start; no camera")
        return 1
    renderer = CameraRenderer(model)
    recorder = JumpRecorder(args.out, args.video_fps)
    window = None if args.no_display else LiveWindow("Belly camera")

    records: queue.SimpleQueue = queue.SimpleQueue()

    def read() -> None:
        stream = sys.stdin.buffer
        while (record := read_record(stream)) is not None:
            records.put(record)
        records.put(None)

    threading.Thread(target=read, name="camera-records", daemon=True).start()
    try:
        running = True
        while running:
            try:
                batch = [records.get(timeout=0.05)]  # the next record (keep the window alive)
            except queue.Empty:
                glfw.poll_events()
                continue
            while True:  # and take whatever else is already there
                try:
                    batch.append(records.get_nowait())
                except queue.Empty:
                    break
            last_live = max((k for k, r in enumerate(batch)
                             if r is not None and r.kind == "frame" and r.flags & LIVE), default=-1)
            for k, record in enumerate(batch):
                if record is None:
                    running = False
                    break
                if record.kind == "jump":
                    recorder.start()
                    print(f"[CAMERA] Recording jump {record.jump}")
                elif record.kind == "end":
                    recorder.finish()
                    print(f"[CAMERA] Jump saved in {args.out}")
                elif record.flags & (VIDEO | STILL) or (k == last_live and window is not None):
                    image = renderer.render(record.qpos)
                    recorder.add(record.time, record.flags, image)
                    if k == last_live and window is not None:
                        if window.open:
                            window.show(image, f"t = {record.time:.2f} s"
                                        + ("  [REC]" if recorder.active else ""))
                        else:
                            window.close()
                            window = None
                            print("[CAMERA] Window closed; recordings go on")
            glfw.poll_events()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.finish()
        if window is not None:
            window.close()
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
