"""The belly camera's video of a recorded hop, from the jump command until the
robot is still (phase GROUND), at FPS frames per simulated second (default 30,
so it plays in real time), 1280x720 H.264, encoded like the viewer's
--camera-video (jumper_sim.camera.JumpRecorder, needs ffmpeg).

usage (from Sim_MuJoCo):
    MUJOCO_GL=egl python report_figures/simulation/scripts/render_camera_video.py HOP.pkl OUT.mp4 [FPS]
HOP.pkl from record_hop.py (a recording with the target's pose).
"""
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, ".")
from jumper_sim.camera import VIDEO, VIDEO_NAME, CameraRenderer, JumpRecorder  # noqa: E402

rec = pickle.load(open(sys.argv[1], "rb"))
out = Path(sys.argv[2])
fps = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
log = rec["log"]
times = np.array([e["t"] for e in log])

model = mujoco.MjModel.from_xml_path("build/Jumping_Robot.xml")
target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
model.geom_pos[target_geom], model.geom_quat[target_geom] = rec["target_pose"]
camera = CameraRenderer(model)
with tempfile.TemporaryDirectory() as work:
    recorder = JumpRecorder(Path(work), video_fps=fps)
    recorder.start()
    frame_times = np.arange(times[0], times[-1] + 1e-9, 1.0 / fps)
    for t in frame_times:  # the logged step nearest each frame time
        i = min(int(np.searchsorted(times, t)), len(log) - 1)
        recorder.add(float(t), VIDEO, camera.render(log[i]["qpos"]))
    recorder.finish()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(Path(work) / VIDEO_NAME), out)
camera.close()
print("saved", out, f"{len(frame_times)} frames at {fps:g} fps ({frame_times[-1] - frame_times[0]:.2f} s)")
