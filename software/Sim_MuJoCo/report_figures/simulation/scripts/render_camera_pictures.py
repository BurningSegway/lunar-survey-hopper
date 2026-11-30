"""The belly camera's picture at every numbered transition of a hop, saved as
one PNG per transition (1280x720, as the camera captures it) in OUT_DIR:
NN_<transition>_<time since the jump command>s.png, NN being the transition's
number in render_hop_figure.py's figure of the same hop. Earlier pictures in
OUT_DIR (NN_*.png) are removed first.

usage (from Sim_MuJoCo):
    MUJOCO_GL=egl python report_figures/simulation/scripts/render_camera_pictures.py HOP.pkl OUT_DIR
HOP.pkl from record_hop.py (a recording with the target's pose).
"""
import pickle
import sys
from pathlib import Path

import mujoco
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, ".")
from hop_events import figure_events  # noqa: E402
from jumper_sim.camera import CameraRenderer  # noqa: E402

rec = pickle.load(open(sys.argv[1], "rb"))
out_dir = Path(sys.argv[2])
log = rec["log"]

EV, _ = figure_events(log)
model = mujoco.MjModel.from_xml_path("build/Jumping_Robot.xml")
target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
model.geom_pos[target_geom], model.geom_quat[target_geom] = rec["target_pose"]
camera = CameraRenderer(model)
out_dir.mkdir(parents=True, exist_ok=True)
for old in out_dir.glob("[0-9][0-9]_*.png"):
    old.unlink()
for n, (i, k) in enumerate(EV, 1):
    path = out_dir / f"{n:02d}_{k}_{log[i]['t']:.3f}s.png"
    Image.fromarray(camera.render(log[i]["qpos"])).save(path)
    print("saved", path)
camera.close()
