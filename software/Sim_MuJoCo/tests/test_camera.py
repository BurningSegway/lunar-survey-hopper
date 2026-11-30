import io
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import mujoco
import numpy as np

from jumper_sim import camera
from jumper_sim.flight_phase import FlightPhase
from jumper_sim.simulation import EARTH_GRAVITY, JumperSimulation

MODEL_PATH = Path(__file__).resolve().parents[1] / "build" / "Jumping_Robot.xml"
HAS_TERRAIN = (MODEL_PATH.parent / "terrain_height.bin").is_file()


def decode(records: list[bytes]) -> list[camera.Record]:
    stream = io.BytesIO(b"".join(records))
    out = []
    while (record := camera.read_record(stream)) is not None:
        out.append(record)
    return out


class CameraModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not HAS_TERRAIN:
            raise unittest.SkipTest("terrain_height.bin not generated")
        cls.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

    def test_camera_sits_under_the_cube_opposite_the_lidar_looking_down(self) -> None:
        model = self.model
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera.CAMERA_NAME)
        self.assertGreaterEqual(cam, 0)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.assertEqual(model.cam_bodyid[cam], base)
        box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body_box")
        lidar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar")
        x, y, z = model.cam_pos[cam]
        self.assertLessEqual(z, -model.geom_size[box][2])  # on (just below) the bottom face
        self.assertGreater(model.site_pos[lidar][0], 0.0)
        self.assertLess(x, -0.05)  # off centre, on the side opposite the lidar
        self.assertAlmostEqual(y, 0.0)
        # A MuJoCo camera looks along its -z: with the body's orientation,
        # straight down the body's -z.
        np.testing.assert_allclose(model.cam_quat[cam], (1.0, 0.0, 0.0, 0.0))

    def test_lens_fits_the_target_into_a_fifth_of_the_frame_at_15_m(self) -> None:
        model = self.model
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera.CAMERA_NAME)
        self.assertAlmostEqual(model.cam_fovy[cam], camera.design_fovy(), delta=0.005)
        target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
        mesh = model.geom_dataid[target]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        size = float((vertices.max(0) - vertices.min(0)).max())
        self.assertAlmostEqual(size, camera.TARGET_SIZE, delta=0.002)
        frame_height = 2.0 * camera.TARGET_DISTANCE * math.tan(math.radians(model.cam_fovy[cam]) / 2)
        self.assertAlmostEqual(size / frame_height, camera.TARGET_FRACTION, delta=0.002)


class CameraRenderTests(unittest.TestCase):
    def test_target_seen_from_15_m_straight_above(self) -> None:
        if not HAS_TERRAIN:
            self.skipTest("terrain_height.bin not generated")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        simulation = JumperSimulation(model, data, "lqr", track_target=(10.0, 5.0))
        target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
        try:
            renderer = camera.CameraRenderer(model)
        except Exception as error:  # noqa: BLE001 - no display / GL here
            self.skipTest(f"no OpenGL: {error}")
        try:
            cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera.CAMERA_NAME)
            qpos = data.qpos.copy()
            qa = model.jnt_qposadr[simulation.ids.root_joint]
            mujoco.mj_forward(model, data)
            centre = data.geom_xpos[target]
            # The camera 15 m above the bunny's centre, level.
            qpos[qa:qa + 3] = centre + (-model.cam_pos[cam][0], 0.0,
                                        camera.TARGET_DISTANCE - model.cam_pos[cam][2])
            qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
            image = renderer.render(qpos)
            self.assertEqual(image.shape, (camera.HEIGHT, camera.WIDTH, 3))
            renderer.renderer.enable_segmentation_rendering()
            renderer.renderer.update_scene(renderer.data, camera=cam)
            segmentation = renderer.renderer.render()
            renderer.renderer.disable_segmentation_rendering()
        finally:
            renderer.close()
        bunny = (segmentation[..., 0] == target) & (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        rows, cols = np.nonzero(bunny)
        self.assertTrue(rows.size)
        # In the middle of the frame, and its footprint (0.31 m across, seen
        # from above) is ~17 % of the frame height (its 0.37 m height is 20 %).
        self.assertAlmostEqual(rows.mean() / camera.HEIGHT, 0.5, delta=0.05)
        self.assertAlmostEqual(cols.mean() / camera.WIDTH, 0.5, delta=0.05)
        extent = max(np.ptp(rows), np.ptp(cols)) / camera.HEIGHT
        self.assertGreater(extent, 0.13)
        self.assertLess(extent, 0.21)


class CameraNearGroundTests(unittest.TestCase):
    def test_standing_camera_sees_the_ground_15_cm_below(self) -> None:
        # MuJoCo's default near plane (relative to the 141 m model extent)
        # was 1.4 m: on the ground the camera saw nothing.
        if not HAS_TERRAIN:
            self.skipTest("terrain_height.bin not generated")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        simulation = JumperSimulation(model, data, "lqr")
        while data.time < 1.0:
            simulation.step()
        try:
            renderer = camera.CameraRenderer(model)
        except Exception as error:  # noqa: BLE001 - no display / GL here
            self.skipTest(f"no OpenGL: {error}")
        try:
            renderer.render(data.qpos)
            renderer.renderer.enable_segmentation_rendering()
            cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera.CAMERA_NAME)
            renderer.renderer.update_scene(renderer.data, camera=cam)
            segmentation = renderer.renderer.render()
        finally:
            renderer.close()
        terrain = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_collision")
        self.assertGreater(np.mean(segmentation[..., 0] == terrain), 0.99)


class LiveWindowTests(unittest.TestCase):
    def test_window_is_visible_after_the_offscreen_renderer(self) -> None:
        # mujoco.Renderer's offscreen context sets the global GLFW hint
        # VISIBLE off; the live window inherited it and never showed up.
        import os

        import glfw

        from jumper_sim.camera_window import LiveWindow

        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or not glfw.init():
            self.skipTest("no display")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        try:
            renderer = camera.CameraRenderer(model)
        except Exception as error:  # noqa: BLE001 - no GL here
            self.skipTest(f"no OpenGL: {error}")
        window = None
        try:
            window = LiveWindow("Belly camera (test)")
            self.assertEqual(glfw.get_window_attrib(window.window, glfw.VISIBLE), 1)
        finally:
            if window is not None:
                window.close()
            renderer.close()


class CameraFeedTests(unittest.TestCase):
    def test_feed_sends_live_video_and_still_frames_in_simulated_time(self) -> None:
        if not HAS_TERRAIN:
            self.skipTest("terrain_height.bin not generated")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        simulation = JumperSimulation(model, data, "lqr", gravity=EARTH_GRAVITY)
        sent: list[bytes] = []
        feed = camera.CameraFeed(sent.append, video_fps=30.0, still_interval=0.5)
        settled = None
        while data.time < 9.0:
            if abs(data.time - 2.0) < 1e-9:
                simulation.handle_key("space")
            simulation.step()
            feed.after_step(simulation)
            if settled is None and data.time > 2.1 and simulation.phase is FlightPhase.GROUND:
                settled = float(data.time)
        records = decode(sent)
        kinds = [r.kind for r in records]
        self.assertEqual(kinds.count("jump"), 1)
        self.assertEqual(kinds.count("end"), 1)
        start, end = kinds.index("jump"), kinds.index("end")
        frames = [r for r in records if r.kind == "frame"]
        live = [r.time for r in frames if r.flags & camera.LIVE]
        video = [r.time for r in records[start:end] if r.kind == "frame" and r.flags & camera.VIDEO]
        stills = [r.time for r in records[start:end] if r.kind == "frame" and r.flags & camera.STILL]
        self.assertAlmostEqual(len(live), 9.0 * camera.LIVE_FPS, delta=2)
        # Video from the jump command until settled (GROUND), at 30 fps.
        self.assertIsNotNone(settled)
        self.assertAlmostEqual(video[0], 2.0, delta=0.002)
        self.assertAlmostEqual(len(video), (settled - 2.0) * 30.0, delta=2)
        np.testing.assert_allclose(np.diff(video), 1 / 30, atol=0.0011)
        np.testing.assert_allclose(np.diff(stills), 0.5, atol=0.0011)
        self.assertFalse(any(r.flags & (camera.VIDEO | camera.STILL) for r in records[end:] if r.kind == "frame"))
        self.assertEqual(frames[0].qpos.size, model.nq)

    def test_a_reset_ends_the_recording(self) -> None:
        if not HAS_TERRAIN:
            self.skipTest("terrain_height.bin not generated")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        simulation = JumperSimulation(model, data, "lqr")
        sent: list[bytes] = []
        feed = camera.CameraFeed(sent.append, live=False, video_fps=30.0)
        while data.time < 0.5:
            simulation.step()
            feed.after_step(simulation)
        simulation.handle_key("space")
        for _ in range(100):
            simulation.step()
            feed.after_step(simulation)
        self.assertTrue(feed.recording)
        simulation.reset()
        simulation.step()
        feed.after_step(simulation)
        self.assertFalse(feed.recording)
        self.assertEqual([r.kind for r in decode(sent) if r.kind != "frame"], ["jump", "end"])

    def test_protocol_round_trip(self) -> None:
        qpos = np.arange(5.0)
        records = decode([camera.encode_jump_start(3), camera.encode_frame(1.25, camera.VIDEO, qpos),
                          camera.encode_jump_end()])
        self.assertEqual([r.kind for r in records], ["jump", "frame", "end"])
        self.assertEqual(records[0].jump, 3)
        self.assertEqual((records[1].time, records[1].flags), (1.25, camera.VIDEO))
        np.testing.assert_array_equal(records[1].qpos, qpos)


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed")
class JumpRecorderTests(unittest.TestCase):
    def frames(self, recorder: camera.JumpRecorder, video: int, stills: int, shade: int) -> None:
        image = np.full((48, 64, 3), shade, dtype=np.uint8)
        for k in range(video):
            flags = camera.VIDEO | (camera.STILL if k < stills else 0)
            recorder.add(k / 30.0, flags, image)

    @staticmethod
    def frame_count(path: Path) -> int:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True)
        return int(out.stdout.strip())

    def test_each_jump_replaces_the_last_ones_video_stills_and_collage(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            recorder = camera.JumpRecorder(out, 30.0, width=64, height=48)
            recorder.start()
            self.frames(recorder, video=12, stills=3, shade=40)
            recorder.finish()
            self.assertEqual(self.frame_count(out / camera.VIDEO_NAME), 12)
            self.assertEqual(len(list((out / camera.FRAMES_NAME).glob("*.png"))), 3)
            self.assertTrue((out / camera.COLLAGE_NAME).is_file())
            recorder.start()
            self.frames(recorder, video=5, stills=2, shade=200)
            recorder.finish()
            self.assertEqual(self.frame_count(out / camera.VIDEO_NAME), 5)
            self.assertEqual(len(list((out / camera.FRAMES_NAME).glob("*.png"))), 2)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted([camera.VIDEO_NAME, camera.FRAMES_NAME, camera.COLLAGE_NAME]))


if __name__ == "__main__":
    unittest.main()
