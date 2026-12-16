from pathlib import Path
import shutil
import tempfile
import unittest

import mujoco
import numpy as np

from jumper_sim import film
from jumper_sim.flight_phase import FlightPhase
from jumper_sim.simulation import JumperSimulation

MODEL_PATH = Path(__file__).resolve().parents[1] / "build" / "Jumping_Robot.xml"
HAS_TERRAIN = (MODEL_PATH.parent / "terrain_height.bin").is_file()


class FrameClockTests(unittest.TestCase):
    def test_frames_are_due_every_rate_over_fps_simulated_seconds(self) -> None:
        clock = film.FrameClock(30.0, start=1.0)
        clock.advance(1.0)
        self.assertAlmostEqual(clock.due, 1.0 + 1 / 30)
        clock.advance(0.15)  # slow motion: less sim time per video frame
        self.assertAlmostEqual(clock.due, 1.0 + 1.15 / 30)
        self.assertAlmostEqual(clock.video_time, 2 / 30)


class CaptionTests(unittest.TestCase):
    def test_only_the_landing_turn_is_shown_without_its_tag_until_cleared(self) -> None:
        captions = film.Captions()
        captions.add("[PHASE] Take-off.")
        captions.add("[FLIGHT] Landing spot seen: aligning with its plane.")
        captions.add("[SCAN] Jump 1: +100 lidar points")
        captions.add(None)
        captions.add("[FLIGHT] Turning to the landing plane: 20 deg, 0.66 s to impact.")
        self.assertEqual(captions.current(),
                         ["Turning to the landing plane: 20 deg, 0.66 s to impact."])
        captions.clear()
        self.assertEqual(captions.current(), [])

    def test_only_the_newest_are_shown(self) -> None:
        captions = film.Captions(keep=2, events=("",))
        for text in ("a", "b", "c"):
            captions.add(text)
        self.assertEqual(captions.current(), ["b", "c"])


class ChaseCameraTests(unittest.TestCase):
    def test_looks_across_the_jump_from_a_little_behind(self) -> None:
        self.assertAlmostEqual(film.chase_azimuth((0.0, 0.0), (10.0, 0.0)), 60.0)
        self.assertAlmostEqual(film.chase_azimuth((1.0, 1.0), (1.0, 6.0)), 150.0)
        self.assertEqual(film.chase_azimuth((0.0, 0.0), None), 135.0)


class _FakeSimulation:
    """Airborne from 0.1 s to the touchdown at 0.3 s, the landing turn at 0.25 s."""

    def __init__(self) -> None:
        class Data:
            time = 0.0
        self.data = Data()
        self.flight_events = []
        self.estimated_airborne = False
        self.phase = FlightPhase.GROUND

    def handle_key(self, key):
        self.phase = FlightPhase.TAKEOFF
        return "[JUMP INITIATED] Releasing spring!"

    def step(self) -> None:
        self.data.time = round(self.data.time + 0.001, 6)
        t = self.data.time
        self.estimated_airborne = 0.1 <= t < 0.3
        if t == 0.25:
            self.flight_events.append("[FLIGHT] Turning to the landing plane: 20 deg, 0.66 s to impact.")
        if t >= 0.3:
            self.phase = FlightPhase.GROUND


class _Writer:
    def __init__(self) -> None:
        self.frames = []

    def write(self, frame) -> None:
        self.frames.append(frame)


class _Film:
    """Records the state at each frame instead of rendering."""

    def __init__(self, simulation) -> None:
        self.simulation = simulation
        self.captions = film.Captions()
        self.jumped = False
        self.rows = []

    def frame(self, rate=1.0):
        if isinstance(self.simulation, JumperSimulation):
            self.rows.append(dict(film.hud_lines(self.simulation, rate)))
        return (float(self.simulation.data.time), self.simulation.phase, list(self.captions.current()))


class LandingTurnNoteTests(unittest.TestCase):
    def test_the_turn_note_is_shown_from_the_decision_until_the_touchdown(self) -> None:
        simulation = _FakeSimulation()
        stub, writer = _Film(simulation), _Writer()
        film.film_hop(simulation, stub, writer, fps=100.0, jump_at=0.05, after_settle=0.05)
        shown = [t for t, _, notes in writer.frames if notes]
        self.assertAlmostEqual(min(shown), 0.25)
        self.assertAlmostEqual(max(shown), 0.29)
        self.assertEqual(writer.frames[-1][2], [])


class _HoppingFake(_FakeSimulation):
    """Each jump: airborne 0.05-0.15 s after the command, GROUND at 0.2 s,
    the jump aim's report at 0.3 s."""

    def __init__(self) -> None:
        super().__init__()
        self.jumps = []

    def handle_key(self, key):
        self.jumps.append(self.data.time)
        self.phase = FlightPhase.TAKEOFF
        return None

    def step(self) -> None:
        self.data.time = round(self.data.time + 0.001, 6)
        if not self.jumps:
            return
        since = round(self.data.time - self.jumps[-1], 6)
        self.estimated_airborne = 0.05 <= since < 0.15
        if since == 0.2:
            self.phase = FlightPhase.GROUND
        if since == 0.3:
            self.flight_events.append("[AIM] Target 8.2 m away: leaning 8.1 deg towards it.")


class HopRunnerTests(unittest.TestCase):
    def test_jumps_again_after_the_legs_report_the_lean(self) -> None:
        simulation = _HoppingFake()
        stub = _Film(simulation)
        notes = []
        runner = film.HopRunner(simulation, stub, jump_at=0.05, hops=2, aim_pause=0.1)
        while not runner.settled(0.05):
            runner.advance(simulation.data.time + 0.01)
            notes.append((simulation.data.time, stub.jumped))
        self.assertEqual(simulation.jumps, [0.05, 0.45])  # landed 0.25, aimed 0.35, + 0.1 s
        # The target note is back (jumped False) between the landing and the next jump.
        self.assertTrue(all(not jumped for t, jumped in notes if 0.26 <= t < 0.45))
        self.assertTrue(all(jumped for t, jumped in notes if t >= 0.46))
        self.assertAlmostEqual(simulation.data.time, 0.7, delta=0.011)  # GROUND at 0.65 + 0.05 s

    def test_side_by_side_films_the_simulations_in_step(self) -> None:
        simulations = [_HoppingFake(), _HoppingFake()]

        class Panel(_Film):
            def frame(self, rate=1.0):
                return np.full((2, 3, 3), len(self.simulation.jumps), np.uint8)

        writer = _Writer()
        film.film_side_by_side(simulations, [Panel(s) for s in simulations], writer, fps=100.0,
                               jump_at=0.05, after_settle=0.05)
        self.assertEqual([s.jumps for s in simulations], [[0.05], [0.05]])
        self.assertEqual(writer.frames[-1].shape, (2, 6, 3))
        self.assertAlmostEqual(simulations[0].data.time, 0.3, delta=0.011)  # GROUND 0.25 + 0.05


@unittest.skipUnless(HAS_TERRAIN, "terrain_height.bin not generated")
class FilmHopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.simulation = JumperSimulation(self.model, self.data, "lqr", track_target=(10.0, 5.0))

    def test_jumps_and_films_in_simulated_time_until_the_cap(self) -> None:
        stub, writer = _Film(self.simulation), _Writer()
        film.film_hop(self.simulation, stub, writer, fps=50.0, jump_at=0.2, max_time=0.5)
        times = [t for t, _, _ in writer.frames]
        np.testing.assert_allclose(np.diff(times), 0.02, atol=1.5e-3)  # 1 ms steps
        self.assertGreaterEqual(times[-1], 0.5)
        phases = [p for _, p, _ in writer.frames]
        self.assertIs(phases[0], FlightPhase.DESCENT)  # spawn: the phases start in DESCENT
        self.assertIn(FlightPhase.TAKEOFF, phases)
        self.assertIn(FlightPhase.ASCENT, phases)
        self.assertTrue(stub.jumped)
        self.assertEqual(stub.captions.items, [])  # no landing turn this early
        self.assertIn("LQR on", [row["Attitude control"] for row in stub.rows])
        self.assertIn("bottom (-z) at the target", [row.get("Reference") for row in stub.rows])

    def test_panel_rows_on_the_ground(self) -> None:
        for _ in range(300):
            self.simulation.step()
        rows = dict(film.hud_lines(self.simulation, rate=0.15))
        self.assertEqual(rows["Time"], "0.30 s   (0.15x slow motion)")
        self.assertEqual(rows["Attitude control"], "off (on the ground)")
        self.assertNotIn("Reference", rows)
        self.assertTrue(rows["Wheels"].endswith("rev/s"))
        self.assertEqual(rows["Spring"], "compressed 257 of 257 mm")
        # The target (10, 5) from the spawn near the origin.
        self.assertRegex(film.target_note(self.simulation),
                         r"^Target is 11\.\d m away, leaning -?\d+\.\d deg towards it")

    @unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed")
    def test_renders_the_chase_view_belly_camera_and_panel_to_a_video(self) -> None:
        try:
            renderer = film.Film(self.simulation, 320, 180)
        except Exception as error:  # noqa: BLE001 - no display / GL here
            self.skipTest(f"no OpenGL: {error}")
        try:
            frame = renderer.frame()
            self.assertEqual(frame.shape, (180, 320, 3))
            plain = film.Film(self.simulation, 320, 180, belly_camera=False, hud=False)
            try:
                bare = plain.frame()
            finally:
                plain.close()
            camera_box = (slice(5, 60), slice(200, 315))  # top right
            panel_box = (slice(5, 60), slice(5, 100))  # top left
            self.assertGreater(np.abs(frame[camera_box].astype(int) - bare[camera_box]).mean(), 5)
            self.assertGreater(np.abs(frame[panel_box].astype(int) - bare[panel_box]).mean(), 1)
            with tempfile.TemporaryDirectory() as folder:
                writer = film.VideoWriter(Path(folder) / "clip.mp4", 320, 180, 30.0)
                writer.write(frame)
                writer.write(frame)
                writer.close()
                self.assertGreater((Path(folder) / "clip.mp4").stat().st_size, 0)
        finally:
            renderer.close()


if __name__ == "__main__":
    unittest.main()
