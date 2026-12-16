from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

BUILD_DIR = Path(__file__).resolve().parents[1] / "build"
SCENE_PATH = BUILD_DIR / "Cave_Scene.xml"
CAVE_FILES = [BUILD_DIR / name for name in ("cave.obj", "cave_shell.xml", "cave_ground.xml")]


def load_convert_cave():
    spec = importlib.util.spec_from_file_location("convert_cave", BUILD_DIR / "convert_cave.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GroundWedgeTests(unittest.TestCase):
    def test_wedges_are_convex_and_tile_the_ground_round_the_hole(self) -> None:
        convert_cave = load_convert_cave()
        lower, upper, radius, count = np.array([-30.0, -50.0]), np.array([20.0, 10.0]), 2.0, 48
        wedges = convert_cave.ground_wedges(lower, upper, radius, 0.5, count)
        self.assertEqual(len(wedges), count)
        area = 0.0
        for wedge in wedges:
            top = wedge[: len(wedge) // 2, :2]
            # Convex: every outline point is a vertex of the hull (MuJoCo
            # collides with the hull, so a concave wedge would fill the hole).
            self.assertEqual(len(ConvexHull(top).vertices), len(top))
            area += ConvexHull(top).volume
        hole = 0.5 * count * radius**2 * math.sin(2 * math.pi / count)
        self.assertAlmostEqual(area, np.prod(upper - lower) - hole, places=6)


class SkylightCheckTests(unittest.TestCase):
    def test_a_blocked_shaft_is_refused(self) -> None:
        convert_cave = load_convert_cave()
        shaft = trimesh.creation.cylinder(radius=2.0, height=4.0, sections=32)
        centre = np.zeros(2)
        with self.assertRaisesRegex(RuntimeError, "blocked"):  # its lid is still on
            convert_cave.check_skylight_open(shaft, centre, 1.5, 0.0)
        walls = np.abs(shaft.face_normals[:, 2]) < 0.5
        open_shaft = trimesh.Trimesh(shaft.vertices, shaft.faces[walls], process=False)
        convert_cave.check_skylight_open(open_shaft, centre, 1.5, 0.0)

    def test_demagnify_undoes_magnify(self) -> None:
        convert_cave = load_convert_cave()
        centre = np.array([1.0, -2.0, 0.5])
        points = np.vstack([centre, np.random.default_rng(0).normal(centre, 4.0, (500, 3))])
        zoomed = convert_cave.magnify(points, centre, 3.0, 5.0)
        np.testing.assert_allclose(convert_cave.demagnify(zoomed, centre, 3.0, 5.0), points, atol=1e-9)
        near = np.linalg.norm(points - centre, axis=1) < 3.0
        np.testing.assert_allclose(zoomed[near] - centre, 5.0 * (points[near] - centre))


@unittest.skipUnless(
    all(path.is_file() for path in CAVE_FILES),
    "Generate the cave with build/convert_cave.py (see README 'Lava tube cave')",
)
class CaveSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        shell = [
            geom for geom in range(cls.model.ngeom)
            if cls.model.geom(geom).name.startswith("cave_shell_")
        ]
        # MuJoCo re-centres each mesh on its centroid: back to world coordinates.
        data = mujoco.MjData(cls.model)
        mujoco.mj_kinematics(cls.model, data)
        lowest = []
        for geom in shell:
            mesh = cls.model.geom_dataid[geom]
            start = cls.model.mesh_vertadr[mesh]
            local = cls.model.mesh_vert[start : start + cls.model.mesh_vertnum[mesh]]
            world = data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T
            lowest.append(world[:, 2].min())
        cls.cave_bottom = float(min(lowest))

    def drop(self, positions, velocities, seconds: float) -> tuple[np.ndarray, float]:
        """Final ball positions and the lowest z any ball reached."""
        data = mujoco.MjData(self.model)
        balls = [self.model.body(f"ball_{k}") for k in range(3)]
        for ball, position, velocity in zip(balls, positions, velocities):
            joint = self.model.joint(int(ball.jntadr[0]))
            data.qpos[joint.qposadr[0] : joint.qposadr[0] + 3] = position
            data.qvel[joint.dofadr[0] : joint.dofadr[0] + 3] = velocity
        lowest = math.inf
        ids = [ball.id for ball in balls]
        for _ in range(int(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, data)
            lowest = min(lowest, float(data.xpos[ids, 2].min()))
        return data.xpos[ids].copy(), lowest

    def test_balls_fall_through_the_skylight_onto_the_cave_floor(self) -> None:
        positions = [[0, 0, 2], [0.8, 0.4, 4], [-0.6, -0.7, 6]]
        final, lowest = self.drop(positions, [[0, 0, 0]] * 3, 8.0)
        self.assertTrue((final[:, 2] < -3.0).all(), final)  # below the roof
        self.assertGreater(lowest, self.cave_bottom)  # never through the floor

    def test_ground_holds_away_from_the_skylight(self) -> None:
        positions = [[10, 0, 1], [0, -10, 1], [-5, 5, 1]]
        final, _ = self.drop(positions, [[0, 0, 0]] * 3, 3.0)
        np.testing.assert_allclose(final[:, 2], 0.15, atol=0.01)

    def test_fast_balls_do_not_go_through_the_walls(self) -> None:
        # Hopper landing speeds on the Moon reach ~7 m/s; a ball through the
        # shell would fall below the cave forever.
        positions = [[0, 0, -12], [0.3, 0.3, -12], [-0.3, -0.3, -12]]
        for angle in np.radians([0, 45, 90, 135, 180, 225, 270, 315]):
            direction = [math.cos(angle), math.sin(angle), -0.3]
            final, lowest = self.drop(positions, [np.multiply(7.0, direction)] * 3, 4.0)
            self.assertGreater(lowest, self.cave_bottom, f"{math.degrees(angle):.0f} deg")
            self.assertTrue((final[:, 2] < 0).all())


ROBOT_MODEL = BUILD_DIR / "Jumping_Robot.xml"
TERRAIN_XML = BUILD_DIR / "terrain.xml"


def cave_on_the_map() -> bool:
    return TERRAIN_XML.is_file() and "cave_shell_" in TERRAIN_XML.read_text()


@unittest.skipUnless(
    cave_on_the_map(),
    "Put the cave under the terrain with build/convert_cave.py --terrain "
    "(see README 'Lava tube cave')",
)
class CaveUnderTerrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from jumper_sim.ray_casting import HeightfieldRayCaster

        cls.model = mujoco.MjModel.from_xml_path(str(ROBOT_MODEL))
        cls.caster = HeightfieldRayCaster(cls.model)
        rows, cols = np.nonzero(cls.caster.hole)
        # The skylight: the middle of the heightfield's window.
        cls.skylight = np.array([
            cls.caster._x0 + cls.caster._dx * cols.mean(),
            cls.caster._y0 + cls.caster._dy * rows.mean(),
        ])
        cls.cave_bottom = min(float(tile.vertices[:, 2].min()) for tile in cls.caster._cave_objects)

    def simulation(self, x: float, y: float, z: float):
        from jumper_sim.lidar import LIVOX_MID360
        from jumper_sim.simulation import JumperSimulation

        data = mujoco.MjData(self.model)
        # Few lidar points: the CPU caster is slow in the shaft.
        simulation = JumperSimulation(
            self.model, data, "lqr", lidar=replace(LIVOX_MID360, point_fraction=0.02))
        root = self.model.joint("root")
        data.qpos[root.qposadr[0] : root.qposadr[0] + 3] = (x, y, z)
        mujoco.mj_forward(self.model, data)
        return simulation, data

    def test_robot_drops_through_the_skylight_onto_the_cave_floor(self) -> None:
        simulation, data = self.simulation(*self.skylight, 1.0)
        scanned = []
        scan = simulation.lidar.scan
        simulation.lidar.scan = lambda *args: scanned.append(scan(*args)) or scanned[-1]
        base = self.model.body("base_link").id
        lowest = math.inf
        # Lands ~3.7 s after the drop, bounces, rests on the shell by ~6.5 s.
        while data.time < 8.0:
            simulation.step()
            lowest = min(lowest, float(data.xpos[base, 2]))
        self.assertLess(data.xpos[base, 2], -3.0)  # in the cave, below its roof
        self.assertGreater(lowest, self.cave_bottom)
        self.assertTrue(simulation.robot_touches_terrain())  # the shell is ground
        # On the way down the lidar saw the cave below the ground.
        points = np.concatenate([returns.points for returns in scanned])
        self.assertLess(float(np.min(points[:, 2])), -3.0)

    def test_ground_round_the_skylight_holds(self) -> None:
        x, y = self.skylight + (0.0, 2.6)  # on the window's prisms
        simulation, data = self.simulation(x, y, 1.0)
        while data.time < 3.0:
            simulation.step()
        ground = float(self.caster.height(np.array([x]), np.array([y]))[0])
        self.assertGreater(data.xpos[self.model.body("base_link").id, 2], ground)
        self.assertTrue(simulation.robot_touches_terrain())

    def test_lidar_sees_down_the_skylight_onto_the_cave_floor(self) -> None:
        origin = np.array([*self.skylight, 5.0])
        rng = np.random.default_rng(0)
        directions = rng.normal(size=(200, 3)) * (0.1, 0.1, 1.0)
        directions[:, 2] = -1.0 - np.abs(directions[:, 2])  # within ~15 deg of down
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances = self.caster.cast(origin, directions, 40.0)
        self.assertFalse(np.isnan(distances).any())
        floor = origin[2] + distances * directions[:, 2]
        self.assertLess(np.median(floor), -5.0)  # well below the ground
        # Same as MuJoCo's rays (group 2: terrain and window, 1: shell).
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        groups = np.array([0, 1, 1, 0, 0, 0], np.uint8)
        base = self.model.body("base_link").id
        reference = np.array([
            mujoco.mj_ray(self.model, data, origin, d, groups, 1, base, np.zeros(1, np.int32))
            for d in directions
        ])
        # MuJoCo hits each prism's convex hull, which at a sharp crease of the
        # cave pokes a few cm past the neighbouring triangle.
        difference = np.abs(distances - reference)
        self.assertLess(float(difference.max()), 0.05)
        self.assertGreater(float(np.mean(difference < 1e-3)), 0.95)

    def test_gpu_caster_agrees_in_the_shaft_and_cave(self) -> None:
        from jumper_sim.gpu_ray_caster import WarpRayCaster, gpu_available

        if not gpu_available():
            self.skipTest("needs an NVIDIA GPU (Warp)")
        gpu = WarpRayCaster(self.caster)
        rng = np.random.default_rng(1)
        directions = rng.normal(size=(2000, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        for z in (5.0, -0.5, self.cave_bottom + 2.0):
            origin = np.array([*self.skylight, z])
            np.testing.assert_allclose(
                gpu.cast(origin, directions, 40.0), self.caster.cast(origin, directions, 40.0),
                atol=1e-3, err_msg=f"from z = {z}")

    def test_ground_height_round_the_hole_and_none_over_it(self) -> None:
        x, y = self.skylight
        self.assertTrue(math.isnan(self.caster.height(np.array([x]), np.array([y]))[0]))
        # On the window's prisms: the original heightfield.
        raw = np.fromfile(BUILD_DIR / "terrain_height.bin", "<f4")[2:]
        raw = raw.reshape(self.caster._rows, self.caster._cols)
        known = ~np.isnan(self.caster._ground)
        np.testing.assert_allclose(self.caster._ground[known], raw[known], atol=1e-3)
        # A track target over the hole parks the target object (no NaN pose).
        from jumper_sim.simulation import JumperSimulation

        model = mujoco.MjModel.from_xml_path(str(ROBOT_MODEL))
        JumperSimulation(model, mujoco.MjData(model), "lqr", track_target=(x, y))
        position = model.geom("target_object").pos
        self.assertTrue(np.isfinite(position).all())
        self.assertLess(position[2], -50.0)

    def test_cave_is_drawn_as_simulated(self) -> None:
        # No separate visual mesh: the viewer shows the collision shell, in a
        # group drawn by default, apart from the ground's (key 2 hides that).
        names = [self.model.geom(geom).name for geom in range(self.model.ngeom)]
        self.assertNotIn("cave_visual", names)
        shell = [geom for geom, name in enumerate(names) if name.startswith("cave_shell_")]
        self.assertEqual(set(self.model.geom_group[shell]), {1})
        self.assertEqual(mujoco.MjvOption().geomgroup[1], 1)
        self.assertNotEqual(self.model.geom("terrain_collision").group[0], 1)
        self.assertTrue((self.model.geom_contype[shell] > 0).all())
        self.assertTrue((self.model.geom_rgba[shell, 3] == 1.0).all())

    def test_cave_is_below_the_heightfield_except_its_shaft(self) -> None:
        # The heightfield is solid from its base up: the cave must not reach
        # into it, except the shaft under the window.
        x0, x1, y0, y1 = self.caster._window
        for tile in self.caster._cave_objects:
            vertices = tile.vertices
            under_window = (
                (vertices[:, 0] > x0) & (vertices[:, 0] < x1)
                & (vertices[:, 1] > y0) & (vertices[:, 1] < y1)
            )
            self.assertTrue((vertices[~under_window, 2] < self.caster._bottom).all())


if __name__ == "__main__":
    unittest.main()
