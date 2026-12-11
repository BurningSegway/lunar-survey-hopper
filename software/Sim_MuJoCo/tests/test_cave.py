import importlib.util
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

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


if __name__ == "__main__":
    unittest.main()
