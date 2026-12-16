
from dataclasses import astuple, replace
from pathlib import Path
import json
import math
import socket
import tempfile
import unittest

import mujoco
import numpy as np

from jumper_sim.simulation import (
    CONTROL_PERIOD,
    EARTH_GRAVITY,
    FLIGHT_DEBOUNCE,
    JUMP_WINDUP_FORCE,
    MOON_GRAVITY,
    WINCH_SPEED,
    JumperSimulation,
    LidarLandingReference,
    WheelControlMode,
    min_draw_back,
)
from jumper_sim.controller import (
    ReactionWheelTuning,
    WheelSpeeds,
    limit_wheel_command,
    robot_inertia,
    wheel_effective_inertia,
)
from jumper_sim.cube_model import (
    JUMP_SPRING,
    JUMP_SPRING_COUNT,
    ROBOT_MASS,
    SENSOR_CUBE,
    dynamics as cube_dynamics,
)
from jumper_sim.ray_casting import TERRAIN_GEOM_GROUP, HeightfieldRayCaster, terrain_geom_ids
from jumper_sim.flight_phase import FlightPhase
from jumper_sim.ground_contact import FREE_FALL_DELAY
from jumper_sim.pointcloud import PointCloudRecorder, read_arcs, read_ply, read_touchdowns
from jumper_sim.telemetry import UdpTelemetry
from jumper_sim.lidar import LIVOX_MID360
from jumper_sim.visualization import (
    MAP_READ_RGBA, WALK_SEGMENTS, draw_flight_target, draw_height_label, draw_landing_map,
    draw_landing_plane,
)

def heightfield_pieces(model):
    """For each terrain heightfield geom, a test of whether (n, 2) points
    are over it."""
    tests = []
    for g in terrain_geom_ids(model):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_HFIELD:
            continue
        half = model.hfield_size[model.geom_dataid[g]][:2]
        low, high = model.geom_pos[g][:2] - half, model.geom_pos[g][:2] + half
        tests.append(lambda xy, low=low, high=high: np.all((xy >= low) & (xy <= high), axis=-1))
    return tests


def mujoco_ray_distances(model, data, origin, directions, max_range):
    """Reference distances from MuJoCo's mj_multiRay (NaN for no hit)."""
    n = len(directions)
    group = np.zeros(6, dtype=np.uint8)
    group[TERRAIN_GEOM_GROUP] = 1
    geom_ids = np.zeros(n, dtype=np.int32)
    dist = np.zeros(n)
    vec = np.ascontiguousarray(directions, dtype=float).ravel()
    pnt = np.asarray(origin, dtype=float)
    try:  # MuJoCo >= 3.3 has an extra optional "normal" output.
        mujoco.mj_multiRay(model, data, pnt, vec, group, True, -1, geom_ids, dist, None, n, max_range)
    except TypeError:
        mujoco.mj_multiRay(model, data, pnt, vec, group, True, -1, geom_ids, dist, n, max_range)
    dist[(geom_ids < 0) | (dist > max_range)] = np.nan
    return dist


MODEL_PATH = Path(__file__).resolve().parents[1] / "build" / "Jumping_Robot.xml"
# A cube face (half size 0.15 m) 1 cm above the spawn ground: dropped from
# higher up, the controller rights the robot before it lands.
ON_ITS_SIDE_HEIGHT = 0.16
TERRAIN_ASSETS = (MODEL_PATH.parent / "terrain_height.bin", MODEL_PATH.parent / "terrain.xml")


@unittest.skipUnless(
    MODEL_PATH.is_file() and all(path.is_file() for path in TERRAIN_ASSETS),
    "Generate build/terrain_height.bin and terrain.xml with build/convert_terrain.py "
    "before running model tests.",
)
class SimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.simulation = JumperSimulation(self.model, self.data, "pid")

    def test_model_is_fitted_to_the_cube_and_springs(self) -> None:
        # build/fit_robot_model.py: in flight the robot is the report's model.
        ids = self.simulation.ids
        inertia = robot_inertia(self.model, ids.root_joint, ids.wheel_joints)
        np.testing.assert_allclose(inertia.rigid_body, SENSOR_CUBE.j_c, atol=1e-7)
        np.testing.assert_allclose(inertia.wheel_spin, (SENSOR_CUBE.wheel_inertia,) * 3)
        self.assertAlmostEqual(inertia.mass, ROBOT_MASS)
        for wheel in ids.wheel_joints:
            self.assertAlmostEqual(self.model.body_mass[self.model.jnt_bodyid[wheel]],
                                   SENSOR_CUBE.wheel_mass)
        joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jump_joint")
        self.assertAlmostEqual(
            float(self.model.jnt_stiffness[joint]), JUMP_SPRING_COUNT * JUMP_SPRING.stiffness
        )
        # Wound to full compression at q = 0, released to the free length.
        np.testing.assert_allclose(self.model.jnt_range[joint], (0.0, JUMP_SPRING.stroke))
        self.assertAlmostEqual(float(self.model.qpos_spring[self.model.jnt_qposadr[joint]]), JUMP_SPRING.stroke)
        self.assertGreater(-JUMP_WINDUP_FORCE, JUMP_SPRING_COUNT * JUMP_SPRING.max_force)

    def test_flying_robot_follows_the_reports_cube_model(self) -> None:
        # Tumbling with spun wheels and varying wheel torques: the report's
        # f(x, u) with u = tau, fed the wheels' net torque (motor minus
        # bearing friction), tracks MuJoCo.
        ids = self.simulation.ids
        self.model.opt.gravity[:] = 0.0
        qa = self.model.jnt_qposadr[ids.root_joint]
        va = self.model.jnt_dofadr[ids.root_joint]
        wheel_dofs = [self.model.jnt_dofadr[j] for j in ids.wheel_joints]
        self.data.qpos[qa + 2] = 20.0  # in the air, foot wound (q = 0)
        self.data.qvel[:] = 0.0
        self.data.qvel[va + 3:va + 6] = (0.7, -0.4, 1.1)
        self.data.qvel[wheel_dofs] = (50.0, -30.0, 80.0)
        mujoco.mj_forward(self.model, self.data)

        def state():
            w, x, y, z = self.data.qpos[qa + 3:qa + 7]
            return np.concatenate([[x, y, z, w], self.data.qvel[va + 3:va + 6]])

        x, dt = state(), float(self.model.opt.timestep)
        for k in range(300):
            self.data.ctrl[:] = 0.0
            self.data.ctrl[ids.wind_up_actuator] = JUMP_WINDUP_FORCE
            self.data.ctrl[list(ids.wheel_actuators)] = 0.4 * np.sin(k * dt * np.array([20.0, 31.0, 17.0]))
            motor = self.data.ctrl[list(ids.wheel_actuators)].copy()
            before = self.data.qvel[wheel_dofs].copy()
            mujoco.mj_step(self.model, self.data)
            after = self.data.qvel[wheel_dofs].copy()
            friction = self.model.dof_damping[wheel_dofs]
            k1 = cube_dynamics(x, before, motor - friction * before)
            k2 = cube_dynamics(x + dt * k1, after, motor - friction * after)
            x = x + 0.5 * dt * (k1 + k2)
            x[:4] /= np.linalg.norm(x[:4])
        mujoco_state = state()
        np.testing.assert_allclose(x[4:], mujoco_state[4:], atol=0.01)
        self.assertLess(math.degrees(2.0 * math.acos(min(1.0, abs(float(x[:4] @ mujoco_state[:4]))))), 0.3)

    def test_jump_foot_extends_the_springs_stroke_and_winds_back(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr", landing_reference=False)
        while self.data.time < 2.0:
            simulation.step()
        joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jump_joint")
        foot = self.model.jnt_qposadr[joint]
        self.assertAlmostEqual(float(self.data.qpos[foot]), 0.0, delta=0.005)  # wound
        va = self.model.jnt_dofadr[simulation.ids.root_joint]
        simulation.handle_key("space")
        speed, extension = 0.0, 0.0
        while self.data.time < 4.0:
            simulation.step()
            speed = max(speed, float(self.data.qvel[va + 2]))
            extension = max(extension, float(self.data.qpos[foot]))
        self.assertAlmostEqual(extension, JUMP_SPRING.stroke, delta=0.005)
        self.assertAlmostEqual(float(self.data.qpos[foot]), 0.0, delta=0.005)  # wound back
        # The foot starts at the cube's bottom, 12.75 cm above the ground: the
        # springs spend much of their energy on it before it pushes off.
        # (6.4 m/s here; all of it in the robot would give 10.3 m/s.)
        ideal = math.sqrt(2.0 * JUMP_SPRING_COUNT * JUMP_SPRING.energy / ROBOT_MASS)
        self.assertGreater(speed, 0.5 * ideal)
        self.assertLess(speed, 0.75 * ideal)

    def _earth_hop_rise(self, draw_back: float | None) -> tuple[float, float]:
        """(foot position wound before the jump, base rise at the apex) of an
        Earth hop straight up from the spawn."""
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        simulation = JumperSimulation(model, data, "lqr", gravity=EARTH_GRAVITY,
                                      landing_reference=False, draw_back=draw_back)
        foot = model.jnt_qposadr[model.actuator_trnid[simulation.ids.wind_up_actuator][0]]
        body = model.jnt_bodyid[simulation.ids.root_joint]
        while data.time < 0.5:
            simulation.step()
        wound, start = float(data.qpos[foot]), float(data.xpos[body][2])
        simulation.handle_key("space")
        top = start
        while data.time < 2.5:
            simulation.step()
            top = max(top, float(data.xpos[body][2]))
        return wound, top - start

    def test_smallest_draw_back_leaves_the_wound_foot_level_with_the_leg_tips(self) -> None:
        # The foot's bottom 12.75 cm above the leg tips' at full compression.
        self.assertAlmostEqual(min_draw_back(self.model), JUMP_SPRING.stroke - 0.1275, places=4)
        self.assertEqual(self.simulation.draw_back, JUMP_SPRING.stroke)  # the default
        with self.assertRaises(ValueError):
            self.simulation.set_draw_back(0.1)
        with self.assertRaises(ValueError):
            self.simulation.set_draw_back(JUMP_SPRING.stroke + 0.01)

    def test_a_smaller_draw_back_winds_the_foot_less_and_hops_lower(self) -> None:
        smallest = min_draw_back(self.model)
        wound, rise = self._earth_hop_rise(smallest)
        self.assertAlmostEqual(wound, JUMP_SPRING.stroke - smallest, delta=0.005)  # on the stop
        full_wound, full_rise = self._earth_hop_rise(None)
        self.assertAlmostEqual(full_wound, 0.0, delta=0.005)
        # Measured: 1.20 vs 2.05 m on Earth (Moon 7.2 vs 11.7 m).
        self.assertLess(rise, 0.7 * full_rise)
        self.assertGreater(rise, 0.4 * full_rise)

    def test_a_new_draw_back_moves_the_stop_at_the_winch_speed(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr", landing_reference=False)
        foot = self.model.jnt_qposadr[self.model.actuator_trnid[simulation.ids.wind_up_actuator][0]]
        joint = self.model.actuator_trnid[simulation.ids.wind_up_actuator][0]
        va = self.model.jnt_dofadr[simulation.ids.root_joint]
        while self.data.time < 1.0:
            simulation.step()
        simulation.set_draw_back(min_draw_back(self.model))
        speed = 0.0
        while self.data.time < 2.0:
            simulation.step()
            speed = max(speed, float(np.linalg.norm(self.data.qvel[va : va + 3])))
        moved = WINCH_SPEED * 1.0
        self.assertAlmostEqual(float(self.model.jnt_range[joint][0]), moved, delta=0.002)
        self.assertAlmostEqual(float(self.data.qpos[foot]), moved, delta=0.005)  # foot on the stop
        self.assertLess(speed, 0.1)  # the robot is not kicked
        simulation.reset()  # wound at the draw-back again, at once
        self.assertAlmostEqual(float(self.model.jnt_range[joint][0]),
                               JUMP_SPRING.stroke - min_draw_back(self.model))
        self.assertAlmostEqual(float(self.data.qpos[foot]), float(self.model.jnt_range[joint][0]))

    def test_up_and_down_step_the_draw_back_between_full_and_smallest(self) -> None:
        simulation, full = self.simulation, JUMP_SPRING.stroke
        self.assertEqual(simulation.draw_back, full)  # the default: 100 %
        self.assertIn("100%", simulation.handle_key("up"))
        self.assertEqual(simulation.draw_back, full)
        self.assertIn("95%", simulation.handle_key("down"))
        self.assertAlmostEqual(simulation.draw_back, 0.95 * full)
        for _ in range(20):
            simulation.handle_key("down")
        self.assertAlmostEqual(simulation.draw_back, min_draw_back(self.model))
        self.assertIn("55%", simulation.handle_key("up"))  # back onto the 5 % steps
        simulation.reset()
        self.assertAlmostEqual(simulation.draw_back, 0.55 * full)  # kept over a reset
        for _ in range(20):
            simulation.handle_key("up")
        self.assertEqual(simulation.draw_back, full)

    def test_label_shows_the_draw_back_only_when_not_full(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr", landing_reference=False)
        scene = mujoco.MjvScene(self.model, maxgeom=4)
        self.assertEqual(draw_height_label(scene, simulation, spring=True), 0)
        simulation.handle_key("down")
        self.assertEqual(draw_height_label(scene, simulation, spring=True), 1)
        self.assertEqual(scene.geoms[0].label, "spring 95% (winding)")
        while simulation.winding and self.data.time < 1.0:
            simulation.step()
        self.assertAlmostEqual(self.data.time, 0.05 * JUMP_SPRING.stroke / WINCH_SPEED, delta=0.01)
        scene.ngeom = 0
        draw_height_label(scene, simulation, spring=True)
        self.assertTrue(scene.geoms[0].label.endswith("spring 95%"))

    def test_takeoff_holds_the_attitude_from_before_the_jump(self) -> None:
        # Leaning towards the target, then jumping: the push turns the body,
        # but the flight starts from (and TAKEOFF holds) the attitude at the
        # jump command.
        simulation = JumperSimulation(self.model, self.data, "lqr", track_target=(10.0, 5.0),
                                      lidar=replace(LIVOX_MID360, point_fraction=0.01))
        while self.data.time < 4.0:
            simulation.step()
        qa = self.model.jnt_qposadr[simulation.ids.root_joint]
        before = self.data.qpos[qa + 3 : qa + 7].copy()
        started = []
        start_flight = simulation.flight_reference.start_flight

        def record(attitude, *args):
            start_flight(attitude, *args)
            held_reference = simulation.flight_reference.update(
                FlightPhase.TAKEOFF, np.zeros(3), 0.0, lambda yaw: (1.0, 0.0, 0.0, 0.0))
            started.append((np.array(attitude), self.data.qpos[qa + 3 : qa + 7].copy(),
                            np.array(held_reference)))

        simulation.flight_reference.start_flight = record
        simulation.handle_key("space")
        while not started and self.data.time < 5.0:
            simulation.step()
        held, at_start, held_reference = started[0]
        np.testing.assert_allclose(held, before)
        angle = lambda a, b: math.degrees(2.0 * math.acos(min(1.0, abs(float(a @ b)))))
        self.assertGreater(angle(at_start, before), 1.0)  # the push turned the body
        # TAKEOFF holds it (the reference has no rate limit, so check it
        # before an ASCENT update moves it to the target).
        np.testing.assert_allclose(held_reference, before, atol=1e-12)

    def test_friction_tuning_matches_model_wheel_damping(self) -> None:
        for joint_id in self.simulation.ids.wheel_joints:
            self.assertAlmostEqual(
                float(self.model.dof_damping[self.model.jnt_dofadr[joint_id]]),
                self.simulation.tuning.wheel_viscous_friction,
            )

    def test_heightfield_ray_caster_matches_mujoco(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        fast = HeightfieldRayCaster(self.model)
        rng = np.random.default_rng(4)
        # The last two: long rays from high up, mostly over blocks the march
        # skips (HeightfieldRayCaster.BLOCK).
        for origin, reach in (((0.0, 0.0, 3.0), 15.0), ((5.0, -3.0, 8.0), 15.0),
                              ((-12.0, 7.0, 1.0), 15.0), ((3.0, 2.0, 20.0), 40.0),
                              ((-20.0, -15.0, 12.0), 40.0)):
            directions = rng.standard_normal((400, 3))
            directions[:, 2] = -np.abs(directions[:, 2])
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            a = fast.cast(np.array(origin), directions, reach)
            b = mujoco_ray_distances(self.model, self.data, origin, directions, reach)
            # With the cave the heightfield is in pieces round the skylight;
            # mj_ray misreports rays entering a heightfield through its side
            # (hits above the ground at the edge, or misses it), so compare
            # the rays that stay over the piece they start over (all, without
            # the cave).
            travel = np.fmax(np.nan_to_num(a, nan=reach), np.nan_to_num(b, nan=reach))
            end = np.array(origin)[:2] + directions[:, :2] * travel[:, None]
            same = [inside(np.array(origin[:2])) & inside(end) for inside in heightfield_pieces(self.model)]
            same = np.any(same, axis=0)
            self.assertGreater(same.mean(), 0.5)
            a, b = a[same], b[same]
            np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
            np.testing.assert_allclose(a[np.isfinite(a)], b[np.isfinite(b)], atol=1e-6)

    def test_landing_reference_fits_the_ground_at_the_predicted_landing_spot(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        self.assertIsNotNone(simulation.landing_reference)
        x, y = -4.0, 7.47  # ~17 deg slope
        truth = self._throw(simulation, x, y, apex=6.0)
        scans_in_contact = []
        original_scan = simulation.lidar.scan

        def scan(data, duration):
            scans_in_contact.append(simulation.in_contact)
            return original_scan(data, duration)

        simulation.lidar.scan = scan
        while not simulation.robot_touches_terrain() and self.data.time < 8.0:
            simulation.step()
        plane = simulation.landing_reference.plane
        self.assertGreater(plane.accepted, 10)
        # The jump's points around the predicted spot give its slope.
        self.assertGreater(math.degrees(math.acos(plane.normal[2])), 10.0)
        self.assertLess(math.degrees(math.acos(min(1.0, float(plane.normal @ truth)))), 3.0)
        body_z = self.data.xmat[self.model.jnt_bodyid[simulation.ids.root_joint]].reshape(3, 3)[:, 2]
        self.assertLess(math.degrees(math.acos(min(1.0, float(body_z @ truth)))), 3.0)
        visual = simulation.landing_reference.visual
        self.assertLess(math.hypot(visual.anchor[0] - x, visual.anchor[1] - y), 0.5)
        self.assertLessEqual(len(visual.points), 150)
        # The lidar only scans while airborne (bounces are flights).
        for _ in range(1500):
            simulation.step()
        self.assertTrue(scans_in_contact)
        self.assertNotIn(True, scans_in_contact)
        telemetry = simulation.telemetry_payload()
        self.assertNotEqual((telemetry["roll_ref"], telemetry["pitch_ref"]), (0.0, 0.0))
        # A new jump starts from "level" with an empty map.
        simulation.handle_key("space")
        np.testing.assert_allclose(plane.normal, (0.0, 0.0, 1.0))
        self.assertEqual(simulation.landing_reference.map.count, 0)

    def _throw(self, simulation, x, y, apex, distance=5.0, heading=0.0):
        """Launch the robot as a hop that lands on (x, y), apex ``apex`` above
        it, Moon gravity; returns the true ground normal there (0.5 m disc)."""
        caster = HeightfieldRayCaster(self.model)
        g = MOON_GRAVITY
        self.model.opt.gravity[2] = -g
        direction = np.array([math.cos(heading), math.sin(heading)])
        start = np.array([x, y]) - distance * direction
        start_z = float(caster.height(start[:1], start[1:])[0]) + 0.6
        ground = float(caster.height(np.array([x]), np.array([y]))[0])
        up = math.sqrt(2.0 * g * (ground + apex - start_z))
        flight = up / g + math.sqrt(2.0 * (apex - 0.3) / g)
        self.data.qpos[:3] = (*start, start_z)
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qvel[:3] = (*(distance / flight * direction), up)
        mujoco.mj_forward(self.model, self.data)
        # As after a real lift-off: in ASCENT, the IMU's vertical velocity known.
        simulation.flight_phase.phase = FlightPhase.ASCENT
        simulation.flight_phase.estimator.vertical_velocity = up
        simulation.landing_reference.reset(float(self.data.time))
        simulation.trajectory.latch(float(self.data.time), self.data.qpos[:3], self.data.qvel[:3], g)
        g_ = np.linspace(-0.5, 0.5, 41)
        gx, gy = np.meshgrid(g_, g_)
        inside = gx**2 + gy**2 <= 0.25
        a, b, _ = np.linalg.lstsq(np.column_stack([gx[inside], gy[inside], np.ones(inside.sum())]),
                                  caster.height(gx[inside] + x, gy[inside] + y), rcond=None)[0]
        normal = np.array([-a, -b, 1.0])
        return normal / np.linalg.norm(normal)

    def _drop(self, simulation, height=1.5, x=0.0, y=0.0):
        caster = HeightfieldRayCaster(self.model)
        ground = float(caster.height(np.array([x]), np.array([y]))[0])
        self.data.qpos[:3] = (x, y, ground + height)
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        if simulation.landing_reference is not None:
            simulation.landing_reference.reset(float(self.data.time))
        simulation.trajectory.latch(float(self.data.time), self.data.qpos[:3], np.zeros(3),
                                    -float(self.model.opt.gravity[2]))

    def test_contact_gating_switches_modes_and_bleeds_wheels(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        self.assertTrue(simulation.contact_gating)
        self.model.opt.gravity[2] = -MOON_GRAVITY
        self._drop(simulation)
        for joint_id, speed in zip(simulation.ids.wheel_joints, (30.0, -20.0, 10.0)):
            self.data.qvel[self.model.jnt_dofadr[joint_id]] = speed
        simulation.step()
        self.assertFalse(simulation.in_contact)
        self.assertIs(simulation.wheel_control_mode, WheelControlMode.STABILIZING)
        while not simulation.in_contact and self.data.time < 3.0:
            simulation.step()
        self.assertTrue(simulation.in_contact)
        self.assertIs(simulation.wheel_control_mode, WheelControlMode.RESTING)
        # In contact only the rest controller acts: it ramps every wheel down.
        # (It tracks a speed ramp, so while a wheel slows faster than the ramp
        # its torque can briefly push along the spin.)
        at_contact = np.abs(astuple(simulation.read_wheel_speeds()))
        for _ in range(500):
            simulation.step()
        if simulation.in_contact:
            later = np.abs(astuple(simulation.read_wheel_speeds()))
            self.assertTrue(np.all(later[at_contact > 1.0] < at_contact[at_contact > 1.0]))
        for _ in range(6000):
            simulation.step()
        if simulation.in_contact:
            self.assertLess(max(abs(v) for v in astuple(simulation.read_wheel_speeds())), 1.0)

    def test_short_contact_gaps_do_not_count_as_flight(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        simulation._update_contact_phase(True)
        self.assertTrue(simulation.in_contact)
        gap_steps = int(0.5 * FLIGHT_DEBOUNCE / self.model.opt.timestep)
        for _ in range(gap_steps):
            simulation._update_contact_phase(False)
        self.assertTrue(simulation.in_contact)
        simulation._update_contact_phase(True)
        for _ in range(int(1.2 * FLIGHT_DEBOUNCE / self.model.opt.timestep)):
            simulation._update_contact_phase(False)
        self.assertFalse(simulation.in_contact)
        self.assertEqual(simulation.contact_phases, 1)

    def test_lift_off_holds_current_heading(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        yaw = 0.7
        self.data.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        mujoco.mj_forward(self.model, self.data)
        simulation._set_airborne(False)  # the IMU's contact estimate
        simulation._set_airborne(True)
        self.assertAlmostEqual(simulation.yaw_reference, yaw, places=9)

    def test_disabled_wheels_stay_disabled_through_contact_changes(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        simulation.handle_key("x")
        simulation._set_airborne(False)
        self.assertIs(simulation.wheel_control_mode, WheelControlMode.DISABLED)
        simulation.handle_key("c")
        self.assertIs(simulation.wheel_control_mode, WheelControlMode.RESTING)

    def test_both_controllers_run_the_same_hop_process(self) -> None:
        # PID and LQR are compared on the same chain: lidar landing plane,
        # contact gating, target tracking on ascent and leaning to the target.
        for controller in ("pid", "lqr"):
            with self.subTest(controller=controller):
                simulation = JumperSimulation(self.model, self.data, controller, track_target=(4.0, 1.0))
                self.assertTrue(simulation.contact_gating)
                self.assertIsNotNone(simulation.landing_reference)
                self.assertIsNotNone(simulation.flight_reference)
                self.assertIsNotNone(simulation.jump_aim)
                np.testing.assert_allclose(simulation.track_target_point[:2], (4.0, 1.0))
        # Only the LQR cancels bearing friction (the PID gains rely on it as damping).
        self.assertFalse(JumperSimulation(self.model, self.data, "pid").compensate_wheel_friction)
        self.assertTrue(JumperSimulation(self.model, self.data, "lqr").compensate_wheel_friction)

    def test_landing_plane_overlay_is_drawn(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        self._throw(simulation, -4.0, 7.47, apex=3.0)
        scene = mujoco.MjvScene(self.model, maxgeom=500)
        self.assertEqual(draw_landing_plane(scene, simulation), 0)  # nothing fitted yet
        while simulation.landing_reference.visual is None and self.data.time < 6.0:
            simulation.step()
        added = draw_landing_plane(scene, simulation)
        self.assertGreater(added, 2)
        disc = scene.geoms[0]
        self.assertEqual(disc.type, mujoco.mjtGeom.mjGEOM_CYLINDER)
        np.testing.assert_allclose(
            disc.mat[:, 2], simulation.landing_reference.visual.measured_normal, atol=1e-6
        )
        small = mujoco.MjvScene(self.model, maxgeom=3)
        self.assertLessEqual(draw_landing_plane(small, simulation), 3)

    def test_landing_map_overlay_shows_the_spot_walk_and_the_map(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        self._throw(simulation, -4.0, 7.47, apex=3.0)
        scene = mujoco.MjvScene(self.model, maxgeom=5000)
        self.assertEqual(draw_landing_map(scene, simulation), 0)  # no prediction yet
        reference = simulation.landing_reference
        while (reference.walk is None or reference.walk.time_to_spot is None) and self.data.time < 6.0:
            simulation.step()
        walk = reference.walk
        self.assertIsNotNone(walk.time_to_spot)
        position, velocity = simulation.trajectory.state(float(self.data.time))
        added = draw_landing_map(scene, simulation)
        geoms = [scene.geoms[i] for i in range(added)]
        lines = [g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_LINE]
        self.assertTrue(0 < len(lines) <= WALK_SEGMENTS)
        spot = next(g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE)
        end = walk.path(walk.time_to_spot)[-1]
        np.testing.assert_allclose(spot.pos, end, atol=1e-5)
        # The walk ends where the base comes within the clearance of the mapped ground.
        ground = reference.map.height(*end[:2])
        self.assertLessEqual(end[2] - reference.config.touchdown_clearance, ground + 1e-9)
        label = next(g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_LABEL)
        self.assertTrue(label.label.startswith(b"spot in") if isinstance(label.label, bytes)
                        else label.label.startswith("spot in"))
        tiles = [g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX]
        self.assertEqual(len(tiles), len(reference.map.cell_heights()))
        self.assertTrue(any(np.allclose(t.rgba, MAP_READ_RGBA) for t in tiles))  # under the walk
        small = mujoco.MjvScene(self.model, maxgeom=5)
        self.assertEqual(draw_landing_map(small, simulation), 5)
        simulation.estimated_airborne = False  # on the ground: nothing drawn
        scene.ngeom = 0
        self.assertEqual(draw_landing_map(scene, simulation), 0)

    def test_height_above_last_ground_contact_is_labelled(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr", gravity=EARTH_GRAVITY)
        scene = mujoco.MjvScene(self.model, maxgeom=10)
        self.assertIsNone(simulation.height_above_last_ground)  # spawn: not landed yet
        self.assertEqual(draw_height_label(scene, simulation), 0)
        while self.data.time < 2.0:
            simulation.step()
        self.assertAlmostEqual(simulation.height_above_last_ground, 0.0, delta=0.01)
        simulation.handle_key("space")
        apex = 0.0
        while self.data.time < 4.0:
            simulation.step()
            if not simulation.in_contact:
                apex = max(apex, simulation.height_above_last_ground)
        self.assertGreater(apex, 1.0)  # an Earth hop (~3 m apex)
        self.assertEqual(draw_height_label(scene, simulation), 1)
        self.assertEqual(scene.geoms[0].type, mujoco.mjtGeom.mjGEOM_LABEL)
        self.assertTrue(scene.geoms[0].label.startswith("h = "))
        simulation.reset()
        self.assertIsNone(simulation.height_above_last_ground)

    def test_terrain_is_firm_and_overdamped(self) -> None:
        terrain = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_collision")
        self.assertEqual(self.model.geom_priority[terrain], 1)
        self.assertAlmostEqual(float(self.model.geom_friction[terrain][0]), 0.7)
        # A soft 0.03 s contact let landing legs sink 8-17 cm and get stuck.
        self.assertLessEqual(float(self.model.geom_solref[terrain][0]), 0.01)
        self.assertGreater(float(self.model.geom_solref[terrain][1]), 1.0)  # overdamped

    def test_leans_towards_target_on_the_ground_from_the_imu(self) -> None:
        target = (-30.0, 0.0)
        simulation = JumperSimulation(self.model, self.data, "lqr", track_target=target,
                                      gravity=EARTH_GRAVITY)
        while self.data.time < 3.0:
            simulation.step()
        self.assertTrue(simulation.in_contact)
        body = self.model.jnt_bodyid[simulation.ids.root_joint]
        lean = simulation.jump_aim.lean_towards(
            self.data.xmat[body].reshape(3, 3), self.data.xpos[body], (*target, 0.0))
        self.assertGreater(lean, math.radians(2.0))  # towards the target
        self.assertLessEqual(lean, simulation.jump_aim.config.max_lean + math.radians(1.0))
        self.assertTrue(any("[AIM]" in e for e in simulation.flight_events))
        np.testing.assert_allclose(
            self.data.ctrl[list(simulation.ids.leg_actuators)],
            simulation._leg_stiffness * simulation.leg_shortening,
        )

    def test_target_object_stands_at_target_and_the_lidar_sees_it(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr", track_target=(8.0, 3.0))
        mujoco.mj_forward(self.model, self.data)
        target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
        caster = simulation._terrain
        self.assertEqual(len(caster.objects), 1)
        # Same distances as MuJoCo's own ray cast against the object.
        groups = self.model.geom_group.copy()
        self.model.geom_group[:] = 5
        self.model.geom_group[target] = 0
        only_target = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        rng = np.random.default_rng(2)
        origin = np.array([8.0, 3.0, 6.0])
        hits = 0
        for direction in rng.normal([0, 0, -1], 0.03, (100, 3)):  # ~0.2 m spread on the 0.3 m bunny
            direction /= np.linalg.norm(direction)
            geom = np.zeros(1, dtype=np.int32)
            expected = mujoco.mj_ray(self.model, self.data, origin, direction, only_target, 1, -1, geom)
            ours = caster.objects[0].cast(origin, direction[None], 20.0)[0]
            if expected < 0:
                self.assertTrue(np.isnan(ours))
            else:
                hits += 1
                self.assertAlmostEqual(ours, expected, places=6)
        self.model.geom_group[:] = groups
        self.assertGreater(hits, 10)
        # It stands on the terrain: its lowest point is at most a little below it.
        ground = caster.height(np.array([8.0]), np.array([3.0]))[0]
        bottom = caster.objects[0].centre[2] - (caster.objects[0].top - caster.objects[0].centre[2])
        self.assertLess(abs(bottom - ground), 0.5)

    def test_target_object_is_hidden_without_a_target(self) -> None:
        JumperSimulation(self.model, self.data, "lqr")
        mujoco.mj_forward(self.model, self.data)
        target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_object")
        self.assertLess(self.data.geom_xpos[target][2], -50.0)

    def test_tipped_robot_pulls_its_legs_in(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        quaternion = np.zeros(4)
        mujoco.mju_euler2Quat(quaternion, np.array([0.0, math.radians(90), 0.0]), "xyz")
        self.data.qpos[3:7] = quaternion
        self.data.qpos[2] = ON_ITS_SIDE_HEIGHT
        while self.data.time < 4.0 and not simulation.tipped:
            simulation.step()
        self.assertTrue(simulation.tipped)
        self.assertIs(simulation.phase, FlightPhase.GROUND)
        self.assertTrue(any("[TIPPED]" in e for e in simulation.flight_events))
        simulation.step()
        forces = self.data.ctrl[list(simulation.ids.leg_actuators)]
        np.testing.assert_allclose(forces, 1500.0 * 0.12 * 1.2)

    def _tip_over(self, simulation, euler_deg) -> None:
        quaternion = np.zeros(4)
        mujoco.mju_euler2Quat(quaternion, np.radians(euler_deg), "xyz")
        self.data.qpos[3:7] = quaternion
        self.data.qpos[2] = ON_ITS_SIDE_HEIGHT
        while self.data.time < 6.0:
            simulation.step()
        self.assertTrue(simulation.tipped)

    def test_tipped_robot_does_not_jump_and_reset_rights_it(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        self._tip_over(simulation, (90.0, 0.0, 0.0))
        self.assertIn("press R", simulation.handle_key("space"))
        self.assertFalse(simulation.jump_triggered)
        simulation.handle_key("r")
        self.assertFalse(simulation.tipped)
        body = self.model.jnt_bodyid[simulation.ids.root_joint]
        self.assertAlmostEqual(float(self.data.xmat[body][8]), 1.0)  # upright

    def test_hop_tracks_target_then_fits_landing_plane_until_impact(self) -> None:
        for controller in ("lqr", "pid"):
            with self.subTest(controller=controller):
                self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
                self.data = mujoco.MjData(self.model)
                self._hop_tracks_target(controller)

    def _hop_tracks_target(self, controller: str) -> None:
        target = (2.0, 0.5)
        simulation = JumperSimulation(self.model, self.data, controller, track_target=target,
                                      gravity=EARTH_GRAVITY)  # hop fits the test window
        self.assertIsNotNone(simulation.flight_reference)
        reference = simulation.landing_reference
        original_step = reference.step
        fit_phases = []

        def step(*args):
            fit_phases.append((simulation.phase, simulation.robot_touches_terrain(),
                               simulation.estimated_airborne, float(self.data.time)))
            return original_step(*args)

        reference.step = step
        while self.data.time < 2.0:
            simulation.step()
        fit_phases.clear()
        simulation.handle_key("space")
        phases, errors, descent_errors = [], [], []
        scene = mujoco.MjvScene(self.model, maxgeom=10)
        sight_line = []  # (tracking, red line drawn) in flight
        imu_impacts = []
        landing_turn = None  # (angle, time to impact) when the landing turn started
        while self.data.time < 6.0:
            airborne = simulation.estimated_airborne
            simulation.step()
            if airborne and not simulation.estimated_airborne:
                imu_impacts.append(float(self.data.time))
            if not phases or phases[-1] is not simulation.phase:
                phases.append(simulation.phase)
            error = simulation.flight_reference.axis_target_angle(
                tuple(self.data.qpos[3:7]), self.data.site_xpos[simulation._lidar_site])
            if landing_turn is None and simulation.flight_reference.landing_turn_start:
                landing_turn = simulation.flight_reference.landing_turn_start  # (a bounce resets it)
            if simulation.phase is FlightPhase.ASCENT:
                errors.append(error)
            if simulation.phase in (FlightPhase.ASCENT, FlightPhase.DESCENT):
                tracking = simulation.flight_reference.tracking_target(simulation.phase)
                if tracking and simulation.phase is FlightPhase.DESCENT:
                    descent_errors.append(error)
                scene.ngeom = 0
                drawn = draw_flight_target(scene, simulation)
                line = any(scene.geoms[i].type == mujoco.mjtGeom.mjGEOM_LINE for i in range(drawn))
                sight_line.append((tracking, line))
        self.assertEqual(phases[:4], [FlightPhase.TAKEOFF, FlightPhase.ASCENT,
                                      FlightPhase.DESCENT, FlightPhase.LANDING])
        ground = simulation._ground_height(*target)
        np.testing.assert_allclose(simulation.flight_reference.active_target, (*target, ground + 0.15))
        # On target at the apex (the robot's bottom, in the middle of the
        # side lidar's band). This short Earth hop leaves little time to
        # settle: without the reference rate limit (2026-12-07) the jump to
        # the target at control start saturates the wheels, LQR 2.7 deg, PID
        # 17.9 deg (6.0 with the old 180 deg/s slew). Earth hops track poorly
        # with or without it (6 targets 2-6 m: end-of-ascent error median
        # LQR 4.3 -> 5.6 deg, PID 7.4 -> 18.5); the springs are to be
        # revisited, only the Moon hop is tuned for now (user, 2026-12-07).
        self.assertLess(math.degrees(errors[-1]), 5.0 if controller == "lqr" else 20.0)
        # On target in the descent until the landing turn is due: it starts on
        # the first sample on which the turn takes as long as the time left.
        # (This short Earth hop falls ~0.58 s from its apex, less than the
        # turn's 0.59 s base time: due at the apex, so no tracking going down.)
        self.assertIsNotNone(landing_turn)
        angle, left = landing_turn
        turn = simulation.flight_reference.turn_time(angle)
        self.assertLessEqual(left, turn)
        self.assertGreater(left, turn - 0.01)
        if descent_errors:  # PID 18.2 deg without the rate limit (see above)
            self.assertLess(math.degrees(max(descent_errors)), 5.0 if controller == "lqr" else 20.0)
        # The viewer's red line of sight stays exactly while the target is tracked.
        self.assertIn((True, True), sight_line)
        self.assertIn((False, False), sight_line)
        self.assertTrue(all(tracking == line for tracking, line in sight_line))
        # Fits on the way down, in LANDING too, up to the IMU's impact (not
        # after): it reads the jump's impact 0-6 ms after the true touch, a
        # soft bounce touchdown's later (11 ms on this hop's second bounce;
        # up to ~60 ms measured on soft touches).
        self.assertTrue(fit_phases)
        self.assertEqual({fit[0] for fit in fit_phases},
                         {FlightPhase.DESCENT, FlightPhase.LANDING})
        self.assertTrue(all(fit[2] for fit in fit_phases))
        for _, touching, _, time in fit_phases:
            if touching:
                impact = min(i for i in imu_impacts if i > time)
                self.assertLessEqual(impact - time, 0.006 if impact == imu_impacts[0] else 0.06)
        self.assertGreater(simulation.landing_reference.plane.accepted, 0)
        self.assertTrue(any("Ascent" in e for e in simulation.flight_events))
        self.assertTrue(any("Descent" in e for e in simulation.flight_events))

    def test_imu_contact_estimate_matches_the_true_lift_off_and_touchdown(self) -> None:
        # Shadow mode: the IMU estimate against the simulator's contact.
        simulation = JumperSimulation(self.model, self.data, "lqr", gravity=EARTH_GRAVITY)
        while self.data.time < 2.0:
            simulation.step()
        self.assertFalse(simulation.estimated_airborne)
        simulation.handle_key("space")
        lift_off = touchdown = None
        while touchdown is None and self.data.time < 4.0:
            touching = simulation.robot_touches_terrain()
            simulation.step()
            if lift_off is None and simulation.estimated_airborne:
                lift_off = float(self.data.time)
                # On the cutoff sample, no longer touching (true lift-off);
                # the arc is latched FREE_FALL_DELAY later.
                self.assertTrue(simulation.trajectory.cut_off)
                self.assertFalse(simulation.trajectory.ballistic)
                self.assertFalse(touching)
                self.assertFalse(simulation.robot_touches_terrain())
                self.assertAlmostEqual(simulation.trajectory.cutoff_time + self.model.opt.timestep,
                                       lift_off, places=6)
            elif lift_off is not None:
                if touching:
                    # The first touching sample is the impact.
                    self.assertFalse(simulation.estimated_airborne)
                    touchdown = float(self.data.time)
                else:
                    self.assertTrue(simulation.estimated_airborne)
        self.assertIsNotNone(lift_off)
        self.assertIsNotNone(touchdown)
        self.assertGreater(touchdown - lift_off, 1.0)  # the whole hop (~1.26 s)

    def test_attitude_control_runs_from_60_ms_after_the_cutoff_to_the_impact(self) -> None:
        # Gated on the IMU's estimate, not the simulator's contact: wheel
        # torques zero through the push (no bleed) and for FREE_FALL_DELAY
        # after the cutoff, so control never acts while the foot may still
        # touch; it starts with the arc's latch and stops at the impact.
        for gravity in (MOON_GRAVITY, EARTH_GRAVITY):
            with self.subTest(gravity=gravity):
                self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
                self.data = mujoco.MjData(self.model)
                simulation = JumperSimulation(self.model, self.data, "lqr", gravity=gravity)
                for joint_id, speed in zip(simulation.ids.wheel_joints, (3.0, -2.0, 1.0)):
                    self.data.qvel[self.model.jnt_dofadr[joint_id]] = speed
                while self.data.time < 1.0:
                    simulation.step()
                self.assertIs(simulation.wheel_control_mode, WheelControlMode.RESTING)
                simulation.handle_key("space")
                torques, touching_after_cutoff = [], []
                while self.data.time < 1.5:
                    touching = simulation.robot_touches_terrain()
                    simulation.step()
                    if simulation.control_active:
                        break
                    torques.extend(float(self.data.ctrl[a]) for a in simulation.ids.wheel_actuators)
                    if simulation.estimated_airborne:
                        touching_after_cutoff.append(touching)
                self.assertEqual(max(map(abs, torques)), 0.0)
                # Control starts FREE_FALL_DELAY after the cutoff, with the arc.
                self.assertTrue(touching_after_cutoff)  # airborne (IMU) meanwhile
                self.assertIs(simulation.wheel_control_mode, WheelControlMode.STABILIZING)
                self.assertTrue(simulation.trajectory.ballistic)
                self.assertAlmostEqual(simulation.trajectory.arc_time, float(self.data.time) - self.model.opt.timestep, places=6)
                self.assertAlmostEqual(simulation.trajectory.cutoff_time + FREE_FALL_DELAY,
                                       simulation.trajectory.arc_time, places=6)
                self.assertFalse(simulation.robot_touches_terrain())
                touched = False
                while simulation.estimated_airborne and self.data.time < 12.0:
                    touched = touched or simulation.robot_touches_terrain()
                    simulation.step()
                    self.assertEqual(simulation.control_active, simulation.estimated_airborne)
                    self.assertIs(simulation.wheel_control_mode,
                                  WheelControlMode.STABILIZING if simulation.estimated_airborne
                                  else WheelControlMode.RESTING)
                self.assertFalse(simulation.estimated_airborne)
                self.assertTrue(touched or simulation.robot_touches_terrain())  # off at the impact

    def test_jump_aim_legs_straighten_at_the_imu_lift_off(self) -> None:
        # Leaning towards the target, the legs hold their forces through the
        # push and go straight at the cutoff (still in TAKEOFF), so their
        # rebound is inside what the tracker integrates before its latch.
        simulation = JumperSimulation(self.model, self.data, "lqr", track_target=(10.0, 5.0),
                                      lidar=replace(LIVOX_MID360, point_fraction=0.01))
        while self.data.time < 4.0:
            simulation.step()
        legs = lambda: [float(self.data.ctrl[a]) for a in simulation.ids.leg_actuators]
        self.assertGreater(max(legs()), 0.0)
        simulation.handle_key("space")
        while not simulation.estimated_airborne and self.data.time < 4.5:
            simulation.step()
            if not simulation.estimated_airborne:
                self.assertGreater(max(legs()), 0.0)  # held through the push
        self.assertIs(simulation.phase, FlightPhase.TAKEOFF)
        self.assertEqual(max(legs()), 0.0)
        self.assertFalse(simulation.trajectory.ballistic)  # latched later

    def test_nothing_the_robot_does_uses_the_simulator_contact(self) -> None:
        # The robot has no contact sensor: with the simulator's contact query
        # blind (never touching), a hop with its bounces, phases, scan and
        # landing fits runs exactly the same.
        runs = []
        for blind in (False, True):
            model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
            data = mujoco.MjData(model)
            with tempfile.TemporaryDirectory() as folder:
                recorder = PointCloudRecorder(Path(folder) / "scan.ply")
                simulation = JumperSimulation(model, data, "lqr", gravity=EARTH_GRAVITY,
                                              track_target=(2.0, 0.5), target_scan=recorder,
                                              lidar=replace(LIVOX_MID360, point_fraction=0.01))
                if blind:
                    simulation.robot_touches_terrain = lambda: False
                recorder.start_run()
                states = []
                while data.time < 5.0:
                    if abs(data.time - 2.0) < 1e-9:
                        simulation.handle_key("space")
                    simulation.step()
                    states.append((simulation.phase, simulation.estimated_airborne))
                events = [e.replace(folder, "<folder>") for e in simulation.flight_events]
                runs.append((data.qpos.copy(), states, events,
                             recorder.point_count, simulation.landing_reference.plane.accepted))
        (qpos, states, events, points, fits), blind_run = runs
        np.testing.assert_array_equal(qpos, blind_run[0])
        self.assertEqual(states, blind_run[1])
        self.assertEqual(events, blind_run[2])
        self.assertEqual((points, fits), blind_run[3:])
        self.assertGreater(points, 0)
        self.assertGreater(fits, 0)
        self.assertIn(FlightPhase.GROUND, {phase for phase, _ in states[-100:]})

    def test_start_up_jolt_does_not_read_as_an_impact(self) -> None:
        # The wound foot settling onto its stop jolts the base (~30 g) in the
        # first steps after a start or reset: started in free flight, attitude
        # control must stay on throughout.
        simulation = JumperSimulation(self.model, self.data, "lqr")
        for _ in range(2):
            self.data.qpos[2] = 50.0
            self.data.qvel[2] = 3.0
            mujoco.mj_forward(self.model, self.data)
            for _ in range(200):
                simulation.step()
                self.assertTrue(simulation.estimated_airborne)
                self.assertIs(simulation.wheel_control_mode, WheelControlMode.STABILIZING)
            simulation.reset()

    def test_jump_latches_the_imu_arc_at_cutoff_and_again_for_the_bounce(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr", gravity=EARTH_GRAVITY)
        body = self.model.jnt_bodyid[simulation.ids.root_joint]
        while self.data.time < 2.0:
            simulation.step()
        self.assertFalse(simulation.trajectory.ballistic)
        simulation.handle_key("space")
        self.assertTrue(simulation.trajectory.integrating)
        while not simulation.trajectory.ballistic and self.data.time < 2.5:
            simulation.step()
        # Latched FREE_FALL_DELAY after the cutoff: the IMU-integrated push-off
        # (with the foot's push after the cutoff) gives the true velocity and position.
        tracker = simulation.trajectory
        self.assertAlmostEqual(tracker.arc_time, tracker.cutoff_time + FREE_FALL_DELAY, places=6)
        np.testing.assert_allclose(tracker.arc_velocity, self.data.qvel[:3], atol=0.05)
        self.assertLess(np.linalg.norm(tracker.arc_position - self.data.xpos[body]), 0.03)
        worst = 0.0
        while tracker.ballistic and self.data.time < 5.0:
            simulation.step()
            if tracker.ballistic:
                position, _ = tracker.state(float(self.data.time))
                worst = max(worst, float(np.linalg.norm(position - self.data.xpos[body])))
        self.assertTrue(simulation.in_contact)  # ended at touchdown
        self.assertLess(worst, 0.05)  # the fixed arc stays on the hop (measured 0.013 m)
        # It runs again for the bounce: latched FREE_FALL_DELAY after it leaves the ground.
        while not tracker.ballistic and self.data.time < 5.0:
            simulation.step()
        self.assertTrue(tracker.ballistic)
        np.testing.assert_allclose(tracker.arc_velocity, self.data.qvel[:3], atol=0.05)
        worst = 0.0
        while tracker.ballistic and self.data.time < 5.0:
            simulation.step()
            if tracker.ballistic:
                position, _ = tracker.state(float(self.data.time))
                worst = max(worst, float(np.linalg.norm(position - self.data.xpos[body])))
        self.assertLess(worst, 0.05)  # (measured 0.015 m)

    def test_scan_keeps_every_lidar_point_of_each_jump(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            recorder = PointCloudRecorder(Path(folder) / "scan.ply")
            lidar = replace(LIVOX_MID360, point_fraction=0.02)
            simulation = JumperSimulation(self.model, self.data, "lqr", gravity=EARTH_GRAVITY,
                                          track_target=(2.0, 0.5), target_scan=recorder,
                                          lidar=lidar)
            self.assertIs(simulation.target_scan, recorder)
            recorder.start_run()
            for jump in (1, 2):
                if jump == 2:
                    simulation.reset()  # the cloud survives a reset (R key)
                while self.data.time < 2.0:
                    simulation.step()
                simulation.handle_key("space")
                while self.data.time < 4.5:
                    simulation.step()
                self.assertEqual(len(read_ply(recorder.path)), recorder.point_count)  # saved at touchdown
            cloud = read_ply(recorder.path)
            self.assertEqual(sorted(set(cloud["jump"].tolist())), [1, 2])
            xyz = np.column_stack([cloud["x"], cloud["y"], cloud["z"]]).astype(float)
            # Everything the lidar saw, not only the target: points well away from it too.
            far = np.linalg.norm(xyz - simulation._target_centre, axis=1)
            self.assertGreater(float(far.max()), 5.0)
            self.assertGreater(len(cloud), 1000)
            self.assertTrue(any("[SCAN] Jump 2: +" in e and "lidar points" in e
                                for e in simulation.flight_events))
            # Where it touched down: the ground under the robot at first contact.
            touchdowns = read_touchdowns(recorder.path)
            self.assertEqual([jump for jump, _ in touchdowns], [1, 2])
            _, position = touchdowns[-1]
            self.assertAlmostEqual(position[2], simulation._ground_height(*position[:2]), places=6)
            self.assertTrue(any("touched down at" in e for e in simulation.flight_events))
            # The predicted paths: each jump's arc, ending at its touchdown, and
            # its bounces' (the Earth hop bounces once, ~0.2 s).
            arcs = read_arcs(recorder.path)
            self.assertEqual(sorted({jump for jump, _, _ in arcs}), [1, 2])
            for jump in (1, 2):
                paths = [(predicted, actual) for j, predicted, actual in arcs if j == jump]
                self.assertGreaterEqual(len(paths), 2)
                hop, actual = paths[0]
                self.assertGreater(hop[:, 2].max() - hop[0, 2], 1.0)  # up to the apex
                landing = dict(touchdowns)[jump]
                self.assertLess(np.linalg.norm(hop[-1, :2] - landing[:2]), 0.1)
                # The actual path over the same time, sampled alike: on the arc.
                self.assertGreater(len(actual), 0.9 * len(hop))
                count = min(len(hop), len(actual)) - 1
                self.assertLess(float(np.linalg.norm(hop[:count] - actual[:count], axis=1).max()), 0.05)
                np.testing.assert_allclose(actual[-1, :2], hop[-1, :2], atol=0.05)

    def test_target_scan_needs_the_hop_reference(self) -> None:
        recorder = PointCloudRecorder(Path(tempfile.gettempdir()) / "unused.ply")
        simulation = JumperSimulation(self.model, self.data, "pid", flight_reference=False,
                                      target_scan=recorder)
        self.assertIsNone(simulation.target_scan)

    def test_estimated_vertical_velocity_matches_truth_in_flight(self) -> None:
        simulation = JumperSimulation(self.model, self.data, "lqr")
        while self.data.time < 2.0:
            simulation.step()
        simulation.handle_key("space")
        worst = 0.0
        while self.data.time < 3.2:
            # The estimate is updated at the start of a step, from the motion
            # up to then, so compare it with the velocity before the step.
            velocity_before = float(self.data.qvel[2])
            simulation.step()
            if not simulation.in_contact:
                worst = max(worst, abs(simulation.flight_phase.vertical_velocity - velocity_before))
        self.assertLess(worst, 0.05)

    def test_model_loads_and_steps_headlessly(self) -> None:
        self.simulation.step()
        self.assertAlmostEqual(self.data.time, self.model.opt.timestep)

    def test_gravity_toggle_and_reset_restore_launch_gravity(self) -> None:
        self.assertEqual(self.model.opt.gravity[2], -MOON_GRAVITY)  # Moon by default
        self.simulation.step()
        qpos_before = self.data.qpos.copy()
        qvel_before = self.data.qvel.copy()
        time_before = self.data.time

        self.simulation.handle_key("backspace")
        self.assertEqual(self.model.opt.gravity[2], -EARTH_GRAVITY)
        self.assertEqual(self.data.time, time_before)
        self.assertEqual(self.data.qpos.tolist(), qpos_before.tolist())
        self.assertEqual(self.data.qvel.tolist(), qvel_before.tolist())

        self.simulation.reset()
        self.assertEqual(self.simulation.selected_gravity, MOON_GRAVITY)
        self.assertEqual(self.model.opt.gravity[2], -MOON_GRAVITY)
        self.simulation.handle_key("backspace")
        self.assertEqual(self.model.opt.gravity[2], -EARTH_GRAVITY)

    def test_terrain_is_one_heightfield_that_collides_and_is_drawn(self) -> None:
        # No plane and no separate visual mesh: the viewer draws the ground
        # that contact and the lidar use.
        self.assertNotIn(mujoco.mjtGeom.mjGEOM_PLANE, self.model.geom_type)
        self.assertEqual(self.model.nhfield, 1)
        self.assertEqual(self.model.nmesh, 1)  # the scan target only
        collision_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_collision"
        )
        self.assertGreaterEqual(collision_id, 0)
        self.assertEqual(
            self.model.geom_type[collision_id], mujoco.mjtGeom.mjGEOM_HFIELD
        )
        self.assertGreater(self.model.geom_contype[collision_id], 0)
        self.assertGreater(self.model.geom_conaffinity[collision_id], 0)
        group = int(self.model.geom_group[collision_id])
        self.assertEqual(mujoco.MjvOption().geomgroup[group], 1)  # drawn by default
        self.assertEqual(self.model.geom_rgba[collision_id][3], 1.0)

    def test_reaction_wheels_are_inside_box_and_cannot_contact_ground(self) -> None:
        for name, expected_pos in (
            ("rw_x", (0.125, 0.0, 0.0)),
            ("rw_y", (0.0, 0.125, 0.0)),
            ("rw_z", (0.0, 0.0, 0.125)),
        ):
            body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, name
            )
            self.assertGreaterEqual(body_id, 0)
            np.testing.assert_allclose(
                self.model.body_pos[body_id], expected_pos
            )

            geom_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom"
            )
            self.assertGreaterEqual(geom_id, 0)
            self.assertEqual(self.model.geom_contype[geom_id], 0)
            self.assertEqual(self.model.geom_conaffinity[geom_id], 0)

    def test_jump_control_updates_actuators(self) -> None:
        self.simulation.handle_key("space")
        self.simulation.step()
        self.assertTrue(self.simulation.jump_triggered)
        # No target to lean towards: the leg motors stay off.
        self.assertEqual(
            self.data.ctrl[list(self.simulation.ids.leg_actuators)].tolist(),
            [0.0, 0.0, 0.0, 0.0],
        )
        self.assertEqual(
            self.data.ctrl[self.simulation.ids.wind_up_actuator], 0.0
        )

    def test_stationary_robot_automatically_restores_wheels(self) -> None:
        time_step = float(self.model.opt.timestep)
        tuning = ReactionWheelTuning(stationary_duration=2.0 * time_step)
        self.simulation = JumperSimulation(
            self.model, self.data, "pid", tuning
        )
        self.simulation.yaw_reference = 0.75
        root_dof = self.model.jnt_dofadr[self.simulation.ids.root_joint]
        self.data.qvel[root_dof : root_dof + 6] = 0.0
        wheel_speeds = (10.0, -5.0, 2.0)
        for joint_id, speed in zip(
            self.simulation.ids.wheel_joints, wheel_speeds, strict=True
        ):
            self.data.qvel[self.model.jnt_dofadr[joint_id]] = speed

        self.simulation._update_wheel_rest_state()
        self.assertEqual(
            self.simulation.wheel_control_mode, WheelControlMode.STABILIZING
        )
        self.simulation._update_wheel_rest_state()
        self.assertEqual(
            self.simulation.wheel_control_mode, WheelControlMode.RESTING
        )
        self.assertTrue(self.simulation.relaxation_active)
        self.assertEqual(self.simulation.yaw_reference, 0.75)
        self.assertEqual(
            self.simulation.wheel_rest_controller.target_speeds,
            WheelSpeeds(*wheel_speeds),
        )

        self.data.qvel[root_dof] = tuning.stationary_linear_speed + 0.1
        self.simulation._update_wheel_rest_state()
        self.assertEqual(
            self.simulation.wheel_control_mode, WheelControlMode.STABILIZING
        )
        self.assertFalse(self.simulation.relaxation_active)
        self.assertFalse(self.simulation.wheel_rest_controller.active)

    def test_relaxation_slows_wheels_and_telemetry_reports_joint_velocity(self) -> None:
        # Ground-rest behaviour only; the lidar landing reference (which the
        # spawn drop would pick up) is covered by the landing tests.
        self.simulation = JumperSimulation(
            self.model, self.data, "lqr", landing_reference=False
        )
        for joint_id, speed in zip(
            self.simulation.ids.wheel_joints, (20.0, -15.0, 10.0), strict=True
        ):
            self.data.qvel[self.model.jnt_dofadr[joint_id]] = speed

        for _ in range(5000):
            self.simulation.step()

        self.assertTrue(self.simulation.relaxation_active)
        wheel_speeds = self.simulation.read_wheel_speeds()
        self.assertLess(max(abs(wheel_speeds.x), abs(wheel_speeds.y), abs(wheel_speeds.z)), 0.1)
        telemetry = self.simulation.telemetry_payload()
        for axis, speed in zip("xyz", (wheel_speeds.x, wheel_speeds.y, wheel_speeds.z), strict=True):
            self.assertEqual(telemetry[f"vel_{axis}"], speed)

    def test_disable_and_reenable_stabilization(self) -> None:
        self.simulation.handle_key("x")
        self.assertEqual(self.simulation.wheel_control_mode, WheelControlMode.DISABLED)
        self.simulation.step()
        self.assertEqual(
            self.data.ctrl[list(self.simulation.ids.wheel_actuators)].tolist(),
            [0.0, 0.0, 0.0],
        )
        self.simulation.handle_key("c")
        self.assertEqual(
            self.simulation.wheel_control_mode, WheelControlMode.STABILIZING
        )

    def test_wheel_command_respects_speed_headroom(self) -> None:
        tuning = ReactionWheelTuning()
        joint_id = self.simulation.ids.wheel_joints[0]
        dof_id = self.model.jnt_dofadr[joint_id]
        speed_headroom = 0.01
        self.data.qvel[dof_id] = tuning.max_wheel_velocity - speed_headroom

        command = limit_wheel_command(
            self.model, self.data, joint_id, 100.0, tuning
        )
        expected = wheel_effective_inertia(tuning) * (
            speed_headroom / self.model.opt.timestep
        )
        self.assertAlmostEqual(command, expected)

        # Held for the 10 ms control period, the wheel may gain only that much.
        held = limit_wheel_command(self.model, self.data, joint_id, 100.0, tuning, CONTROL_PERIOD)
        self.assertAlmostEqual(held, wheel_effective_inertia(tuning) * speed_headroom / CONTROL_PERIOD)

        self.data.qvel[dof_id] = tuning.max_wheel_velocity
        self.assertEqual(
            limit_wheel_command(self.model, self.data, joint_id, 100.0, tuning),
            0.0,
        )

    def test_attitude_control_runs_at_the_control_period_with_held_torques(self) -> None:
        # 100 Hz control on 1 ms physics: new wheel torques every 10th step
        # (reading the state of that step), held in between.
        simulation = JumperSimulation(self.model, self.data, "lqr")
        self.assertAlmostEqual(simulation.control_period, CONTROL_PERIOD)
        self.assertAlmostEqual(CONTROL_PERIOD, 0.01)
        self.data.qpos[2] = 50.0
        self.data.qpos[3:7] = (math.cos(0.1), math.sin(0.1), 0.0, 0.0)  # 11.5 deg off level
        self.data.qvel[3:6] = (0.3, -0.2, 0.1)
        mujoco.mj_forward(self.model, self.data)
        torques = []
        for _ in range(100):
            simulation.step()
            torques.append([float(self.data.ctrl[a]) for a in simulation.ids.wheel_actuators])
        torques = np.array(torques)
        steps = round(CONTROL_PERIOD / self.model.opt.timestep)
        changed = [k for k in range(1, len(torques)) if np.any(torques[k] != torques[k - 1])]
        self.assertTrue(changed)
        self.assertTrue(all(k % steps == 0 for k in changed))
        self.assertGreater(np.abs(torques).max(), 0.0)
        with self.assertRaises(ValueError):
            JumperSimulation(self.model, self.data, "lqr", control_period=0.0025)

    def test_reset_clears_jump_and_disabled_state(self) -> None:
        self.simulation.handle_key("space")
        self.simulation.handle_key("x")
        self.simulation.reset()
        self.assertFalse(self.simulation.jump_triggered)
        self.assertEqual(
            self.simulation.wheel_control_mode, WheelControlMode.STABILIZING
        )
        self.assertEqual(self.data.time, 0.0)


class TelemetryTests(unittest.TestCase):
    def test_udp_datagram_matches_plotjuggler_signal_names(self) -> None:
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(1.0)
        telemetry = UdpTelemetry(port=receiver.getsockname()[1])
        payload = {
            "roll": 0.1,
            "roll_ref": 0.0,
            "pitch": 0.2,
            "pitch_ref": 0.0,
            "yaw": 0.3,
            "yaw_ref": 0.4,
            "vel_x": 1.0,
            "vel_y": 2.0,
            "vel_z": 3.0,
            "sat_max": 4.0,
            "sat_min": -4.0,
        }
        try:
            telemetry.send(payload)
            datagram, _ = receiver.recvfrom(2048)
        finally:
            telemetry.close()
            receiver.close()

        self.assertEqual(json.loads(datagram), payload)


class LandingTrackTests(unittest.TestCase):
    def test_ground_track_ends_past_where_the_arc_is_back_at_take_off_height(self) -> None:
        reference = LidarLandingReference(0.02)
        g, beyond = MOON_GRAVITY, reference.config.map_track_beyond
        position, velocity = (1.0, 2.0, 3.0), (2.0, 1.5, 4.0)  # 2.5 m/s across, 4 m/s up
        # Back at z = 0.5: 3 + 4 t - g t^2 / 2 = 0.5.
        t = (4.0 + math.sqrt(16.0 + 2.0 * g * 2.5)) / g
        self.assertAlmostEqual(reference.track_length(position, velocity, g, 0.5),
                               2.5 * t + beyond, places=9)
        self.assertIsNone(reference.track_length(position, velocity, g, None))
        self.assertIsNone(reference.track_length(position, velocity, 0.0, 0.5))
        reference.set_arc(0.0, position, velocity, g, 0.5)
        self.assertAlmostEqual(reference.map._track[2], 2.5 * t + beyond, places=9)


if __name__ == "__main__":
    unittest.main()
