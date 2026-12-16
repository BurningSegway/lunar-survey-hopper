from __future__ import annotations

from dataclasses import dataclass, replace
import math
from enum import Enum, auto

import mujoco
import numpy as np

from .controller import (
    AttitudeController,
    LqrController,
    ReactionWheelController,
    ReactionWheelTuning,
    WheelRestController,
    WheelSpeeds,
    combine_attitude_and_rest_torque,
    limit_wheel_command,
    quaternion_error,
    read_simulated_imu,
    read_wheel_speeds,
    reference_rate,
    wheel_friction_compensation,
    SensorData,
)
from .cube_model import JUMP_SPRING, JUMP_SPRING_COUNT
from .flight_phase import FlightPhase, FlightPhaseDetector, gravity_magnitude
from .flight_reference import FlightReference, FlightReferenceConfig
from .ground_contact import FREE_FALL_DELAY, GroundContactEstimator
from .jump_aim import JumpAim
from .ray_casting import LIDAR_SITE, TERRAIN_GEOM, HeightfieldRayCaster, MeshRayCaster, terrain_geom_ids
from .landing_reference import (
    GroundMap,
    LandingPlane,
    LandingReferenceConfig,
    PlaneEstimate,
    fit_ground_plane,
    quaternion_to_matrix,
)
from .gpu_ray_caster import WarpRayCaster, gpu_available
from .lidar import LIVOX_MID360, LidarSpec, SimulatedLidar
from .pointcloud import PointCloudRecorder
from .telemetry import TelemetryPayload, make_telemetry_payload
from .trajectory import TrajectoryTracker

EARTH_GRAVITY = 9.81
MOON_GRAVITY = 1.62
# The attitude controller's period (user's decision: the robot runs it at
# 100 Hz; `RW_PID.cpp`'s CAN pump delays each loop ~10 ms). Physics stays at
# the model's 1 ms; the controller reads attitude, rates and wheel speeds
# every CONTROL_PERIOD and the wheel torques are held in between
# (zero-order hold, as the ODrive's torque setpoint).
CONTROL_PERIOD = 0.01
JUMP_RELEASE_DURATION = 0.4
JUMP_CYCLE_DURATION = 3.0
# Holds the foot against the wound stop: 25 % above the jump springs' force
# at full compression; keep within the wind_up_motor ctrlrange in the MJCF.
JUMP_WINDUP_FORCE = -1.25 * JUMP_SPRING_COUNT * JUMP_SPRING.max_force
# Spring draw-back (user's request, 2026-12-15; a stand-in until the
# mechanism is modelled in more detail): the wind-up winds the springs to a
# chosen compression, held by a latch stop on the foot's slide joint (its
# lower range, stroke - draw-back) that the wind-up motor presses the foot
# against. The wound foot hangs above the leg tips (the springs sit at the
# bottom of the cube), so the draw-back goes down only to where the foot is
# level with them (`min_draw_back`). A new draw-back moves the stop at
# WINCH_SPEED (made up), so a wound foot is not kicked out.
WINCH_SPEED = 0.05  # m/s of foot travel
DRAW_BACK_STEP = 0.05  # share of the full draw-back per press of Up/Down
# Simulator contact (phases, lidar, the tracker's restarts; attitude control
# is gated on the IMU estimate instead): the robot counts as airborne again
# only after this long without terrain contact, so rocking on the legs or a
# skid reads as one contact phase. Real bounces in Moon gravity last >= ~0.1 s.
FLIGHT_DEBOUNCE = 0.06
# The IMU's ground contact estimate skips the samples before this time after
# a start or reset (the tracker and the hop phases still get them): the wound foot
# settles onto its stop then (the soft joint limit builds up its force over a
# few steps) and jolts the base, 26-31 g on the Moon for 2 samples, > 1.25 g
# up to 4 ms, < 0.1 g by 10 ms; the contact estimate would read it as a
# landing impact (the sim starts in DESCENT). A sim artefact, not physics the
# robot sees (user's choice, 2026-11-25, over settling the start state).
IMU_START_SETTLE_TIME = 0.01
# Predicted paths shorter than this are not plotted (not a flight).
MIN_ARC_TIME = FLIGHT_DEBOUNCE
PATH_PERIOD = 0.02  # s between samples of the plotted paths
# The LQR follows the reference's rotation up to this rate [rad/s] (target
# tracking turns slower); beyond it, e.g. a jump in the reference (control
# start, the turn to the landing plane), the rest counts as error: chasing
# the old 180 deg/s reference slew at full rate overshot by 20 deg when it
# stopped (short Earth hop to a close target: 0.2 deg off at the apex with
# 1 rad/s, 7 deg uncapped, 2.8 deg without following the reference's rate).
REFERENCE_RATE_FEEDFORWARD_LIMIT = 1.0
TARGET_GEOM = "target_object"
TARGET_PARKED_DEPTH = 100.0  # m below the terrain while no target is set
# Tipped over (on the ground): body tilt beyond TIPPED_TILT; upright again
# below UPRIGHT_TILT. While tipped the legs are pulled in as far as they go.
TIPPED_TILT = math.radians(60.0)
UPRIGHT_TILT = math.radians(45.0)
TIPPED_LEG_FORCE_MARGIN = 1.2  # x spring force at full stroke


LEGS = ("fl", "fr", "bl", "br")


class WheelControlMode(Enum):
    STABILIZING = auto()
    RESTING = auto()
    DISABLED = auto()


@dataclass(frozen=True)
class ModelIds:
    root_joint: int
    wheel_joints: tuple[int, int, int]
    wheel_actuators: tuple[int, int, int]
    wind_up_actuator: int
    leg_actuators: tuple[int, int, int, int]  # fl, fr, bl, br
    leg_joints: tuple[int, int, int, int]


def _required_id(model: mujoco.MjModel, object_type: int, name: str) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Model is missing required MuJoCo object {name!r}")
    return object_id


def find_model_ids(model: mujoco.MjModel) -> ModelIds:
    return ModelIds(
        root_joint=_required_id(model, mujoco.mjtObj.mjOBJ_JOINT, "root"),
        wheel_joints=(
            _required_id(model, mujoco.mjtObj.mjOBJ_JOINT, "rw_x_joint"),
            _required_id(model, mujoco.mjtObj.mjOBJ_JOINT, "rw_y_joint"),
            _required_id(model, mujoco.mjtObj.mjOBJ_JOINT, "rw_z_joint"),
        ),
        wheel_actuators=(
            _required_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_rw_x"),
            _required_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_rw_y"),
            _required_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_rw_z"),
        ),
        wind_up_actuator=_required_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wind_up_motor"
        ),
        leg_actuators=tuple(
            _required_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"tilt_{leg}")
            for leg in LEGS
        ),
        leg_joints=tuple(
            _required_id(model, mujoco.mjtObj.mjOBJ_JOINT, f"shock_{leg}")
            for leg in LEGS
        ),
    )


VISUAL_POINTS = 150


@dataclass(frozen=True)
class LandingVisual:
    anchor: np.ndarray  # world point on the fitted plane at the predicted landing spot
    measured_normal: np.ndarray  # latest single fit
    points: np.ndarray  # sample of the lidar points that fit used (world)
    radius: float
    used: bool = True  # False: ignored (too noisy) or rejected


@dataclass(frozen=True)
class SpotWalk:
    """The latest landing-spot prediction, for the viewer (sim only): the
    arc from ``position`` and ``velocity`` walked to where it first met the
    mapped ground, ``time_to_spot`` later (None: it met no mapped ground)."""

    position: np.ndarray  # the robot's on the arc when the fit ran
    velocity: np.ndarray
    gravity: float
    time_to_spot: float | None

    def path(self, duration: float, step: float = 0.02) -> np.ndarray:
        """Base positions along the arc from the fit to ``duration`` later (n x 3)."""
        t = np.append(np.arange(0.0, duration, step), duration)[:, None]
        return self.position + self.velocity * t - 0.5 * np.array([0.0, 0.0, self.gravity]) * t * t


class LidarLandingReference:
    """Feeds the lidar points to the landing-plane fit.

    While the robot is airborne, every lidar batch goes into the ground map
    of the current jump (:meth:`add_points`). Every ``fit_period`` (when
    asked to fit), the landing spot is predicted from the trajectory, the
    jump's points around it are fitted and the fit becomes the landing
    plane. On the ground
    nothing is updated, so the last estimate is held. :meth:`reset` (called
    at take-off) empties the map and returns to "land level".
    """

    def __init__(self, point_sigma: float,
                 config: LandingReferenceConfig = LandingReferenceConfig()) -> None:
        self.map = GroundMap(config.map_cell, config.map_corridor)
        self._arc_time: float | None = None  # latch time of the map's track
        self.plane = LandingPlane(config)
        self.config = config
        self._point_sigma = point_sigma
        self._next_fit = 0.0
        self.visual: LandingVisual | None = None
        self.walk: SpotWalk | None = None
        self.touchdown_time: float | None = None  # predicted, along the current arc

    def reset(self, time: float) -> None:
        self.plane.reset()
        self.map.clear()
        self._arc_time = None
        self._next_fit = time
        self.visual = None
        self.walk = None
        self.touchdown_time = None

    def set_arc(self, arc_time: float, position, velocity, gravity: float = 0.0,
                ground_z: float | None = None) -> None:
        """The tracker's current arc (from its latch): the map bins the
        points along its ground track, which ends ``map_track_beyond`` past
        where the arc is back at ``ground_z`` (the take-off standing height;
        None: no end). A new arc (a bounce's) is passed on."""
        if arc_time != self._arc_time:
            self._arc_time = arc_time
            self.touchdown_time = None  # the old arc's
            self.map.set_track(position, velocity,
                               self.track_length(position, velocity, gravity, ground_z))

    def track_length(self, position, velocity, gravity: float,
                     ground_z: float | None) -> float | None:
        """Horizontal distance from ``position`` to where the arc is back at
        ``ground_z``, plus ``map_track_beyond``; None if that is unknown."""
        beyond = self.config.map_track_beyond
        if beyond is None or ground_z is None or gravity <= 0.0:
            return None
        z0, vz = float(position[2]), float(velocity[2])
        disc = vz * vz + 2.0 * gravity * (z0 - ground_z)
        if disc < 0.0:
            return None
        return float(np.hypot(velocity[0], velocity[1])) * (vz + math.sqrt(disc)) / gravity + beyond

    def add_points(self, points: np.ndarray) -> None:
        self.map.add(points)

    def step(self, time: float, position: np.ndarray, velocity: np.ndarray,
             gravity: float) -> None:
        """Fit if a fit is due (call only while it should fit). ``position``
        and ``velocity``: the robot's on the trajectory estimate."""
        if time < self._next_fit:
            return
        self._next_fit = time + self.config.fit_period
        landing = self.map.predict_landing(position, velocity, gravity,
                                           self.config.touchdown_clearance)
        self.walk = SpotWalk(np.array(position, float), np.array(velocity, float), gravity,
                             None if landing is None else landing[1])
        if landing is None:
            self.plane.update(PlaneEstimate(False, timestamp=time))
            return
        spot, time_to_spot = landing
        self.touchdown_time = time + time_to_spot
        points = self.map.points_near(spot, self.config.roi_radius, self.config.max_points)
        estimate = fit_ground_plane(points, spot, float(position[2]), self._point_sigma,
                                    time, self.config)
        used = self.plane.update(estimate)
        if estimate.valid:
            self._store_visual(spot, points, estimate, float(position[2]), used)

    def _store_visual(self, spot: np.ndarray, points: np.ndarray, estimate: PlaneEstimate,
                      robot_z: float, used: bool) -> None:
        """Keep the latest fit for the viewer (sim only)."""
        if len(points) > VISUAL_POINTS:
            points = points[:: max(1, len(points) // VISUAL_POINTS)][:VISUAL_POINTS]
        self.visual = LandingVisual(
            anchor=np.array([spot[0], spot[1], robot_z - estimate.height]),
            measured_normal=np.array(estimate.normal),
            points=points,
            radius=self.config.roi_radius,
            used=used,
        )

    def reference_quaternion(self, yaw_reference: float) -> tuple[float, float, float, float]:
        return self.plane.reference_quaternion(yaw_reference)


class JumperSimulation:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller_name: str,
        tuning: ReactionWheelTuning = ReactionWheelTuning(),
        landing_reference: bool = True,
        contact_gating: bool = True,
        flight_reference: bool = True,
        track_target: tuple[float, float] | None = None,
        target_scan: PointCloudRecorder | None = None,
        gravity: float = MOON_GRAVITY,
        lidar: LidarSpec | None = None,
        control_period: float = CONTROL_PERIOD,
        draw_back: float | None = None,
    ) -> None:
        self.model = model
        self.data = data
        timestep = float(model.opt.timestep)
        steps = round(control_period / timestep)
        if steps < 1 or abs(steps * timestep - control_period) > 1e-9:
            raise ValueError(f"control period {control_period} s is not a multiple of "
                             f"the physics step {timestep} s")
        self.control_period = steps * timestep
        self._control_steps = steps
        self._steps_to_control = 0  # physics steps until the next control update
        self.ids = find_model_ids(model)
        # Spring draw-back [m]: the latch stop at stroke - draw_back (full
        # stroke: the stop at q = 0, as before the draw-back existed).
        self._jump_joint = int(model.actuator_trnid[self.ids.wind_up_actuator][0])
        self.full_draw_back = float(model.jnt_range[self._jump_joint][1])
        self.min_draw_back = min_draw_back(model)
        self.draw_back = self.full_draw_back
        if draw_back is not None:
            self.set_draw_back(draw_back)
        self._wind_to_stop()
        self.tuning = tuning
        self.default_gravity = gravity
        self.selected_gravity = gravity
        self.model.opt.gravity[2] = -gravity

        if controller_name == "pid":
            self.controller: AttitudeController = ReactionWheelController(tuning)
        elif controller_name == "lqr":
            # The report's LQR on the sensor cube model (SENSOR_CUBE, which
            # build/Jumping_Robot.xml is fitted to).
            self.controller = LqrController(tuning)
        else:
            raise ValueError(f"Unknown controller {controller_name!r}; use 'pid' or 'lqr'")
        self.controller_name = controller_name
        # What the control law needs fed (see the controller classes): only
        # the LQR cancels bearing friction and regulates the rate error to a
        # moving reference.
        self.compensate_wheel_friction = self.controller.compensates_wheel_friction
        self.track_reference_rate = self.controller.follows_reference_rate
        self._previous_reference: tuple[float, float, float, float] | None = None
        # Both controllers run the same hop process (lidar landing reference,
        # contact gating, target tracking, jump aim, scan) so they can be
        # compared; only the control law differs.
        # The terrain (and the target object on it) for the lidar's rays.
        self._terrain: HeightfieldRayCaster | None = (
            HeightfieldRayCaster(model)
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TERRAIN_GEOM) >= 0 else None
        )
        # The side Mid-360S lidar (default: full point rate with a GPU, 10 %
        # without; ``lidar`` overrides it, e.g. its point fraction): scans while airborne, for the
        # landing plane and the target scan.
        if lidar is None:
            lidar = replace(LIVOX_MID360, point_fraction=1.0 if gpu_available() else 0.1)
        self._lidar_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, LIDAR_SITE)
        self.lidar: SimulatedLidar | None = None
        if self._terrain is not None and self._lidar_site >= 0:
            caster = WarpRayCaster(self._terrain) if gpu_available() else self._terrain
            self.lidar = SimulatedLidar(model, lidar, caster, seed=1)
        self._lidar_next = 0.0
        # Roll/pitch reference from the lidar points around the landing spot.
        self.landing_reference: LidarLandingReference | None = None
        if landing_reference and self.lidar is not None:
            self.landing_reference = LidarLandingReference(self.lidar.spec.range_sigma)
        self._robot_geoms = _robot_geom_mask(model, self.ids.root_joint)
        # The ground: heightfield (pieces), skylight window and cave shell.
        self._terrain_geoms = np.zeros(model.ngeom, bool)
        self._terrain_geoms[terrain_geom_ids(model)] = True
        # Attitude control while the IMU estimate says airborne, wheel
        # momentum bleed-off otherwise (replaces the stationary-for-a-while
        # rest trigger). ``in_contact`` is the simulator's contact: ground
        # truth for tests and benchmarks, nothing the robot does uses it.
        self.contact_gating = contact_gating
        self.in_contact = False
        self._time_without_contact = math.inf
        self.contact_phases = 0
        # Lidar landing reference + gating: ascent/descent from the IMU
        # accelerometer, and the hop reference (track a point going up,
        # level/plane coming down).
        self.flight_phase = FlightPhaseDetector()
        self._previous_velocity: np.ndarray | None = None
        # Ground contact from the IMU alone (the robot has no contact
        # sensor). Attitude control (with the flight reference) runs while
        # ``control_active``: from a bounce's lift-off, or FREE_FALL_DELAY
        # after a jump's cutoff (``_control_start``), to the impact.
        self.ground_contact = GroundContactEstimator()
        self.estimated_airborne = self.ground_contact.airborne
        self.control_active = self.estimated_airborne
        self._control_start: float | None = None  # a jump's pending control start
        # The hop's ballistic arc from the IMU (latched 60 ms after propulsion cutoff):
        # the landing spot is predicted along it.
        self.trajectory = TrajectoryTracker()
        # The true base path along the current arc, for the point cloud plot.
        self._actual_path: list[np.ndarray] = []
        self._actual_arc: float | None = None
        self._actual_next = 0.0
        self.flight_reference: FlightReference | None = None
        if flight_reference and self.landing_reference is not None and self.contact_gating:
            self.flight_reference = FlightReference(
                FlightReferenceConfig(), track_target, self._ground_height,
            )
        self._jump_command = False  # given since the last phase update
        self._jump_attitude: tuple[float, float, float, float] | None = None  # at the jump command
        self._near_at_descent = 0  # near-touchdown fits before this descent
        self.flight_events: list[str] = []
        # LQR + hop reference: on the ground, lean the body axis towards the
        # track target (closed loop on the IMU attitude, by shortening legs) so
        # the next jump heads towards it. Needs a set target (--track-target).
        self.jump_aim: JumpAim | None = (
            JumpAim(_leg_feet(model, self.ids.leg_joints))
            if self.flight_reference is not None else None
        )
        self._leg_stiffness = np.array(
            [float(model.jnt_stiffness[j]) for j in self.ids.leg_joints]
        )
        self.leg_shortening = np.zeros(len(LEGS))
        self._aim_announced = False
        self._leg_stroke = np.array([float(model.jnt_range[j][1]) for j in self.ids.leg_joints])
        self.tipped = False
        # Base height (world z) when the robot last touched the ground.
        self.last_ground_z: float | None = None
        # The scan target object, if the model has one: placed at the target.
        self._target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TARGET_GEOM)
        # MuJoCo centres a mesh on its centre of mass: the geom sits at the
        # mesh's offset (mesh_pos) from the asset origin (the object's base).
        # Taken from the mesh, as other simulations on this model move the geom.
        # The mesh's orientation (mesh_quat) is the geom's when upright.
        self._target_offset = (
            model.mesh_pos[model.geom_dataid[self._target_geom]].copy()
            if self._target_geom >= 0 else None
        )
        self._target_quat = (
            model.mesh_quat[model.geom_dataid[self._target_geom]].copy()
            if self._target_geom >= 0 else None
        )
        self._target_centre: np.ndarray | None = None  # placed object's centre
        self._place_target_object(track_target)
        # Optional: point cloud of every lidar point of tracked jumps,
        # lift-off to touchdown.
        self.target_scan: PointCloudRecorder | None = None
        self._scan_open = False  # a tracked jump is collecting points
        self._awaiting_touchdown = False  # a scanned jump's first contact to record
        self._scan_points_before = 0
        if target_scan is not None and self.flight_reference is not None:
            self.target_scan = target_scan
        self.wheel_rest_controller = WheelRestController(tuning)
        self.wheel_control_mode = WheelControlMode.STABILIZING
        self._stationary_duration = 0.0
        self.yaw_reference = 0.0
        self.jump_triggered = False
        self.jump_start_time = 0.0

    def handle_key(self, key: str) -> str | None:
        if key == "space":
            if self.tipped:
                return "[TIPPED] Can't jump while tipped over: press R to reset."
            if not self.jump_triggered:
                self._release_spring()
                return "[JUMP INITIATED] Releasing spring!"
        elif key == "backspace":
            self.selected_gravity = (
                MOON_GRAVITY
                if self.selected_gravity == EARTH_GRAVITY
                else EARTH_GRAVITY
            )
            self.model.opt.gravity[2] = -self.selected_gravity
            name = "Moon" if self.selected_gravity == MOON_GRAVITY else "Earth"
            return f"[GRAVITY] Switched to {name} ({self.selected_gravity} m/s^2)."
        elif key == "c":
            if self.wheel_control_mode is WheelControlMode.DISABLED:
                self.wheel_control_mode = WheelControlMode.STABILIZING
                self._stationary_duration = 0.0
                if self.contact_gating and not self.estimated_airborne:
                    self._enter_contact_mode()
                return "[CONTROLLER] Attitude stabilization enabled."
        elif key == "x":
            self.wheel_rest_controller.cancel()
            self.wheel_control_mode = WheelControlMode.DISABLED
            self._stationary_duration = 0.0
            self.controller.reset()
            return "[CONTROLLER] Disabled; reaction-wheel motor torques are zero."
        elif key in ("up", "down"):
            self._step_draw_back(1 if key == "up" else -1)
            return (f"[SPRING] Draw-back {self.draw_back / self.full_draw_back:.0%} "
                    f"({self.draw_back * 1000:.0f} mm) for the next jump.")
        elif key == "r":
            self.reset()
            return "[RESET] Simulation reset to initial state."
        return None

    def set_draw_back(self, draw_back: float) -> None:
        """Wind the springs to ``draw_back`` [m] of compression, between
        ``min_draw_back`` and the full stroke; the stop moves there at
        WINCH_SPEED."""
        if not self.min_draw_back - 1e-9 <= draw_back <= self.full_draw_back + 1e-9:
            raise ValueError(
                f"draw-back {draw_back * 1000:.0f} mm is outside "
                f"{self.min_draw_back * 1000:.0f}-{self.full_draw_back * 1000:.0f} mm"
            )
        self.draw_back = min(max(draw_back, self.min_draw_back), self.full_draw_back)

    def _step_draw_back(self, direction: int) -> None:
        """To the next multiple of DRAW_BACK_STEP up (1) or down (-1), within
        the smallest (which is between two multiples) and the full draw-back."""
        steps = self.draw_back / self.full_draw_back / DRAW_BACK_STEP
        steps = math.floor(steps + 1e-6) + 1 if direction > 0 else math.ceil(steps - 1e-6) - 1
        wanted = steps * DRAW_BACK_STEP * self.full_draw_back
        self.set_draw_back(min(max(wanted, self.min_draw_back), self.full_draw_back))

    @property
    def winding(self) -> bool:
        """Whether the latch stop is still on its way to the draw-back."""
        return self._stop != self.full_draw_back - self.draw_back

    def _wind_to_stop(self) -> None:
        """Start wound at the draw-back: the stop there and the foot on it."""
        self._stop = self.full_draw_back - self.draw_back
        self.model.jnt_range[self._jump_joint][0] = self._stop
        foot = self.model.jnt_qposadr[self._jump_joint]
        if self.data.qpos[foot] < self._stop:
            self.data.qpos[foot] = self._stop
            mujoco.mj_forward(self.model, self.data)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._wind_to_stop()
        self.model.opt.gravity[2] = -self.default_gravity
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self._previous_reference = None
        if self.landing_reference is not None:
            self.landing_reference.reset(float(self.data.time))
        self.wheel_rest_controller.cancel()
        self.wheel_control_mode = WheelControlMode.STABILIZING
        self._stationary_duration = 0.0
        self.yaw_reference = 0.0
        self.jump_triggered = False
        self.jump_start_time = 0.0
        self.tipped = False
        self.last_ground_z = None
        self.selected_gravity = self.default_gravity
        self.in_contact = False
        self._time_without_contact = math.inf
        self.contact_phases = 0
        self.flight_phase.reset()
        self._steps_to_control = 0
        self._previous_velocity = None
        self.ground_contact.reset()
        self.estimated_airborne = self.ground_contact.airborne
        self.control_active = self.estimated_airborne
        self._control_start = None
        self.trajectory.reset()
        self._jump_command = False
        self._jump_attitude = None
        self._near_at_descent = 0
        self._close_scan()  # keep what the run collected; the file stays as saved
        self._lidar_next = 0.0  # time starts again from 0
        self._awaiting_touchdown = False
        self.flight_events.clear()
        self.leg_shortening[:] = 0.0
        self._aim_announced = False
        if self.jump_aim is not None:
            self.jump_aim.reset()
        if self.flight_reference is not None:
            self.flight_reference.commanded = (1.0, 0.0, 0.0, 0.0)
            self.flight_reference.tracking = False
            self.flight_reference.active_target = None

    def _release_spring(self) -> None:
        self.jump_triggered = True
        self.jump_start_time = float(self.data.time)
        # Start each flight with an empty integrator rather than
        # whatever it collected while standing on the ground.
        self.controller.reset()
        if self.landing_reference is not None:
            self.landing_reference.reset(float(self.data.time))
        body = self.model.jnt_bodyid[self.ids.root_joint]
        self.trajectory.begin(self.data.xpos[body])  # from rest at the launch point
        # The last attitude before the push (incl. the jump aim's lean): TAKEOFF
        # holds it once control starts, before the push has turned the body.
        qa = self.model.jnt_qposadr[self.ids.root_joint]
        self._jump_attitude = tuple(float(v) for v in self.data.qpos[qa + 3 : qa + 7])
        if self.contact_gating:
            # No wheel momentum bleed through the push: the wheel torques are
            # zero from here until attitude control starts at the cutoff.
            self.wheel_rest_controller.cancel()
            for actuator_id in self.ids.wheel_actuators:
                self.data.ctrl[actuator_id] = 0.0  # not the held bleed torque
        self._jump_command = True  # GROUND -> TAKEOFF

    def set_track_target(self, target: tuple[float, float] | None) -> None:
        """Ground position (x, y) the lidar tracks during ascent (None: default)."""
        if self.flight_reference is not None:
            self.flight_reference.set_target(target)
        self._place_target_object(target)

    def _place_target_object(self, target) -> None:
        """Stand the target object on the terrain at ``target`` (hide it for None)."""
        if self._target_geom < 0:
            return
        terrain = self._terrain
        if terrain is not None:
            terrain.objects = []
        self.model.geom_quat[self._target_geom] = self._target_quat
        self._target_centre = None
        if target is None or terrain is None:
            self.model.geom_pos[self._target_geom] = self._target_offset - (0.0, 0.0, TARGET_PARKED_DEPTH)
            return
        x, y = float(target[0]), float(target[1])
        # Rest on the ground like a real object: tilt it to a plane fitted to
        # the ground under its footprint and put its base on that plane. On a
        # crater wall, the lowest ground (upright) buried it by up to 60%.
        ring = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        reach = float(np.hypot(*self._target_footprint().T).max())
        dx = np.append(np.concatenate([r * np.cos(ring) for r in (0.5 * reach, reach)]), 0.0)
        dy = np.append(np.concatenate([r * np.sin(ring) for r in (0.5 * reach, reach)]), 0.0)
        heights = terrain.height(x + dx, y + dy)
        valid = np.isfinite(heights)
        if not valid.any():  # e.g. over the skylight's hole: nothing to stand on
            self.model.geom_pos[self._target_geom] = self._target_offset - (0.0, 0.0, TARGET_PARKED_DEPTH)
            return
        if valid.sum() >= 3:
            a, b, base = np.linalg.lstsq(
                np.column_stack([dx, dy, np.ones_like(dx)])[valid], heights[valid], rcond=None
            )[0]
            normal = np.array([-a, -b, 1.0]) / math.hypot(a, b, 1.0)
        else:
            base, normal = float(np.nanmin(heights)), np.array([0.0, 0.0, 1.0])
        tilt = np.zeros(4)
        mujoco.mju_quatZ2Vec(tilt, normal)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, tilt)
        mujoco.mju_mulQuat(self.model.geom_quat[self._target_geom], tilt, self._target_quat)
        self.model.geom_pos[self._target_geom] = (
            rotation.reshape(3, 3) @ self._target_offset + (x, y, float(base))
        )
        terrain.objects = [MeshRayCaster.from_model(self.model, self._target_geom)]
        self._target_centre = terrain.objects[0].centre.copy()

    def _ground_height(self, x: float, y: float) -> float:
        """Terrain height at (x, y); NaN off the terrain."""
        terrain = self._terrain
        if terrain is None:
            return math.nan
        return float(terrain.height(np.array([x]), np.array([y]))[0])

    @property
    def track_target_point(self) -> np.ndarray | None:
        """The point a set track target makes the lidar track (None: default)."""
        if self.flight_reference is None or self.flight_reference.target_setting is None:
            return None
        return self.flight_reference.target_setting.copy()

    def _target_footprint(self) -> np.ndarray:
        """Horizontal extent of the upright object around its base (x, y)."""
        return self._target_upright()[:, :2]

    def _target_upright(self) -> np.ndarray:
        """The object's vertices upright, relative to its base."""
        mesh = int(self.model.geom_dataid[self._target_geom])
        adr, num = int(self.model.mesh_vertadr[mesh]), int(self.model.mesh_vertnum[mesh])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, self._target_quat)
        upright = self.model.mesh_vert[adr : adr + num] @ rotation.reshape(3, 3).T
        return upright + self._target_offset

    @property
    def phase(self) -> FlightPhase:
        return self.flight_phase.phase

    def read_wheel_speeds(self) -> WheelSpeeds:
        return read_wheel_speeds(self.model, self.data, self.ids.wheel_joints)

    @property
    def relaxation_active(self) -> bool:
        return self.wheel_control_mode is WheelControlMode.RESTING

    @property
    def height_above_last_ground(self) -> float | None:
        """Base height above where it was at the last ground contact (None before any)."""
        if self.last_ground_z is None:
            return None
        body = self.model.jnt_bodyid[self.ids.root_joint]
        return float(self.data.xpos[body][2]) - self.last_ground_z

    def telemetry_payload(self) -> TelemetryPayload:
        sensor = read_simulated_imu(self.model, self.data, self.ids.root_joint)
        roll_ref, pitch_ref = 0.0, 0.0
        if self.landing_reference is not None:
            r = quaternion_to_matrix(self.reference_quaternion())
            roll_ref = math.atan2(r[2, 1], r[2, 2])
            pitch_ref = math.asin(max(-1.0, min(1.0, -r[2, 0])))
        return make_telemetry_payload(
            sensor, self.yaw_reference, self.read_wheel_speeds(), self.tuning,
            roll_reference=roll_ref, pitch_reference=pitch_ref,
        )

    def robot_touches_terrain(self) -> bool:
        contacts = self.data.contact.geom[: self.data.ncon]
        if not len(contacts):
            return False
        touching = (
            (self._robot_geoms[contacts[:, 0]] & self._terrain_geoms[contacts[:, 1]])
            | (self._robot_geoms[contacts[:, 1]] & self._terrain_geoms[contacts[:, 0]])
        )
        return bool(np.any(touching))

    def time_to_impact(self) -> float | None:
        """Predicted time [s] to touchdown: at the landing spot predicted along
        the arc, or (no spot yet) when the arc's base is back at its take-off
        standing height; None without an arc."""
        now = float(self.data.time)
        if self.landing_reference is not None and self.landing_reference.touchdown_time is not None:
            return self.landing_reference.touchdown_time - now
        tracker = self.trajectory
        if not tracker.ballistic or self.last_ground_z is None or tracker.gravity <= 0.0:
            return None
        z0, vz, g = float(tracker.arc_position[2]), float(tracker.arc_velocity[2]), tracker.gravity
        disc = vz * vz + 2.0 * g * (z0 - self.last_ground_z)
        if disc < 0.0:
            return None
        return tracker.arc_time + (vz + math.sqrt(disc)) / g - now

    def reference_quaternion(self) -> tuple[float, float, float, float]:
        """Attitude the LQR regulates to.

        In flight with the hop reference: the rate-limited flight reference
        (target tracking on the way up, level then landing plane on the way
        down). Otherwise: landing plane tilt + yaw reference.
        """
        if self.flight_reference is not None and self.control_active:
            return self.flight_reference.commanded
        if self.landing_reference is not None:
            return self.landing_reference.reference_quaternion(self.yaw_reference)
        half = 0.5 * self.yaw_reference
        return (math.cos(half), 0.0, 0.0, math.sin(half))

    def step(self) -> None:
        # The simulator's contact: ground truth for tests and benchmarks only.
        self._update_contact_phase(self.robot_touches_terrain())
        if not self.contact_gating:
            # With gating the wheel mode follows the IMU's contact estimate instead.
            self._update_wheel_rest_state()
        phase = self._update_flight_phase()
        if not self.estimated_airborne:
            body = self.model.jnt_bodyid[self.ids.root_joint]
            self.last_ground_z = float(self.data.xpos[body][2])
        self._sample_actual_path()
        if self.landing_reference is not None and self.trajectory.ballistic:
            tracker = self.trajectory
            self.landing_reference.set_arc(tracker.arc_time, tracker.arc_position,
                                           tracker.arc_velocity, tracker.gravity,
                                           self.last_ground_z)
        if self.estimated_airborne:
            self._lidar_step()
        if self.landing_reference is not None:
            # Without the hop reference: fit the ground whenever airborne.
            # With it: only on the way down (the jump's points so far include
            # the ascent's), until the moment of impact.
            # Only along an arc: a hop's, or a bounce's (latched 60 ms
            # after it leaves the ground).
            fit = self.estimated_airborne and self.trajectory.ballistic and (
                phase in (FlightPhase.DESCENT, FlightPhase.LANDING)
                or self.flight_reference is None
            )
            accepted = self.landing_reference.plane.accepted
            if fit:
                time = float(self.data.time)
                position, velocity = self.trajectory.state(time)
                self.landing_reference.step(time, position, velocity, self.trajectory.gravity)
            if (self.flight_reference is not None and accepted == 0
                    and self.landing_reference.plane.accepted > 0):
                self.flight_events.append("[FLIGHT] Landing spot seen: aligning with its plane.")
        if self.flight_reference is not None and self.control_active:
            qa = self.model.jnt_qposadr[self.ids.root_joint]
            turning = self.flight_reference.landing_turn
            self.flight_reference.update(
                phase,
                self.data.site_xpos[self._lidar_site],
                self.yaw_reference,
                self.landing_reference.reference_quaternion,
                attitude=tuple(float(v) for v in self.data.qpos[qa + 3 : qa + 7]),
                time_to_impact=self.time_to_impact(),
            )
            if self.flight_reference.landing_turn and not turning:
                angle, left = self.flight_reference.landing_turn_start
                self.flight_events.append(
                    f"[FLIGHT] Turning to the landing plane: {angle:.0f} deg, "
                    f"{left:.2f} s to impact.")
        self._update_tipped()
        self._update_jump_aim()
        if self._scan_open and not self.estimated_airborne:
            self._close_scan()  # touchdown
        self._apply_controls()
        mujoco.mj_step(self.model, self.data)

    def _update_contact_phase(self, touching: bool) -> None:
        """The simulator's contact (ground truth only; nothing the robot does
        uses it): contact starts on the first touching step, flight needs a
        quiet spell."""
        if touching:
            self._time_without_contact = 0.0
            if not self.in_contact:
                self.in_contact = True
                self.contact_phases += 1
            return
        self._time_without_contact += float(self.model.opt.timestep)
        if self.in_contact and self._time_without_contact >= FLIGHT_DEBOUNCE:
            self.in_contact = False

    def _update_tipped(self) -> None:
        """Tipped over on the ground: pull the legs in as far as they go.

        Only an attempt: with the current hardware neither the legs nor the
        reaction wheels can right the robot (see README); reset it (R).
        """
        if self.flight_reference is None:
            return
        body = self.model.jnt_bodyid[self.ids.root_joint]
        tilt = math.acos(max(-1.0, min(1.0, float(self.data.xmat[body][8]))))
        if not self.tipped and self.phase is FlightPhase.GROUND and tilt > TIPPED_TILT:
            self.tipped = True
            self.flight_events.append(
                f"[TIPPED] Tipped over ({math.degrees(tilt):.0f} deg): legs pulled in."
            )
        elif self.tipped and tilt < UPRIGHT_TILT:
            self.tipped = False
            self.flight_events.append("[TIPPED] Upright again.")

    def _update_jump_aim(self) -> None:
        """Leg shortening that leans the body axis towards the target (ground only)."""
        target = None if self.flight_reference is None else self.flight_reference.target_setting
        phase = self.phase
        if self.jump_aim is None or target is None:
            return
        if (self.tipped or phase not in (FlightPhase.GROUND, FlightPhase.TAKEOFF)
                or self.estimated_airborne):
            # Straight legs from lift-off (the IMU's cutoff, still in TAKEOFF)
            # until the robot has settled again. At the cutoff, so the legs'
            # rebound falls inside the 60 ms the tracker integrates before it
            # latches the arc (released at ASCENT, 0.5 m up, the Moon jump's
            # arc was 14.6 cm off at touchdown instead of 11.2; user's choice).
            self.jump_aim.reset()
            self.leg_shortening = self.jump_aim.shortening
            self._aim_announced = False
            return
        body = self.model.jnt_bodyid[self.ids.root_joint]
        rotation = self.data.xmat[body].reshape(3, 3)
        position = self.data.xpos[body]
        dof = self.model.jnt_dofadr[self.ids.root_joint]
        self.leg_shortening = self.jump_aim.update(
            rotation, self.data.qvel[dof + 3 : dof + 6], position, target,
            float(self.model.opt.timestep), hold=phase is FlightPhase.TAKEOFF,
        )
        if phase is FlightPhase.TAKEOFF:
            return
        lean = self.jump_aim.lean_towards(rotation, position, target)
        still = float(np.linalg.norm(self.data.qvel[dof + 3 : dof + 6])) < 0.05
        reached = abs(lean - self.jump_aim.desired) < math.radians(1.0)
        if not self._aim_announced and still and (reached or self.jump_aim.limited):
            self._aim_announced = True
            distance = math.hypot(target[0] - position[0], target[1] - position[1])
            note = "" if reached else (
                f" (wanted {math.degrees(self.jump_aim.desired):.1f}; legs at their limit)"
            )
            self.flight_events.append(
                f"[AIM] Target {distance:.1f} m away: leaning {math.degrees(lean):.1f} deg "
                f"towards it{note}."
            )

    def _sample_actual_path(self) -> None:
        """Sample the true base position along the current arc (from its
        latch) for the plot next to the prediction."""
        tracker = self.trajectory
        if self.target_scan is None or not tracker.ballistic:
            return
        time = float(self.data.time)
        if self._actual_arc != tracker.arc_time:  # a new arc
            self._actual_arc = tracker.arc_time
            self._actual_path = []
            self._actual_next = time
        if time >= self._actual_next - 1e-9:  # on the prediction's 20 ms grid
            body = self.model.jnt_bodyid[self.ids.root_joint]
            self._actual_path.append(self.data.xpos[body].copy())
            self._actual_next += PATH_PERIOD

    def _record_arc(self) -> None:
        """Store a predicted path that just ended, for the point cloud plot.
        Arcs shorter than a flight (latched while still sliding or rocking on
        the ground) are left out."""
        tracker = self.trajectory
        time = float(self.data.time)
        if (self.target_scan is None or not tracker.ballistic
                or time - tracker.arc_time < MIN_ARC_TIME):
            return
        body = self.model.jnt_bodyid[self.ids.root_joint]
        actual = (self._actual_path if self._actual_arc == tracker.arc_time else [])
        actual = [*actual, self.data.xpos[body].copy()]  # up to the touchdown
        try:
            self.target_scan.add_arc(tracker.path(time, PATH_PERIOD), actual)
        except OSError as error:
            self.flight_events.append(f"[SCAN] Could not write the predicted path: {error}")

    def _record_touchdown(self) -> None:
        """Store where the jump landed: the ground under the robot."""
        body = self.model.jnt_bodyid[self.ids.root_joint]
        x, y, z = (float(v) for v in self.data.xpos[body])
        ground = self._ground_height(x, y)
        # Below the ground (in the lava tube): the robot's own height.
        position = (x, y, ground if math.isfinite(ground) and ground <= z else z)
        try:
            self.target_scan.add_touchdown(position)
        except OSError as error:
            self.flight_events.append(f"[SCAN] Could not write the touchdown: {error}")
            return
        self.flight_events.append(
            f"[SCAN] Jump {self.target_scan.jumps} touched down at "
            f"({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f})."
        )

    def _lidar_step(self) -> None:
        """Cast the lidar points emitted since the last batch (while airborne)."""
        if self.lidar is None or (self.landing_reference is None and not self._scan_open):
            return
        now = float(self.data.time)
        if now < self._lidar_next:
            return
        period = self.lidar.spec.batch_period
        returns = self.lidar.scan(self.data, period)
        self._lidar_next = now + period
        if self.landing_reference is not None:
            self.landing_reference.add_points(returns.points)
        if self._scan_open:
            self.target_scan.add_points(returns.points, returns.ranges, returns.timestamp)

    def _close_scan(self) -> None:
        """End of a tracked ascent: write the cloud (all jumps so far)."""
        if not self._scan_open:
            return
        self._scan_open = False
        scan = self.target_scan
        try:
            scan.save()
        except OSError as error:
            self.flight_events.append(f"[SCAN] Could not write {scan.path}: {error}")
            return
        added = scan.point_count - self._scan_points_before
        self.flight_events.append(
            f"[SCAN] Jump {scan.jumps}: +{added} lidar points (lift-off to touchdown); "
            f"{scan.point_count} total saved to {scan.path}."
        )

    def _update_flight_phase(self) -> FlightPhase:
        before = self.flight_phase.phase
        qa = self.model.jnt_qposadr[self.ids.root_joint]
        quaternion = tuple(float(v) for v in self.data.qpos[qa + 3 : qa + 7])
        # Simulated accelerometer: the body's actual velocity change over the
        # last step, as specific force in the body frame. MuJoCo's own
        # accelerometer sensor (imu_accel) reports the explicit acceleration,
        # which with this model's heavily damped jump joint (implicit damping
        # in the Euler integrator) does not match the velocity change -- it
        # put the integrated vertical velocity ~1 m/s off. A real IMU measures
        # the true motion, so the finite difference is the faithful stand-in.
        dof = self.model.jnt_dofadr[self.ids.root_joint]
        velocity = self.data.qvel[dof : dof + 3].copy()
        dt = float(self.model.opt.timestep)
        acceleration = (
            np.zeros(3) if self._previous_velocity is None
            else (velocity - self._previous_velocity) / dt
        )
        self._previous_velocity = velocity
        specific_force = quaternion_to_matrix(quaternion).T @ (acceleration - self.model.opt.gravity)
        time = float(self.data.time)
        if time >= IMU_START_SETTLE_TIME - 1e-9:  # past the start-up jolt
            self._set_airborne(
                self.ground_contact.update(
                    specific_force, gravity_magnitude(self.model.opt.gravity), dt, before),
                track=before is FlightPhase.TAKEOFF,
            )
        if (self._control_start is not None and self.estimated_airborne
                and time >= self._control_start - 1e-9):
            self._start_control(track=True)  # a jump: FREE_FALL_DELAY after its cutoff
        if not self.estimated_airborne:
            # On the ground (IMU): the arc ends and the tracker runs again
            # for a bounce, restarted on every such sample before it is
            # integrated (so the impact is the bounce's push-off).
            self._record_arc()
            self.trajectory.touchdown(time)
        self.trajectory.update(time, specific_force, quaternion, self.model.opt.gravity, dt)
        touchdown_near = (
            self.landing_reference is not None
            and self.landing_reference.plane.near_touchdown > self._near_at_descent
        )
        phase = self.flight_phase.update(
            specific_force, quaternion, gravity_magnitude(self.model.opt.gravity),
            float(self.model.opt.timestep), not self.estimated_airborne,
            body_rate=self.data.qvel[dof + 3 : dof + 6],
            jump=self._jump_command,
            touchdown_near=touchdown_near,
        )
        self._jump_command = False
        if phase is not before:
            self._enter_phase(phase)
        return phase

    def _set_airborne(self, airborne: bool, track: bool = False) -> None:
        """The IMU's contact estimate: off the ground from its lift-off (a
        jump's cutoff, or a bounce) to its impact; attitude control from a
        bounce's lift-off or FREE_FALL_DELAY after a jump's, the wheel bleed
        after the impact."""
        was_airborne = self.estimated_airborne
        self.estimated_airborne = airborne
        if airborne and not was_airborne:
            self._lift_off(track)
        elif was_airborne and not airborne:
            self._touch_down()

    def _lift_off(self, track: bool) -> None:
        """Off the ground. ``track``: a jump (its cutoff), not a bounce: its
        scan starts now, and attitude control FREE_FALL_DELAY later, so it
        never acts while the foot may still touch lightly (< 0.5 g; user's
        request, 2026-11-30), on the sample the arc is latched. A bounce has
        already been in free fall for FREE_FALL_DELAY: control starts now."""
        if not track:
            self._start_control(track=False)
            return
        self._control_start = float(self.data.time) + FREE_FALL_DELAY
        if self.flight_reference is not None and self.target_scan is not None:
            self.target_scan.start_jump()
            self._scan_open = True
            self._awaiting_touchdown = True
            self._scan_points_before = self.target_scan.point_count

    def _start_control(self, track: bool) -> None:
        """Attitude control starts: fresh integrator, the current heading as
        yaw reference, and the flight reference (user's choice, 2026-11-30:
        all at the control start)."""
        self._control_start = None
        self.control_active = True
        if self.contact_gating:
            self._enter_flight_mode()
        if self.flight_reference is None:
            return
        qa = self.model.jnt_qposadr[self.ids.root_joint]
        self.flight_reference.start_flight(
            self._jump_attitude if track and self._jump_attitude is not None
            else tuple(float(v) for v in self.data.qpos[qa + 3 : qa + 7]),
            self.data.qpos[qa : qa + 3].copy(),
            self.yaw_reference,
            track,
        )

    def _touch_down(self) -> None:
        """The IMU's impact (or the robot seen standing): attitude control
        stops, the wheels bleed; a scanned jump's touchdown is stored."""
        self.control_active = False
        self._control_start = None
        if self.contact_gating:
            self._enter_contact_mode()
        if self._awaiting_touchdown:
            self._awaiting_touchdown = False
            self._record_touchdown()

    def _enter_phase(self, phase: FlightPhase) -> None:
        if phase is FlightPhase.GROUND:
            self.trajectory.reset()  # e.g. a jump that never left the ground
            if (self.contact_gating and not self.estimated_airborne
                    and not self.wheel_rest_controller.active):
                self._enter_contact_mode()  # a jump that did not happen: bleed again
        if phase is FlightPhase.DESCENT and self.landing_reference is not None:
            # Only a near-touchdown fit from this descent on counts.
            self._near_at_descent = self.landing_reference.plane.near_touchdown
        if self.flight_reference is None:
            return
        if phase is FlightPhase.ASCENT and self.flight_reference.tracking:
            t = self.flight_reference.active_target
            message = f"[FLIGHT] Ascent: lidar tracking target ({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f})."
        else:
            message = {
                FlightPhase.GROUND: "[PHASE] On the ground.",
                FlightPhase.TAKEOFF: "[PHASE] Take-off.",
                FlightPhase.ASCENT: "[PHASE] Ascent.",
                FlightPhase.DESCENT: (
                    "[FLIGHT] Descent: tracking the target until the turn to the "
                    "landing plane is due."
                    if self.flight_reference.tracking
                    else "[FLIGHT] Descent: levelling until the landing spot is seen."),
                FlightPhase.LANDING: "[PHASE] Landing: touchdown close."
                if self.estimated_airborne else "[PHASE] Landing: ground contact.",
            }[phase]
        self.flight_events.append(message)

    def _enter_contact_mode(self) -> None:
        # The ground now sets the attitude: stop regulating it and use the
        # contact to bleed the wheels' momentum into the terrain instead.
        if self.wheel_control_mode is WheelControlMode.DISABLED:
            return
        self.controller.reset()
        self.wheel_rest_controller.begin(self.read_wheel_speeds())
        self.wheel_control_mode = WheelControlMode.RESTING

    def _enter_flight_mode(self) -> None:
        if self.wheel_control_mode is WheelControlMode.DISABLED:
            return
        self.controller.reset()
        self.wheel_rest_controller.cancel()
        self.wheel_control_mode = WheelControlMode.STABILIZING
        # Hold the heading the robot left the ground with.
        self.yaw_reference = read_simulated_imu(
            self.model, self.data, self.ids.root_joint
        ).yaw

    def _update_wheel_rest_state(self) -> None:
        if self.wheel_control_mode is WheelControlMode.DISABLED:
            self._stationary_duration = 0.0
            return

        dof_address = self.model.jnt_dofadr[self.ids.root_joint]
        linear_velocity = self.data.qvel[dof_address : dof_address + 3]
        angular_velocity = self.data.qvel[dof_address + 3 : dof_address + 6]
        stationary = (
            not self.jump_triggered
            and float(linear_velocity @ linear_velocity)
            <= self.tuning.stationary_linear_speed**2
            and float(angular_velocity @ angular_velocity)
            <= self.tuning.stationary_angular_speed**2
        )

        if stationary:
            self._stationary_duration += float(self.model.opt.timestep)
            if (
                self.wheel_control_mode is WheelControlMode.STABILIZING
                and self._stationary_duration >= self.tuning.stationary_duration
            ):
                self.wheel_rest_controller.begin(self.read_wheel_speeds())
                self.wheel_control_mode = WheelControlMode.RESTING
                self.controller.reset()
        else:
            self._stationary_duration = 0.0
            if self.wheel_control_mode is WheelControlMode.RESTING:
                self.wheel_rest_controller.cancel()
                self.wheel_control_mode = WheelControlMode.STABILIZING

    def _apply_controls(self) -> None:
        control_update = self._steps_to_control == 0
        self._steps_to_control = (self._steps_to_control - 1) % self._control_steps
        if self.wheel_control_mode is WheelControlMode.DISABLED:
            self._previous_reference = None
            for actuator_id in self.ids.wheel_actuators:
                self.data.ctrl[actuator_id] = 0.0
        elif control_update:
            period = self.control_period
            # Both controllers work on the body-frame quaternion error to the
            # reference attitude, which lines up with the gyro rates and wheel
            # axes at any attitude.
            qpos_address = self.model.jnt_qposadr[self.ids.root_joint]
            dof_address = self.model.jnt_dofadr[self.ids.root_joint]
            attitude = tuple(float(v) for v in self.data.qpos[qpos_address + 3 : qpos_address + 7])
            reference = self.reference_quaternion()
            rates = self.data.qvel[dof_address + 3 : dof_address + 6]
            if self.track_reference_rate and self._previous_reference is not None:
                # The LQR's rate state is the error to the reference's rate,
                # so a turning reference (target tracking) is followed without lag.
                rates = rates - reference_rate(
                    self._previous_reference, reference, attitude,
                    period, REFERENCE_RATE_FEEDFORWARD_LIMIT,
                )
            self._previous_reference = reference
            sensor = SensorData(*quaternion_error(attitude, reference), *(float(v) for v in rates))
            wheel_speeds = self.read_wheel_speeds()
            torques = self.controller.compute_torque(sensor, wheel_speeds, period)
            rest_torques = self.wheel_rest_controller.compute_motor_torques(wheel_speeds, period)
            body_torques = (torques.tau_x, torques.tau_y, torques.tau_z)
            rest_values = (rest_torques.x, rest_torques.y, rest_torques.z)
            for actuator_id, joint_id, body_torque, rest_torque in zip(
                self.ids.wheel_actuators,
                self.ids.wheel_joints,
                body_torques,
                rest_values,
                strict=True,
            ):
                wheel_speed = float(self.data.qvel[self.model.jnt_dofadr[joint_id]])
                attitude_command = -body_torque
                if self.contact_gating and not self.control_active:
                    attitude_command = 0.0  # gated: only the rest torque acts
                elif self.compensate_wheel_friction:
                    attitude_command += wheel_friction_compensation(
                        wheel_speed, self.tuning
                    )
                command = combine_attitude_and_rest_torque(
                    attitude_command, rest_torque, self.tuning
                )
                self.data.ctrl[actuator_id] = limit_wheel_command(
                    self.model, self.data, joint_id, command, self.tuning, period
                )
        # Between control updates the wheel torques are held.

        # Leg force = spring stiffness x shortening (open loop); tipped over:
        # pull every leg in to the end of its stroke.
        leg_forces = self._leg_stiffness * (
            self._leg_stroke * TIPPED_LEG_FORCE_MARGIN if self.tipped else self.leg_shortening
        )
        for actuator_id, force in zip(self.ids.leg_actuators, leg_forces, strict=True):
            self.data.ctrl[actuator_id] = float(force)

        stop = self.full_draw_back - self.draw_back
        if self._stop != stop:  # the winch moves the latch stop
            travel = WINCH_SPEED * float(self.model.opt.timestep)
            self._stop = stop if abs(stop - self._stop) <= travel else (
                self._stop + math.copysign(travel, stop - self._stop))
            self.model.jnt_range[self._jump_joint][0] = self._stop
        if not self.jump_triggered:
            self.data.ctrl[self.ids.wind_up_actuator] = JUMP_WINDUP_FORCE
        else:
            time_since_jump = float(self.data.time) - self.jump_start_time
            if time_since_jump < JUMP_RELEASE_DURATION:
                self.data.ctrl[self.ids.wind_up_actuator] = 0.0
            elif time_since_jump < JUMP_CYCLE_DURATION:
                self.data.ctrl[self.ids.wind_up_actuator] = JUMP_WINDUP_FORCE
            else:
                self.jump_triggered = False


def min_draw_back(model: mujoco.MjModel) -> float:
    """Smallest spring draw-back [m]: the wound foot's bottom level with the
    leg tips' (legs at rest), the springs' stroke minus the foot's fall."""
    ids = find_model_ids(model)
    joint = int(model.actuator_trnid[ids.wind_up_actuator][0])
    body = int(model.jnt_bodyid[joint])
    geom = int(np.flatnonzero(model.geom_bodyid == body)[0])
    foot = model.body_pos[body][2] + model.geom_pos[geom][2] - model.geom_size[geom][0]
    tips = []
    for leg in ids.leg_joints:
        leg_geom = int(np.flatnonzero(model.geom_bodyid == model.jnt_bodyid[leg])[0])
        tips.append(model.geom_size[leg_geom][0])  # capsule radius below its axis end
    tip = float(np.min(_leg_feet(model, ids.leg_joints)[:, 2] - np.array(tips)))
    return float(model.jnt_range[joint][1]) - (float(foot) - tip)


def _leg_feet(model: mujoco.MjModel, leg_joints) -> np.ndarray:
    """Lower end of each leg's capsule in the root body frame (legs at rest)."""
    feet = []
    for joint in leg_joints:
        body = int(model.jnt_bodyid[joint])
        geom = int(np.flatnonzero(model.geom_bodyid == body)[0])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        axis = rotation.reshape(3, 3)[:, 2] * model.geom_size[geom][1]
        ends = (model.geom_pos[geom] + axis, model.geom_pos[geom] - axis)
        feet.append(model.body_pos[body] + min(ends, key=lambda end: end[2]))
    return np.array(feet)


def _robot_geom_mask(model: mujoco.MjModel, root_joint_id: int) -> np.ndarray:
    """Boolean per geom: does it belong to the robot (the root body's subtree)?"""
    root_body = int(model.jnt_bodyid[root_joint_id])
    in_robot = np.zeros(model.nbody, dtype=bool)
    for body in range(model.nbody):
        b = body
        while b > 0 and b != root_body:
            b = int(model.body_parentid[b])
        in_robot[body] = b == root_body
    return in_robot[model.geom_bodyid]

