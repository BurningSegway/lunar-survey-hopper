"""Viewer overlays: the lidar's estimated landing plane.

Drawn into a ``mujoco.MjvScene`` (the passive viewer's ``user_scn``):

* a translucent disc on the latest plane fit at the predicted landing spot,
  the size of the fitting region: orange when that fit updated the
  reference, grey when it did not (too noisy,
  rejected as an outlier) or while the robot is in contact and the estimate
  is held;
* a green arrow along the filtered reference normal the controller aligns body z to;
* small blue dots: a sample of the lidar points the fit used;
* the lidar's tracking target (red sphere) while a hop is under way, with a
  red line from the lidar to it while it is tracked (the ascent, and the
  descent until the turn to the landing plane is due);
* cyan dots: a sample of the point cloud collected so far (with scanning
  on), refreshed at each touchdown;
* a text label above the robot: its height above where it last touched the
  ground;
* with ``--show-landing-map`` (or ``--slow-descent``), how the landing spot
  is found: the lidar's ground map (a flat tile per binned 0.5 m cell at
  its median height; yellow under the arc the spot prediction walked,
  grey elsewhere), the arc it walked from the robot (magenta to the spot, red
  for its first seconds when it met no mapped ground) and the base's
  position at the spot (magenta sphere), labelled with the time to it, the
  robot's height above the fitted plane, the cells in the fit and whether
  touchdown counts as near (LANDING).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .simulation import JumperSimulation

DISC_FLIGHT_RGBA = np.array([1.0, 0.55, 0.1, 0.35], dtype=np.float32)
DISC_HELD_RGBA = np.array([0.6, 0.6, 0.6, 0.25], dtype=np.float32)
ARROW_RGBA = np.array([0.1, 0.85, 0.2, 0.9], dtype=np.float32)
POINT_RGBA = np.array([0.2, 0.5, 1.0, 0.9], dtype=np.float32)
TARGET_RGBA = np.array([0.95, 0.15, 0.15, 0.9], dtype=np.float32)
SIGHT_RGBA = np.array([0.95, 0.15, 0.15, 0.6], dtype=np.float32)
TARGET_RADIUS = 0.06
ARROW_LENGTH = 0.45
POINT_RADIUS = 0.008
SCAN_RGBA = np.array([0.1, 0.9, 0.9, 0.8], dtype=np.float32)
SCAN_POINT_RADIUS = 0.01
HEIGHT_LABEL_OFFSET = 0.4  # m above the robot's base
HEIGHT_LABEL_RGBA = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
MAP_CELL_RGBA = np.array([0.6, 0.6, 0.65, 0.35], dtype=np.float32)
MAP_READ_RGBA = np.array([1.0, 0.85, 0.1, 0.75], dtype=np.float32)
WALK_RGBA = np.array([0.9, 0.2, 0.9, 0.95], dtype=np.float32)
WALK_MISS_RGBA = np.array([0.95, 0.15, 0.15, 0.95], dtype=np.float32)
SPOT_RGBA = np.array([0.9, 0.2, 0.9, 0.5], dtype=np.float32)
SPOT_RADIUS = 0.12
WALK_MISS_HORIZON = 3.0  # s of the arc drawn when it met no mapped ground
WALK_SEGMENTS = 60  # most line segments drawn for the walked arc
MAP_LIFT = 0.02  # m, tiles drawn this far above their cell's median height


def frame_from_normal(normal: np.ndarray) -> np.ndarray:
    """Rotation matrix whose z axis is ``normal``."""
    z = np.asarray(normal, dtype=float)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _add_geom(scene: mujoco.MjvScene) -> mujoco.MjvGeom | None:
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    return geom


def draw_landing_plane(scene: mujoco.MjvScene, simulation: JumperSimulation,
                       show_points: bool = True) -> int:
    """Append the landing-plane overlay to ``scene``; returns geoms added."""
    reference = simulation.landing_reference
    if reference is None or reference.visual is None:
        return 0
    visual = reference.visual
    start = scene.ngeom
    disc = _add_geom(scene)
    if disc is not None:
        mujoco.mjv_initGeom(
            disc,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([visual.radius, 0.002, 0.0]),
            visual.anchor + 0.003 * visual.measured_normal,
            frame_from_normal(visual.measured_normal).ravel(),
            DISC_FLIGHT_RGBA if visual.used and simulation.estimated_airborne else DISC_HELD_RGBA,
        )
    arrow = _add_geom(scene)
    if arrow is not None:
        tip = visual.anchor + ARROW_LENGTH * reference.plane.normal
        mujoco.mjv_initGeom(arrow, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                            np.zeros(3), np.eye(3).ravel(), ARROW_RGBA)
        mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.012,
                             visual.anchor, tip)
    if show_points:
        for point in visual.points:
            geom = _add_geom(scene)
            if geom is None:
                break
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([POINT_RADIUS, 0.0, 0.0]), point,
                                np.eye(3).ravel(), POINT_RGBA)
    return scene.ngeom - start


def draw_flight_target(scene: mujoco.MjvScene, simulation: JumperSimulation) -> int:
    """Append the tracking target (and the line of sight while it is tracked)."""
    reference = simulation.flight_reference
    if reference is None or reference.active_target is None or not reference.tracking:
        return 0
    start = scene.ngeom
    marker = _add_geom(scene)
    if marker is not None:
        mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([TARGET_RADIUS, 0.0, 0.0]), reference.active_target,
                            np.eye(3).ravel(), TARGET_RGBA)
    if reference.tracking_target(simulation.phase):
        line = _add_geom(scene)
        if line is not None:
            mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                                np.eye(3).ravel(), SIGHT_RGBA)
            mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 2.0,
                                 simulation.data.site_xpos[simulation._lidar_site],
                                 reference.active_target)
    return scene.ngeom - start


def draw_target_scan(scene: mujoco.MjvScene, simulation: JumperSimulation) -> int:
    """Append an even sample of the point cloud collected so far."""
    scan = simulation.target_scan
    if scan is None:
        return 0
    start = scene.ngeom
    for point in scan.preview:
        geom = _add_geom(scene)
        if geom is None:
            break
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([SCAN_POINT_RADIUS, 0.0, 0.0]), point,
                            np.eye(3).ravel(), SCAN_RGBA)
    return scene.ngeom - start


def draw_height_label(scene: mujoco.MjvScene, simulation: JumperSimulation,
                      spring: bool = False) -> int:
    """Append a label with the height above the last ground contact and, with
    ``spring``, the spring draw-back while it is not full (or still winding)."""
    height = simulation.height_above_last_ground
    parts = [] if height is None else [f"h = {height:.2f} m"]
    if spring and (simulation.draw_back < simulation.full_draw_back or simulation.winding):
        share = simulation.draw_back / simulation.full_draw_back
        parts.append(f"spring {share:.0%}" + (" (winding)" if simulation.winding else ""))
    if not parts:
        return 0
    geom = _add_geom(scene)
    if geom is None:
        return 0
    body = simulation.model.jnt_bodyid[simulation.ids.root_joint]
    position = simulation.data.xpos[body] + (0.0, 0.0, HEIGHT_LABEL_OFFSET)
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), position,
                        np.eye(3).ravel(), HEIGHT_LABEL_RGBA)
    geom.label = ", ".join(parts)
    return 1


def draw_landing_map(scene: mujoco.MjvScene, simulation: JumperSimulation) -> int:
    """Append the latest landing-spot prediction (walked arc, spot, label)
    and the ground map it read, while the robot is airborne."""
    reference = simulation.landing_reference
    if reference is None or reference.walk is None or not simulation.estimated_airborne:
        return 0
    start = scene.ngeom
    walk = reference.walk
    found = walk.time_to_spot is not None
    path = walk.path(walk.time_to_spot if found else WALK_MISS_HORIZON)
    shown = path[np.unique(np.linspace(0, len(path) - 1, WALK_SEGMENTS + 1).astype(int))]
    for a, b in zip(shown[:-1], shown[1:]):
        line = _add_geom(scene)
        if line is None:
            return scene.ngeom - start
        mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), WALK_RGBA if found else WALK_MISS_RGBA)
        mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 3.0, a, b)
    if found:
        spot = _add_geom(scene)
        if spot is not None:
            mujoco.mjv_initGeom(spot, mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([SPOT_RADIUS, 0.0, 0.0]), path[-1],
                                np.eye(3).ravel(), SPOT_RGBA)
        label = _add_geom(scene)
        if label is not None:
            mujoco.mjv_initGeom(label, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3),
                                path[-1] + (0.0, 0.0, 0.3), np.eye(3).ravel(), HEIGHT_LABEL_RGBA)
            label.label = _spot_text(reference, walk.time_to_spot)
    cell = reference.map.cell
    read = {(math.floor(x / cell), math.floor(y / cell)) for x, y in path[:, :2]}
    size = np.array([0.45 * cell, 0.45 * cell, 0.005])
    for x, y, z in reference.map.cell_heights():
        if not math.isfinite(z):
            continue
        tile = _add_geom(scene)
        if tile is None:
            break
        rgba = MAP_READ_RGBA if (math.floor(x / cell), math.floor(y / cell)) in read else MAP_CELL_RGBA
        mujoco.mjv_initGeom(tile, mujoco.mjtGeom.mjGEOM_BOX, size,
                            np.array([x, y, z + MAP_LIFT]), np.eye(3).ravel(), rgba)
    return scene.ngeom - start


def _spot_text(reference, time_to_spot: float) -> str:
    text = f"spot in {time_to_spot:.2f} s"
    estimate = reference.plane.last_estimate
    if estimate is None or not estimate.valid:
        cells = 0 if estimate is None else estimate.points
        return f"{text}, no fit ({cells} cells)"
    near = "  LANDING" if reference.plane.touchdown_close(estimate.height) else ""
    return f"{text}, h = {estimate.height:.2f} m, {estimate.points} cells{near}"
