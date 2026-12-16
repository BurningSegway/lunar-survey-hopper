"""Convert a lava tube lidar scan to a MuJoCo cave with a single skylight.

Input is a LAS/LAZ point cloud of the inside of a tube; the default is NASA
TubeX's Valentine Cave scan, 10 cm spacing (Whelley et al. 2026, USGS data
release doi:10.5066/P14AC3J5, Lava Beds National Monument):

    curl -L -o build/Testing/Temporary/valentine-cave/Valentine_TUBE_UTM_10cm.copc.laz \\
      https://prod-is-usgs-sb-prod-publish.s3.amazonaws.com/6a2c1f771ba49b14390b0bd3/Valentine_TUBE_UTM_10cm.copc.laz

The scan only has wall points, so the cave's air is found on a voxel grid: a
voxel is inside when there is wall in at least 5 of the 6 axis directions
(4 of 6 leaked over the roof into the open), away from the (slightly dilated)
walls, in the largest connected pocket. That closes the scan's open ends and
data shadows. A vertical shaft is then carved from the ceiling up to a flat
surface ``--cover`` metres above the cave's highest point, and marching cubes
turn the air into the cave surface, open only at the top of the shaft.

Cave frame: x east, y north (UTM zone 10, unrotated), z up; the origin is the
centre of the skylight at the surface, so the whole cave lies below z = 0.

Outputs:
- ``cave.obj``: visual surface, faces towards the air (into the cave);
- ``cave_shell.xml``: MJCF include with the collision shell. MuJoCo collides
  with a mesh's convex hull, so a cave cannot be one collision mesh; the shell
  is a coarser copy of the surface with each triangle extruded into the rock
  as a thin prism (its own convex mesh), the triangle being the prism's face;
- ``cave_ground.xml``: MJCF include with a flat ground at z = 0 over the cave
  with a round hole for the skylight (convex wedges), for the standalone
  ``Cave_Scene.xml``.

``--terrain`` instead puts the cave under the moon terrain (made by
``convert_terrain.py``), cropped to the map, and rewrites ``terrain.xml``, the
terrain ``Jumping_Robot.xml`` includes; see ``place_under_terrain``.
"""

import argparse
import math
from pathlib import Path
import re

import numpy as np
from scipy import ndimage
import trimesh

BUILD_DIR = Path(__file__).resolve().parent
HEIGHTFIELD_MARKER = "whole heightfield:"  # as in convert_terrain.py
VALENTINE = (
    BUILD_DIR / "Testing" / "Temporary" / "valentine-cave"
    / "Valentine_TUBE_UTM_10cm.copc.laz"
)
# Collision faces of the whole cave (the map keeps ~69 % of it). Each is a geom
# that MuJoCo moves every step, so under the map, where the robot hops, the
# shell is coarser.
SHELL_FACES = 8000
TERRAIN_SHELL_FACES = 1000
# The skylight is magnified MAGNIFY x within MAGNIFY_RADIUS m while the shell is
# decimated (see magnify); without it the shaft closed below ~900 map faces.
MAGNIFY = 5.0
MAGNIFY_RADIUS = 3.0
SIX_CONNECTED = ndimage.generate_binary_structure(3, 1)


def load_points(path: Path) -> np.ndarray:
    import laspy

    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z]).astype(float)


def _walls_before(walls: np.ndarray, axis: int, reverse: bool) -> np.ndarray:
    """Whether there is wall somewhere along ``axis`` before each voxel."""
    if reverse:
        walls = np.flip(walls, axis)
    seen = np.logical_or.accumulate(walls, axis=axis)
    return np.flip(seen, axis) if reverse else seen


def cave_air(
    points: np.ndarray, voxel: float, dilation: int = 1, votes: int = 5, pad: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Air voxels of the cave, the wall voxels, and the grid origin (the
    corner of voxel 0, 0, 0)."""
    origin = points.min(axis=0) - pad * voxel
    index = np.floor((points - origin) / voxel).astype(int)
    walls = np.zeros(index.max(axis=0) + pad + 1, bool)
    walls[tuple(index.T)] = True

    # Dilating closes holes in the scanned walls (data shadows) for the inside
    # test and for the connectivity below.
    thick_walls = ndimage.binary_dilation(walls, SIX_CONNECTED, iterations=dilation)
    count = np.zeros(walls.shape, np.uint8)
    for axis in range(3):
        for reverse in (False, True):
            count += _walls_before(thick_walls, axis, reverse)
    air = (count >= votes) & ~thick_walls
    labels, _ = ndimage.label(air)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    air = labels == sizes.argmax()
    # Grow back up to the scanned walls, never through them.
    for _ in range(dilation):
        air = ndimage.binary_dilation(air, SIX_CONNECTED) & ~walls
    return ndimage.binary_fill_holes(air), walls, origin


def roomiest_spot(air: np.ndarray, voxel: float) -> tuple[int, int]:
    """Grid x, y of the centre of the largest sphere that fits in the cave."""
    clearance = ndimage.distance_transform_edt(air)
    i, j, _ = np.unravel_index(np.argmax(clearance), air.shape)
    return int(i), int(j)


def carve_skylight(
    air: np.ndarray, centre: tuple[int, int], radius: float, voxel: float,
    surface_layer: int,
) -> np.ndarray:
    """Air grid extended up to ``surface_layer`` (plus two layers, cut off
    later), with a vertical shaft from the ceiling above ``centre``."""
    extra = surface_layer + 3 - air.shape[2]
    air = np.pad(air, ((0, 0), (0, 0), (0, max(extra, 0))))
    column = np.flatnonzero(air[centre[0], centre[1]])
    if not len(column):
        raise ValueError("The skylight centre is not above the cave")
    ceiling = column.max()
    i, j = np.ogrid[: air.shape[0], : air.shape[1]]
    disc = (i - centre[0]) ** 2 + (j - centre[1]) ** 2 <= (radius / voxel) ** 2
    air[:, :, ceiling - 1 :] |= disc[:, :, None]
    return air


def air_surface(air: np.ndarray, voxel: float, smoothing: float) -> trimesh.Trimesh:
    """Marching-cubes surface of the air grid, in metres from the corner of
    voxel 0, 0, 0 (winding not yet oriented; see ``face_the_air``)."""
    from skimage import measure

    field = ndimage.gaussian_filter(np.pad(air, 1).astype(np.float32), smoothing)
    vertices, faces, _, _ = measure.marching_cubes(field, 0.5, spacing=(voxel,) * 3)
    # Sample k of the padded grid is the centre of voxel k - 1.
    return trimesh.Trimesh(vertices - 0.5 * voxel, faces, process=True)


def face_the_air(mesh: trimesh.Trimesh, air: np.ndarray, voxel: float, offset: np.ndarray) -> float:
    """Wind ``mesh`` consistently with its faces towards the air (``offset``:
    the grid corner minus the mesh frame's origin); returns the share of
    faces whose front, 10 cm out, is in the air."""
    mesh.fix_normals()

    def share() -> float:
        probe = (mesh.triangles_center + 0.1 * mesh.face_normals - offset) / voxel
        probe = np.clip(np.floor(probe).astype(int), 0, np.array(air.shape) - 1)
        return float(air[tuple(probe.T)].mean())

    # The probe misses where the smoothed surface lies across a voxel (~13 %
    # of faces at 0.25 m); ray casts from the faces confirm > 99.9 % facing
    # the opposite wall.
    if share() < 0.5:
        mesh.invert()
    return share()


def largest_part(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Drops loose bubbles (a few dozen faces) left by the smoothing."""
    return max(mesh.split(only_watertight=False), key=lambda part: len(part.faces))


def check_closed_below(mesh: trimesh.Trimesh, below_z: float) -> None:
    """The only opening is the skylight's rim (above ``below_z``): decimating
    next to a pinch in the surface tore holes elsewhere (smoothing 1.0 voxel)."""
    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    open_z = mesh.vertices[edges[counts == 1], 2]
    if (open_z < below_z).any() or (counts > 2).any():
        raise RuntimeError(
            f"Cave surface has {int((open_z < below_z).any(axis=1).sum())} open "
            f"and {int((counts > 2).sum())} non-manifold edges below the rim; "
            "try another --smoothing"
        )


def check_skylight_open(
    mesh: trimesh.Trimesh, centre: np.ndarray, radius: float, roof_z: float
) -> None:
    """No face above ``roof_z`` (the cave's highest roof) may cover the disc of
    ``radius`` round ``centre`` (x, y): decimating too far closes the shaft."""
    triangles = mesh.triangles[mesh.triangles[:, :, 2].max(axis=1) > roof_z][:, :, :2]
    steps = np.linspace(-radius, radius, 21)
    x, y = np.meshgrid(steps, steps)
    inside = np.hypot(x, y) <= radius
    points = np.column_stack([x[inside], y[inside]]) + centre
    edges = np.roll(triangles, -1, axis=1) - triangles
    to_point = points[:, None, None] - triangles  # (points, triangles, 3, 2)
    side = edges[..., 0] * to_point[..., 1] - edges[..., 1] * to_point[..., 0]
    area = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    covered = ((side > 0).all(axis=2) | (side < 0).all(axis=2)) & (np.abs(area) > 1e-9)
    if covered.any():
        raise RuntimeError(
            f"The skylight is blocked over {covered.any(axis=1).mean():.0%} of its "
            f"middle ({len(mesh.faces)} faces): use more --shell-faces"
        )


def cut_at_surface(mesh: trimesh.Trimesh, surface_z: float) -> trimesh.Trimesh:
    """Remove the shaft's lid: keep the surface below ``surface_z``."""
    # Leaves the cut open (slice_plane would cap it, and needs shapely).
    vertices, faces = trimesh.intersections.slice_faces_plane(
        mesh.vertices, mesh.faces, plane_normal=[0, 0, -1], plane_origin=[0, 0, surface_z]
    )[:2]
    return trimesh.Trimesh(vertices, faces, process=True)


def simplify(mesh: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    import open3d as o3d

    o3d_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces)
    )
    o3d_mesh = o3d_mesh.simplify_quadric_decimation(faces)
    o3d_mesh.remove_degenerate_triangles()
    o3d_mesh.remove_unreferenced_vertices()
    return trimesh.Trimesh(
        np.asarray(o3d_mesh.vertices), np.asarray(o3d_mesh.triangles), process=True
    )


def magnify(points: np.ndarray, centre: np.ndarray, radius: float, factor: float) -> np.ndarray:
    """Scale space by ``factor`` within ``radius`` of ``centre`` and shift the
    rest outwards. Decimating in this space spends faces on the small shaft."""
    offset = points - centre
    distance = np.linalg.norm(offset, axis=1)
    moved = np.where(distance < radius, factor * distance, distance + (factor - 1.0) * radius)
    return centre + offset * (moved / np.maximum(distance, 1e-12))[:, None]


def demagnify(points: np.ndarray, centre: np.ndarray, radius: float, factor: float) -> np.ndarray:
    """The inverse of :func:`magnify`."""
    offset = points - centre
    distance = np.linalg.norm(offset, axis=1)
    moved = np.where(
        distance < factor * radius, distance / factor, distance - (factor - 1.0) * radius)
    return centre + offset * (moved / np.maximum(distance, 1e-12))[:, None]


def simplify_round(mesh: trimesh.Trimesh, faces: int, centre: np.ndarray) -> trimesh.Trimesh:
    """:func:`simplify` that keeps the detail round ``centre`` (the skylight)."""
    zoom = (centre, MAGNIFY_RADIUS, MAGNIFY)
    coarse = simplify(
        trimesh.Trimesh(magnify(mesh.vertices, *zoom), mesh.faces, process=False), faces)
    return trimesh.Trimesh(demagnify(coarse.vertices, *zoom), coarse.faces, process=True)


def shell_prisms(mesh: trimesh.Trimesh, thickness: float) -> np.ndarray:
    """(faces, 6, 3) prisms: each triangle and its copy ``thickness`` into
    the rock along the vertex normals, so neighbouring prisms share sides."""
    triangles = mesh.vertices[mesh.faces]
    inner = (mesh.vertices - thickness * mesh.vertex_normals)[mesh.faces]
    return np.concatenate([triangles, inner], axis=1)


def ground_wedges(
    lower: np.ndarray, upper: np.ndarray, radius: float, thickness: float, count: int
) -> list[np.ndarray]:
    """Convex prisms tiling the rectangle ``lower``..``upper`` (x, y) at z = 0
    except a disc of ``radius`` round the origin (as a ``count``-gon).

    Each is the rectangle within one angular sector, beyond the sector's chord
    of the hole: an intersection of convex sets, so convex.
    """
    corners = np.array(
        [[lower[0], lower[1]], [upper[0], lower[1]], [upper[0], upper[1]], [lower[0], upper[1]]]
    )
    corner_angles = np.arctan2(corners[:, 1], corners[:, 0]) % (2 * math.pi)

    def to_boundary(angle: float) -> np.ndarray:
        direction = np.array([math.cos(angle), math.sin(angle)])
        with np.errstate(divide="ignore"):
            limits = np.where(direction > 0, upper, lower) / direction
        return direction * np.nanmin(np.abs(limits))

    wedges = []
    angles = np.linspace(0.0, 2 * math.pi, count + 1)
    for start, end in zip(angles[:-1], angles[1:]):
        inside = corners[(corner_angles > start) & (corner_angles < end)]
        inside = inside[np.argsort(np.arctan2(inside[:, 1], inside[:, 0]) % (2 * math.pi))]
        outline = np.vstack([
            radius * np.array([[math.cos(start), math.sin(start)]]),
            to_boundary(start)[None],
            inside,
            to_boundary(end)[None],
            radius * np.array([[math.cos(end), math.sin(end)]]),
        ])
        top = np.column_stack([outline, np.zeros(len(outline))])
        wedges.append(np.vstack([top, top - [0.0, 0.0, thickness]]))
    return wedges


def _vertex_attribute(points: np.ndarray) -> str:
    return " ".join(f"{value:.4f}" for value in points.ravel())


def write_shell_xml(path: Path, prisms: np.ndarray) -> None:
    meshes = "\n".join(
        f'    <mesh name="cave_shell_{k}" vertex="{_vertex_attribute(prism)}"/>'
        for k, prism in enumerate(prisms)
    )
    geoms = "\n".join(
        f'    <geom name="cave_shell_{k}" class="cave_shell" mesh="cave_shell_{k}"/>'
        for k in range(len(prisms))
    )
    path.write_text(
        "<!-- Generated by build/convert_cave.py: the cave's collision shell. -->\n"
        "<mujoco>\n"
        "  <default>\n"
        '    <default class="cave_shell">\n'
        "      <!-- Same contact as the moon terrain (Jumping_Robot.xml). Hidden\n"
        "           in the viewer (group 3, toggle with 3); cave.obj shows it. -->\n"
        '      <geom type="mesh" group="3" rgba="0.6 0.3 0.3 1" friction="0.7 0.01 0.001"\n'
        '            priority="1" solref="0.005 1.5" solimp="0.9 0.95 0.01 0.5 2"/>\n'
        "    </default>\n"
        "  </default>\n"
        f"  <asset>\n{meshes}\n  </asset>\n"
        f"  <worldbody>\n{geoms}\n  </worldbody>\n"
        "</mujoco>\n"
    )


def write_ground_xml(path: Path, wedges: list[np.ndarray]) -> None:
    meshes = "\n".join(
        f'    <mesh name="cave_ground_{k}" vertex="{_vertex_attribute(wedge)}"/>'
        for k, wedge in enumerate(wedges)
    )
    geoms = "\n".join(
        f'    <geom name="cave_ground_{k}" class="cave_ground" mesh="cave_ground_{k}"/>'
        for k in range(len(wedges))
    )
    path.write_text(
        "<!-- Generated by build/convert_cave.py: flat ground over the cave with\n"
        "     the skylight hole, for the standalone Cave_Scene.xml. -->\n"
        "<mujoco>\n"
        "  <default>\n"
        '    <default class="cave_ground">\n'
        "      <!-- group 1: hide with 1 in the viewer to look into the cave -->\n"
        '      <geom type="mesh" group="1" rgba="0.45 0.5 0.4 1" friction="0.7 0.01 0.001"\n'
        '            priority="1" solref="0.005 1.5" solimp="0.9 0.95 0.01 0.5 2"/>\n'
        "    </default>\n"
        "  </default>\n"
        f"  <asset>\n{meshes}\n  </asset>\n"
        f"  <worldbody>\n{geoms}\n  </worldbody>\n"
        "</mujoco>\n"
    )


def convert(
    input_path: Path,
    output_dir: Path,
    voxel: float = 0.25,
    skylight: tuple[float, float] | None = None,
    radius: float = 2.0,
    cover: float = 3.0,
    visual_faces: int = 60000,
    shell_faces: int = 8000,
    shell_thickness: float = 0.3,
    ground_margin: float = 10.0,
    smoothing: float = 1.25,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Point cloud not found: {input_path} (download command in this "
            "script's docstring)"
        )
    points = load_points(input_path)
    print(f"Read {len(points)} points from {input_path.name}")
    air, _, origin = cave_air(points, voxel)
    print(f"Cave air: {air.sum() * voxel**3:.0f} m^3")

    if skylight is None:
        centre = roomiest_spot(air, voxel)
    else:
        centre = tuple(int(v) for v in np.floor((np.array(skylight) - origin[:2]) / voxel))
    top_layer = int(np.flatnonzero(air.any(axis=(0, 1))).max())
    surface_layer = top_layer + 1 + math.ceil(cover / voxel)
    # The shaft is a voxel wider than the ground's hole: a small lip.
    air = carve_skylight(air, centre, radius + voxel, voxel, surface_layer)

    # Cave frame: origin at the skylight's centre on the surface.
    frame = origin + voxel * np.array([centre[0] + 0.5, centre[1] + 0.5, surface_layer])
    surface = air_surface(air, voxel, smoothing)
    surface.apply_translation(origin - frame)
    surface = largest_part(cut_at_surface(surface, 0.0))
    print(
        f"Skylight at UTM {frame[0]:.2f} E, {frame[1]:.2f} N, surface at "
        f"{frame[2]:.2f} m; cave {-surface.bounds[0][2]:.1f} m deep, roof "
        f"{-(origin[2] + voxel * (top_layer + 1) - frame[2]):.1f} m down at its highest"
    )

    visual = largest_part(simplify(surface, visual_faces))
    shell = largest_part(simplify(surface, shell_faces))
    for mesh in (visual, shell):
        check_closed_below(mesh, -voxel)
        into_air = face_the_air(mesh, air, voxel, origin - frame)
        if into_air < 0.7:
            raise RuntimeError(f"Only {into_air:.0%} of the faces point into the air")

    output_dir.mkdir(parents=True, exist_ok=True)
    visual.export(output_dir / "cave.obj")
    write_shell_xml(output_dir / "cave_shell.xml", shell_prisms(shell, shell_thickness))
    lower = surface.bounds[0][:2] - ground_margin
    upper = surface.bounds[1][:2] + ground_margin
    write_ground_xml(
        output_dir / "cave_ground.xml", ground_wedges(lower, upper, radius, 0.5, 48)
    )
    print(
        f"Exported cave.obj ({len(visual.faces)} faces), cave_shell.xml "
        f"({len(shell.faces)} prisms, {into_air:.0%} facing the air), "
        f"cave_ground.xml to {output_dir}"
    )


class Terrain:
    """The moon terrain from ``build/convert_terrain.py``: heightfield
    samples (world z, rows in +y) on the grid ``x0 + dx * col``,
    ``y0 + dy * row``. Its extent comes from the whole heightfield's MJCF
    size and pos in ``terrain.xml``'s header (kept there by this script)."""

    def __init__(self, build_dir: Path) -> None:
        data = (build_dir / "terrain_height.bin").read_bytes()
        rows, cols = np.frombuffer(data[:8], "<i4")
        self.heights = np.frombuffer(data[8:], "<f4").reshape(rows, cols).astype(float)
        header = re.search(
            HEIGHTFIELD_MARKER + r' size="([^"]+)" pos="([^"]+)"',
            (build_dir / "terrain.xml").read_text(),
        )
        if header is None:
            raise RuntimeError("Run build/convert_terrain.py first (terrain.xml has no "
                               f"'{HEIGHTFIELD_MARKER}' line)")
        self.marker = header.group(0)
        size = np.array(header.group(1).split(), float)
        pos = np.array(header.group(2).split(), float)
        lower, upper = pos[:2] - size[:2], pos[:2] + size[:2]
        self.x0, self.y0 = lower
        self.dx, self.dy = (upper - lower) / (cols - 1, rows - 1)
        self.upper = upper

    def cell_range(self, low: float, high: float, axis: int) -> tuple[int, int]:
        """First and one-past-last cell along x (0) or y (1) covering low..high."""
        start, step = ((self.x0, self.dx), (self.y0, self.dy))[axis]
        return math.floor((low - start) / step), math.ceil((high - start) / step)

    def near(self, centre: np.ndarray, radius: float) -> np.ndarray:
        """Heights of the samples within ``radius`` of ``centre`` (x, y)."""
        y, x = np.mgrid[: self.heights.shape[0], : self.heights.shape[1]]
        x = self.x0 + self.dx * x
        y = self.y0 + self.dy * y
        return self.heights[np.hypot(x - centre[0], y - centre[1]) <= radius]


def heightfield_pieces(
    terrain: Terrain, window: tuple[int, int, int, int]
) -> dict[str, tuple[np.ndarray, float, float]]:
    """The terrain heightfield minus the cells in ``window`` (row0, row1,
    col0, col1; one past the last), as four heightfields with their corner
    (x0, y0), by name suffix (the south piece keeps the plain names; its
    file is terrain_height_south.bin, not to overwrite convert_terrain.py's).
    Neighbours share their edge samples."""
    r0, r1, c0, c1 = window
    h = terrain.heights
    corner = lambda r, c: (terrain.x0 + terrain.dx * c, terrain.y0 + terrain.dy * r)
    return {
        "": (h[: r0 + 1], *corner(0, 0)),  # south: keeps the name terrain_collision
        "_north": (h[r1:], *corner(r1, 0)),
        "_west": (h[r0 : r1 + 1, : c0 + 1], *corner(r0, 0)),
        "_east": (h[r0 : r1 + 1, c1:], *corner(r0, c1)),
    }


def window_prisms(
    terrain: Terrain, window: tuple[int, int, int, int], hole: np.ndarray,
    radius: float, thickness: float,
) -> np.ndarray:
    """(n, 6, 3) prisms paving the window's cells except those whose centre is
    within ``radius`` of ``hole``: per cell its two heightfield triangles
    (split along the (0, 0)-(1, 1) diagonal, like MuJoCo's and the ray
    caster's), extruded straight down. Top triangle first."""
    r0, r1, c0, c1 = window
    prisms = []
    for r in range(r0, r1):
        for c in range(c0, c1):
            x, y = terrain.x0 + terrain.dx * c, terrain.y0 + terrain.dy * r
            if math.hypot(x + 0.5 * terrain.dx - hole[0], y + 0.5 * terrain.dy - hole[1]) < radius:
                continue
            corner = lambda i, j: (x + terrain.dx * j, y + terrain.dy * i, terrain.heights[r + i, c + j])
            v00, v10, v11, v01 = corner(0, 0), corner(0, 1), corner(1, 1), corner(1, 0)
            for top in ((v00, v10, v11), (v00, v11, v01)):
                top = np.array(top)
                prisms.append(np.vstack([top, top - (0.0, 0.0, thickness)]))
    return np.array(prisms)


def _heightfield_file(suffix: str) -> str:
    return f"terrain_height{suffix or '_south'}.bin"


def write_heightfield_bin(path: Path, heights: np.ndarray) -> None:
    """MuJoCo's binary heightfield (as convert_terrain.py writes it)."""
    rows, cols = heights.shape
    path.write_bytes(np.array([rows, cols], "<i4").tobytes() + heights.astype("<f4").tobytes())


def write_terrain_xml(
    path: Path, pieces: dict, terrain: Terrain, window: np.ndarray, shell: np.ndarray,
    note: str,
) -> None:
    """The MJCF include Jumping_Robot.xml takes the terrain from:
    heightfield pieces, window prisms and cave shell, all of class ``terrain``
    (defined in Jumping_Robot.xml) and drawn as simulated: no separate visual
    mesh. The ground is group 2 and the shell group 1, so in the viewer key 2
    hides the ground and key 1 the cave."""
    bottom = float(terrain.heights.min()) - 0.1  # the whole heightfield's base
    assets, geoms = [], []
    for suffix, (heights, x0, y0) in pieces.items():
        rows, cols = heights.shape
        low, high = float(heights.min()), float(heights.max())
        half = 0.5 * np.array([terrain.dx * (cols - 1), terrain.dy * (rows - 1)])
        assets.append(
            f'    <hfield name="terrain_heightfield{suffix}" file="{_heightfield_file(suffix)}" '
            f'size="{half[0]:.6f} {half[1]:.6f} {max(high - low, 1e-3):.6f} {low - bottom:.6f}"/>'
        )
        geoms.append(
            f'    <geom name="terrain_collision{suffix}" class="terrain" type="hfield" '
            f'hfield="terrain_heightfield{suffix}" '
            f'pos="{x0 + half[0]:.6f} {y0 + half[1]:.6f} {low:.6f}"/>'
        )
    for name, prisms, extra in (
        ("terrain_collision_window", window, ""),
        ("cave_shell", shell, ' group="1" rgba="0.42 0.36 0.32 1"'),
    ):
        for k, prism in enumerate(prisms):
            assets.append(f'    <mesh name="{name}_{k}" vertex="{_vertex_attribute(prism)}"/>')
            geoms.append(f'    <geom name="{name}_{k}" class="terrain" type="mesh" mesh="{name}_{k}"{extra}/>')
    newline = "\n"
    path.write_text(
        f"<!-- Generated by build/convert_cave.py (terrain mode). {note}\n"
        f"     {terrain.marker} -->\n"
        "<mujoco>\n"
        f"  <asset>\n{newline.join(assets)}\n  </asset>\n"
        f"  <worldbody>\n{newline.join(geoms)}\n  </worldbody>\n"
        "</mujoco>\n"
    )


def place_under_terrain(
    input_path: Path,
    build_dir: Path,
    place: tuple[float, float] = (0.0, 15.0),
    yaw: float = -15.0,
    radius: float = 2.0,
    roof_z: float = -1.0,
    margin: float = 3.0,
    voxel: float = 0.25,
    shell_faces: int = TERRAIN_SHELL_FACES,
    shell_thickness: float = 0.3,
    ground_thickness: float = 1.0,
    smoothing: float = 1.25,
) -> None:
    """Put the cave under the moon terrain with its skylight at ``place``
    (x, y), turned by ``yaw`` degrees, cropped to the map (``margin`` inside
    its edges), its highest roof at ``roof_z`` (below the heightfield's base,
    which would otherwise fill it). Writes ``terrain.xml`` and its files.

    The heightfield cannot have a hole, so it is split into four pieces round
    a square window of cells over the skylight; the window is paved with
    convex prisms (the heightfield's triangles, ``ground_thickness`` deep)
    except for the hole. The shaft reaches up into those prisms.
    """
    terrain = Terrain(build_dir)
    place = np.asarray(place, float)
    points = load_points(input_path)
    air, _, origin = cave_air(points, voxel)
    centre = roomiest_spot(air, voxel)
    skylight = origin[:2] + voxel * (np.array(centre) + 0.5)  # UTM

    # Crop: keep the voxel columns that land on the map, then the part of
    # the cave connected to the skylight.
    turn = np.radians(yaw)
    rotation = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])

    def to_world_xy(utm_xy: np.ndarray) -> np.ndarray:
        return place + (utm_xy - skylight) @ rotation.T

    i, j = np.meshgrid(np.arange(air.shape[0]), np.arange(air.shape[1]), indexing="ij")
    world = to_world_xy(origin[:2] + voxel * (np.stack([i, j], axis=-1) + 0.5))
    on_map = (
        (world[..., 0] > terrain.x0 + margin) & (world[..., 0] < terrain.upper[0] - margin)
        & (world[..., 1] > terrain.y0 + margin) & (world[..., 1] < terrain.upper[1] - margin)
    )
    labels, _ = ndimage.label(air & on_map[:, :, None])
    column = labels[centre[0], centre[1]]
    kept = labels == column[column > 0][-1]  # the pocket under the shaft
    # The face counts are for the whole cave: the same resolution, cropped.
    share = kept.sum() / air.sum()
    shell_faces = round(share * shell_faces)
    air = kept
    print(f"Cropped cave air: {air.sum() * voxel**3:.0f} m^3 ({share:.0%} of the cave)")

    # Heights: the cave's highest roof at roof_z; the shaft up into the
    # window's prisms, ending below the lowest ground round its rim.
    top_layer = int(np.flatnonzero(air.any(axis=(0, 1))).max())
    lift = roof_z - (origin[2] + voxel * (top_layer + 1))
    rim = terrain.near(place, radius + 1.5)
    shaft_top = float(rim.min()) - 0.05
    if float(rim.max()) - ground_thickness > shaft_top - 0.1:
        raise RuntimeError(
            f"Ground round the skylight varies by {np.ptp(rim):.2f} m: the shaft "
            f"would not reach the {ground_thickness} m ground prisms; pick a flatter --place"
        )
    shaft_layer = math.ceil((shaft_top - lift - origin[2]) / voxel)
    air = carve_skylight(air, centre, radius + voxel, voxel, shaft_layer)

    # Surface in grid metres (corner of voxel 0, 0, 0), then to the world.
    surface = air_surface(air, voxel, smoothing)
    cut = shaft_top - lift - origin[2]
    surface = largest_part(cut_at_surface(surface, cut))
    shaft = np.array([*(voxel * (np.array(centre) + 0.5)), voxel * (top_layer + 1)])
    shell = largest_part(simplify_round(surface, shell_faces, shaft))
    check_closed_below(shell, cut - voxel)
    check_skylight_open(shell, shaft[:2], 0.75 * radius, shaft[2])
    into_air = face_the_air(shell, air, voxel, np.zeros(3))
    if into_air < 0.7:
        raise RuntimeError(f"Only {into_air:.0%} of the faces point into the air")
    utm = shell.vertices + origin
    shell.vertices = np.column_stack([to_world_xy(utm[:, :2]), utm[:, 2] + lift])

    # Window round the skylight: the shaft plus a cell each side, for the
    # decimated shaft's corners (each cell is two geoms).
    reach = radius + voxel + max(terrain.dx, terrain.dy)
    c0, c1 = terrain.cell_range(place[0] - reach, place[0] + reach, 0)
    r0, r1 = terrain.cell_range(place[1] - reach, place[1] + reach, 1)
    window = (r0, r1, c0, c1)
    pieces = heightfield_pieces(terrain, window)
    for suffix, (heights, _, _) in pieces.items():
        write_heightfield_bin(build_dir / _heightfield_file(suffix), heights)
    ground = window_prisms(terrain, window, place, radius, ground_thickness)

    note = (
        f"Skylight at x {place[0]:g}, y {place[1]:g} (radius {radius:g} m), cave "
        f"turned {yaw:g} deg; rerun build/convert_terrain.py for the plain terrain."
    )
    write_terrain_xml(build_dir / "terrain.xml", pieces, terrain, ground,
                      shell_prisms(shell, shell_thickness), note)
    print(
        f"Skylight at ({place[0]:g}, {place[1]:g}) on ground {float(terrain.near(place, 0.2).mean()):.2f} m, "
        f"cave floor down to {shell.bounds[0][2]:.1f} m, roof at {roof_z:g} m; "
        f"{len(ground)} window prisms, {len(shell.faces)} shell prisms "
        f"({into_air:.0%} facing the air); wrote terrain.xml to {build_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a lava tube point cloud (LAS/LAZ) to a MuJoCo cave."
    )
    parser.add_argument("--input", type=Path, default=VALENTINE)
    parser.add_argument("--output-dir", type=Path, default=BUILD_DIR)
    parser.add_argument("--voxel", type=float, default=0.25, help="grid size, m")
    parser.add_argument(
        "--skylight", type=float, nargs=2, metavar=("EAST", "NORTH"),
        help="skylight centre, UTM metres (default: over the roomiest spot)",
    )
    parser.add_argument("--radius", type=float, default=2.0, help="skylight radius, m")
    parser.add_argument(
        "--cover", type=float, default=3.0,
        help="rock between the cave's highest point and the surface, m",
    )
    parser.add_argument(
        "--visual-faces", type=int, default=60000,
        help="faces of the standalone cave.obj (with --terrain the collision "
        "shell itself is drawn)",
    )
    parser.add_argument(
        "--shell-faces", type=int,
        help="collision faces of the whole cave, each a geom MuJoCo moves every "
        f"step (default: {SHELL_FACES}; {TERRAIN_SHELL_FACES} with --terrain)",
    )
    parser.add_argument(
        "--smoothing", type=float, default=1.25,
        help="Gaussian smoothing of the air grid, voxels (1.0 left pinches "
        "that decimation tore open)",
    )
    parser.add_argument(
        "--terrain", action="store_true",
        help="put the cave under the moon terrain (build/terrain_height.bin "
        "and terrain.xml from convert_terrain.py) and rewrite build/terrain.xml",
    )
    parser.add_argument(
        "--place", type=float, nargs=2, default=(0.0, 15.0), metavar=("X", "Y"),
        help="--terrain: skylight position on the map, m (default 0 15: flat "
        "ground, 15 m from the spawn, keeps the most cave on the map)",
    )
    parser.add_argument(
        "--yaw", type=float, default=-15.0, help="--terrain: turn of the cave, deg"
    )
    parser.add_argument(
        "--roof-z", type=float, default=-1.0,
        help="--terrain: height of the cave's highest roof (the heightfield's "
        "base is at about -0.39 m), m",
    )
    args = parser.parse_args()
    if args.shell_faces is None:
        args.shell_faces = TERRAIN_SHELL_FACES if args.terrain else SHELL_FACES
    if args.terrain:
        place_under_terrain(
            args.input.expanduser().resolve(),
            args.output_dir.expanduser().resolve(),
            args.place,
            args.yaw,
            args.radius,
            args.roof_z,
            voxel=args.voxel,
            shell_faces=args.shell_faces,
            smoothing=args.smoothing,
        )
        return
    convert(
        args.input.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        args.voxel,
        args.skylight,
        args.radius,
        args.cover,
        args.visual_faces,
        args.shell_faces,
        smoothing=args.smoothing,
    )


if __name__ == "__main__":
    main()
