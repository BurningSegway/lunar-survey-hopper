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
"""

import argparse
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
import trimesh

BUILD_DIR = Path(__file__).resolve().parent
VALENTINE = (
    BUILD_DIR / "Testing" / "Temporary" / "valentine-cave"
    / "Valentine_TUBE_UTM_10cm.copc.laz"
)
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


def check_closed_below(mesh: trimesh.Trimesh, depth: float) -> None:
    """The only opening is the skylight's rim at z = 0: decimating next to a
    pinch in the surface tore holes elsewhere (smoothing 1.0 voxel)."""
    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    open_z = mesh.vertices[edges[counts == 1], 2]
    if (open_z < -depth).any() or (counts > 2).any():
        raise RuntimeError(
            f"Cave surface has {int((open_z < -depth).any(axis=1).sum())} open "
            f"and {int((counts > 2).sum())} non-manifold edges below the rim; "
            "try another --smoothing"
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
        check_closed_below(mesh, voxel)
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
    parser.add_argument("--visual-faces", type=int, default=60000)
    parser.add_argument("--shell-faces", type=int, default=8000)
    parser.add_argument(
        "--smoothing", type=float, default=1.25,
        help="Gaussian smoothing of the air grid, voxels (1.0 left pinches "
        "that decimation tore open)",
    )
    args = parser.parse_args()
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
