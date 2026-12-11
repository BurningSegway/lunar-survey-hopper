"""Ray casting against the terrain heightfield and objects on it (the lidar).

:class:`HeightfieldRayCaster` is an exact ray/heightfield intersection,
vectorised in numpy. MuJoCo's own ``mj_multiRay`` gives the same distances
(checked in the tests) but costs ~30 us per ray on the 257x257 terrain
heightfield. Objects standing on the terrain (the scan target) are added to it
as :class:`MeshRayCaster` s in ``HeightfieldRayCaster.objects``; a ray returns
the nearest of all. With the lava tube (``build/convert_cave.py --terrain``)
the heightfield comes in pieces round the skylight, stitched back into one
grid whose uncovered cells are a deep pit, and the convex prisms of the
skylight's window and the cave's shell are ``static_objects``.
:class:`jumper_sim.gpu_ray_caster.WarpRayCaster` casts the same triangles on
the GPU. Any object with a matching ``cast`` method (see
:class:`RayCaster`) can be used instead, e.g. for non-heightfield terrain.
"""

from __future__ import annotations

from typing import Protocol

import mujoco
import numpy as np

TERRAIN_GEOM = "terrain_collision"  # also the prefix of its pieces and window prisms
CAVE_GEOM = "cave_shell"  # prefix of the lava tube's collision prisms
TERRAIN_GEOM_GROUP = 2
HOLE_DEPTH = 1000.0  # m below the lowest ground: cells with no heightfield
LIDAR_SITE = "lidar"


class RayCaster(Protocol):
    def cast(self, origin: np.ndarray, directions: np.ndarray, max_range: float) -> np.ndarray:
        """Distance along each unit direction to the terrain; NaN for no hit."""
        ...


class HeightfieldRayCaster:
    """Vectorised ray marching against an axis-aligned MuJoCo heightfield geom.

    The surface is the heightfield's grid with linear interpolation inside
    each triangle, using the same cell split as MuJoCo's collision mesh.
    Agreement with ``mj_multiRay`` is checked in the tests.
    """

    BLOCK = 8  # cells per side of the max-height blocks the march skips

    def __init__(self, model: mujoco.MjModel, geom_name: str = TERRAIN_GEOM,
                 ) -> None:
        geom_id = _required(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_HFIELD:
            raise ValueError(f"{geom_name!r} is not a heightfield geom")
        # The heightfield and its pieces round a skylight (``<name>_north``
        # etc.), stitched into one grid; they share their edge samples.
        names = _geom_names(model)
        pieces = [
            _heightfield_samples(model, g) for g, name in enumerate(names)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD
            and (name == geom_name or name.startswith(geom_name + "_"))
        ]
        self._dx, self._dy = pieces[0][3], pieces[0][4]
        if any(not np.isclose(p[3], self._dx) or not np.isclose(p[4], self._dy) for p in pieces):
            raise ValueError("Heightfield pieces need the same grid spacing")
        self._x0 = min(p[1] for p in pieces)
        self._y0 = min(p[2] for p in pieces)
        self._cols = 1 + round((max(p[1] + self._dx * (p[0].shape[1] - 1) for p in pieces) - self._x0) / self._dx)
        self._rows = 1 + round((max(p[2] + self._dy * (p[0].shape[0] - 1) for p in pieces) - self._y0) / self._dy)
        heights = np.full((self._rows, self._cols), np.nan)
        for samples, x0, y0, _, _, _ in pieces:
            i, j = round((y0 - self._y0) / self._dy), round((x0 - self._x0) / self._dx)
            heights[i : i + samples.shape[0], j : j + samples.shape[1]] = samples
        # Rays fall into uncovered cells (the skylight's window, paved with
        # prisms in ``static_objects``) as into a deep pit, but its walls
        # end at the heightfield's base: nothing is solid below it (the cave).
        self._bottom = min(p[5] for p in pieces)
        self.hole = np.isnan(heights)
        # height(): the ground, also on the window's prisms (the heightfield's
        # own triangles); NaN over the skylight's hole.
        self._ground = heights.copy()
        vertices, faces = _prism_faces(model, names, TERRAIN_GEOM, _PRISM_TOP)
        top = vertices[faces.ravel()]
        if len(top):
            j = np.rint((top[:, 0] - self._x0) / self._dx).astype(int)
            i = np.rint((top[:, 1] - self._y0) / self._dy).astype(int)
            self._ground[i, j] = top[:, 2]
        heights[self.hole] = np.nanmin(heights) - HOLE_DEPTH
        self._heights = heights
        self._max_height = float(self._heights.max())
        # Highest vertex of each BLOCK x BLOCK cells (its edge vertices too):
        # a ray that passes a whole block above it cannot hit the terrain
        # there, so the march skips the block in one step. (Window cells are
        # deep down, so a block over the skylight is skipped only above the
        # ground round it.)
        block_rows = -(-(self._rows - 1) // self.BLOCK)
        block_cols = -(-(self._cols - 1) // self.BLOCK)
        self._block_max = np.array([
            [
                self._heights[
                    bi * self.BLOCK : (bi + 1) * self.BLOCK + 1,
                    bj * self.BLOCK : (bj + 1) * self.BLOCK + 1,
                ].max()
                for bj in range(block_cols)
            ]
            for bi in range(block_rows)
        ])
        # The skylight window's prisms and the cave's shell (see
        # _prism_faces), in tiles so a ray tests only the near ones.
        self._window_objects = MeshRayCaster.tiles(
            *_prism_faces(model, names, TERRAIN_GEOM, _PRISM_ALL), STATIC_TILE)
        self._cave_objects = MeshRayCaster.tiles(
            *_prism_faces(model, names, CAVE_GEOM, _PRISM_TOP), STATIC_TILE)
        self.static_objects = [*self._window_objects, *self._cave_objects]
        # From above the heightfield's base, rays reach the cave only through
        # the window (x0, x1, y0, y1).
        rows, cols = np.nonzero(self.hole)
        self._window = None if not len(rows) else (
            self._x0 + self._dx * (cols.min() - 1), self._x0 + self._dx * (cols.max() + 1),
            self._y0 + self._dy * (rows.min() - 1), self._y0 + self._dy * (rows.max() + 1),
        )
        # Meshes on the terrain the lidar and camera also see (e.g. the target).
        self.objects: list[MeshRayCaster] = []

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Terrain height at (x, y); NaN outside the heightfield and over a
        skylight's hole."""
        return self._interpolate(self._ground, x, y)

    def _surface(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The heightfield the rays march over: holes are a deep pit."""
        return self._interpolate(self._heights, x, y)

    def _interpolate(self, heights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        fx = (np.asarray(x) - self._x0) / self._dx
        fy = (np.asarray(y) - self._y0) / self._dy
        inside = (fx >= 0) & (fx <= self._cols - 1) & (fy >= 0) & (fy <= self._rows - 1)
        i = np.clip(np.floor(fy).astype(int), 0, self._rows - 2)
        j = np.clip(np.floor(fx).astype(int), 0, self._cols - 2)
        u = np.clip(fx - j, 0.0, 1.0)
        v = np.clip(fy - i, 0.0, 1.0)
        h00 = heights[i, j]
        h10 = heights[i, j + 1]
        h01 = heights[i + 1, j]
        h11 = heights[i + 1, j + 1]
        # Each cell is split along its (0,0)-(1,1) diagonal into two triangles.
        lower = u >= v
        h = np.where(
            lower,
            h00 + u * (h10 - h00) + v * (h11 - h10),
            h00 + v * (h01 - h00) + u * (h11 - h01),
        )
        return np.where(inside, h, np.nan)

    def cast(self, origin: np.ndarray, directions: np.ndarray, max_range: float) -> np.ndarray:
        """Distance to the terrain or the nearest object on it; NaN for no hit."""
        origin = np.asarray(origin, dtype=float)
        result = self.cast_terrain(origin, directions, max_range)
        for obj in (*self._window_objects, *self.objects):
            # Only nearer hits matter: objects behind the ground are skipped.
            hit = obj.cast(origin, directions, np.where(np.isnan(result), max_range, result))
            result = np.fmin(result, hit)  # fmin: a NaN (miss) never wins
        if self._cave_objects:
            rays = np.flatnonzero(self._may_reach_cave(origin, directions, max_range, result))
            # Nearest tiles first, so the hits found cull the farther ones.
            for obj in sorted(self._cave_objects,
                              key=lambda obj: np.linalg.norm(obj.centre - origin) - obj.radius):
                if not len(rays):
                    break
                hit = obj.cast(origin, directions[rays],
                               np.where(np.isnan(result[rays]), max_range, result[rays]))
                result[rays] = np.fmin(result[rays], hit)
        return result

    def _may_reach_cave(self, origin, directions, max_range, result) -> np.ndarray:
        """Rays that can reach the cave: all from below the heightfield's
        base, else those passing over the window before their hit."""
        if origin[2] < self._bottom or self._window is None:
            return np.ones(len(directions), bool)
        reach = np.where(np.isnan(result), max_range, result)
        enter, leave = np.zeros(len(directions)), reach.copy()
        x0, x1, y0, y1 = self._window
        for axis, low, high in ((0, x0, x1), (1, y0, y1)):
            d = directions[:, axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (low - origin[axis]) / d, (high - origin[axis]) / d
            inside = (origin[axis] >= low) & (origin[axis] <= high)
            near = np.where(d == 0, np.where(inside, -np.inf, np.inf), np.minimum(a, b))
            far = np.where(d == 0, np.where(inside, np.inf, -np.inf), np.maximum(a, b))
            enter, leave = np.maximum(enter, near), np.minimum(leave, far)
        return enter <= leave

    def cast_terrain(self, origin: np.ndarray, directions: np.ndarray, max_range: float) -> np.ndarray:
        """Exact ray/heightfield intersection.

        Along a ray the gap between ray and terrain is piecewise linear: it
        only changes slope where the ray crosses a grid line (x or y) or a
        cell diagonal. Stepping from breakpoint to breakpoint therefore finds
        the first sign change exactly, and the hit is a linear interpolation.
        Where the ray stays above a whole block's highest vertex until it
        leaves the block, it jumps to the block's edge instead (the surface
        is below that vertex everywhere in the block): ~10x fewer steps for
        long rays, same hits.
        """
        origin = np.asarray(origin, dtype=float)
        n = len(directions)
        result = np.full(n, np.nan)
        rate_x = directions[:, 0] / self._dx
        rate_y = directions[:, 1] / self._dy
        rate_w = rate_x - rate_y  # diagonal family: fx - fy = integer
        dz = directions[:, 2]
        start = np.zeros(n)
        if origin[2] > self._max_height:
            with np.errstate(divide="ignore"):
                start = np.where(dz < 0, (origin[2] - self._max_height) / -dz, np.inf)

        def gap(idx: np.ndarray, t: np.ndarray) -> np.ndarray:
            p = origin + directions[idx] * t[:, None]
            return p[:, 2] - self._surface(p[:, 0], p[:, 1])

        def next_crossing(f: np.ndarray, rate: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                target = np.where(rate > 0, np.floor(f) + 1.0, np.ceil(f) - 1.0)
                dt = (target - f) / rate
            return np.where(np.abs(rate) > 1e-12, dt, np.inf)

        fx0 = (origin[0] - self._x0) / self._dx
        fy0 = (origin[1] - self._y0) / self._dy
        active = np.flatnonzero(start < max_range)
        t = start[active]
        g = gap(active, t)
        alive = g > 0  # below ground or off the map: no hit
        active, t, g = active[alive], t[alive], g[alive]
        block_rate_x = rate_x / self.BLOCK
        block_rate_y = rate_y / self.BLOCK
        last_block = np.array(self._block_max.shape) - 1
        while active.size:
            rx, ry = rate_x[active], rate_y[active]
            fx = fx0 + t * rx
            fy = fy0 + t * ry
            dt = np.minimum.reduce([
                next_crossing(fx, rx),
                next_crossing(fy, ry),
                next_crossing(fx - fy, rate_w[active]),
            ])
            t_next = np.minimum(t + np.maximum(dt, 1e-9), max_range)
            # Skip the rest of the block where the ray stays above its top.
            bx, by = fx / self.BLOCK, fy / self.BLOCK
            brx, bry = block_rate_x[active], block_rate_y[active]
            to_edge = np.minimum(next_crossing(bx, brx), next_crossing(by, bry))
            t_edge = np.minimum(t + np.maximum(to_edge, 1e-9), max_range)  # > t
            ray_dz = dz[active]
            z_low = origin[2] + ray_dz * np.where(ray_dz < 0.0, t_edge, t)
            # The block the segment crosses: at its middle (at its start, a
            # ray on a block edge moving down the grid would read the block
            # behind it).
            half = 0.5 * (t_edge - t)
            bi = np.clip(np.floor(by + half * bry).astype(int), 0, last_block[0])
            bj = np.clip(np.floor(bx + half * brx).astype(int), 0, last_block[1])
            skip = z_low > self._block_max[bi, bj]
            t_next = np.where(skip, np.maximum(t_edge, t_next), t_next)
            g_next = gap(active, t_next)
            crossed = g_next <= 0  # NaN (left the map) compares False
            if np.any(crossed):
                g0, g1 = g[crossed], g_next[crossed]
                t0, t1 = t[crossed], t_next[crossed]
                result[active[crossed]] = t0 + (t1 - t0) * g0 / (g0 - g1)
            keep = ~crossed & np.isfinite(g_next) & (t_next < max_range)
            active, t, g = active[keep], t_next[keep], g_next[keep]
        with np.errstate(invalid="ignore"):
            result[origin[2] + result * dz < self._bottom] = np.nan  # a pit wall
        return result


class MeshRayCaster:
    """Exact ray/triangle intersection (Moller-Trumbore) with a static mesh.

    Only rays passing the mesh's bounding sphere are tested against its
    triangles, so a small object far from the view costs next to nothing.
    """

    CHUNK = 64  # rays tested against all triangles at once

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        vertices = np.asarray(vertices, float)
        faces = np.asarray(faces, int)
        # Keep only the vertices used (tiles share one vertex array).
        used, faces = np.unique(faces, return_inverse=True)
        vertices, faces = vertices[used], faces.reshape(-1, 3)
        self.vertices, self.faces = vertices, faces
        self._v0 = vertices[faces[:, 0]]
        self._e1 = vertices[faces[:, 1]] - self._v0
        self._e2 = vertices[faces[:, 2]] - self._v0
        self._det_axis = np.cross(self._e2, self._e1)
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        self.centre = 0.5 * (lower + upper)
        self.radius = float(np.linalg.norm(vertices - self.centre, axis=1).max())
        self.top = float(upper[2])

    @classmethod
    def tiles(cls, vertices: np.ndarray, faces: np.ndarray, size: float) -> list["MeshRayCaster"]:
        """Casters for the faces in each ``size`` x ``size`` m column (by
        centroid): small bounding spheres, so a ray tests the tiles it passes."""
        if not len(faces):
            return []
        tile = np.floor(vertices[faces].mean(axis=1)[:, :2] / size).astype(int)
        _, which = np.unique(tile, axis=0, return_inverse=True)
        return [cls(vertices, faces[which.ravel() == k]) for k in range(which.max() + 1)]

    @classmethod
    def from_model(cls, model: mujoco.MjModel, geom_id: int) -> "MeshRayCaster":
        """World-frame triangles of a static (world body) mesh geom."""
        mesh = int(model.geom_dataid[geom_id])
        vadr, vnum = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        fadr, fnum = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
        vertices = model.mesh_vert[vadr : vadr + vnum] @ rotation.reshape(3, 3).T + model.geom_pos[geom_id]
        return cls(vertices, model.mesh_face[fadr : fadr + fnum])

    def cast(self, origin: np.ndarray, directions: np.ndarray,
             max_range: float | np.ndarray) -> np.ndarray:
        """Distances (NaN: no hit within ``max_range``, a scalar or per ray)."""
        origin = np.asarray(origin, float)
        result = np.full(len(directions), np.nan)
        limit = np.broadcast_to(np.asarray(max_range, float), (len(directions),))
        to_centre = self.centre - origin
        along = directions @ to_centre
        miss_sq = float(to_centre @ to_centre) - along**2
        candidates = np.flatnonzero(
            (miss_sq <= self.radius**2) & (along + self.radius > 0.0) & (along - self.radius <= limit)
        )
        if not len(candidates):
            return result
        # Moller-Trumbore with the triple products rewritten so that only the
        # ray direction d varies: det = d.(e2 x e1), u*det = d.(e2 x s),
        # v*det = d.(s x e1), t*det = e2.(s x e1). Each is then one matrix
        # product per chunk of rays instead of (rays, faces, 3) cross products.
        # (einsum, not @: OpenBLAS threads these small products and that is slower.)
        s = origin - self._v0  # (f, 3)
        q = np.cross(s, self._e1)
        u_axis = np.cross(self._e2, s)
        t_num = np.einsum("fk,fk->f", self._e2, q)
        for start in range(0, len(candidates), self.CHUNK):
            rays = candidates[start : start + self.CHUNK]
            d = directions[rays]
            det = np.einsum("rk,fk->rf", d, self._det_axis)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / det
                u = np.einsum("rk,fk->rf", d, u_axis) * inv
                v = np.einsum("rk,fk->rf", d, q) * inv
                t = t_num[None] * inv
            ok = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t <= limit[rays, None])
            t = np.where(ok, t, np.inf).min(axis=1)
            result[rays] = np.where(np.isfinite(t), t, np.nan)
        return result


STATIC_TILE = 10.0  # m, tile size of the static meshes' casters


def _geom_names(model: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]


def terrain_geom_ids(model: mujoco.MjModel) -> np.ndarray:
    """The ground's geoms: the terrain heightfield (or its pieces round the
    skylight), the skylight window's prisms and the cave's shell."""
    return np.array([
        g for g, name in enumerate(_geom_names(model)) if name.startswith((TERRAIN_GEOM, CAVE_GEOM))
    ], dtype=int)


def _heightfield_samples(model: mujoco.MjModel, geom_id: int):
    """World heights (rows in +y), corner x0, y0, spacing dx, dy and the
    base's height (the heightfield is solid from there up)."""
    if not np.allclose(model.geom_quat[geom_id], (1.0, 0.0, 0.0, 0.0)):
        raise ValueError("HeightfieldRayCaster needs an axis-aligned heightfield")
    hfield = int(model.geom_dataid[geom_id])
    rows, cols = int(model.hfield_nrow[hfield]), int(model.hfield_ncol[hfield])
    size_x, size_y, size_z, _ = model.hfield_size[hfield]
    adr = int(model.hfield_adr[hfield])
    position = model.geom_pos[geom_id]
    heights = model.hfield_data[adr : adr + rows * cols].reshape(rows, cols) * size_z + position[2]
    return (heights, position[0] - size_x, position[1] - size_y,
            2.0 * size_x / (cols - 1), 2.0 * size_y / (rows - 1),
            position[2] - model.hfield_size[hfield][3])


# Triangles of a prism (top triangle 0-2, bottom 3-5 below it): its top, or
# all of it. The cave's shell shows only its tops (the rest is in the rock);
# the skylight window's prisms whole, as their edge overhangs the shaft.
_PRISM_TOP = np.array([[0, 1, 2]])
_PRISM_ALL = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]])


def _prism_faces(model: mujoco.MjModel, names: list[str], prefix: str,
                 triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World vertices and ``triangles`` of the prism meshes named ``prefix...``
    (convert_cave.py writes the top triangle first; MuJoCo keeps the order)."""
    geoms = [
        g for g, name in enumerate(names)
        if name.startswith(prefix) and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]
    if not geoms:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    meshes = model.geom_dataid[geoms]
    if (model.mesh_vertnum[meshes] != 6).any():
        raise ValueError(f"{prefix} meshes must be prisms of 6 vertices")
    local = model.mesh_vert[model.mesh_vertadr[meshes][:, None] + np.arange(6)]  # (n, 6, 3)
    rotation = np.zeros((len(geoms), 9))
    for k, g in enumerate(geoms):
        mujoco.mju_quat2Mat(rotation[k], model.geom_quat[g])
    world = np.einsum("nij,nvj->nvi", rotation.reshape(-1, 3, 3), local) + model.geom_pos[geoms][:, None]
    faces = 6 * np.arange(len(geoms))[:, None, None] + triangles
    return world.reshape(-1, 3), faces.reshape(-1, 3)


def _required(model: mujoco.MjModel, object_type: int, name: str) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Model is missing required MuJoCo object {name!r}")
    return object_id
