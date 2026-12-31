"""Layer contacts for hair. The route is part of the style, not a camera.

Normals of the support planes are fixed in head space. At every outer step
sample the updated shell, including its curved edges and interior. Keep only
the most restrictive samples per solver cell. The exported triangles need a
separate intersection test because this is a finite sampling of the surface.
"""

from dataclasses import dataclass

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix


class Support:
    def __init__(self, parts):
        self.scene = EmbreeScene()
        self.meshes = []
        bounds = []
        for p, f in parts:
            self.meshes.append(TriangleMesh(self.scene, p.astype("f"), f.astype("i")))
            bounds.append([p.min(0), p.max(0)])
        if not bounds:
            raise ValueError("No support triangles")
        self.lo = np.min(bounds, axis=(0, 1))
        self.hi = np.max(bounds, axis=(0, 1))

    def depth(self, p, axis):
        distance = np.maximum(self.lo * axis, self.hi * axis).sum() + 1
        origins = p + (distance - p @ axis)[:, None] * axis
        rays = np.broadcast_to(-axis, p.shape).astype("f")
        depth = self.scene.run(origins.astype("f"), rays, query="DISTANCE")
        return np.where(
            (depth >= 0) & (depth < np.linalg.norm(self.hi - self.lo) + 2),
            distance - depth,
            -np.inf,
        )


@dataclass(frozen=True)
class Layer:
    name: str
    support: Support
    normal: tuple = (0.0, 0.0, 1.0)
    gap: float = 0.72
    window: tuple = (0.0, 1.0)

    def __post_init__(self):
        if not (
            0 <= self.window[0] < self.window[1] <= 1
            and 0 < self.gap < np.inf
            and np.shape(self.normal) == (3,)
            and np.isclose(np.linalg.norm(self.normal), 1)
        ):
            raise ValueError("Invalid contact layer")


def drape(
    model,
    section,
    across,
    layers,
    *,
    samples=3,
    passes=10,
    tolerance=0.025,
    report=None,
):
    """Solve a full strip, separating locked, front and tucked layers.

    section(rails, t) returns the complete sampled perimeter at each t.
    across gives each sample's material fraction between the two rails.
    Cubic basis weights propagate support between stations back to the
    elastic grid. Refreeze the offsets and cast the next set of rays after
    each solve. A contradictory route must not silently become a kink.
    """
    state = {}
    p = model.relax(report=state)
    if not layers:
        if report is not None:
            report.update(state)
        return p
    n = len(model.s)
    if samples < 1 or passes < 1 or tolerance <= 0:
        raise ValueError("Expected positive contact sampling and tolerance")
    t = np.linspace(0, 1, samples * (n - 1) + 1)
    B = CubicSpline(model.s / model.s[-1], np.eye(n), bc_type="natural")(t)
    u = np.asarray(across, float)
    if u.ndim != 1 or not u.size or np.any((u < 0) | (u > 1)) or not np.isfinite(u).all():
        raise ValueError("Invalid transverse samples")
    weights = np.column_stack([1 - u, u])
    # The same roots, interleaved left/right nodes and XYZ components
    # as Strip. The contact scale is relative to the cell's material mass.
    constraints = {}
    initial = {}
    if len({layer.name for layer in layers}) != len(layers):
        raise ValueError("Contact layer names must be unique")
    for step in range(passes + 1):
        points = section((B @ p.reshape(n, 6)).reshape(len(t), 2, 3), t)
        if points.shape != (len(t), len(u), 3) or not np.isfinite(points).all():
            raise ValueError("Invalid shell samples")
        gaps = {}
        for layer in layers:
            axis = np.asarray(layer.normal, float)
            take = np.flatnonzero((t >= layer.window[0]) & (t <= layer.window[1]))
            if not len(take):
                raise ValueError("Empty contact window")
            pt = points[take].reshape(-1, 3)
            deficit = layer.support.depth(pt, axis) + layer.gap - pt @ axis
            gap = float(deficit.max(initial=0.0))
            gaps[layer.name] = gap
            initial.setdefault(layer.name, gap)
            if gap <= tolerance:
                continue
            bad = np.flatnonzero(deficit > tolerance)
            i = take[bad // len(u)]
            j = bad % len(u)
            # Separate the two shoulders as well as the centre of each
            # strip. Same-bucket samples have nearly parallel gradients.
            cells = np.rint(i / samples).astype(int) * 3 + np.rint(u[j] * 2).astype(int)
            order = np.argsort(-deficit[bad], kind="stable")
            chosen = order[np.unique(cells[order], return_index=True)[1]]
            for k in chosen:
                row = (B[i[k], :, None, None] * weights[j[k], :, None] * axis).ravel()
                if np.linalg.norm(row[model.free]) < 1e-7:
                    raise ArithmeticError("Pinned root in " + layer.name)
                key = (layer.name, int(i[k]), int(j[k]))
                bound = row @ p.ravel() + deficit[bad[k]] + 0.5 * tolerance
                constraints[key] = (row, bound)
        peak = max(gaps.values())
        if peak <= tolerance:
            if report is not None:
                report.update(
                    state,
                    contacts=len(constraints),
                    passes=step,
                    depthBefore=initial,
                    depthAfter=gaps,
                )
            return p
        if step == passes:
            raise ArithmeticError(f"Unresolved contact with {max(gaps, key=gaps.get)} ({peak:.3f})")
        rows, limits = zip(*constraints.values(), strict=True)
        C = csr_matrix(np.array(rows))
        k = np.full(len(rows), 1e4 * model.mass.mean() * 2 ** min(step, 5))
        p = model.relax(p, contact=(C, np.asarray(limits), k), report=state)
