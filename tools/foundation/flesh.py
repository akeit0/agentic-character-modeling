"""Neutral tissue support and a quasi-static two-layer facial shell.

All lengths are in the actor's head coordinates. No review camera or
threshold participates in this solve. This is an authoring model, not a
patient-specific estimate of bone shape or individual muscle activation.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

from core.fair import operators
from core.mesh import smooth


@dataclass(frozen=True)
class Material:
    # Effective depth relative to the upper dental clearance. Mental
    # thickness uses the *lower* dental clearance. Dimensionless moduli.
    lip: float = 1.0
    cheek: float = 2.0
    mental: float = 1.0
    bulk: float = 6.0
    attachment: float = 1.0
    sliding: float = 1.0
    arch: float = 1.0
    traction: float = 1.0


ZONES = ("upper", "lower", "mental", "cheekR", "cheekL")


@dataclass
class Tissue:
    material: Material
    regions: np.ndarray
    thickness: np.ndarray
    support: np.ndarray
    routes: list
    gap: float
    radius: float
    laplacian: object
    mobility: np.ndarray
    chin: int

    def record(self):
        return dict(
            relativeProperties=asdict(self.material),
            padRoutes=self.routes,
            upperClearance=self.gap,
            lipRadius=self.radius,
            regions=list(ZONES),
            thicknessRange=[float(self.thickness.min()), float(self.thickness.max())],
            chinIndex=self.chin,
            basis="neutral skin + initial jaw and dental clearance",
            estimated=True,
        )

    def drive(self, p, edge):
        # Shortening of each corner-to-zygoma route, not the width of
        # the projected mouth. Spread pull under the cheek towards its
        # superior attachment, fading to zero at that attachment.
        field = np.zeros_like(p)

        lengths = []
        for j, path in enumerate(self.routes):
            a = np.asarray(path["origin"])
            b = np.asarray(path["anchor"])
            d = b - a
            u = np.clip((p - a) @ d / (d @ d), 0, 1)
            length = np.linalg.norm(d)
            move = edge[path["station"]] - a
            stretch = np.linalg.norm(d - move) / length
            lengths.append(float(stretch))
            w = self.regions[:, 3 + j]
            shortening = max(0, 1 - stretch)
            field += (w * shortening * (1 - u) * self.material.traction)[:, None] * d

        return field, lengths


def supports(p, mx, my, mz, radius):
    """Bind the whole mandibular border to one continuous field.

    Estimate the symphysis from the frontmost lower return. Across
    the ramus the bony border rises as depth decreases. Release the
    attachment towards the throat, using a wider footprint laterally.
    """
    x, y, z = (p - [mx, my, mz]).T
    tip = np.flatnonzero((abs(x) < radius) & (z > -2 * radius) & (y > 0))
    chin = tip[y[tip].argmax()]
    height = y[chin]
    if not radius < height < 6 * radius:
        raise ValueError("Cannot identify the loaded chin")
    front = z + 0.5 * (np.hypot(x, radius) - radius)
    level = y - 0.42 * z
    width = height
    bone = smooth(-0.22 * height, 0.66 * height, level)
    throat = smooth(-2.65 * width, -0.75 * width, front) * smooth(
        1.65 * height, 1.12 * height, y
    )
    bound = bone * throat
    active = smooth(-3 * width, -0.8 * width, front) * smooth(
        1.8 * height, 1.14 * height, y
    )
    active *= smooth(-1.1 * height, -0.46 * height, y)
    return bound, active, int(chin)


def loading(tissue, p, seam, jaw, edge, corners, wide):
    """Assemble loads in rest space, then take their weighted rest state.

    The lower arch and its skin share a joint. The oral ring can slide.
    A commissure recruits nearby material and each cheek route exerts
    distributed tension, both in full 3-D. No inherited per-vertex
    expression displacements appear here.
    """
    pull, paths = tissue.drive(p, edge) if wide else (np.zeros_like(p), [])
    deep = tissue.support[:, None] * np.column_stack([np.zeros(len(p)), jaw])
    tension = (1 - tissue.support)[:, None] * pull
    origin = p[seam[list(corners)]]
    fan = edge[list(corners)] - origin
    d = np.linalg.norm(p[:, None, :] - origin, axis=2)
    gather = np.exp(-0.5 * (d / tissue.gap) ** 2)
    # Normalized springs over a common reference. The same fraction
    # couples both components of the mandibular excursion.
    total = 1 + gather.sum(1)
    target = tissue.mobility[:, None] * (deep + tension + gather @ fan) / total[:, None]
    return target, paths


def design(skin, seam, profile, teeth):
    """Bind an anatomy once, before reading the amplitude of any pose."""
    mat = Material(**profile.get("flesh", {}))
    if not all(0 < value < np.inf for value in asdict(mat).values()):
        raise ValueError("All relative tissue properties must be positive")
    p = skin.p
    mx, my, mz = profile["marks"]["mouth"]
    radius = np.ptp(p[seam, 0]) / 2
    maxilla, mandible = np.split(teeth.p, 2)
    gap = mz - maxilla[:, 2].max()
    chin = mz - mandible[:, 2].max()
    if min(radius, gap, chin) <= 0:
        raise ValueError("Missing lip or mandibular clearance")
    lo, hi = sorted((p[seam, 0].argmin(), p[seam, 0].argmax()))
    bands = (np.arange(lo, hi + 1), np.arange(hi, len(seam) + lo + 1) % len(seam))
    # Only use an open label to disambiguate coincident cuts.
    arcs = tuple(sorted(bands, key=lambda a: skin.morph["laugh"][seam[a], 1].mean()))
    # Shortest paths on the connected material. Euclidean distance
    # would bridge the coincident sheets of the closed mouth.
    e = np.unique(np.sort(skin.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    graph = coo_matrix(
        (np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1), e.T), shape=(len(p), len(p))
    ).tocsr()
    lips = []
    for ids in arcs:
        distance = dijkstra(
            graph, directed=False, indices=seam[ids[1:-1]], min_only=True
        )
        lips.append(np.exp(-distance / (1.5 * gap)))
    support, mobility, chin_id = supports(p, mx, my, mz, radius)
    attach = support * smooth(2.4 * radius, 0.67 * radius, abs(p[:, 0] - mx))
    paths = []
    bundles = []
    from core.face.skindisk import loops

    rims = [v for v in loops(skin.f) if p[v, 1].mean() < my - radius]
    for j, eye in zip(
        sorted((lo, hi), key=lambda j: p[seam[j], 0]),
        sorted(rims, key=lambda r: p[r, 0].mean()),
        strict=True,
    ):
        # A malar attachment immediately below each actor's lower orbit.
        anchor = p[eye].mean(0)
        anchor[1] = p[eye, 1].max() + gap
        origin = p[seam[j]]
        start = origin[:2]
        vec = anchor[:2] - start
        t = np.clip(((p[:, :2] - start) @ vec) / (vec @ vec), 0, 1)
        off = np.linalg.norm(p[:, :2] - start - t[:, None] * vec, axis=1)
        bundles.append(np.exp(-0.5 * (off / radius) ** 2))
        paths.append(
            dict(station=int(j), origin=origin.tolist(), anchor=anchor.tolist())
        )
    w = np.column_stack((*lips, attach, *bundles))
    w /= np.maximum(1, w.sum(axis=1, keepdims=True))
    thickness = gap + w @ np.array(
        [
            gap * (mat.lip - 1),
            gap * (mat.lip - 1),
            chin * mat.mental - gap,
            gap * (mat.cheek - 1),
            gap * (mat.cheek - 1),
        ]
    )
    return Tissue(
        mat,
        w,
        thickness,
        support,
        paths,
        gap,
        radius,
        operators(p, skin.f)[0],
        mobility,
        chin_id,
    )


@dataclass
class Load:
    tissue: Tissue
    backing: np.ndarray
    report: dict
    envelope: object = None
    enamel: object = None
    natural: object = None
    chart: object = None
    crown: object = None


def projected(p, tri):
    a, b, c = p[tri].transpose(1, 0, 2)
    return np.cross(b - a, c - a)[:, 2]


def crown_support(points, free, crown):
    """Linear depth of each intersection of the lip band and crown layers.

    Both material neighbours carry pressure in proportion to the overlap.
    The row stays at the measured tooth height while the strip yields in Z.
    """
    heights, front, band = crown
    y = points[band, 1]
    hit = (np.minimum(y[:-1], y[1:])[:, None] <= heights) & (
        np.maximum(y[:-1], y[1:])[:, None] > heights
    )
    left, level = np.nonzero(hit)
    fraction = (heights[level] - y[left]) / (y[left + 1] - y[left])
    pair = np.c_[band[left], band[left + 1]]
    weights = np.c_[1 - fraction, fraction]
    excess = front[level] - (points[pair, 2] * weights).sum(1)
    column = np.full(len(points), -1, dtype=int)
    column[free] = np.arange(len(free))
    ix = column[pair]
    rows = np.zeros((len(free), len(level)))
    sample, b = np.nonzero(ix >= 0)
    rows[ix[sample, b], sample] = -weights[sample, b]
    active = (rows != 0).any(0)
    if np.any(excess[~active] > 1.0e-7):
        raise ValueError("Crown conflicts with the closed part of the lips")
    return rows[:, active], excess[active]


def equilibrium(load, free, faces, H, mass, width, rest, q):
    """One equilibrium for exposed skin height and flesh thickness.

    z - t is a moving backing, not a pin on the surface. The two fields
    share distributed attachment, thickness strain, membrane bending and
    volume terms. Both triangulations contribute equally to the areas.
    """
    tissue = load.tissue
    mat = tissue.material
    tri = faces.reshape(-1, 3)
    tri = tri[np.any(np.isin(tri, free), axis=1)]

    def area(p):
        a = abs(projected(p, tri))
        return np.bincount(tri.ravel(), weights=np.repeat(a / 6, 3), minlength=len(p))[
            free
        ]

    a0 = area(rest)
    a = area(q)
    t = tissue.thickness[free]
    n = len(free)
    active = tissue.regions[free]
    B = H[:, free]
    pad = mass[free] / width[free] ** 4
    deep = mat.attachment * a / (2.4 * t) ** 4
    elastic = mat.sliding * a / (2.6 * t) ** 4
    # Resist changes of relative thickness over connected triangles.
    J = diags(1 / t) @ tissue.laplacian[free][:, free] @ diags(1 / t)
    C = bmat(
        [
            [B.T @ B + diags(pad + deep), -diags(deep)],
            [-diags(deep), diags(deep + elastic) + 0.08 * J],
        ],
        format="csc",
    )
    e = q[free, 2] - t - load.backing[free]
    bending = H @ q[:, 2]
    if load.natural is not None:
        bending -= load.natural
    f = np.r_[-B.T @ bending - deep * e, deep * e]
    # Soft regional pressure. Each linear prism has volume equal to
    # projected area times mean thickness. A thick cheek cannot pay for
    # a collapsed lower lip. Only integrate mobile columns, on both poses.
    G = a[:, None] * active
    neutral = active.T @ (a0 * t)
    change = active.T @ ((a - a0) * t)
    span = np.sum(G**2 / elastic[:, None], axis=0)
    keep = span > 1e-10
    V = np.vstack((np.zeros((n, keep.sum())), G[:, keep]))
    excess = change[keep]
    compliance = span[keep] / mat.bulk
    lu = splu(C)
    Y = lu.solve(V)
    gram = V.T @ Y + np.diag(compliance)

    def respond(rhs):
        x = lu.solve(rhs)
        return x - Y @ np.linalg.solve(gram, V.T @ x)

    s = lu.solve(f)
    step = s - Y @ np.linalg.solve(gram, excess + V.T @ s)
    # Both unilateral terms act through the coupled skin and tissue
    # Hessian. Pressure at a tooth can move the backing, compress the
    # layer, or bend adjacent skin. No point is snapped afterwards.
    contacts = []
    if load.envelope is not None:
        ids, limit = load.envelope
        ix, ind, loc = np.intersect1d(free, ids, return_indices=True)
        contacts.extend(
            (
                int(i),
                1.0,
                0.0,
                float(q[j, 2] - bound),
                0.025 / pad[i] if load.chart is None else 0.0,
            )
            for i, j, bound in zip(ind, ix, limit[loc], strict=True)
        )
    if load.enamel is not None:
        # Deep support can slide freely along the crown.
        z = load.enamel[free]
        valid = np.flatnonzero(np.isfinite(z))
        contacts.extend(
            (int(i), -1.0, 1.0, float(z[i] + t[i] - q[free[i], 2]), 0.0) for i in valid
        )
    if contacts or load.crown is not None:
        if contacts:
            i, z, b, offset, comp = map(np.array, zip(*contacts, strict=True))
        else:
            i = np.empty(0, dtype=int)
            z = b = offset = comp = np.empty(0)
        W = np.zeros((2 * n, len(i)))
        W[i, np.arange(len(i))] = z
        W[n + i, np.arange(len(i))] = b
        if load.crown is not None:
            rows, overlap = crown_support(q, free, load.crown)
            W = np.c_[W, np.vstack((rows, np.zeros_like(rows)))]
            offset = np.r_[offset, overlap]
            comp = np.r_[comp, np.zeros_like(overlap)]
        R = respond(W)
        compliance = W.T @ R + np.diag(comp)
        if load.chart is not None:
            # Several heights may load the same two material intervals.
            # Regularize only the redundant dual directions, in local units.
            compliance += np.diag(np.diag(compliance) * np.sqrt(np.finfo(float).eps))
        M = np.linalg.cholesky(compliance)
        pressure = nnls(M.T, np.linalg.solve(M, offset + W.T @ step))[0]
        step -= R @ pressure
        load.report["enamelContact"] = int(np.sum((b == 1) & (pressure[: len(b)] > 0)))
        if load.crown is not None:
            slack = offset + W.T @ step
            if np.max(slack, initial=0) > 1.0e-5 * tissue.gap:
                raise ValueError("Incompatible labial support and tooth clearance")
            load.report["crownContacts"] = int(np.sum(pressure[len(b) :] > 0))
            load.report["crownSamples"] = len(overlap)
    q[free, 2] += step[:n]
    thick = t + step[n:]
    if not np.isfinite(step).all() or np.min(thick) <= 0:
        raise ValueError("Collapsed flesh layer")
    # Sample material columns near the mid-plane. Keep each side of
    # the oral cut separate even when the rest points coincide.
    mx = np.mean([path["origin"][0] for path in tissue.routes])
    sample = np.flatnonzero(abs(rest[free, 0] - mx) < 0.08 * tissue.radius)
    ix = free[sample]
    load.report["columns"] = (
        np.column_stack([rest[ix, 1:], t[sample], q[ix, 1:], thick[sample]])
        .round(5)
        .tolist()
    )
    load.report.update(
        minThickness=float(np.min(thick / t)),
        maxThickness=float(np.max(thick / t)),
        worstColumn=int(free[np.argmin(thick / t)]),
        volume={
            key: float(num / den)
            for key, num, den in zip(ZONES, G.T @ thick, neutral, strict=True)
            if den > 1e-8
        },
    )
