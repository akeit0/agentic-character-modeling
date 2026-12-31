"""Match a *bound* rest head to the measured design.

The two sides of the eye, the painted lash wing and the centre of the
iris are different observations. Orbit and oral anchors affect a common
material field, so attachments and the motion endpoints follow the fit.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .face import cage, contour, observations, vault
from .mesh import Mesh, smooth
from .reference import PORTRAIT, read
from .source import primitive


def support(source):
    """Collect the actual jaw, skull and throat. Exclude ears, teeth and costume."""
    a = source.asset
    ids = [source.binding["skin"]]
    if "support" in source.binding:
        ids.extend(source.binding["support"])
    elif "VRM" in a.doc.get("extensions", {}):
        for i, j, p in a.primitives():
            if i == ids[0][0] or "_Body_00_SKIN" not in a.doc["materials"][p["material"]]["name"]:
                continue
            ids.append((i, j))
    else:
        ids.extend((i, 0) for i, m in enumerate(a.doc["meshes"]) if m["name"] == "Throat")
    points = []
    faces = []
    offset = 0
    for pair in ids:
        index, tri = primitive(a, pair)
        xyz = source.frame.local(a.array(index))
        keep = (xyz[:, 1] < 525) & (abs(xyz[:, 0]) < 210)
        f = tri[keep[tri].all(1)]
        if not len(f):
            continue
        vertices, remap = np.unique(f.ravel(), return_inverse=True)
        points.append(xyz[vertices])
        faces.append(offset + remap.reshape(-1, 3))
        offset += len(vertices)
    return Mesh(np.vstack(points), np.vstack(faces), None, attrs={"jawFaces": faces[0]})


def bounded(prior, values, epsilon):
    """Do not displace a supported prior. Two rounded picks cost one pixel."""
    v = np.asarray(values, float)
    return np.clip(prior, v.min(0) - epsilon, v.max(0) + epsilon)


def frame(obs):
    eye = np.array(obs["eye"])
    chin = obs["landmarks"]["chin"]
    span = chin[1] - eye[1]
    nominal = 1.66 * span
    top = eye[1] - nominal
    if obs["vault"]:
        top = float(np.mean([v["top"] for v in obs["vault"].values()]))
    return SimpleNamespace(
        eye=eye,
        jaw=chin[1],
        nose=obs["landmarks"]["nose"][2],
        neck={
            key: np.mean([np.median(r[key], axis=0) for r in obs["neckRows"]], axis=0)
            for key in ("front", "side")
        },
        crown=span,
        top=top,
        vault_ratio=(eye[1] - top) / nominal,
        optics={"selected": eye[2] + 0.5 * abs(np.mean(obs["diameters"], axis=0)[1])},
    )


def aperture(source, obs):
    """Transfer opening size and canthal slope, retaining depth around the globe."""
    marks = obs["features"]["eye"]
    plate = obs["front"]
    unit = 1 / plate["scale"]
    u, l = [(np.array(marks[k]) - plate["origin"]) * unit for k in ("upper", "lower")]
    eye = source.marks["pupilL"]
    rim = source.skin.p[source.rims["L"]]
    ends = rim[[rim[:, 0].argmin(), rim[:, 0].argmax()]]
    measured = u[[0, -1], :]
    width, height = np.ptp(np.vstack([u, l]), axis=0)
    center = np.array(obs["eye"], float)
    center[2] = bounded(
        eye[2],
        obs["landmarks"]["nose"][2]
        - np.asarray(obs["irisSetback"])
        + 0.5 * abs(np.array(obs["diameters"])[:, 1]),
        unit,
    )
    # Distinguish the rim from cosmetic extensions. Use the drawing's
    # temporal tilt in addition to its width and height.
    sx, sy = bounded(np.ptp(rim[:, :2], axis=0), [[width, height]], unit) / np.ptp(
        rim[:, :2], axis=0
    )
    past = ends[1, :2] - ends[0, :2]
    future = measured[1] - measured[0]
    slope = (future[1] - sy * past[1]) / past[0]
    mat = np.array([[sx, 0, 0], [slope, sy, 0], [0, 0, 1.0]])
    y = 0.5 * (u[:, 1].min() + l[:, 1].max())
    expected = (rim - eye) @ mat.T + center
    expected[:, 1] += y - 0.5 * (expected[:, 1].min() + expected[:, 1].max())
    return rim, expected, eye, center, mat


def oral_sweep(source):
    """Material that has to stay coherent when a lip becomes a side wall."""
    a = source.asset
    meta = a.doc.get("extras", {}).get("portrait", {})
    keys = set(meta.get("mouthKeys", []) + meta.get("vowels", []))
    if not keys:
        return None
    i, j = source.binding["skin"]
    g = a.doc["meshes"][i]["primitives"][j]
    ix = source.rims["mouth"]
    base = source.skin.p[ix]
    reaches = [base]
    for k, t in zip(a.names(i), g["targets"], strict=True):
        if k in keys:
            reaches.append(
                base + a.array(t["POSITION"])[ix] * source.frame.basis / source.frame.scale
            )
    return np.vstack(reaches)


def floor_interval(obs, span):
    """Where the profile can actually distinguish the bottom of the chin."""
    rows = [obs["underJaw"], *[u["trace"] for u in obs.get("underProfiles", [])]]
    depths = []
    for row in rows:
        if not len(row):
            continue
        z, y = np.array(row).T
        bottom = z[y >= y.max() - 0.005 * span]
        depths.append([bottom.min(), bottom.max()])
    if not depths:
        return [obs["landmarks"]["chin"][2]] * 2
    low, high = np.array(depths).T
    # Prefer agreement. Do not manufacture a unique point for disjoint plates.
    lo, hi = low.max(), high.min()
    return [lo, hi] if lo <= hi else [low.min(), high.max()]


def align(source, obs):
    f = frame(obs)
    template = vault.adapt(f, obs, read(PORTRAIT / "cranium.json"))
    curve, strength = contour.throat(f, obs)
    obs = {**obs, "underJaw": curve, "underJawStrength": strength}
    mesh = support(source)
    rim, targets, pupil, center, mat = aperture(source, obs)
    f.optics["selected"] = center[2]
    # A rotating globe and its surrounding cap must be a similarity.
    # The other rig deforms its gaze shapes, so the same local affine
    # transform may be applied to all lens and lid positions.
    moving = "Joy" not in source.asset.names(source.binding["skin"][0])
    if moving:
        mat = np.eye(3)
        targets = rim - pupil + center
    mouth = source.skin.p[source.rims["mouth"]]
    lip = source.marks["mouth"]
    front = obs["front"]
    scale = front["scale"]
    lips = (np.asarray(obs["features"]["lips"]) - front["origin"]) / scale
    half = np.mean(abs(lips[[0, -1], 0]))
    height = (obs["stroke"]["height"] - front["origin"][1]) / scale
    tip = np.array(obs["landmarks"]["chin"])
    tip[2] = np.clip(source.marks["chin"][2], *floor_interval(obs, f.crown))
    nose = np.array(obs["landmarks"]["nose"])
    shape = mouth.copy()
    shape[:, 0] *= bounded(abs(mouth[:, 0]).max(), [[half]], 1 / scale)[0] / abs(mouth[:, 0]).max()
    shape[:, 1] += height - lip[1]
    shape[:, 2] += obs["landmarks"]["mouth"][2] - lip[2]
    field = cage.Volume(mesh.p, 0.26 * f.crown)
    swept = oral_sweep(source)
    if swept is not None:
        middle = source.marks["mouth"]
        offset = np.array([0, height - middle[1], obs["landmarks"]["mouth"][2] - middle[2]])
    log = []
    for _ in range(4):
        fit = cage.Fit(field, mesh)
        fit.shape(f, template, {**obs, "oblique": []})
        observations.tangents(fit, f, obs["oblique"])
        fit.anchor(rim, targets, 2.6 * np.sqrt(80 / len(rim)), "opening")
        fit.anchor(pupil[None], center[None], 10, "iris")
        fit.anchor(mouth, shape, 1.25 * np.sqrt(80 / len(mouth)), "lips")
        if swept is not None:
            # Balance an entire expression library as one observation.
            fit.push(
                swept,
                [0, 0, 1],
                swept[:, 2] + offset[2] - field(swept)[:, 2],
                19 / np.sqrt(len(swept)),
                "oralMotion",
            )
        fit.anchor(source.marks["nose"][None], nose[None], 5, "nose")
        fit.anchor(source.marks["chin"][None], tip[None], 12, "chin")
        # At the lowest chin sample the two sagittal tangents meet.
        # A drift in their slope changes which vertex is the tip.
        old = source.marks["chin"]
        probes = old + np.array([[0, 0, -1], [0, 0, 1]]) * 0.10 * f.crown
        fit.push(probes, [0, 1, 0], tip[1] - field(probes)[:, 1], 8, "chinStation")
        crown = mesh.p[[mesh.p[:, 1].argmin()]]
        fit.push(crown, [0, 1, 0], [f.top - field(crown)[0, 1]], 6 if obs["vault"] else 1.5, "pole")
        log.append(fit.run(0.8))
    return Warp(field, source, center, mat, swept), log


@dataclass
class Warp:
    grid: object
    source: object
    center: np.ndarray
    eye_matrix: np.ndarray
    swept: object = None
    amount: float = 1.0

    def __post_init__(self):
        self.eye = self.source.marks["pupilL"]
        rim = self.source.skin.p[self.source.rims["L"]]
        width = np.ptp(rim[:, 0])
        self.radii = np.maximum(
            np.max(abs(rim - self.eye), axis=0), width * np.array([0.5, 0.43, 0.7])
        )
        self.band = width * 0.58
        self.chin = self.source.marks["chin"]
        self.anchor = self.grid(self.chin[None])[0] - self.chin
        self.span = self.chin[1] - self.eye[1]
        if self.swept is not None:
            lip = self.source.marks["mouth"]
            self.shift = self.grid(lip[None])[0] - lip
            self.extent = self.swept.min(0), self.swept.max(0)
            self.feather = 0.48 * np.ptp(self.swept[:, 1])

    def optics(self, p):
        sign = np.where(p[:, 0, None] < 0, [-1.0, 1, 1], 1.0)
        return ((p * sign - self.eye) @ self.eye_matrix.T + self.center) * sign

    def joints(self, p, labels):
        result = self(p)
        keep = np.array([n in ("EyeL", "EyeR") or n.endswith("_FaceEye") for n in labels])
        q = p[keep]
        result[keep] = q + self.amount * (self.optics(q) - q)
        return result

    def __call__(self, p):
        # Preserve the body, floor and grip pose outside the neck.
        active = (p[:, 1] < 530) & (abs(p[:, 0]) < 235)
        v = p[active]
        out = p.copy()
        k = smooth(530, 449, v[:, 1]) * smooth(235, 165, abs(v[:, 0]))
        normal = self.grid(v)
        distance = abs(v - self.eye)
        distance[:, 0] = abs(abs(v[:, 0]) - self.eye[0])
        gap = np.maximum(distance - self.radii, 0)
        t = smooth(self.band, 0, np.linalg.norm(gap, axis=1)) * smooth(
            0, self.eye[0] - self.radii[0], abs(v[:, 0])
        )
        total = normal + t[:, None] * (self.optics(v) - normal)
        if self.swept is not None:
            nearest = np.clip(v, *self.extent)
            gap = np.linalg.norm(v - nearest, axis=1)
            fraction = smooth(self.feather, 0, gap)
            total[:, 2] += fraction * (v[:, 2] + self.shift[2] - total[:, 2])
            # Preserve the authored chin station throughout the jaw arc.
            r = np.linalg.norm((v - self.chin) * [1, 1.3, 0.65], axis=1)
            t = smooth(0.245 * self.span, 0.08 * self.span, r)
            total[:, 1] += t * (v[:, 1] + self.anchor[1] - total[:, 1])
        out[active] += self.amount * k[:, None] * (total - v)
        return out
