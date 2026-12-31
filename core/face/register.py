"""Retarget a neutral head before deriving apertures, morphs and material coordinates."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..mesh import smooth
from .meridians import orbit


class Placement:
    """Use a similarity around the eyes; vary the remaining stations smoothly."""

    def __init__(self, face, observation):
        lid = face["eye"]
        x, y = lid["pupil"]
        eye = observation["eye"]
        lip = face["mouth"]["level"]
        chin = face["jaw"]["sections"][-1][0]
        target = observation["landmarks"]
        # The horizontal scale uses two independent distances. Preserve
        # clearance at the temple even when most of it is hidden by hair.
        span = observation["features"]["eye"]["outer"][0] - observation["front"]["origin"][0]
        span /= observation["front"]["scale"]
        scale = np.sqrt((eye[0] / x) * (span / lid["rim"][-1][0]))
        self.scale = scale
        self.eye = np.array(eye)
        self.median = y
        self.z0 = target["nose"][2] - scale * face["profile"]["nose"][1]
        self.crown = target["chin"][1] - eye[1]
        self.nose = target["nose"][2]
        self.jaw = target["chin"][1]
        self.chin = chin
        self.neck = {}
        for name in ("front", "side"):
            cuts = np.array([np.median(block[name], axis=0) for block in observation["neckRows"]])
            self.neck[name] = np.mean(cuts, axis=0)
        self.eyeLevel = y
        self.origin = np.array([0, eye[1] - y * scale, self.z0])
        # Use a smooth vertical registration and a rigid eye region.
        from scipy.interpolate import CubicSpline

        knots = np.array([46, 164, y - 32, y, y + 22, lip, chin, 422, 493])
        station = eye[1] + scale * (knots - y)
        distance = self.crown / (chin - y)
        station[:2] = eye[1] + distance * (knots[:2] - y)
        nominal = 1.66 * self.crown
        self.top = eye[1] - nominal
        if observation.get("vault"):
            self.top = float(np.mean([v["top"] for v in observation["vault"].values()]))
        self.vault_ratio = (eye[1] - self.top) / nominal
        station[0] = self.top
        if observation.get("vault"):
            station[1] = eye[1] + (self.top - eye[1]) * (y - knots[1]) / (y - knots[0])
        # Use the frontal seam. A painted profile smile can sit well
        # inside the actual sagittal outline.
        front = observation["front"]
        station[5] = (observation["stroke"]["height"] - front["origin"][1]) / front["scale"]
        station[6:] = self.jaw + (knots[6:] - chin) * distance
        self.y = CubicSpline(knots, station, bc_type="natural")
        self.inverse = PchipInterpolator(self.y(np.arange(35, 515)), np.arange(35, 515))
        self.dz = (target["chin"][2] - self.z0) / scale - face["jaw"]["sections"][-1][2]
        self.sculpt = None

    def position(self, p):
        x, y, z = p.T
        q = np.stack([x * self.scale, self.y(y), z * self.scale + self.z0], axis=-1)
        return q if self.sculpt is None else self.sculpt(q)

    def profiles(self, obs, face):
        spec = face["profile"]
        a, b = spec["range"]
        levels = np.arange(a, b, 0.25)
        # Areas behind fringe or ink are unobserved. Continue the registered
        # planes only as far as the first reliable contour. A mark on the lip
        # can be several pixels below the actual end of the upper lip.
        output = []
        for data in obs["profiles"]:
            row, depth = np.transpose(data)
            y = self.inverse(row)
            z = (depth - self.z0) / self.scale - self.dz * smooth(self.median + 24, self.chin, y)
            blend = smooth(y[0], y[0] + 9, levels)
            profile = np.interp(levels, y, z)
            native = np.interp(levels, *np.transpose(spec["bridge"]))
            output.append(np.c_[levels, native + blend * (profile - native)])
        # Keep a gently turned lip on the continuous profile. Both endpoints
        # are on the measured curve to prevent an artificial peak at the mouth.
        y = np.array(spec["softLip"])[:, 0]
        z = np.mean([np.interp(y, *t.T) for t in output], axis=0)
        spec["softLip"] = np.c_[y, z].tolist()
        return output


def register(face, paint, obs, cranium):
    frame = Placement(face, obs)
    from .vault import adapt

    frame.cranium = adapt(frame, obs, cranium)
    cranium = frame.cranium
    s = frame.scale
    front = obs["front"]
    px, py, _ = frame.eye
    lid = face["eye"]
    features = obs["features"]["eye"]
    iris = np.mean(obs["diameters"], axis=0) / s
    shift = lid["pupil"][1]

    def local(points):
        u, v = (np.asarray(points) - front["origin"]).T / front["scale"]
        return np.stack([u / s, shift + (v - py) / s], axis=-1)

    # A drawn wing is beyond the socket. Align the two anatomical corners,
    # fit the slit, then size the ink and optical insert independently.
    center, radius = orbit(lid)
    old = np.array(lid["rim"])
    cx = px / s
    dx, dz, height = iris
    upper, lower = [local(features[k]) for k in ("upper", "lower")]
    rim = np.vstack([upper[0], upper[-1]])[:, 0]
    if not np.allclose(lower[[0, -1]], upper[[0, -1]]) or not rim[0] < cx < rim[1]:
        raise ValueError("Both margins need common corners around the pupil")
    u = np.linspace(0, 1, 19)
    # Semicircular sampling avoids losing the short return at either corner.
    x = rim[0] + np.diff(rim)[0] * (0.5 - 0.5 * np.cos(np.pi * u))
    hi = PchipInterpolator(*upper.T)(x)
    lo = PchipInterpolator(*lower.T)(x)
    if np.any(hi[1:-1] >= lo[1:-1]):
        raise ValueError("Eyelids cross")
    ink = local(features["pigment"])
    thickness = np.clip(hi - np.interp(x, *ink.T), 1.0, 9.5)
    thickness = np.minimum(thickness, np.interp(u, [0, 0.24, 0.72, 1], [1.25, 8.1, 9, 6.8]))
    lid["rim"] = np.column_stack([x, hi, lo, thickness]).tolist()
    # Accommodate the swept iris at all four gaze extremes. Transfer
    # the normal at the pupil, then bend the temple to the fitted arc.
    normal = (lid["pupil"][0] - center[0]) / radius
    growth = np.hypot(np.ptp(rim), np.max(lo - hi)) / np.hypot(
        np.ptp(old[:, 0]), np.max(old[:, 2] - old[:, 1])
    )
    radius *= growth
    # Chords in a profile do not directly locate the pupil. The two
    # endpoints of the visible ellipse are set back by the sagitta. Fit
    # all independent profile measurements and one registered skin prior.
    planes = face["form"]["planes"]
    half = cranium["support"][cranium["heights"].index(0)][cranium["angles"].index(90)]
    angle = np.degrees(np.arcsin(px * 100 / (half * frame.crown)))
    if not 0 < angle <= planes["latitude"][-1]:
        raise ValueError("Pupil lies outside the measured facial surface")
    line = planes["depth"][planes["height"].index(0)]
    surface = frame.nose + 0.01 * frame.crown * np.interp(angle, planes["latitude"], line)
    chords = np.asarray(obs["diameters"])[:, :2]
    sphere = s * (radius - lid["inset"] + lid["separation"])
    lengths = np.linalg.norm(chords, axis=1)
    if np.any(0.5 * lengths >= sphere):
        raise ValueError("Profile chord lies outside eye sphere")
    sagitta = (sphere - np.sqrt(sphere**2 - 0.25 * lengths**2)) * chords[:, 0] / lengths
    depths = frame.nose - np.asarray(obs["irisSetback"]) + sagitta
    # Retain the independent anatomical estimate when several sheets
    # disagree. For a single drawing, use the midpoint of both estimates.
    selected = float(np.median(np.r_[depths, surface]))
    initial_z = (selected - frame.z0) / s + lid["inset"] - lid["separation"]
    frame.optics = {
        "chordSetback": obs["irisSetback"],
        "sagitta": sagitta.tolist(),
        "profiles": depths.tolist(),
        "standard": float(surface),
        "selected": selected,
    }
    cz = initial_z - np.sqrt(1 - normal**2) * radius
    x0 = cx - normal * radius
    stations = np.array([rim[0], cx, rim[1]])
    z = cz + np.sqrt(radius**2 - (stations - x0) ** 2)
    lid["orbit"] = np.c_[stations, z].tolist()
    lid["pupil"] = [cx, shift]
    lid["iris"] = [np.hypot(dx, dz) * 0.54, height * 0.56]
    lid["closure"]["stroke"] = 0.17
    lid["stroke"] = [0.17, 0.156, 0.164]
    lid["range"] = [173, 321]
    brow = np.array(features["brow"])
    lid["brow"] = np.c_[local(brow[:, :2]), brow[:, 2] / s].tolist()
    # Width of the mouth comes from both corners of the seam.
    mouth = face["mouth"]
    left, _, right = local(obs["features"]["lips"])
    width = mouth["reach"] = (right[0] - left[0]) / 2
    stroke = obs["stroke"]
    rim_level = frame.y(mouth["level"]) - stroke["rise"] / front["scale"]
    mouth["keys"]["rest"][3] = float((frame.inverse(rim_level) - mouth["level"]) / width)
    mouth["keys"]["rest"][5] = stroke["power"]
    mouth["measured"] = True
    if obs["acting"]:
        acting = obs["acting"]
        height = max(lo - hi) * s
        link = lid["closure"]
        link["stroke"] = acting["closed"]["blink"]["rise"] / height
        link["lift"] = link["stroke"] - acting["closed"]["laugh"]["rise"] / height
        for name in ["blink", "laugh"]:
            link[name + "Thickness"] = acting["closed"][name]["width"] / (max(thickness) * s)
        # Match the aperture. Keep the upper teeth attached to the skull
        # and share the remainder between the lower lip and the mandible.
        base = frame.y(mouth["level"])
        from .articulation import Excursion

        y0 = mouth["level"]
        z0 = float(np.interp(y0, *np.transpose(face["profile"]["softLip"])))
        for key, mark in acting["mouths"].items():
            shape = mouth["keys"][key]
            gap = mark["height"]
            up = 0.24 * gap
            edge = mark["turn"] - up
            drop = gap - up

            def distance(v):
                return float((frame.inverse(base + v) - mouth["level"]) / width)

            travel = distance(drop) * 0.80
            swing = Excursion(mouth["mandible"], travel * width)
            extra = (swing([0, y0, z0])[1] - y0) / width - travel
            shape[:5] = [
                float(mark["width"] / (2 * width * s)),
                distance(-up),
                distance(drop) - extra,
                distance(edge),
                travel,
            ]
            mouth["rounding"][key] = 0.65
    for section in features.get("sweeps", []):
        # Each handle records front x, y and the corresponding depth as a
        # side-view abscissa. Transfer displacements, fitting the root later.
        path = np.array(section["path"], float)
        path[:, :2] /= front["scale"] * s
        path[:, 2] /= -obs["side"]["scale"] * s
        paint["eye"].setdefault("blades", []).append(
            {
                "path": path - path[0],
                "breadth": section["breadth"] / (front["scale"] * s),
                "root": section["root"],
            }
        )
    return frame, iris[:2], frame.profiles(obs, face)
