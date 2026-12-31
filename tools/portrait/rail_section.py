"""Loft two material edges. Each cross-section is a sheared, closed ellipse."""

import numpy as np
from scipy.interpolate import CubicSpline


def norm(p):
    return np.linalg.norm(p, axis=-1, keepdims=True)


def unit(p):
    length = norm(p)
    if length.min() < 1e-9:
        raise ValueError("Degenerate material section")
    return p / length


def fair_samples(x, fraction, *, pin=True, weights=1.0):
    """Minimise proximity plus integrated squared bending on material time."""
    n = len(x)
    d = np.diff(np.eye(n), n=2, axis=0) * ((n - 1) * fraction) ** 2
    a = np.eye(n) * weights + d.T @ d
    if pin:
        a[[0, -1]] = np.eye(n)[[0, -1]]
    rhs = np.asarray(x) * np.broadcast_to(weights, (n,)).reshape(
        (n,) + (1,) * (x.ndim - 1)
    )
    return np.linalg.solve(a, rhs)


def comb_rails(rails, bend, roll):
    """Fit a strand's centre, width, cant and roll separately before draping."""
    from scipy.optimize import isotonic_regression

    if not 0 < bend < 0.5 or not 0 < roll < 0.5:
        raise ValueError("Invalid smoothing length")
    pair = np.asarray(rails, float)
    if (
        pair.ndim != 3
        or pair.shape[1:] != (2, 3)
        or len(pair) < 5
        or not np.isfinite(pair).all()
    ):
        raise ValueError("Expected ordered material rails")
    center = fair_samples(pair.mean(1), bend)
    tangent = unit(np.gradient(center, axis=0))
    edge = pair[:, 1] - pair[:, 0]
    width = norm(edge).ravel()
    # One widening and one taper. Fit both portions in material order,
    # keeping the designed width at the root and point.
    smoothed = fair_samples(width, bend)
    i = int(np.argmax(smoothed))
    left = isotonic_regression(smoothed[: i + 1]).x
    right = isotonic_regression(smoothed[i:], increasing=False).x
    width = np.r_[
        np.maximum(width[0], left[:-1]),
        max(width[0], width[-1], left[-1]),
        np.maximum(width[-1], right[1:]),
    ]
    a = unit(edge)
    cant = np.arcsin(np.clip((a * tangent).sum(1), -1, 1))
    # Transport a reference using the shortest rotation at each sample.
    base = np.empty_like(a)
    base[0] = unit(a[0] - tangent[0] * np.sin(cant[0]))
    for j in range(1, len(a)):
        p, q = tangent[j - 1 : j + 1]
        if p @ q < -0.99999:
            raise ValueError("Hair guide reverses")
        base[j] = base[j - 1] - (base[j - 1] @ q) * (p + q) / (1 + p @ q)
    cross = np.cross(tangent, base)
    phase = np.unwrap(np.arctan2((a * cross).sum(1), (a * base).sum(1)))
    # A nearly closed tip does not supply a reliable roll direction.
    confidence = np.minimum(1.0, 2 * width / width.max()) ** 2

    def fair_angle(u):
        return fair_samples(u, roll, pin=False, weights=confidence)[:, None]

    twist, tilt = fair_angle(phase), fair_angle(cant)
    direction = (np.cos(twist) * base + np.sin(twist) * cross) * np.cos(
        tilt
    ) + tangent * np.sin(tilt)
    return (
        center[:, None]
        + np.array([-0.5, 0.5])[None, :, None]
        * width[:, None, None]
        * direction[:, None]
    )


class Profile:
    """Budget the entire envelope, including camber, before any sampling."""

    def __init__(self, bow, radius, ratio, *, envelope):
        if not (
            0 < envelope < 1
            and 0 <= bow < 0.5
            and 0 < radius < np.inf
            and 0 < ratio < 1
        ):
            raise ValueError("Invalid section budget")
        # Share a single depth budget between arch and solid material.
        envelope = min(envelope, bow + 2 * ratio)
        self.bow = envelope * bow / (bow + 2 * ratio)
        self.ratio = envelope * ratio / (bow + 2 * ratio)
        self.radius = radius

    def __call__(self, rails, angles, side=1):
        # Contact and render must use the same transverse construction.
        sweep = RailSection(
            np.linspace(0, 1, len(rails)),
            rails,
            camber=self.bow,
            radius=self.radius,
            ratio=self.ratio,
        )
        return sweep(np.linspace(0, 1, len(rails)), angles, side)


class RailSection:
    def __init__(self, t, rails, *, camber, radius, ratio):
        if not (0 <= camber < 0.5 and 0 < radius < np.inf and 0 < ratio < 1):
            raise ValueError("Invalid rail section")
        self.curve = CubicSpline(t, rails, axis=0, bc_type="natural")
        self.camber, self.radius, self.ratio = camber, radius, ratio

    def frame(self, t):
        # Differentiate the material curve, independent of render tessellation.
        rail = self.curve(t)
        velocity = self.curve(t, 1).mean(1)
        span = rail[:, 1] - rail[:, 0]
        width = norm(span)
        a = unit(span)
        b = unit(np.cross(a, velocity))
        return rail.mean(1), width, a, b

    def __call__(self, t, angles, side=1):
        center, width, a, b = self.frame(t)
        b = b * side
        half = self.radius * np.tanh(self.ratio * width / self.radius)
        # The two flanks share their side tangents. The crown is a shear
        # along b at fixed a, so it cannot reverse a transverse coordinate.
        u = np.sin(angles)[None, :, None]
        v = np.cos(angles)[None, :, None]
        return (
            center[:, None]
            + (0.5 * width * a)[:, None] * u
            + (self.camber * width * b)[:, None] * (1 - u * u)
            + (half * b)[:, None] * v
        )

    def sampling(self, count, pitch, tolerance):
        """Subdivide on the swept perimeter, including the tight side of a bend."""
        angles = np.arange(16) * (np.pi / 8)
        t = np.linspace(0.0, 1.0, count + 1)
        for _ in range(12):
            p = self(t, angles)
            mid = (t[1:] + t[:-1]) * 0.5
            error = norm(self(mid, angles) - 0.5 * (p[:-1] + p[1:]))
            span = norm(p[:, 4] - p[:, 12]).ravel()
            local = np.minimum(span[:-1], span[1:])
            spacing = np.minimum(pitch, 1.55 * local)
            split = np.any(
                (error > tolerance)
                | (norm(np.diff(p, axis=0)) > spacing[:, None, None]),
                axis=(1, 2),
            )
            if not split.any():
                return t
            t = np.sort(np.r_[t, mid[split]])
        raise ValueError("Non-regular rail frame")
