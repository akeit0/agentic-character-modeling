"""Calibrate a low-dimensional pigment field on the rotating iris."""

import numpy as np

from ..mesh import Mesh, gaussian, smooth, unit
from .shapes import grid


def shadow_rows(cfg, bias=0):
    """Reparameterise only the soft band, preserving the lid seam and both ends."""
    span = cfg["span"]
    v = np.linspace(-cfg.get("top", span), span, cfg["grid"][1])
    shifted = v + bias * np.maximum(v, 0) * (v / span - 1)
    if not np.all(np.diff(shifted) > 0):
        raise ValueError("Invalid shadow spacing")
    return shifted


def opacity_error(cfg, bias):
    """Worst 1D interpolation error against the continuous pigment, not a screenshot."""
    v = shadow_rows(cfg, bias)
    x = np.linspace(v[0], v[-1], 257)
    masks = np.linspace(0, 1, 13)
    soft = cfg["falloff"] * (1.75 - 0.88 * masks)
    a, b = cfg["opacity"]
    ink = b - (b - a) * masks

    def profile(y):
        return ink * gaussian(np.maximum(y[:, None], 0), soft)

    i = np.clip(np.searchsorted(v, x) - 1, 0, len(v) - 2)
    t = ((x - v[i]) / (v[i + 1] - v[i]))[:, None]
    samples = profile(v)
    return float(abs((1 - t) * samples[i] + t * samples[i + 1] - profile(x)).max())


def choose_spacing(cfg, build, parents, curves):
    """Try fixed-count reparametrisations. Keep a failed original for diagnostics."""
    from .transitions import closure, linear

    baseline = opacity_error(cfg, 0)
    attempts = []
    for bias in (0.0, 0.125, -0.125, 0.25, -0.25, 0.375, -0.375):
        opacity = opacity_error(cfg, bias)
        if opacity > baseline + 1e-8:
            continue
        mesh = build(bias)
        if not bias:
            original = mesh
        pairs = linear(mesh, parents, 10)
        blink = closure(mesh, curves, 10)
        errors = pairs["restFailures"] + len(pairs["failures"]) + len(blink["failures"])
        attempts.append({"bias": bias, "opacityError": opacity, "violations": errors})
        if not errors:
            return mesh, {"selected": bias, "attempts": attempts}
    return original, {"selected": None, "attempts": attempts}


def shadows(meshes, sockets, cfg, parents, expressions, *, edges=None, count=None):
    from .transitions import curves

    samples = list(curves({"expressions": expressions, "speech": []}))
    for j, side in enumerate("LR"):
        socket = sockets[side]
        rim = None if edges is None else edges[j]
        source = meshes["Kohl" if edges is None else "Skin"]

        def build(bias, j=j, rim=rim, socket=socket, source=source):
            return penumbra(source, socket, j, cfg, count, parents, rim=rim, bias=bias)

        mesh, trace = choose_spacing(cfg, build, parents, samples)
        meshes["Overhang" + side] = mesh
        socket["shadowSampling"] = trace


def penumbra(k, socket, index, cfg, count=None, parents=None, *, rim=None, bias=0.0):
    side = "LR"[index]
    sign = 1 - index * 2
    ids = index * len(k.p) // 2 + np.arange(count) if rim is None else rim
    center = socket["center"]
    radius = socket["irisRadius"]

    def angles(p):
        q = unit(p - center)
        a = np.arctan2(q[:, 0] * sign, q[:, 2])
        b = np.arcsin(q[:, 1])
        return a, b

    neutral = k.p[ids]
    a0, _ = angles(neutral)
    top = a0.argmax() + 1
    w, h = cfg["grid"]
    reach = cfg.get("extend", 0.16)
    theta = np.linspace(a0.min() - reach, a0.max() + reach, w)
    phi = shadow_rows(cfg, bias)[:, None]

    def locate(loop):
        a, b = angles(loop)
        order = np.argsort(a[:top])
        tide = np.interp(theta, a[order], b[order])
        height = phi
        if cfg.get("followLower"):
            # End the shadow just beyond the lower margin. A constant
            # depth measured from the upper lid can leave the socket on
            # a blink and protrude through the cheek.
            ids = np.r_[top - 1 : len(loop), 0]
            ids = ids[np.argsort(a[ids])]
            lower = np.interp(theta, a[ids], b[ids])
            span = np.clip(lower - tide + 0.014, cfg.get("minimum", 0.014), cfg["span"])
            height = np.where(phi > 0, phi * span[None, :] / cfg["span"], phi)
        t = height + tide[None, :]
        return np.stack(
            [sign * np.cos(t) * np.sin(theta), np.sin(t), np.cos(t) * np.cos(theta)], -1
        ).reshape(-1, 3)

    if cfg.get("followLower"):
        # Equal azimuths stretch cells at a steep outer canthus. Measure
        # the longest rail on each interval, including every lid station,
        # and share its arc-length spacing across all rows and poses.
        theta = np.unique(np.r_[theta, a0])
        rails = locate(neutral).reshape(h, -1, 3)
        steps = np.linalg.norm(np.diff(rails, axis=1), axis=2).max(0)
        arc = np.r_[0, steps.cumsum()]
        theta = np.interp(np.linspace(0, arc[-1], w), arc, theta)

    n = locate(neutral)
    r = radius + cfg["offset"]
    p = n * r + center
    f = grid(h, w)
    if sign < 0:
        f = f[:, ::-1]
    distance = (theta - a0.min()) / np.ptp(a0)
    bright = smooth(0.82, 0.33, distance)
    front = cfg["opacity"]
    soft = cfg["falloff"] * (1.75 - 0.88 * bright)
    shade = (front[1] - (front[1] - front[0]) * bright) * gaussian(np.maximum(phi, 0), soft)
    color = np.broadcast_to(cfg["tint"], p.shape).copy()
    obj = Mesh(p, f, color, n=n, attrs={"opacity": shade.ravel()})
    # A signed half-blink key compensates for the chord between
    # raw endpoints. It must also carry the shadow around the eye.
    from ..mesh import split
    from .corners import as_panels

    relative = parents if parents is not None else {"Half" + side: {"Blink" + side: 0.5}}
    poses = []
    for key, delta in k.morph.items():
        if not np.any(delta[ids]):
            continue
        pose = neutral + delta[ids]
        base = n.copy()
        for name, amount in relative.get(key, {}).items():
            pose += k.morph[name][ids] * amount
            base += amount * (locate(neutral + k.morph[name][ids]) - n)
        target = locate(pose)
        poses.append(r * (target - n))
        obj.morph[key] = r * (target - base)
    # A rectangular grid shears with the sloping lid ends. Keep each
    # quad and choose its diagonal over full poses, including correctives.
    obj.f = split(p, as_panels(obj).quads, poses)
    obj.material = "Overhang"
    return as_panels(obj)
