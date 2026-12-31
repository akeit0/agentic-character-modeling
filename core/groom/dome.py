"""Two-sided gathering chart on a crown and a curved hairline."""

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

from ..face.silhouette import Surface
from ..mesh import Mesh, course, smooth, split, unit, vec


def chart(flow, u, v, correction=None):
    field = np.asarray(flow["part"], float)
    sy, sx = np.shape(field)[:2]
    x, y = np.linspace(0, 1, sx), np.linspace(0, 1, sy)
    from .combing import inverse

    loc = inverse(correction, v, u) if correction is not None else u[None, :]
    return vec(
        *(RectBivariateSpline(y, x, d).ev(v[:, None], loc) for d in field.transpose(2, 0, 1))
    )


def base(flow, plane):
    x, z = np.moveaxis(plane, -1, 0)
    radius = np.hypot(x, z)
    azimuth = np.arctan2(x, z)
    row = np.asarray(flow["sections"], float)
    span, center, front, back = np.moveaxis(
        CubicSpline(row[:, 0], row[:, 1:], bc_type="natural")(radius), -1, 0
    )
    a, b = flow["crest"]
    height = a + b * (1 - np.cos(np.radians(radius)))
    sin, cos = np.sin(azimuth), np.cos(azimuth)
    return vec(span * sin, height, center + cos * np.where(cos > 0, front, back))


def outline(flow, plane, t, u):
    center = base(flow, plane)
    ds, da = 0.01 * np.eye(2)
    n = unit(
        np.cross(
            base(flow, plane + ds) - base(flow, plane - ds),
            base(flow, plane + da) - base(flow, plane - da),
        )
    )
    k = u * len(flow["shape"])
    height = np.interp(k, np.arange(len(flow["shape"])) + 0.5, flow["shape"])
    ridge = np.sin(k * np.pi) ** 2
    rise = ridge * height * smooth(0.0, 0.066, t) * (1 - 0.97 * smooth(0.81, 0.985, t))
    seam = (1 + 0.9 * smooth(0.4, 0.69, u)) * (1.0 - smooth(0.0, 0.058, t))
    p = center + n * (rise - seam)[..., None]
    p[t == 0, 0] = 0.0
    value = 0.988 - 0.027 * smooth(166, 405, p[:, 1]) + 0.014 * np.cos(k * 2 + 3 * t)
    value *= 0.92 + 0.08 * smooth(0, 0.04, t)
    return p, value


def grid_rows(counts):
    t = np.linspace(0, 1, len(counts))
    t = 1 - (1 - t) ** 1.28
    u = np.concatenate([np.linspace(0, 1, n + 1) for n in counts])
    v = np.repeat(t, np.add(counts, 1))
    return u, v, t


def cap(flow, high, base_color, field=None, skin=None):
    bands = len(flow["shape"])
    counts = (
        np.repeat([6, 5, 4, 3, 2, 1], [20, 5, 5, 4, 3, 2])
        if high
        else np.repeat([3, 2, 1], [11, 5, 2])
    )
    counts *= bands
    u, v, t = grid_rows(counts)
    coords = chart(flow, np.linspace(0, 1, 512), t, field)
    start = np.repeat(np.arange(len(counts)), counts + 1)
    plane = CubicSpline(np.linspace(0, 1, 512), coords, axis=1)(u)[start, np.arange(len(u))]
    p, value = outline(flow, plane, v, u)
    uv = np.c_[u, v]
    rgb = np.asarray(base_color) * value[:, None] * [1.04, 1.10, 1.11]
    q, tri = course(counts)
    edge = np.r_[0, np.cumsum(counts + 1)]
    along = np.r_[edge[:-2], np.arange(edge[-2], edge[-1]), edge[-2:0:-1] - 1]
    # The part is a shared edge in both the working mesh and the GLB.
    if skin is not None:
        p, rgb, uv, q, tri, follow = hairline(flow["line"], skin, along, high, p, rgb, uv, q, tri)
    keep = uv[:, 1] > 0
    other = np.arange(len(p))
    other[keep] = np.arange(len(p), len(p) + keep.sum())
    p = np.vstack([p, p[keep] * [-1, 1, 1]])
    rgb = np.vstack([rgb, rgb[keep]])
    uv = np.vstack([uv, uv[keep] * [1, -1]])
    q = np.vstack([q, other[q[:, ::-1]]])
    tri = np.vstack([tri, other[tri[:, ::-1]]])
    out = Mesh(p, np.vstack([split(p, q, ()), tri]), rgb, uv=uv, pairs=len(q))
    if skin is not None:
        out.attrs["neck"] = np.r_[follow, follow[keep]]
    return out


def hairline(line, skin, edge, high, p, rgb, uv, q, tri):
    """Roll the open edge under to a continuous buried root."""
    from scipy.interpolate import PchipInterpolator

    border = p[edge]
    x, y, z = border.T
    radius = np.hypot(x, z)
    theta = np.arctan2(x, z)
    line = np.asarray(line, float)
    if line.shape[1] == 4:
        line = np.column_stack([line, np.zeros(len(line))])
    root, turn, cant, taper = PchipInterpolator(line[:, 0], line[:, 1:])(np.degrees(theta)).T
    seat = theta + np.radians(cant)
    direction = vec(np.sin(seat), 0, np.cos(seat))
    buried = Surface([skin]).project(vec(0, root, 0), direction, 270.0)
    anchor = (buried * direction).sum(1) - 5
    if np.any(anchor >= radius):
        raise ValueError(
            f"Skin breaks through hairline at {np.round(np.degrees(theta[anchor >= radius]), 1)}"
        )
    length = np.hypot(radius - anchor, root - y) + turn * 0.5
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(border, axis=0), axis=1))]
    stride = np.gradient(arc)
    width = np.maximum(stride * (radius + anchor) / (2 * radius), 2.5 if high else 5.0)
    # Match each pair of adjacent courses by progress along their common arc.
    resolution = 11.0 if high else 26.0
    segments = np.rint(
        np.clip(length / np.sqrt(resolution * width), 2 if high else 1, 20 if high else 9)
    ).astype(int)
    lo = np.repeat(np.arange(len(edge)), segments)
    fr = np.concatenate([np.arange(1, n + 1) / n for n in segments])
    # Shorten the inward steps as the courses converge under the knot.
    h = np.maximum(0.2, anchor[lo] / radius[lo])
    a = (fr * 0.3 + 0.7 * (1 - h**fr) / (1 - h)) ** 0.65
    r = radius[lo] - (radius - anchor)[lo] * (1 - np.cos(a * np.pi * 0.5))
    yy = y[lo] + (root - y)[lo] * smooth(0, 1, a) + turn[lo] * np.sin(a * np.pi)
    # The broad fold peaks halfway around the turn. Delay the second peak
    # to 89% of the arc, close to the neck rather than under the back of the head.
    yy += taper[lo] * np.sin(np.pi * a**6)
    angle = theta[lo] + np.radians(cant[lo]) * smooth(0.28, 1.0, a)
    xyz = vec(r * np.sin(angle), yy, r * np.cos(angle))
    xyz[(lo == 0) | (lo == len(edge) - 1), 0] = 0.0
    inward = rgb[edge][lo] * (1 - 0.25 * a[:, None])
    u, v = uv[edge][lo].T
    out = vec(u + 0.078 * a * (2 * u - 1), v * (1 + 0.19 * a))
    a0, b0 = course(segments)
    first = np.r_[0, np.cumsum(1 + segments[:-1])]
    ids = np.full(len(lo) + len(edge), -1, int)
    ids[first] = edge
    ids[ids < 0] = np.arange(len(p), len(p) + len(lo))
    return (
        np.vstack([p, xyz]),
        np.vstack([rgb, inward]),
        np.vstack([uv, out]),
        np.vstack([q, ids[a0[:, ::-1]]]),
        np.vstack([tri, ids[b0[:, ::-1]]]),
        np.r_[np.zeros(len(p)), smooth(0.3, 0.98, a)],
    )
