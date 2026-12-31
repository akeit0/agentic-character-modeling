"""Count separate, visible occluding edges below the mouth, in object units.

A smooth concavity can produce two ink lines without any self intersection.
Evaluate both one-sided depths at actual projected edges, independent of DPI.
"""

import numpy as np

from ..reference import axes
from .mandibular import submental


def floor(mesh, chin, height):
    """Locate the apex and the return dynamically, in the rest surface.

    The anchor moves with one triangle, not with a neighbourhood whose
    vertex count and spacing change with the topology. Use the turning
    point of the sagittal profile to distinguish the neck overlap.
    """
    depths = chin[2] + height * np.linspace(-0.72, 0.0, 181)
    row, ids, weights = submental(mesh, np.c_[depths, np.full_like(depths, chin[1])])
    if len(row) < 3 or row[-1] != len(depths) - 1:
        raise ValueError("Missing chin or underside")
    y = (mesh.p[ids, 1] * weights).sum(1)
    posterior = depths[row] < chin[2] - 0.1 * height
    if not posterior.any():
        raise ValueError("Missing jaw return")
    turn = np.argmin(np.where(posterior, y, np.inf))
    return ids[-1], weights[-1], float(depths[row[turn]])


class Jaw:
    def __init__(self, mesh, marks, height, columns=131):
        p, f = mesh.p, mesh.f
        self.triangles = f
        self.mesh = mesh
        edges = np.stack((f, np.roll(f, -1, 1)), 2).reshape(-1, 2)
        keys = np.sort(edges, 1)
        key = keys[:, 0] * np.int64(len(p)) + keys[:, 1]
        order = np.argsort(key)
        linked = np.nonzero(np.diff(key[order]) == 0)[0]
        # Boundary edges of the actual mouth do not have a twin.
        self.twins = order[linked[:, None] + [0, 1]]
        self.edges = edges
        self.height = height
        self.columns = np.linspace(-0.305, 0.305, columns) * height
        self.chin = np.asarray(marks["chin"])
        self.anchor, self.weights, self.turn = floor(mesh, self.chin, height)

    def audit(self, key, yaw, pitch=0, step=0.065, separate=0.001):
        m = self.mesh
        R = axes(yaw, pitch)
        p = m.p + m.morph.get(key, 0)
        origin = self.weights @ p[self.anchor]
        scale = self.height
        q = (p - origin) @ R.T
        f = self.triangles
        tri = q[f]
        a, b, c = tri.transpose(1, 0, 2)
        front = np.cross(b - a, c - a)[:, 2] < -1e-10
        u, v = self.twins.T
        edges = self.edges[
            np.r_[u[front[u // 3] & ~front[v // 3]], v[front[v // 3] & ~front[u // 3]]]
        ]
        # A foreground triangle whose bottom edge runs left to right ends here.
        A, B = q[edges].transpose(1, 0, 2)
        lo, hi = np.searchsorted(self.columns, np.stack([A[:, 0], B[:, 0]]))
        span = np.maximum(hi - lo, 0)
        e = np.repeat(np.arange(len(A)), span)
        k = np.arange(len(e)) + np.repeat(lo - np.cumsum(span) + span, span)
        t = (self.columns[k] - A[e, 0]) / (B[e, 0] - A[e, 0])
        point = A[e] + (B[e] - A[e]) * t[:, None]
        xyz = point @ R
        # Select candidates only. All triangles still participate in visibility.
        keep = (
            (abs(xyz[:, 0]) < 0.57 * scale)
            & (xyz[:, 1] > -0.29 * scale)
            & (xyz[:, 1] < 0.07 * scale)
            & (xyz[:, 2] > -0.55 * scale)
        )
        point, k, e, t = [a[keep] for a in (point, k, e, t)]
        if not len(point):
            return {
                "columns": len(self.columns),
                "covered": 0,
                "multiple": 0,
                "maximum": 0,
                "examples": [],
                "ahead": {"multiple": 0, "maximum": 0.0, "examples": []},
            }
        xx, yy, zz = point.T
        eps = 1e-7 * scale
        above, below = layers(tri[front], xx, yy, eps)
        keep = (abs(zz - above) < 0.001 * scale) & (zz - below >= step * scale)
        chosen = np.flatnonzero(keep)
        order = chosen[np.lexsort((yy[keep], k[keep]))]
        indices = []
        for i in order:
            if not indices or k[i] != k[indices[-1]] or yy[i] - yy[indices[-1]] >= separate * scale:
                indices.append(i)
        samples = np.asarray(indices, dtype=int)
        # Rest depth of the very same material points, including at
        # maximum jaw opening. Retain the overall measurement as well.
        z = m.p[edges[e], 2]
        rest = z[:, 0] + t * (z[:, 1] - z[:, 0])

        def widths(rows):
            counts = np.bincount(k[rows], minlength=len(self.columns))
            multiple = np.flatnonzero(counts > 1)
            widest = 0.0
            examples = []
            for col in multiple:
                ids = rows[k[rows] == col]
                gap = float(np.ptp(yy[ids]))
                if gap > widest:
                    widest = gap
                    examples = [
                        {
                            "x": float(self.columns[col]),
                            "p": (point[ids] @ R + origin).round(3).tolist(),
                            "edge": edges[e[ids]].tolist(),
                            "along": t[ids].round(4).tolist(),
                            "restZ": rest[ids].round(3).tolist(),
                        }
                    ]
            return {"multiple": len(multiple), "maximum": widest, "examples": examples}

        return {
            "columns": len(self.columns),
            "covered": len(np.unique(k[samples])),
            **widths(samples),
            "ahead": widths(samples[rest[samples] >= self.turn]),
        }


def layers(tri, x, y, eps):
    """Depth of the foremost visible skin immediately above and below each point."""
    lo = tri.min(1)
    hi = tri.max(1)
    results = []
    for sign in [-1, 1]:
        v = y + sign * eps
        i, j = np.where(
            (x[:, None] >= lo[:, 0])
            & (x[:, None] <= hi[:, 0])
            & (v[:, None] >= lo[:, 1])
            & (v[:, None] <= hi[:, 1])
        )
        a, b, c = tri[j].transpose(1, 0, 2)
        b, c = b - a, c - a
        u, w = x[i] - a[:, 0], v[i] - a[:, 1]
        area = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        left = (u * c[:, 1] - w * c[:, 0]) / area
        right = (w * b[:, 0] - u * b[:, 1]) / area
        inside = (np.minimum(left, right) >= -1e-10) & (left + right <= 1 + 1e-10)
        depth = a[:, 2] + left * b[:, 2] + right * c[:, 2]
        z = np.full(len(x), -np.inf)
        np.maximum.at(z, i[inside], depth[inside])
        results.append(z)
    return results


def sweep(path, poses, yaws, pitches, columns):
    """Audit the exported, triangulated skin without rebuilding a character."""
    from ..delivery import Packet

    glb = Packet(path)
    skin = glb.meshes()["Skin"]
    marks = glb.profile["marks"]
    height = marks["chin"][1] - marks["pupilL"][1]
    jaw = Jaw(skin, marks, height, columns=columns)
    results = {}
    for pose in poses:
        key = "" if pose == "rest" else pose
        if key and key not in skin.morph:
            raise ValueError(f"No skin key {key}")
        cases = [
            {"yaw": yaw, "pitch": pitch, **jaw.audit(key, yaw, pitch)}
            for yaw in yaws
            for pitch in pitches
        ]
        peak = max(cases, key=lambda x: x["ahead"]["maximum"])
        results[pose] = {
            "turnDepth": jaw.turn,
            "ahead": {
                "multiple": sum(x["ahead"]["multiple"] for x in cases),
                "worst": {"yaw": peak["yaw"], "pitch": peak["pitch"], **peak["ahead"]},
            },
            "views": len(cases),
            "multiple": sum(x["multiple"] for x in cases),
            "worst": max(cases, key=lambda x: x["maximum"]),
        }
    return results


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("--poses", nargs="+", default=["rest", "happy", "laugh"])
    parser.add_argument(
        "--yaw", nargs=3, type=int, metavar=("START", "STOP", "STEP"), default=[35, 76, 2]
    )
    parser.add_argument(
        "--pitch", nargs=3, type=int, metavar=("START", "STOP", "STEP"), default=[0, 31, 4]
    )
    parser.add_argument("--columns", type=int, default=161)
    args = parser.parse_args()
    if args.columns < 2 or any(not v[2] or not range(*v) for v in (args.yaw, args.pitch)):
        parser.error("Need at least two columns and non-empty angle ranges")
    report = sweep(args.glb, args.poses, range(*args.yaw), range(*args.pitch), args.columns)
    print(json.dumps(report, indent=2, allow_nan=False))
