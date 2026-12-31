"""Conservative clothing contact for pendulums with a joint on the skull.

A separating plane is a certificate for every point of both triangle
unions, including the interiors. Separation may fail for disjoint meshes.
"""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..mesh import BASIS, unit


def extreme(points):
    return points[np.unique(ConvexHull(points).simplices)]


def planes():
    # Any sampled direction can prove clearance. Missing a direction only
    # makes us move too far. Search the upward hemisphere of the garment.
    elevation = np.radians(np.arange(10, 91, 10))
    count = np.maximum(1, np.rint(np.sin(elevation) * 30)).astype(int)
    az = np.concatenate([np.arange(n) * 2 * np.pi / n for n in count])
    a = np.repeat(elevation, count)
    return np.vstack(
        [[0, 1, 0], np.column_stack([np.sin(a) * np.cos(az), np.cos(a), np.sin(a) * np.sin(az)])]
    )


class Swing:
    def __init__(self, meshes, joints, attachments, names):
        self.rest = {name: np.asarray(pos) * BASIS for name, _, pos in joints}

        def hull(name):
            pts = np.vstack([meshes[k].p for k, parent in attachments.items() if parent == name])
            return extreme(pts * BASIS) - self.rest[name]

        self.arms = {k: hull(k) for k in names}
        self.normals = planes()
        self.wall = (self.normals @ (hull("Chest") + self.rest["Chest"]).T).max(axis=1)

    @classmethod
    def from_model(cls, model, rig):
        return cls(model.meshes, rig["joints"], model.attachments, model.recipe["swings"])

    @classmethod
    def from_delivery(cls, packet, meshes, names):
        (rig,) = packet.doc["skins"]
        labels = [packet.doc["nodes"][i]["name"] for i in rig["joints"]]
        attachments = {}
        for key, m in meshes.items():
            live = np.unique(m.attrs["joints"][m.attrs["weights"] > 0])
            if len(live) == 1 and labels[live[0]] in {"Chest", *names}:
                if m.morph:
                    raise ValueError("Swing proof requires rigid parts")
                attachments[key] = labels[live[0]]
        bind = packet.array(rig["inverseBindMatrices"]).reshape(-1, 4, 4)
        p = packet.profile["origin"] - bind[:, 3, :3] * BASIS / packet.profile["scale"]
        joints = [(name, None, point) for name, point in zip(labels, p, strict=True)]
        return cls(meshes, joints, attachments, names)

    def clearance(self, name, pivot, rotations):
        # For each time step, choose the plane with the largest separation.
        arm = self.arms[name]
        result = []
        for start in range(0, len(rotations), 48):
            s = slice(start, start + 48)
            offset = pivot[s] @ self.normals.T - self.wall
            axes = self.normals @ rotations[s]
            gap = (axes @ arm.T).min(axis=2) + offset
            result.append(gap)
        return np.concatenate(result)

    def adjust(self, clip, name, axis, *, margin, limit, ease):
        neck = Rotation.from_quat(clip.rotations["Neck"])
        head = neck * Rotation.from_quat(clip.rotations["Head"])
        free = Rotation.from_quat(clip.rotations[name])
        p = self.rest
        pivot = p["Neck"] + neck.apply(p["Head"] - p["Neck"]) + head.apply(p[name] - p["Head"])
        direction = unit(np.asarray(axis))

        def motion(indices, angles):
            lift = Rotation.from_rotvec(np.radians(angles[:, None]) * direction)
            return lift * free[indices]

        def gap(indices, angles):
            matrix = (head[indices] * motion(indices, angles)).as_matrix()
            return self.clearance(name, pivot[indices], matrix).max(axis=1)

        t = clip.time
        all_keys = np.arange(len(t))
        angles = np.zeros(len(t))
        initial = gap(all_keys, angles)
        active = np.where(initial < margin)[0]
        if len(active):
            lo = angles[active]
            hi = lo + limit
            for _ in range(10):
                mid = (lo + hi) / 2
                good = gap(active, mid) >= margin
                hi = np.where(good, mid, hi)
                lo = np.where(good, lo, mid)
            # Anticipate contact and release over time without reducing the
            # required angle at the point of contact. Respect loop boundaries.
            x = t[active]
            if clip.score["loop"]:
                x = np.concatenate([x - t[-1], x, x + t[-1]])
                hi = np.tile(hi, 3)
            for i in range(0, len(t), 128):
                keys = t[i : i + 128]
                # Beyond 28 widths the double-precision exponential is zero.
                left, right = np.searchsorted(x, [keys[0] - 28 * ease, keys[-1] + 28 * ease])
                dt = keys[:, None] - x[left:right]
                ramp = hi[left:right] * np.exp(-((dt / ease) ** 2))
                angles[i : i + 128] = ramp.max(axis=1, initial=0.0)
            clip.rotations[name] = motion(all_keys, angles).as_quat()
            final = gap(all_keys, angles)
        else:
            final = initial
        i = int(np.argmin(final))
        return {
            "before": float(initial.min()),
            "after": float(final[i]),
            "time": float(t[i]),
            "pressure": len(active),
            "peak": float(angles.max()),
        }

    def fit(self, clip, rules):
        return {name: self.adjust(clip, name, **rules[name]) for name in self.arms}

    def bound(self, take, name):
        """Lower bound on separation *between* stored samples.

        For glTF LINEAR rotation tracks each local slerp is constant speed on
        its interval. Unit interval angular increment a bounds ||R'|| by a
        and ||R''|| by a^2. The product rule gives (a+b)^2 for two joints.
        The maximum deviation from a chord is bounded by ||x''||/8.
        """
        chest = take.frame[:, take.joints.index("Chest")]
        arm = take.frame[:, take.joints.index(name)]
        inv = chest[:, :, :3].transpose(0, 2, 1)
        pose = arm.copy()
        pose[:, :, 3] -= chest[:, :, 3]
        pose = inv @ pose
        rotation = pose[:, :, :3] * BASIS[None, :, None] * BASIS[None, None, :]
        pivot = rotation @ self.rest[name] + pose[:, :, 3] * BASIS
        gaps = self.clearance(name, pivot, rotation)

        def angle(key):
            v = take.rotation[key]
            return Rotation.from_matrix(v[1:] @ v[:-1].transpose(0, 2, 1)).magnitude()

        n = angle("Neck")
        h = n + angle("Head")
        s = h + angle(name)
        p = self.rest
        acceleration = n * n * np.linalg.norm(p["Head"] - p["Neck"])
        acceleration += h * h * np.linalg.norm(p[name] - p["Head"])
        acceleration += s * s * np.linalg.norm(self.arms[name], axis=1).max()
        common = np.minimum(gaps[:-1], gaps[1:]).max(1)
        guaranteed = common - acceleration / 8
        i = int(guaranteed.argmin())
        return {
            "interval": take.time[i : i + 2].tolist(),
            "atKeys": float(gaps.max(1).min()),
            "between": float(guaranteed[i]),
            "deviation": float(acceleration[i] / 8),
        }
