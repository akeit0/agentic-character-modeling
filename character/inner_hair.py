"""Staggered locks from the occiput to the free span behind the ears."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates

from core.groom.elastic import sweep_path
from core.mesh import Mesh, course, smooth, split


def nape(spec, support, color, high):
    """Each inner lock is a closed, tapered sweep with an independent end."""
    sides = 16 if high else 10
    phi = np.arange(sides) * (2 * np.pi / sides)
    for row, layer in enumerate(spec["layers"]):
        start, end = np.radians(layer["arc"])
        heights = layer["ends"]
        step = (end - start) / len(heights)
        h, near, back = np.array(layer["reach"], float).T
        radii = CubicSpline(h, np.c_[near, back], bc_type="natural")
        for j, tip in enumerate(heights):
            axis = start + (j + 0.5) * step
            rear = smooth(0.5, 0.96, -np.cos(axis))
            entry = spec["earStart"] + rear * (spec["start"] - spec["earStart"])
            if not (
                0 < step < np.pi / 2
                and h[0] <= entry < tip <= h[-1]
                and layer["half"] > 0
            ):
                raise ValueError("Invalid rear lock extent")
            t = np.linspace(0, 1, max(20, int((tip - entry) / (4 if high else 7))))[
                :, None
            ]
            y = entry + (tip - entry) * t
            # Sweep towards the sides, alternating the free arc at each fork.
            turn = np.sin(axis) * 0.12 + 0.34 * np.sin(j * 2.39 + row)
            # Start behind the pinna, fan out under it and follow
            # the free arc of this section near the ends.
            sweep = smooth(spec["earStart"], spec["release"], y)
            base = np.pi + (axis - np.pi) * 0.66
            az = (
                base
                + (axis - base) * sweep
                + step * turn * (t * t + 0.72 * np.sin(np.pi * t) * t)
            )
            if spec.get("flowLength"):
                az = sweep_path(az, tip - entry, spec["flowLength"])
            fullness = (1 - (1 - t) ** 8) ** 0.62 * (
                1 - t ** (5.7 + 1.95 * np.sin(2.51 * j + row))
            ) ** 1.4
            theta = az + (0.46 + 0.29 * sweep) * step * fullness * np.cos(phi)
            half = layer["half"] * fullness * (0.69 + 0.31 * rear)
            r = radii(y[:, 0])
            path = ((1 - rear) * r[:, 0] + rear * r[:, 1])[:, None]
            # The inner face of each row follows the prior row below
            # the widest part of the skull, where the bob turns inward.
            # A whole station moves together, keeping the cross section
            # rounded when the inner rail clears the back of the pinna.
            floor = map_coordinates(
                support.radius,
                [np.broadcast_to(y, theta.shape), np.degrees(theta) % 360],
                order=1,
                mode="grid-wrap",
            )
            obstacle = floor.max(axis=1, keepdims=True) + spec["padding"] + half
            track = np.logaddexp(path * 0.45, obstacle * 0.45) / 0.45
            # Seat the roots against the shared scalp envelope before
            # the layers fan out into the free volume.
            axis_radius = obstacle + smooth(0, 0.38, t) * (track - obstacle)
            if spec.get("flowLength"):
                axis_radius = np.maximum(
                    obstacle, sweep_path(axis_radius, tip - entry, spec["flowLength"])
                )
            radius = axis_radius + half * np.sin(phi)
            p = np.stack(
                [
                    radius * np.sin(theta),
                    np.broadcast_to(y, theta.shape),
                    radius * np.cos(theta),
                ],
                -1,
            )

            def flatten(a):
                return np.concatenate(
                    [a[0, :1], a[1:-1].reshape(-1, a.shape[-1]), a[-1, :1]]
                )

            points = flatten(p)
            uv = flatten(np.stack(np.broadcast_arrays((1 + np.cos(phi)) * 0.5, t), -1))
            tone = layer["tint"] * (0.91 + 0.08 * np.sin(phi) + 0.055 * t)
            rgb = flatten(tone[..., None] * color)
            q, tri = course([0] + [sides] * (len(y) - 2) + [0], cut=False)
            f = np.vstack([split(points, q, ()), tri])
            a, b, c = points[f].transpose(1, 0, 2)
            if np.sum(a * np.cross(b, c)) > 0:
                f = np.vstack([split(points, q[:, ::-1], ()), tri[:, ::-1]])
            mesh = Mesh(points, f, rgb, uv=uv, pairs=len(q))
            ids = np.arange(1, len(points) - 1).reshape(-1, sides)
            tip_record = {
                "pole": len(points) - 1,
                "rows": ids[[0, len(ids) // 2, -1], : sides // 2 + 1].tolist(),
            }
            yield (
                mesh,
                {
                    "root": 0,
                    "forkY": float(entry),
                    "junctions": [],
                    "tips": [tip_record],
                },
            )
