"""Plan the lower border from continuous free courses without building a mesh."""

import numpy as np
from scipy.optimize import least_squares
from core.mesh import smooth
from .hair import Meridian, release_angle


def plan_ends(plan, observations):
    head = Meridian(plan)
    summaries = {}
    for key in ("fringe", "rearEdge"):
        if key not in observations:
            continue
        front = key == "fringe"
        x, goal = np.array(observations[key], float).T
        # Project both returning edges. At each cross section use the
        # furthest visible end. Different branches compete for a given ray.
        lines = []
        control = []
        for k, (role, fork, *tips) in enumerate(plan["locks"]):
            if k in head.ribbons:
                continue
            if (role == "front") != front or role == "hairline":
                continue
            shares = np.r_[0.0, np.cumsum([tip[0] for tip in tips])]
            shares /= shares[-1]
            for j, tip in enumerate(tips):
                _, end, turn, radial, bow = tip
                t = np.linspace(0, 1, 48)[:, None]
                y = fork + (end - fork) * t
                a, b = shares[j : j + 2]
                u = np.array([[a, a, b, b]])
                l, r = head.span(y, k)
                remain = head.remaining(t)
                angle = release_angle(l, r, u, (a + b) / 2, t, remain, turn, bow)
                if not front and np.all(np.cos(angle) > 0):
                    continue
                c = np.clip((head.equator - y) / head.height, 0, 1)
                ring = np.sqrt(1 - c * c)
                w = head.profile(y.clip(head.equator, head.bottom))[..., 0]
                ridge = np.sin(np.pi * u) * (1 - smooth(0, 0.82, t))
                skin = (0.6 + 1.65 * ridge) * [-1, 1, -1, 1]
                offset = (
                    head.start + head.lift[k] * ridge + 4.6 * (0.5 - u) + skin
                ) * ring * remain + radial * t * t * (2 - t)
                if head.continuous:
                    relief = np.sin(np.pi * u) ** 2 * (1 - smooth(0, 0.82, t))
                    skin = (0.48 + 0.92 * relief) * [-1, 1, -1, 1]
                    offset = (
                        (head.start + head.lift[k] * relief) * ring + skin
                    ) * ring * remain + radial * t * t * (2 - t)
                values = np.broadcast_arrays(
                    angle,
                    np.radians(16 * t * t * (1 - t) ** 2),
                    ring * (w + offset),
                    head.part[0] * (1 - smooth(0, 1, ring)),
                    y - offset * c,
                )
                lines.append(np.stack(values))
                control.append(tip)
        if not lines:
            continue
        angle, gain, radius, shift, y = np.stack(lines, axis=1)

        def projected(d):
            a = angle + gain * d[:, None, None]
            u = shift + np.sin(a) * radius
            m = (np.cos(a) > 0) == front
            x0 = u[:, :-1, :, None]
            x1 = u[:, 1:, :, None]
            ok = ((x0 <= x) & (x1 >= x) | (x1 <= x) & (x0 >= x)) & m[:, 1:, :, None]
            rows, i, j, q = np.nonzero(ok)
            t0 = u[rows, i, j]
            t1 = u[rows, i + 1, j]
            weight = np.divide(
                x[q] - t0, t1 - t0, out=np.zeros_like(t0), where=t1 != t0
            )
            edge = np.full_like(goal, -np.inf)
            np.maximum.at(
                edge, q, (1 - weight) * y[rows, i, j] + weight * y[rows, i + 1, j]
            )
            return edge

        initial = np.zeros(len(control))
        before = projected(initial)
        visible = np.isfinite(before)
        if not visible.any():
            continue

        def error(d):
            a = projected(d)[visible] - goal[visible]
            return np.r_[np.where(np.isfinite(a), a, -200), d * 1.6]

        result = least_squares(
            error, initial, loss="soft_l1", f_scale=6, bounds=(-4, 4), max_nfev=20
        )
        after = projected(result.x)

        def score(p):
            return float(np.abs(p[visible] - goal[visible]).mean())

        if score(after) < score(before):
            for tip, d in zip(control, result.x):
                tip[4] = float(tip[4] + d)
        else:
            after = before
        summaries[key] = dict(
            before=round(score(before), 3),
            after=round(score(after), 3),
            rays=int(visible.sum()),
            missing=x[~visible].tolist(),
        )
    return summaries
