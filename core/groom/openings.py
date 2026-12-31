"""Locate daylight passing through the planned solid mass of a hairstyle.

Sample the actual delivery triangles. The artist selects which parts are
intended to overlap and the vertical interval, in eye-to-chin units.
Separate flyaways or gaps designed into bangs are not a failure.
"""

import numpy as np

from ..face.silhouette import Surface


def windows(scene, yaw, x, y):
    """Return the lengths and locations of complete empty runs in each row."""
    inside = np.isfinite(scene.hit(x[None, :], y[:, None], yaw))
    hole = (
        ~inside
        & np.maximum.accumulate(inside, axis=1)
        & np.maximum.accumulate(inside[:, ::-1], axis=1)[:, ::-1]
    )
    left, right = np.where(np.diff(hole, axis=1))
    if not len(right):
        return np.empty((0, 3))
    start = right[::2]
    stop = right[1::2]
    pitch = x[1] - x[0]
    return np.column_stack([x[start] + pitch / 2, y[left[::2]], (stop - start) * pitch])


def boundaries(scene, meshes, solid, locks):
    """Identify both occupied samples next to the widest gap, in camera order."""
    from ..face.shapes import labels

    names = {}
    for key, item in locks.items():
        part, i = item["part"], item["island"]
        names[part, i] = key
        if item["mirror"]:
            names[part, i + 1] = key + " (mirror)"
    groups = {k: labels(meshes[k]) for k in solid if any(s[0] == k for s in names)}

    def identify(angle, gap, step):
        x, y, width = gap
        start, direction = scene.rays([x - step / 2, x + width + step / 2], y, angle)
        hits = scene.scene.run(start, direction, output=1)
        pair = []
        for i, geometry in enumerate(hits["geomID"]):
            if geometry < 0:
                # A ray exactly on an edge may hit in only one batch.
                pair.append(None)
                continue
            part = solid[geometry]
            b = meshes[part]
            where = start[i] + direction[i] * hits["tfar"][i]
            hit = {"part": part, "xyz": where.astype(float).round(2).tolist()}
            if part in groups:
                triangle = b.f[hits["primID"][i]]
                hit["lock"] = names[part, groups[part][triangle[0]]]
                hit["station"] = float(
                    np.average(
                        b.uv[triangle, 1],
                        weights=[1.0 - hits["u"][i] - hits["v"][i], hits["u"][i], hits["v"][i]],
                    )
                )
            pair.append(hit)
        return pair

    return identify


def check(meshes, marks, config, locks=None):
    anchor = np.array([marks["pupilL"], marks["pupilR"]]).mean(0)
    height = marks["chin"][1] - anchor[1]
    step = height / 240
    interval = anchor[1] + np.array(config["span"]) * height
    if interval[1] <= interval[0] or step <= 0:
        raise ValueError("Empty hair inspection interval")
    y = np.arange(*interval, step)
    parts = [meshes[k] for k in config["solid"]]
    scene = Surface(parts)
    identify = boundaries(scene, meshes, config["solid"], locks or {})
    report = []
    # Each orthographic silhouette also describes its opposite camera.
    for a in np.arange(45, 136, 3):
        theta = np.deg2rad(a)
        u = np.array([np.cos(theta), 0.0, -np.sin(theta)])
        # Front half, relative to the centre of the head under the eyes.
        x = np.arange(min(np.min(m.p @ u) for m in parts) - step, 0, step)
        gaps = windows(scene, a, x, y)
        largest = gaps[gaps[:, 2].argmax()] if len(gaps) else None
        report.append(
            {
                "angle": int(a),
                "area": float(step * gaps[:, 2].sum()),
                "width": float(gaps[:, 2].max(initial=0.0)),
                "at": largest[:2].tolist() if len(gaps) else None,
                "borders": identify(a, largest, step) if len(gaps) else [],
            }
        )
    return {"step": float(step), "views": report}
