"""Terminate a continuous head-to-shoulder quad net on an existing collar loop."""

import numpy as np


def collar(quads, points, height):
    """Remove entire courses from the lowest boundary, never clip triangles."""
    q = np.asarray(quads)
    oriented = np.stack([q, np.roll(q, -1, axis=1)], axis=2).reshape(-1, 2)
    _, ids, count = np.unique(
        np.sort(oriented), axis=0, return_index=True, return_counts=True
    )
    edges = oriented[ids[count == 1]]
    forward = dict(edges)
    rim = [edges[np.argmax(points[edges[:, 0], 1]), 0]]
    while forward[rim[-1]] != rim[0]:
        rim.append(forward[rim[-1]])
        if len(rim) > len(edges):
            raise ValueError("Invalid collar boundary")
    rim = np.array(rim)
    keep = np.ones(len(q), bool)
    while np.median(points[rim, 1]) > height:
        touched = keep & np.any(np.isin(q, rim), axis=1)
        strip = q[touched]
        # Exactly one outside edge per removed quad. Opposite edge
        # has the reverse orientation on the surviving surface.
        across = {}
        for a, b, c, d in np.concatenate([np.roll(strip, k, axis=1) for k in range(4)]):
            across[a, b] = d
        if len(strip) != len(rim):
            raise ValueError("Collar entered a pole")
        other = np.array(
            [across[a, b] for a, b in zip(rim, np.roll(rim, -1), strict=True)]
        )
        if (
            len(np.unique(other)) != len(rim)
            or points[other, 1].mean() >= points[rim, 1].mean()
        ):
            raise ValueError("Ambiguous cervical course")
        keep[touched] = False
        rim = other
    return keep, rim


def mount(skin, height, base_joint=0):
    keep, rim = collar(skin.quads, skin.p, height)
    # Preserve the diagonals selected on the complete speech and blink family.
    pairs = skin.f.reshape(-1, 6)
    if not np.isin(pairs, np.arange(len(skin.p))).all() or not (
        (pairs[:, :, None] == skin.quads[:, None, :]).any(1).all()
    ):
        raise ValueError("Expected triangulation in working-quad order")
    used, inv = np.unique(skin.quads[keep], return_inverse=True)
    skin.quads = inv.reshape(-1, 4)
    skin.f = np.searchsorted(used, pairs[keep]).reshape(-1, 3)
    rim = np.searchsorted(used, rim)
    skin.p = skin.p[used]
    skin.n = None
    for attr in ("uv", "rgb"):
        v = getattr(skin, attr)
        if v is not None:
            setattr(skin, attr, v[used])
    for values in [skin.attrs, skin.morph]:
        for k in values:
            values[k] = values[k][used]
    # Flatten only the end of the neck. Carry every jaw pose to the same
    # planar ring and blend to the base bone with zero endpoint derivatives.
    p = skin.p
    y = np.mean(p[rim, 1])
    span = 0.26 * np.ptp(p[rim, 0])
    radius = np.linalg.norm(p[:, [0, 2]] - p[rim][:, [0, 2]].mean(0), axis=1)
    d = np.clip((y - p[:, 1]) / span, 0, 1)
    t = d**3 * (10 - 15 * d + 6 * d * d)
    t[radius > 2 * radius[rim].max()] = 1
    t[rim] = 0
    # Remove the circumferential variation, without collapsing the next rings.
    theta = np.arctan2(p[:, 0], p[:, 2] - p[rim, 2].mean())
    offset = np.interp(theta, theta[rim], p[rim, 1] - y, period=2 * np.pi)
    p[:, 1] -= offset * (1 - t)
    for delta in skin.morph.values():
        delta *= t[:, None]
    ids, weights = (skin.attrs[k] for k in ("joints", "weights"))
    if not (ids[:, 0] == base_joint).all():
        raise ValueError("Expected the first influence to be the attachment bone")
    weights *= t[:, None]
    weights[:, 0] += 1 - t
    return rim
