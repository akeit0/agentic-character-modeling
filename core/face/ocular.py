"""Measure pupil travel in units of visible aperture and test lid occlusion."""

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.spatial.transform import Rotation

from ..mesh import unit


class Rays:
    def __init__(self, center, xy, axes):
        normal = axes[2]
        self.origin = (xy @ axes[:2] + center + normal * 250).astype("f")
        self.ray = np.broadcast_to(-normal, self.origin.shape).astype("f")

    def depth(self, geometry):
        scene = EmbreeScene()
        _pieces = [TriangleMesh(scene, p.astype("f"), f.astype("i")) for p, f in geometry]
        return scene.run(self.origin, self.ray, query="DISTANCE")


class Plate(Rays):
    def __init__(self, center, width, height, interval, angle=0, elevation=0):
        # A plate on each eye. Test the front of the actual surface, not
        # the centroid of a painted region, which moves during occlusion.
        from ..reference import axes

        self.xy = np.stack(
            np.meshgrid(
                np.arange(-width / 2, width / 2, interval) + 0.5 * interval,
                np.arange(-height / 2, height / 2, interval) + 0.5 * interval,
            ),
            -1,
        ).reshape(-1, 2)
        super().__init__(center, self.xy, axes(angle, -elevation))


def eye_axis(socket, dx, dy):
    # The neutral sightline isn't a radial normal from the fitted orbit.
    # Convert the desired *projected* travel into a point on that orbit.
    u, v, _ = socket["forward"]
    x = u + dx / socket["irisRadius"]
    y = v + dy / socket["irisRadius"]
    if x * x + y * y >= 1:
        raise ValueError("Eye travel exceeds the fitted sphere")
    return np.array([x, y, np.sqrt(1 - x * x - y * y)])


def tilt(points, socket, dx, dy):
    a = np.array(socket["forward"])
    b = eye_axis(socket, dx, dy)
    q = unit(np.r_[np.cross(a, b), 1 + a @ b])
    center = np.array(socket["center"])
    return Rotation.from_quat(q).apply(points - center) + center


def displaced(mesh, weights):
    p = mesh.p.copy()
    for k, v in weights.items():
        if k in mesh.morph:
            p += mesh.morph[k] * v
    return p, mesh.f


def test(m, socket, side, step=0.18, angle=0, elevation=0, stroke=None):
    iris = m["Iris" + side]
    shell = m["Sclera"]
    plate = Plate(iris.p[0], 96, 80, step, angle, elevation)
    # Reject the other side by object coordinates. At large yaw the
    # far eye can graze the rectangle used to measure the near eye.
    sign = 1 if side == "L" else -1
    own = shell.f[np.mean(shell.p[shell.f, 0], axis=1) * sign > 0]
    white = plate.depth([(shell.p, own)])
    dark = plate.depth([(iris.p, iris.f)])
    # Only triangles able to lie between the plate and the sphere.
    # A broad margin allows for the largest sampled eyelid movement.
    from ..mesh import Mesh

    active = []
    for k in ("Skin", "Kohl"):
        mesh = m[k]
        pts = mesh.p[mesh.f]
        keep = (
            (np.max(pts[:, :, 2], 1) > 42)
            & (np.min(pts[:, :, 1], 1) < iris.p[0, 1] + 85)
            & (np.max(pts[:, :, 1], 1) > iris.p[0, 1] - 100)
        )
        idx, f = np.unique(mesh.f[keep], return_inverse=True)
        active.append(
            Mesh(
                mesh.p[idx],
                f.reshape(-1, 3),
                None,
                {k: v[idx] for k, v in mesh.morph.items()},
            )
        )

    def lid(weights):
        return plate.depth([displaced(mesh, weights) for mesh in active])

    eye = np.minimum(white, dark)
    rest = lid({})
    hole = eye < rest
    visible = (dark < white) & hole
    span = np.ptp(plate.xy[hole], axis=0) + step
    travel = np.asarray(stroke)
    shutter = []
    for b in np.linspace(0, 1, 11 if angle == elevation == 0 else 2):
        d = lid({"Blink" + side: b, "Half" + side: 4 * b * (1 - b)})
        shutter.append(
            [
                b,
                float((eye < d).sum() / hole.sum()),
                float(((dark < d) & (dark < white)).sum() / visible.sum()),
            ]
        )
    result = {
        "step": step,
        "aperture": span.tolist(),
        "visibleIris": float(visible.sum() / hole.sum()),
        "closure": shutter,
    }
    if angle == elevation == 0:
        x, u, d = (span[[0, 1, 1]] * travel).tolist()
        result["travel"] = [x, u, d]
        result["directions"] = {}
        for key, dx, dy, follow in [
            ("Left", x, 0, {}),
            ("Right", -x, 0, {}),
            ("Up", 0, -u, {"LookUp" + side: 1}),
            ("Down", 0, d, {"LookDown" + side: 1}),
        ]:
            points = tilt(iris.p, socket, dx, dy)
            surface = plate.depth([(points, iris.f)])
            skin = lid(follow) if follow else rest
            ratio = ((surface < skin) & (surface < white)).sum() / (
                np.minimum(surface, white) < skin
            ).sum()
            result["directions"][key] = [
                *(points[0] - iris.p[0])[:2].tolist(),
                float(ratio),
            ]
    return result


def calibrate(m, sockets, stroke, step=0.32):
    out = {}
    for side in "LR":
        out[side] = test(m, sockets[side], side, step, stroke=stroke)
        out[side]["oblique"] = []
        for yaw, pitch in [(42, 0), (66, 0), (0, 20), (0, -20)]:
            row = test(
                m,
                sockets[side],
                side,
                step * 2.5,
                yaw if side == "L" else -yaw,
                pitch,
                stroke,
            )
            out[side]["oblique"].append([yaw, pitch, *row["closure"][-1][1:]])
    return out
