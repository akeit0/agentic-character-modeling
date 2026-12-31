"""Attach a fitted head without scaling a rotating iris into an ellipsoid."""

import numpy as np

from ..mesh import smooth


class Seat:
    def __init__(self, frame, sockets, chart):
        self.frame = frame
        self.centre = np.array(sockets["L"]["center"])
        self.r = sockets["L"]["radius"]
        self.low, self.high = np.array(chart.cfg["eye"]["rim"])[[0, -1], 0]
        self.bounds = np.array(chart.cfg["eye"]["rim"])[:, 1:3]
        self.y0 = self.bounds[:, 0].min()
        self.y1 = self.bounds[:, 1].max()

    def rigid(self, p):
        return self.frame.origin + self.frame.scale * p

    def __call__(self, p):
        if not len(p):
            return p.copy()
        u, y, z = p.T
        x = abs(u)
        d = (
            np.sqrt(
                (x - self.centre[0]) ** 2 + (y - self.centre[1]) ** 2 + (z - self.centre[2]) ** 2
            )
            - self.r
        )
        # A maximum of signed distances has gradient jumps at the
        # diagonal bisectors, which print as grooves on the cheek.
        margins = np.array(
            [self.low - x, x - self.high, self.y0 - y, y - self.y1, self.centre[2] + 16 - z, d - 5]
        )
        gap = np.sqrt(np.sum(np.maximum(0, margins) ** 2, axis=0))
        w = smooth(0.0, 0.4 * self.r, gap)[:, None]
        a = self.rigid(p)
        return a + w * (self.frame.position(p) - a)


def transfer(model, chart, frame, sockets):
    seat = Seat(frame, sockets, chart)
    for k, v in model.meshes.items():
        model.attachments[k] = (
            "Eye" + k[-1] if k.startswith("Iris") else ("neckBlend" if k == "Skin" else "Head")
        )
        if k.startswith(("Iris", "Overhang", "Sclera")):
            v.p = seat.rigid(v.p)
            v.morph = {name: d * frame.scale for name, d in v.morph.items()}
        else:
            v.deform(seat, chart.parents)
    for socket in sockets.values():
        socket["center"] = seat.rigid(np.array(socket["center"])).tolist()
        for k in ["radius", "irisRadius"]:
            socket[k] = float(frame.scale * socket[k])
    skin = model.meshes["Skin"]
    skin.p += frame.relax
    from .clearance import seal

    seal(skin, model.meshes["Kohl"], chart.rims)
    return np.percentile(np.linalg.norm(frame.relax, axis=1), [50, 95, 100]).tolist()
