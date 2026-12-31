"""Cross sections for a portrait bust and overlapping turns of its garment."""

import numpy as np

from ..mesh import Mesh, gaussian, smooth
from .meridians import table
from .shapes import grid


class Block:
    def __init__(self, recipe):
        self.spec = recipe
        self.section = table(recipe["body"]["rows"])
        self.bone = table(recipe["body"]["clavicle"])
        self.h = recipe["body"]["height"]

    def support(self, u, y, cloth=False):
        a = np.deg2rad(u)
        y = np.clip(y, self.spec["body"]["rows"][0][0], self.h + 5)
        w, center, front, back, power = self.section(y)
        x = w * np.sin(a)
        k = np.abs(x)
        v = np.abs(np.sin(a))
        rear = np.cos(a) > 0
        arc = np.sqrt(np.maximum(0, 1 - v**power))
        z = center + np.where(rear, back - center, front - center) * arc

        # Two overlapping volumes must have a common horizontal tangent
        # through the sternum. Reflecting the nearer lobe gives a V.
        distance, width, height = self.spec["body"]["rise"]
        combined = gaussian(x - distance, width) + gaussian(x + distance, width)
        # The added thickness tends to zero at the sides. Subtracting
        # a calibrated centre offset here can invert the sign laterally,
        # leaving a concave pocket along both the bust and its facing.
        rise = smooth(510, 632, y) * smooth(729, 657, y)
        valley = gaussian(x, 24.0)
        core = smooth(533, 602, y) * smooth(675, 614, y)
        relief = rise * height * combined - (0 if cloth else 1.18) * valley * core
        clavicle, amount = self.bone(np.minimum(k, 169))
        d = y - clavicle
        relief += (
            amount * (2.17 * gaussian(d, 6.9) - 0.84 * gaussian(d - 7, 8.7)) * smooth(0, 16, k)
        )
        tendon = 19 + 0.58 * (491 - y)
        relief += (gaussian(x - tendon, 8) + gaussian(x + tendon, 8)) * gaussian(y - 467, 19) * 1.22
        spine = gaussian(x, 20) * smooth(469, 557, y) * 2.3
        z += np.where(rear, spine, relief) * smooth(0.998, 0.817, v)
        return np.stack([x, np.broadcast_to(y, x.shape), z], axis=-1)

    def body(self):
        cfg = self.spec["body"]
        a = np.linspace(-180, 180, 185)[None, :-1]
        y = np.linspace(cfg.get("start", cfg["rows"][0][0]), self.h - 0.85, 105)[:, None]
        p = self.support(a, y)
        # The skin is a single surface. The collar and jewellery are
        # distinct objects and must not leave fixed marks on it.
        return Mesh(p.reshape(-1, 3), grid(*p.shape[:2], True)[:, ::-1], None)
