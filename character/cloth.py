"""Rasterise garment regions in orthographic body coordinates."""

import numpy as np
import cv2
from .wear import pigment


def wardrobe(model, p, recipe):
    colors = recipe["colors"]
    field = np.empty((2048, 1152, 3), dtype="B")
    field[:] = pigment(colors["cloth"], colors)
    for patch in recipe.get("regions", []):
        points = np.array(patch["points"], float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("Invalid body region")
        ink = pigment(patch["paint"], colors).tolist()
        for x in [1, -1] if patch.get("mirror") else [1]:
            path = np.int32(np.rint(points * [x, 1] + [575, -300]))
            if "width" in patch:
                cv2.polylines(
                    field, [path], False, ink, int(patch["width"]), cv2.LINE_AA
                )
            elif len(points) > 2:
                cv2.fillPoly(field, [path], ink, cv2.LINE_AA)
                if "rib" in patch:
                    # Directional knit defined in the same garment coordinates.
                    spacing, contrast = patch["rib"]
                    if spacing < 3 or not 0 <= contrast <= 0.3:
                        raise ValueError("Invalid rib")
                    mask = np.zeros(field.shape[:2], "B")
                    cv2.fillPoly(mask, [path], 1)
                    rows, cols = np.where(mask)
                    phase = 2 * np.pi * (cols - 575) / spacing
                    relief = np.cos(phase) - 0.32 * np.cos(2 * phase)
                    field[rows, cols] = np.clip(
                        np.array(ink) * (1 + contrast * relief[:, None]), 0, 255
                    )
            else:
                raise ValueError("Need three points to fill a region")
    model.images["Wardrobe"] = field
    return (p[:, :2] + [575, -300]) / [1152, 2048]
