"""Blender --background --factory-startup --disable-autoexec <file> --python tools/portrait/controls.py.

Extract the four reference bodies in the same local coordinate system
as the standalone stylized head. The scene and data blocks are unchanged.
"""

from pathlib import Path

import bpy
import numpy as np

out = Path(".cache/controls")
out.mkdir(parents=True, exist_ok=True)
for sex in ["female", "male"]:
    for form in ["realistic", "stylized"]:
        name = f"GEO-body_{sex}_{form}"
        obj = bpy.data.objects[name]
        inv = obj.matrix_world.inverted()
        obj.data.calc_loop_triangles()
        p = np.array([tuple(v.co) for v in obj.data.vertices])
        f = np.array([t.vertices[:] for t in obj.data.loop_triangles], dtype=np.int32)
        centers = []
        for s in ["L", "R"]:
            eye = bpy.data.objects[name + ".eye." + s]
            q = np.array(
                [tuple(inv @ eye.matrix_world @ v.co) for v in eye.data.vertices]
            )
            centers.append((q.max(0) + q.min(0)) * 0.5)

        def convert(p):
            return p[:, [0, 2, 1]] * [1000, 1000, -1000]

        xyz = convert(p)
        center = convert(np.array(centers))
        print(
            "control",
            sex,
            form,
            center.round(1).tolist(),
            xyz[xyz[:, 1].argmax()].round(1).tolist(),
        )
        np.savez_compressed(out / (name + ".npz"), p=xyz, f=f, center=center)
