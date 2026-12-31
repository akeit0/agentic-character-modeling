# Blender Human Base Meshes

Blender Foundation, Blender Studio and the Blender community. [Human Base Meshes 1.4.1](https://download.blender.org/demo/asset-bundles/human-base-meshes/) is supplied under [CC0 1.0](../../LICENSES/CC0-1.0.txt) according to the archive README.

- Archive `human-base-meshes-bundle-v1.4.1.zip` SHA-256 `811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515`.
- `head.obj` is GEO-head_stylized, local-space positions rounded to 0.0001 mm, face order and corner UVs retained.
- The four `GEO-body_*.npz` files store the original triangulated local surface p, triangle indices f and the two eye centres center. Coordinates are millimetres in the order (1000x, 1000z, −1000y) of Blender's metre coordinates. The original rig and scene are excluded.
- To re-extract into .cache/controls use Blender with [controls.py](../../tools/portrait/controls.py).

```sh
blender --background --factory-startup --disable-autoexec human_base_meshes_bundle.blend --python-exit-code 1 --python tools/portrait/controls.py
```

The exported character cuts the body at the cervical contour, removes the original head, fits the retained body and joins a new neck. Input illustrations and character designs have separate terms.

## Asuka Create

[Procedural base mesh](https://asuka-create.com/body/) ver1.1, CC0 1.0 per the supplied README and distribution page. The user supplied body-cc0.zip with SHA-256 `822642BD0403CA812773D111CCC1A005235A7A3710B2CF66E1C51AD4936677CB`.

`GEO-body_asuka_cc0.npz` contains the default shape with the arms lowered 40 degrees using the embedded weights, triangulated in the units above. The virtual eye height is only a neck-cut reference. A further 18 degrees is handled by the shared deformation solver. The editor, sliders, animation and skeleton are excluded. Re-extract to a new filename with `python -m tools.portrait.asuka body-cc0.zip --out new.npz`.
