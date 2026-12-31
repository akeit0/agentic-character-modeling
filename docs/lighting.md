# Toon shading and the face SDF

The [viewer](../viewer.js) starts in **Toon shading** with **Face SDF** enabled. Move **Light direction** to compare left and right. Turn off Face SDF to keep the toon materials with a normal-based face shadow. Turn off Toon shading to see the standard GLB materials. The original UV sets and normals remain in the file.

![Six faces under different light and shading settings](lighting.png)

Left to right: SDF at −75°, SDF at +75°, normal-based toon at +75°, and standard materials at +75°. Rows: Shion, Fujisuzu, Baker, Opal, Botan and Shizuku.

## From curves to light

1. [lighting.json](../lighting.json) supplies rest-pose pupil and chin landmarks in Y-up millimetres. The viewer converts them to the measurement convention. The eye midpoint is the origin, half the pupil separation defines the horizontal unit and the chin defines the vertical scale.
2. [shadows.js](../studio/shadows.js) stores nine ordered shadow boundaries. The artist edits their horizontal positions at twelve heights. The baker rounds the control lines, calculates signed Euclidean distances and stores them in a 184 × 136 × 9 half-float 3D texture.
3. [toon.js](../studio/toon.js) projects head-local positions into this field. Light azimuth selects adjacent layers. Mirroring handles the opposite side. The shader interpolates distances before applying an antialiased threshold. Cranial shading takes over near the crown and back. A separate depth raster estimates the fringe shadow.
4. The hair shader reads flow coordinates from UV0 and honours each colour map's own UV channel. This matters for Shion, Fujisuzu and Botan, whose hair colour atlases use UV1. Glasses, metal and some clothing retain standard materials.

This is an authored lighting field. It does not represent solid geometry or serve as a collision volume. GLB viewers that load only the mesh will show the standard materials. To reproduce the toon look, use the included Three.js runtime, the landmark table and the shader sources. The field is generated locally when a portrait loads.

Run `node tools/release/preview.mjs . Portraits.html` and `node tools/release/inspect.mjs Portraits.html out/preview` after installing browser support. The review script switches angles, expressions, layers and lights and checks that the modes produce different renders.
