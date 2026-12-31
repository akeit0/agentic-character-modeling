# Portrait geometry

Every portrait is an indexed, triangulated GLB in metres, Y up. The supplied render meshes support posing and editing. Open hems, eyelid rims and layered clothing are intentional. This is not a watertight printing set or an all-quad subdivision library.

## Construction

- Original facial indices, morph deltas, bind matrices, UVs and skin weights are retained. The export checks unchanged acting attributes against the source. The six rigs use different control names. The viewer tests `BlinkL`, `BlinkR` and the vowel `aa` or `A`. It does not play the original animation systems.
- Where present, `mesh.extras.quadPairs` records how many consecutive triangle pairs at the beginning of the index buffer form editable quads. Never apply this convention to simplified hair. Reduced meshes discard stale pair metadata.
- The reduction pass processes each connected shell separately, with borders locked and normals included in the error metric. It checks repeated and degenerate faces, edge incidence, winding, connected components, boundary counts and Euler characteristic. Local intersections trigger a higher budget when the trial has more hits than its input. The original triangles are retained when no trial passes.
- Opal uses a shared intersection point on each edge crossing the upper-chest plane. Her collar, straps and sleeve edges finish at the open cut. The cushions compress the side locks smoothly. The inner band and pads can overlap hair as fitted accessories. Removing the headphones exposes the fitted profile.
- Texture images are embedded. Source-only editor metadata, unused buffer views and baked motion tracks are excluded. Downloading the combined GLB once is sufficient to regenerate the separate layers.
- Shizuku’s bob is attached to the head joint. Evaluate bounds with the joint transform. Its two cheek controls require the original vertex order. The [Face Spring controls](../portraits/shizuku/spring) include the separate iris layers, movable pigment, guide points and the hash of the matching GLB.

## Checks

| Portrait | Preserved editable quad pairs | Separate GLB layers |
| --- | ---: | --- |
| Shion | 4,610 | Base, hair, accessories |
| Fujisuzu | 5,641 | Base, hair, accessories |
| Baker | 16,984 | Base, hair, accessories |
| Opal | 22,882 | Base, hair, accessories, headphones |
| Botan | 4,127 | Base, hair, accessories |
| Shizuku | 15,932 | Base, hair |

[Portrait comparison](checks.png) shows the front, two obliques, right profile, back, blink with vowel and base alone. The columns run front, +45°, +90°, 180°, −45°, blink with vowel, base. Rows are Shion, Fujisuzu, Baker, Opal, Botan and Shizuku.

Each `portraits/<id>/report.json` records source and export fingerprints, vertex and triangle counts, topological checks and per-layer sizes. The exporter also verifies that morph attributes survive serialization. The Node tests run the Khronos glTF validator. These checks do not prove collision-free motion across every combination of morphs, joints, accessories and physics. The controls and the lighting can look different across renderers.
