# Agentic Character Modeling

**This is an experimental project made with Astra 6.3.** I am sharing six rigged 3D portraits and the tools I used to build heads from character drawings so others can study, reuse and improve them. Inspect the face, follow each lock of hair and remove the accessories without changing the pose.

**[Open the interactive 3D viewer](https://akeit0.github.io/agentic-character-modeling/)** in a WebGL 2 browser. No installation or file download required.

[![Shion, Fujisuzu, Baker, Opal, Botan and Shizuku](docs/collection.png)](https://akeit0.github.io/agentic-character-modeling/)

[Shion](https://akeit0.github.io/agentic-character-modeling/#shion) · [Fujisuzu](https://akeit0.github.io/agentic-character-modeling/#fujisuzu) · [Baker](https://akeit0.github.io/agentic-character-modeling/#baker) · [Opal](https://akeit0.github.io/agentic-character-modeling/#opal) · [Botan](https://akeit0.github.io/agentic-character-modeling/#botan) · [Shizuku](https://akeit0.github.io/agentic-character-modeling/#shizuku)

**[Open Face Spring with Shizuku](https://akeit0.github.io/agentic-character-modeling/FaceSpring.html)** to try nine expressions, drag the cheeks, control the iris layers and compare the motion of 41 hair locks. [Build and review Shizuku](models/shizuku/README.md) · [日本語の制作記録](models/shizuku/notes.ja.md)

**[Models and artwork · CC0](LICENSES/CC0-1.0.txt)** &nbsp; **[Code · MIT-0](LICENSE)** &nbsp; [Sources and reuse](REUSE.md) &nbsp; [Authoring guide](docs/authoring.md)

## Downloads

[Shizuku GLB](https://akeit0.github.io/agentic-character-modeling/portraits/shizuku/portrait.glb) · [Face Spring standalone HTML](https://akeit0.github.io/agentic-character-modeling/FaceSpring.html)

The original **v0.1.0** downloads cover the first five portraits. Build the viewer below for all six.

[Offline viewer](https://github.com/akeit0/agentic-character-modeling/releases/download/v0.1.0/Portraits.html) · [Five assembled portraits](https://github.com/akeit0/agentic-character-modeling/releases/download/v0.1.0/portraits.zip) · [Separate layers](https://github.com/akeit0/agentic-character-modeling/releases/download/v0.1.0/layers.zip)

Save the HTML file and open it in a WebGL 2 browser to explore all five portraits offline. The ZIP archives contain GLB files for use in 3D software.

## Pick a portrait

All downloads are standard binary glTF 2.0 with embedded textures. Each file opens on its own. No account, API key or paid software is required.

| Portrait | Triangles | GLB | Facial keys | Removable details |
| --- | ---: | ---: | ---: | --- |
| [Shion](portraits/shion/portrait.glb) | 20,794 | 3.77 MB | 31 | Glasses, jewelry and trim |
| [Fujisuzu](portraits/fujisuzu/portrait.glb) | 20,902 | 5.37 MB | 23 | Bows, flowers and bells |
| [Baker](portraits/baker/portrait.glb) | 68,596 | 4.87 MB | 26 | Ribbons |
| [Opal](portraits/opal/portrait.glb) | 104,460 | 6.69 MB | 26 | Headphones, hairpins and straps |
| [Botan](portraits/botan/portrait.glb) | 20,723 | 5.71 MB | 27 | Hair ornaments and jewelry |
| [Shizuku](portraits/shizuku/portrait.glb) | 213,138 | 9.52 MB | 26 | Bob with cheek clearance controls |

The models cover the head, neck and upper chest to different depths. Baker and Shizuku end at the neck. Each has its own skeleton, proportions and expression names. Download a single portrait or [extract its layers](#separate-the-parts).

## View the collection

**[Toon shading and face SDF](docs/lighting.md)** are enabled by default. Rotate the light or switch to the standard GLB materials. The custom shaders run in the viewer and are included as source.

[Launch the viewer](https://akeit0.github.io/agentic-character-modeling/) and select a portrait. Drag to rotate, scroll to zoom or right-drag to pan. Switch layers independently, try a blink or vowel, and use wireframe to see the geometry. Only the selected portrait loads.

### Run locally

Install Node.js 22.12+ and run these commands from the repository root.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite. To build a static copy, run `npm run build` and serve the resulting `dist/` directory over HTTP.

For a single offline HTML file with all six models embedded, run `node tools/release/preview.mjs . Portraits.html` after installing the dependencies. Open the resulting file directly in a WebGL 2 browser.

## Separate the parts

In a GLB editor, select mesh nodes by the `Base_`, `Hair_`, `Accessories_` and optional `Headphones_` prefixes. The GLBs also expose `extras.layer` on each mesh and mesh node.

To write standalone layers, use Python 3.12 and the project dependencies. Activate your virtual environment first.

```sh
python -m pip install -r requirements.txt
python -m tools.release.split --out out/layers
```

Add `--character opal` to export just Opal. Her cat ears are built into `headphones.glb`. Her hairpins, collar and straps are in `accessories.glb`. The hair remains shaped for the pads. Shizuku has two layers, base and hair. The remaining portraits have three.

Import the layers at their original transforms. Each includes its own copy of the bind skeleton. When animating extracted layers together, link matching joints or use the assembled portrait. The layers fit their own character. They are not universal wigs or clothing.

## Build and check

[Start from a drawing](docs/authoring.md) to register front and reference views, trace hair boundaries and choose how to construct the locks. [Geometry and limits](docs/geometry.md) covers topology, facial controls and validation.

```sh
npm test
python -m unittest discover -s tests
```

The tests check geometry, export behavior and viewer data. Visual review is still needed for each new character, expression and camera angle.
