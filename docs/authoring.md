# Build a portrait from a drawing

The portrait library works without the generation pipeline. The calibration examples are [Baker](../examples/baker), [Opal](../models/opal) and [Shizuku](../models/shizuku/README.md). Shion, Fujisuzu and Botan are finished, editable portraits from earlier studies. Their earlier production environments are not required or included.

## Set up

Use Python 3.12 in a virtual environment and Node.js 22.12 or newer. Run commands from the root. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. On macOS or Linux use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment, then run
python -m pip install -r requirements.txt
npm ci
npx playwright install chromium
```

Use a new output directory for every build. Put private drawings in `.local/`. The tools run locally. Model construction requires measured guides and art direction.

## Register the head

1. Choose the front drawing that best defines the face. Label fitting views and independent checks. Record the image dimensions, crop, camera scale and origin. Do not average inconsistent rotations.
2. Locate the eye corners, upper and lower lid arcs, iris centres, jaw corners, nose support and mouth opening. Keep features seen in the drawing separate from inferred depth. Compare the unmodified base with the fitted face.
3. Fit the lids and mouth to the neutral pose. Check blink, upward gaze, an open vowel and a smile in front, oblique and profile views. A closed lid must follow the eye. Check teeth and tongue with the jaw open.
4. Fit hair and accessories after checking the face. Keep the first pass for comparison. Inspect the final GLB again after reducing the geometry.

Use [Baker's registered views](../examples/baker/views.json) for the sheet schema or [Opal's design](../models/opal/design.json) for a detailed front with supporting angles. For a single drawing, `python -m character survey .local/front.png --out out/survey` produces a starting plan. Replace all character-specific coordinates, measurements and hashes.

## Fit an articulated base

[Shizuku](../models/shizuku/README.md) uses the high-density base with its original eye rims, oral lining and jaw. The optional `rigFit` section in the view registration selects this path. Check both the base file and its index map before moving a boundary. Fit the skull independently of the eyes. Compare [lash roots and outer tips](eye-art.md) in motion. Keep pressure, pose timing and secondary motion under separate controls.

## Trace visible hair

```sh
python -m character.hair_workflow init .local/front.png --out .local/hair-map.json
# Fill in groups, edges and faces, then inspect the overlay
python -m character.hair_workflow map .local/hair-map.json --out out/trace
```

For a sheet add `--box X Y WIDTH HEIGHT` to `init`. Coordinates stay in original image pixels. Each group has a label, display colour and evidence note. Each edge is a named path using absolute M, L, Q or C commands. Walk edges in order to close each region in `faces`. Prefix a reversed edge with `-`. Mark inferred edges with `~` and fill-only edges with `_`. Keep accessory masks, internal detail and observed samples separate.

Open `out/trace/hair-map/index.html`. Follow both edges from each tip to the part. Check the gaps around the eyebrows and where one lock hides another. `front-spans.json` lists visible horizontal intervals after masking. The right ends are exclusive. `plan.json` records overlaps, crossings and sample errors. These are review prompts. A fill cannot establish depth or the hidden root of a strand.

## Choose the hair construction

| Path | Input | Best for |
| --- | --- | --- |
| `bob` | [Measured guide sections](../models/shizuku/bob.json) | Independent short locks with pinned roots, cheek clearance and delayed tips |
| `mapped` | [Paired base](../examples/baker/sheet-groom-rebuilt.json) and [lock banks](../examples/baker/mapped-locks.json) | A precise front silhouette, returning tips and low ties |
| `mass` | [Flow guide](../models/opal/flow-study.json) | Establish the volume at the crown, temples and back |
| `locks` | [Branches](../models/opal/branches.json) and [parent sections](../models/opal/sections.json) | Shared roots that open into separate tips |

**Baker.** Each bank names a region and two visible rails. When both reach the same tip, `depths` accepts pairs of Z values followed by a single tip depth. XY follows the arc length of each rail. Where hidden, use `rows` of two XYZ points and finish with one tip. XY is in pixels and Z is in head coordinates. Order the stations by travel along the lock, including upward hooks. A child uses `parent` and `fork` to inherit part of its parent's width. Each `slot` replaces the specified mesh or appends to its retained core.

```sh
python -m tools.foundation.first_fit examples/baker --groom examples/baker/sheet-groom-rebuilt.json --out out/baker-plan --plan
python -m character.hair_workflow mapped examples/baker/mapped-locks.json --plan --out out/baker-hair-plan
python -m tools.foundation.first_fit examples/baker --groom examples/baker/sheet-groom-rebuilt.json --out out/baker-base
python -m character.hair_workflow mapped examples/baker/mapped-locks.json --source out/baker-base/high/groom.glb --out out/baker
python -m tools.release.portraits baker out/baker/high/groom.glb --out out/baker-export
```

**Opal.** The flow solver fits six boundaries, left and right for each of `center`, `arc` and `rise`. Use `sampleEdges` to map those roles to your own line names. `sampleCounts` takes points along a visible curve when no manual samples exist. Begin with a continuous hair mass. Assign each branch to one parent and give each parent its full transverse span. The fitting surface is built in the original body coordinate system. Only the portrait cut is distributed.

```sh
python -m character plan models/opal/front.png --design models/opal/design.json --out out/opal-plan
python -m character.hair_workflow locks models/opal/sections.json --plan --out out/opal-hair-plan
python -m character.hair_workflow mass models/opal/flow-study.json --source out/opal-plan/recipe.json --out out/opal-mass
python -m character.lock_sections out/opal-plan/recipe.json out/opal-mass/high models/opal/sections.json --mounts models/opal/portrait-parts.json --out out/opal-fitted
python -m tools.release.portraits opal out/opal-fitted/model.glb --out out/opal-export
```

The mass study omits `Bridge` while fitting the hair. `--mounts` restores its cat ears, cups and headband together. The two pins follow the final hair surface. The export profile shapes the hair under the pads, cuts the bust and writes separate layers. For a hair-only study use `hair_workflow locks` without the fittings.

## Review and export

Use `order` to record a near group, a far group, tested yaw angles and the vertical overlap interval. Review `flow.json` and the front overlays. In the Opal reference trace, 9 crossings and 459 overlapping pixels remain for visual review. They refer to the 2D drawing.

For another portrait add a profile to [layers.json](../tools/release/layers.json). Assign each mesh once. Use the source's own distances for any trim plane or pad fit. Only non-morph meshes may be reduced. Compare [the checks](geometry.md) with renders before replacing an existing export.
