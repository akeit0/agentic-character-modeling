# Shizuku · 雫（しずく）

[Face Spring](https://akeit0.github.io/agentic-character-modeling/FaceSpring.html) · [Collection viewer](https://akeit0.github.io/agentic-character-modeling/#shizuku) · [Download GLB](https://akeit0.github.io/agentic-character-modeling/portraits/shizuku/portrait.glb) · [日本語の制作記録](notes.ja.md)

![Shizuku in Face Spring](front.png)

Shizuku is a head and neck study with 26 facial keys and 41 individually guided locks. The [drawing](reference/sheet.png), measurements and model are available under [CC0](../../REUSE.md).

## Try it

The collection viewer lets you turn the portrait, hide the hair, blink and open the mouth. Face Spring adds layered iris motion, cheek deformation, reflective hair and nine expressions. The controls in Face Spring are in Japanese.

| Control | What to try |
| --- | --- |
| 顔を動かす / 首を振る | Drag the face or shake the head. The tips follow with a slight delay. Right-drag to move only the camera. |
| 遷移速度 / まぶたの揺れ | Slow the expression transition, then vary lid motion. The closed lids move together. |
| 頬を引く / 奥行き | Pull one cheek sideways or up and down. Switch to depth to pull toward the camera or push in. Watch the nearer lip corner and the nose. |
| むー / ぷくっ | Hold a pout or inflate both cheeks briefly. Toggle キラキラステッカー to see the skin stretch. |
| 髪 / 髪の揺れ | Toggle the bob, compare with zero swing or press H to identify each lock. |

## Rebuild

Follow [setup](../../docs/authoring.md#set-up). Run these commands at the repository root with the virtual environment active. Choose a fresh output directory on each pass.

```sh
python -m tools.foundation.first_fit models/shizuku --out out/shizuku-plan --plan
```

Compare the preflight with [visible and inferred features](front-review.json) and [registered views](views.json). Use the front and profile for fitting. Keep the reverse oblique as a check. The cranium, neck and hidden ear rim use rounded estimates under the hair.

```sh
python -m tools.foundation.first_fit models/shizuku --out out/shizuku
python tests/check_shizuku_eyes.py out/shizuku/high
python -m tools.foundation.bob models/shizuku out/shizuku/high
python -m tools.release.portraits shizuku out/shizuku/high/groom.glb --out out/shizuku/export
node tools/spring-pack.js models/shizuku out/shizuku/high out/shizuku/export
```

Open `out/shizuku/high/FaceSpring.html` locally. The export contains the assembled portrait, two separate layers, the validation report and the spring controls. To update the collection after review, copy `portrait.glb`, `report.json` and `spring/` together to [portraits/shizuku](../../portraits/shizuku). Run `npm run build` to produce the hosted viewer and `dist/FaceSpring.html` from the published assets. The build verifies the portrait and drawing input hashes. Keep the head in the same coordinate system when updating [lighting landmarks](../../lighting.json).

## What changed

- **Head and jaw.** Enlarging the eyes used to pull the skull inward. The [fitter](../../tools/foundation/rig_fit.py) keeps the existing eyelid rims, oral lining and jaw, solves the [rounded outline](../../tools/foundation/round_contour.py) separately, then fits the nose to 17 profile samples. The eye-to-nose height changed from 44.6 to 38.1 drawing pixels. Below the nose, a separate 1.35 px setback moves the lips and inner lining together. The smiling mouth uses the neutral surface at the original lateral coordinate and the new height to avoid a protrusion or dent.
- **Eyes.** A valid blink hid an incorrect brow and wing. [Rebuild the strokes](../../tools/foundation/eye_art.py) from their measured edges and compare the output at the registered camera. The largest distance from the six brow samples to a brow vertex fell from 18.77 to 1.53 px. Check the attachment and visible width of each lash in a blink and upward gaze. [Illustrated comparisons](notes.ja.md#眉とまつ毛の照合)
- **Motion.** The [CPU controller](../../web/lib/face-spring.js) blends poses separately from the damped oscillators. Changing bounce cannot reopen a closed eye. The GPU moves the cheek surface, lip edge and nose with different weights and composites the iris, pupil and highlights. The displayed CPU time excludes GPU rendering.
- **Hair.** [Measured guides](bob.json) describe individual paths. Reversing depth several times made the side locks ripple at rest. Fix the guide before tuning dynamics. The [spring code](../../web/lib/bob-spring.js) tracks two points per lock in world space. The [shader](../../web/lib/bob.js) pins the roots, bends the tips and accounts for cheek clearance.

## Verify

```sh
node tests/face-spring-bob.js out/shizuku/high
node tests/face-spring-motion.js out/shizuku/high
node tests/face-spring-sway.js out/shizuku/high
node tests/face-spring-view.js out/shizuku/high
python -m tools.release.split --character shizuku --out out/layers
```

Review the base and fitted head in `reference.png`, `surfaces.png` and `motion.png`, then compare the reloaded hair in `hair/groom.png`, `hair/flow.png`, `hair/turn.png` and `hair/detail.png`. The mesh tests found no folds in 144 skin poses or mouth contacts in 247 poses. At 30° the near wing still extends farther outward than the drawing. The side tips sit slightly forward and the nape is more unified. Continuous collision testing across all control combinations and performance on physical phones remain open. [Review notes](decision.md)