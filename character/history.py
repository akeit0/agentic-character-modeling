"""Re-read first generation and later attempts without pooling drawing coordinates."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tools.foundation.face_checks import decode

from .balance import oblique, signed_seal
from .revision import read, save


def archive(root, folder):
    folder.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    skipped = []
    cache = {}
    for path in sorted(root.rglob("model.glb")):
        name = path.parent.relative_to(root).as_posix()
        config = path.with_name("recipe.json")
        try:
            parts, rig = decode(path)
            skin = parts["Skin"]
            config = read(config) if config.exists() else {}
            src = rig.get("design")
            if not src or config.get("source", src) != src:
                raise ValueError("unregistered source")
            camera = path.with_name("design.json")
            camera = read(camera).get("camera") if camera.exists() else None
            body = rig.get("body", {}).get("source", "?")
            cal = hashlib.sha256(
                json.dumps(camera, sort_keys=True).encode()
            ).hexdigest()[:10]
            key = (
                src,
                cal if camera else "unknown-" + name,
                body,
                rig.get("faceDensity", "?"),
                config.get("quality", "?"),
            )
            h = hashlib.sha256()
            for k in ["Skin", "Contact"]:
                h.update(parts[k].p.tobytes())
                h.update(parts[k].f.tobytes())
            digest = h.hexdigest()
            if digest not in cache:
                # Calibrated head units only. No image landmarks are shared.
                from tools.foundation.surface_review import cheek_windows

                windows = cheek_windows(skin)
                if not all(k in windows for k in ("left", "right")):
                    raise ValueError("no validated aperture or lip boundary")
                start = max(windows[k][1] for k in ("left", "right"))
                end = min(windows[k][3] for k in ("left", "right"))
                if end <= start:
                    raise ValueError("no shared cheek interval")
                test = oblique(skin, [start, end], 1.0)
                cache[digest] = {
                    "interval": [start, end],
                    "sealY": signed_seal(parts["Contact"]).round(3).tolist(),
                    "chord": [test[k]["peakPx"] for k in ("left", "right")],
                }
            status = path.with_name("checks.json")
            results = read(status) if status.exists() else {}
            row = dict(
                name=name,
                geometry=digest,
                **cache[digest],
                evidence=sorted(
                    k
                    for k in (
                        "preflight",
                        "front-review",
                        "surfaces",
                        "projection-review",
                        "visibility",
                        "decision",
                    )
                    if path.with_name(k + ".json").exists()
                ),
                errors=len(results["errors"]) if "errors" in results else None,
            )
            groups[key].append(row)
        except (ValueError, KeyError, IndexError, OSError, TypeError) as err:
            skipped.append([name, str(err)])
    rows = [
        {
            "source": k[0],
            "registration": k[1],
            "body": k[2],
            "density": k[3],
            "quality": k[4],
            "runs": v,
        }
        for k, v in groups.items()
    ]
    save(folder / "history.json", {"groups": rows, "skipped": skipped})
    md = [
        "# Previous builds and missing measurements",
        "",
        f"Registered outputs  {sum(map(len, groups.values()))} . Unique face and closed-mouth pairs  {len(cache)} . Distinct references  {len({k[0] for k in groups})} . Unmeasurable outputs  {len(skipped)} .",
        "",
        "Count a repeated face once. Separate the source, front registration, base and resolution. Mouth-line offsets are positive downward from the centre. Cheek recession uses ±45° chords over the interval defined by that face’s eyes and mouth. Values use drawing coordinates. Review intended smiles and relief against their own drawing. Never transfer measurements from another reference.",
        "",
    ]
    for k, v in groups.items():
        md += [
            f"## {k[0][:10]} · Registration  {k[1]} {k[2]} {k[3]} / {k[4]}",
            "",
            "|Output|Face ID|Closed mouth L/R|Cheeks L/R|Structural errors|Recorded checks|",
            "|---|---|---|---|---|---|",
        ]
        for r in v:
            md.append(
                f"|{r['name']}|{r['geometry'][:9]}|{r['sealY']}|{r['chord']}|{r['errors'] if r['errors'] is not None else 'Unchecked'}|{', '.join(r['evidence'])}|"
            )
        md.append("")
    md += ["## Unmeasurable sources", ""] + [f"- {k} {v}" for k, v in skipped]
    (folder / "history.md").write_text("\n".join(md), encoding="utf8")
    print(md[2])


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("--out", type=Path, required=True)
    opt = arg.parse_args()
    archive(opt.root, opt.out)
