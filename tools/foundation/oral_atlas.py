"""Compare native gestures in the same anatomical frame without editing assets."""

import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

import numpy as np

from .oral_mechanics import jaw_motion, rotation


def estimate_turn(before, after, pivot):
    """Best rigid sagittal motion, reporting unexplained motion separately."""
    p = before[:, 1:]
    q = after[:, 1:]
    a = p - p.mean(0)
    b = q - q.mean(0)
    turn = np.arctan2(a[:, 1] @ b[:, 0] - a[:, 0] @ b[:, 1], (a * b).sum())
    predicted = (p - pivot) @ rotation(turn) + pivot
    shift = (q - predicted).mean(0)
    difference = np.c_[after[:, 0] - before[:, 0], q - predicted - shift]
    return turn, shift, np.linalg.norm(difference, axis=1).max()


def read(path):
    from core.asset import Asset

    a = Asset(path)
    parts = {}
    units = np.array([1000.0, -1000.0, 1000.0])
    for m in a.doc["meshes"]:
        if m["name"] in ("Skin", "Face", "Contact", "Mouth", "Teeth"):
            (p,) = m["primitives"]
            vert = a.array(p["attributes"]["POSITION"]) * units
            targets = {
                k: a.array(v["POSITION"]) * units
                for k, v in zip(
                    m.get("extras", {}).get("targetNames", []),
                    p.get("targets", []),
                    strict=True,
                )
            }
            parts[m["name"]] = (vert, a.array(p["indices"]).reshape(-1, 3), targets)
    return parts


def extract(path):
    from dataclasses import asdict

    from core.face.skindisk import loops
    from core.mesh import Mesh

    from .oral_bind import measure_skin

    parts = read(path)
    v, faces, t = parts.get("Skin", parts.get("Face"))
    guide = parts.get("Contact", parts.get("Mouth"))
    if guide is None:
        raise ValueError("Missing named inner mouth")
    rings = loops(faces)
    L = min(rings, key=lambda i: np.linalg.norm(v[i].mean(0) - guide[0].mean(0)))
    x = v[L, 0]
    w = np.ptp(x)
    sides = L[[x.argmin(), x.argmax()]]
    i, j = sorted((x.argmin(), x.argmax()))
    arcs = [L[i : j + 1], np.r_[L[j:], L[: i + 1]]]
    mid = v[sides, 0].mean()
    centers = [a[np.argmin(abs(v[a, 0] - mid))] for a in arcs]
    rest = v[centers].mean(0)
    px, py, pz = (v - rest).T
    front = (abs(px) < 0.5 * w) & (pz > -w) & (py < 2.7 * w)
    chin = np.where(front, py, -np.inf).argmax()
    eyes = sorted(
        [v[I].mean(0) for I in rings if v[I, 1].mean() < rest[1] - w * 0.5],
        key=lambda a: a[0],
    )
    if len(eyes) != 2:
        raise ValueError("Expected two orbital holes above lip")
    nasal = np.where(
        (py < 0) & (v[:, 1] > np.mean(eyes, 0)[1]) & (abs(px) < w * 0.25), pz, -np.inf
    ).argmax()
    marks = dict(
        pupilR=eyes[0], pupilL=eyes[1], mouth=rest, nose=v[nasal], chin=v[chin]
    )
    teeth, tf, dental = parts["Teeth"]
    upper, lower = np.split(teeth, 2)
    if upper[:, 1].mean() >= lower[:, 1].mean():
        raise ValueError("Ambiguous dental order")
    o, r, a = measure_skin(
        Mesh(v, faces, None), Mesh(teeth, tf, None), dict(marks=marks), L
    )
    if not np.isfinite(a.crown).all():
        raise ValueError("Incomplete incisor section")
    J = a.joint * r + o[1:]

    def shape(p, teeth):
        arcs2 = sorted(arcs, key=lambda a: p[a, 1].mean())
        rows = [cut[np.argmin(abs(v[cut, 0] - mid))] for cut in arcs2]
        central = []
        for q in np.split(teeth, 2):
            dx = abs(q[:, 0] - mid)
            central.append((q[dx <= dx.min() + 1.0e-4 * r, 1:] - o[1:]).tolist())
        return dict(
            rim=(p[L] - o).tolist(),
            centers=(p[rows, 1:] - o[1:]).tolist(),
            chin=(p[chin, 1:] - o[1:]).tolist(),
            teeth=central,
            corner=(p[sides, 1:] - o[1:]).mean(0).tolist(),
            width=float(np.ptp(p[L, 0])),
            signedArch=float(p[sides, 1].mean() - p[rows[0], 1]),
        )

    base = shape(v, teeth)
    states = {}
    for name, alternative in [("happy", "Grin"), ("laugh", "Laugh"), ("aa", "A")]:
        key = name if name in t else alternative
        if key not in t or key not in dental:
            continue
        p = v + t[key] + t.get(key + "Upper", 0)
        enamel = teeth + dental[key]
        U, B = np.split(enamel, 2)
        turn, shift, error = estimate_turn(lower, B, J)
        _, deep, _, _, rigid = jaw_motion(a, turn, shift / r)
        state = shape(p, enamel)
        motion = p[chin, 1:] - v[chin, 1:]
        state.update(
            native=key,
            turnDeg=float(np.rad2deg(turn)),
            jointShift=shift.tolist(),
            dentalResidual=float(error),
            upperTravel=float(np.linalg.norm(U - upper, axis=1).max()),
            lowerTravel=(B - lower).mean(0)[1:].tolist(),
            skinTravel=motion.tolist(),
            slip=(motion - r * rigid).tolist(),
            symphysis=(deep * r).tolist(),
            lipTravel=(np.array(state["centers"]) - base["centers"]).tolist(),
            cornerTravel=(np.array(state["corner"]) - base["corner"]).tolist(),
        )
        states[name] = state
    if "laugh" not in states:
        raise ValueError("No native laugh and tooth pair")
    return dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        origin=o.tolist(),
        radius=r,
        units="mm +Y down +Z forward. Rest in half-mouth units. Joint and mental pad inferred.",
        rest={k: np.asarray(q).tolist() for k, q in asdict(a).items()},
        neutral=base,
        poses=states,
    )


def transfer(data):
    """Re-author the measured performance, preserving signed corner height.

    Return the independent control data. This does not replace a finished
    asset, copy its tooth motion, or assume that its incisor was fixed.
    """
    from .oral_mechanics import Gesture, Rest, lower_drive, plan

    rest = Rest(
        **{
            k: np.asarray(v) if isinstance(v, list) else v
            for k, v in data["rest"].items()
        }
    )
    r = data["radius"]
    intent = {}
    controls = {}
    for k, v in data["poses"].items():
        upper, lower = np.array(v["centers"])[:, 0] / r
        top, bottom = [np.array(q)[:, 0] / r for q in v["teeth"]]
        show = max(0.0, top.max() - upper)
        below = max(0.0, lower - bottom.min())
        item = dict(
            width=v["width"] / r,
            lift=-upper,
            drop=lower,
            rise=v["signedArch"] / r,
            chin=v["skinTravel"][0] / r / rest.chin[0],
            upperShow=show,
            lowerShow=below,
        )
        controls[k] = item
        intent[k] = Gesture(
            item["width"],
            -upper,
            lower,
            item["rise"],
            0.0,
            item["chin"] * rest.chin[0],
            show,
            below,
            k != "aa",
        )
    ratio = np.median(
        [
            v["skinTravel"][0] / v["lipTravel"][1][0]
            for v in data["poses"].values()
            if v["lipTravel"][1][0] > 0
        ]
    )
    profile = dict(version=1, mentalTravel=float(ratio), expressions=controls)
    result = dict(oralAnatomy=profile)
    try:
        seat, states, solve = plan(rest, intent, profile)
        poses = {}
        for k, v in states.items():
            _, deep, turn, glide, travel = lower_drive(rest, intent[k], v[7], v[8])
            poses[k] = dict(
                control=v.tolist(),
                turnDeg=np.rad2deg(turn),
                jointShift=(glide * r).tolist(),
                symphysis=(deep * r).tolist(),
                slip=((np.array([v[10], -v[11]]) - travel) * r).tolist(),
                archMm=v[2] * r,
            )
        result.update(
            status="plan", archShift=(-seat * r).tolist(), solution=poses, solve=solve
        )
    except ValueError as exc:
        result.update(status="hold", error=str(exc))
    return result


def review_links(asset, out, digest):
    """Only point at measurements bound to this exact output."""
    import os
    from urllib.parse import quote

    if asset.name == "head.glb":
        stamp = "head.json"
        names = [
            ("head.html", "Geometry"),
            ("oral.html", "Profile"),
            ("motion.png", "Motion"),
            ("review-needed.md", "Checks"),
        ]
    elif asset.name == "model.glb":
        stamp = "decision.json"
        names = [
            ("model.html", "Geometry"),
            ("oral.html", "Profile"),
            ("motion.html", "Normals"),
            ("smile.html", "Measured"),
            ("decision.md", "Result"),
        ]
    else:
        return {}
    record = asset.with_name(stamp)
    if not record.exists() or json.loads(record.read_bytes()).get("sha256") != digest:
        return {}
    links = {}
    for file, label in names:
        path = asset.with_name(file)
        if not path.is_file():
            continue
        try:
            url = quote(Path(os.path.relpath(path, out)).as_posix())
        except ValueError:
            url = path.resolve().as_uri()
        links[label] = url
    return links


def view(name, data, key):
    base = data["neutral"]
    if key not in data["poses"]:
        return ""
    p = data["poses"][key]

    def line(q, color, close=False, width=2.2):
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in q)
        tag = "polygon" if close else "polyline"
        return f'<{tag} points="{points}" stroke="{color}" fill="none" stroke-width="{width}" stroke-linejoin="round"/>'

    def dot(q, color):
        return '<circle cx="{:.2f}" cy="{:.2f}" r="3" fill="{}"/>'.format(*q, color)

    def side(q):
        return np.array([342.0, 74.0]) + np.asarray(q)[..., ::-1] * 4

    def color(shape, ink):
        rim = np.array(shape["rim"])
        result = line([125, 74] + rim[:, :2] * 4, ink, True)
        for c in shape["centers"] + [shape["chin"]]:
            result += dot(side(c), ink)
        for tooth in shape["teeth"]:
            v = np.array(tooth)
            center = v.mean(0)
            order = np.argsort(np.arctan2(*(v - center).T))
            result += line(side(v[order]), ink, True, 1.6)
        return result

    pic = color(base, "#9ba3b6") + color(p, "#933259")
    for a, b in zip(
        base["centers"] + [base["chin"]], p["centers"] + [p["chin"]], strict=True
    ):
        pic += line(side([a, b]), "#127c70", False, 1.6)

    def pair(q):
        return " / ".join(f"{v:+.1f}" for v in q)

    warn = "Upper teeth move" if p["upperTravel"] > 1.0e-3 else "Upper teeth fixed"
    trial = data["rehearsal"]
    if "solution" in trial:
        row = trial["solution"][key]
        result = (
            f"Shared solver height difference {row['archMm']:+.1f} mm Rotation  {row['turnDeg']:.1f}°"
        )
    else:
        result = "Recalculation pending " + html.escape(trial["error"])
    links = " ".join(
        f'<a href="{html.escape(url + ("#" + key if url.endswith("model.html") else ""))}">{html.escape(label)}</a>'
        for label, url in data.get("reviewLinks", {}).items()
    )
    return f"""<article><strong>{html.escape(name)}</strong><small>{warn}</small>
    <svg viewBox="0 0 390 285"><rect fill="url(#grid)" x="5" y="13" width="380" height="240"/>
    <path d="M5 74H385 M125 14V254 M342 14V254" stroke="#cbced2"/>{pic}
    <text x="14" y="274">Front opening</text><text x="240" y="274">Midline samples</text></svg>
    <div>Closed width {base["width"]:.1f} Corner depth  {-base["corner"][1]:.1f} mm</div>
    <div>Upper lip to corner height difference {p["signedArch"]:+.1f} mm</div>
    <div>Upper lip {pair(p["lipTravel"][0])} Lower lip {pair(p["lipTravel"][1])}</div>
    <div>Chin {pair(p["skinTravel"])} Lower teeth {p["turnDeg"]:.1f}°</div>
    <div>Upper teeth maximum {p["upperTravel"]:.2f} mm · Lower teeth rigid error {p["dentalResidual"]:.4f}</div>
    <footer>{result}</footer><div>{links}</div></article>"""


def render(actors):
    body = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Mouth structure and motion</title><style>
    body{background:#f6f4f0;color:#182c3d;max-width:1400px;margin:auto;padding:3vw;font:15px/1.75 system-ui,sans-serif} h1{font-size:28px;letter-spacing:.06em} h2{margin:24px 0 8px}
    section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr));gap:14px}
    article{background:#fff;padding:18px 22px;border:1px solid #ddd9d3;border-radius:12px;font-variant-numeric:tabular-nums}
    strong{font-size:19px}small{float:right}svg{display:block;width:100%;font-size:11px;fill:#445166}
    footer{border-top:1px solid #dedede;margin-top:10px;padding-top:9px;color:#116c64;font-size:13px}
    a{color:#852246}nav{display:flex;gap:25px}p{max-width:1000px;margin:5px 0}b{color:#933259}</style>
    <svg style="height:0"><defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse" x="5" y="14"><path d="M0 20V0H20" fill="none" stroke="#e3e4e6"/></pattern></defs></svg>
    <nav><a href="#laugh">Laugh</a><a href="#happy">Smile</a><a href="#aa">Ah</a><a href="atlas.json">Measurements and calculations</a></nav>
    <h1>Mouth structure and motion</h1>
    <p>Gray shows neutral, <b>magenta the same character in motion</b>. Left shows the opening. Right shows lip and chin samples and both incisors. Front is right. Grid spacing is 5 mm. Green shows sample movement.</p>
    <p>Motion in mm is down / forward. A negative height difference places corners above the upper lip center. Rotation is estimated from lower teeth alone.</p>
    <p>Only the bottom row in each field is recomputed from this neutral face and performance. Keep motion character-specific. Internal pivots are estimated and the recalculated appearance remains unverified.</p>"""
    for key, label in [("laugh", "Laugh"), ("happy", "Smile"), ("aa", "Ah")]:
        body += (
            f'<h2 id="{key}">{label}</h2><section>'
            + "".join(view(n, d, key) for n, d in actors.items())
            + "</section>"
        )
    return body + "</html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actors", nargs="+", metavar="LABEL=GLB")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    project = root / "research/character-creation"
    if project.is_dir():
        sys.path.insert(0, str(project))
    actors = {}
    for spec in args.actors:
        name, filename = spec.split("=", 1)
        if not name or name in actors:
            raise ValueError("Expected unique model labels")
        row = extract(Path(filename))
        row["reviewLinks"] = review_links(Path(filename), args.out, row["sha256"])
        actors[name] = row
        row["rehearsal"] = transfer(row)
        print(name, row["rehearsal"]["status"], row["rehearsal"].get("error", ""))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "atlas.json").write_text(
        json.dumps(actors, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8",
    )
    (args.out / "index.html").write_text(render(actors), encoding="utf8")


if __name__ == "__main__":
    main()
