"""Inspect two exported smiles in identical cameras using the same viewer."""

import argparse
import hashlib
import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIEWS = {"front": 0, "left": -45, "right": 45, "side": 90}
PASSES = {
    "rest": ("Neutral", 0.0, False),
    "eighth": ("12.5%", 0.125, False),
    "quarter": ("25%", 0.25, False),
    "third": ("33%", 0.33, False),
    "three": ("37.5%", 0.375, False),
    "half": ("50%", 0.5, False),
    "five": ("62.5%", 0.625, False),
    "six": ("75%", 0.75, False),
    "seven": ("87.5%", 0.875, False),
    "color": ("100%", 1, False),
    "third_normal": ("33%  normals", 0.33, True),
    "half_normal": ("50%  normals", 0.5, True),
    "normal": ("100%  normals", 1, True),
}


def read(glb):
    folder = glb.parent
    head = glb.name == "head.glb"
    checks = json.loads(
        (folder / ("head.json" if head else "checks.json")).read_bytes()
    )
    with glb.open("rb") as f:
        if checks["sha256"] != hashlib.file_digest(f, "sha256").hexdigest():
            raise ValueError(f"Stale checks for {glb}")
    return (
        checks["relations"]
        if head
        else json.loads((folder / "relations.json").read_bytes())
    )


def cameras(anatomy, mood, passes):
    r = anatomy["radius"]
    return {
        f"{mode}-{angle}": dict(
            layer="face",
            size=512,
            mood=mood,
            expressionLevel=weight,
            **({"mode": "recompute"} if normals else {}),
            view={"yaw": yaw, "pitch": 0, "at": anatomy["origin"], "frame": r * 7},
        )
        for mode, (_, weight, normals) in passes.items()
        for angle, yaw in VIEWS.items()
    }


def render(out, glb, tag, cams):
    # Repack from the checked asset. An older HTML can ignore a fractional weight.
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        shutil.copyfile(glb, temp / f"{tag}.glb")
        for cmd in [["pack.js", tag], ["render.js", tag, str(out / "cameras.json")]]:
            subprocess.run(
                ["node", "tools/view/" + cmd[0], *cmd[1:]],
                cwd=ROOT,
                check=True,
                env={**os.environ, "OUTPUT_DIR": tmp},
            )
        for key in cams:
            path = temp / f"{tag}-{key}.png"
            shutil.copyfile(path, out / path.name)
        if (out / f"{tag}-half-front.png").read_bytes() == (
            out / f"{tag}-color-front.png"
        ).read_bytes():
            raise ValueError("No change between half and full expression")


def path_summary(glb, mood):
    """Independently replay equal steps, including times between release events."""
    from dataclasses import replace

    from core.expressions import mix
    from core.face.ocular import displaced

    from .face_checks import decode
    from .motion_review import (
        frontal_aperture,
        lip_arcs,
        lip_loop,
        peak_turns,
        profile_turns,
        tissue_turns,
    )

    parts, profile = decode(glb)
    skin = parts["Skin"]
    support = profile["oralSupport"]["anatomy"]
    o, r = np.array(support["origin"]), support["radius"]
    top, bottom = lip_arcs(skin, lip_loop(skin))
    if top[0] != bottom[0]:
        bottom = bottom[::-1]
    frames = []
    for t in np.linspace(0, 1, 33):
        weights = mix(profile, {mood: t}, {}, [0, 0], 0)
        p = displaced(skin, weights)[0]
        posed = replace(skin, p=p)
        turns = profile_turns(posed, o, r)
        front = frontal_aperture(p[top], p[bottom])
        widths = front["contactWidths"]
        y = p[bottom, 1] - p[top, 1]
        mid = np.argmin(abs(skin.p[top, 0] - o[0]))
        frames.append(
            {
                "strength": float(t),
                "turns": peak_turns(turns),
                "tissueTurns": peak_turns(tissue_turns(posed, (top, bottom), r)),
                "frontal": front,
                "closedMm": None
                if widths is None
                else [v * 1000 * profile["scale"] for v in widths],
                "active": int(np.sum(y > 1.0e-5 * r)),
                "centralHeightMm": float(y[mid] * 1000 * profile["scale"]),
            }
        )
    return frames


def path_report(out, before, after, mood):
    old, now = (path_summary(f, mood) for f in (before, after))
    (out / "path.json").write_text(
        json.dumps({"before": old, "after": now}, indent=2), encoding="utf8"
    )

    def plot(frames, col):
        points = " ".join(
            f"{16 + 608 * f['strength']:.1f},{188 - max(f['tissueTurns']):.1f}"
            for f in frames
        )
        return f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2.6"/>'

    rows = ""
    for s, t in zip(old, now, strict=True):

        def degrees(d):
            return " ".join(f"{number:.1f}°" for number in d["tissueTurns"])

        rows += f"<tr><td>{t['strength']:.1%}</td><td>{degrees(s)}</td><td>{degrees(t)}</td><td>{s['centralHeightMm']:.2f} → {t['centralHeightMm']:.2f}</td></tr>"

    def band(frames, col):
        points = " ".join(
            f"{16 + 608 * f['strength']:.1f},{188 - 180 * f['frontal']['quarterSpan']:.1f}"
            for f in frames
        )
        return f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2.6"/>'

    def closed(frame):
        return (
            "Closed mouth"
            if frame["closedMm"] is None
            else " / ".join(f"{x:.2f}" for x in frame["closedMm"])
        )

    span_rows = ""
    for i in (4, 8, 12, 16, 20, 24, 28, 32):
        a = old[i]["frontal"]
        b = now[i]["frontal"]
        span_rows += f"<tr><td>{now[i]['strength']:.1%}</td><td>{a['quarterSpan']:.1%} → {b['quarterSpan']:.1%}</td><td>{a['areaFraction']:.1%} → {b['areaFraction']:.1%}</td><td>{closed(old[i])} → {closed(now[i])}</td></tr>"
    series = ""
    for tag, title in (("previous", "Before"), ("current", "Current")):
        series += f"<b>{title}</b>"
        for k in (
            "rest",
            "eighth",
            "quarter",
            "three",
            "half",
            "five",
            "six",
            "seven",
            "color",
        ):
            series += f'<a href="{tag}-{k}-front.png"><img src="{tag}-{k}-front.png" alt="{title} {k}"></a>'
    span = f"""<article><section style="overflow-x:auto">
    <b>Front changes from 0 to 100% in 12.5% steps</b>
    <div style="display:grid;grid-template-columns:4em repeat(9, minmax(90px,1fr));align-items:center;gap:2px">{series}</div>
    </section></article><article><section><b>Open fraction of frontal width</b>
    <svg viewBox="0 0 650 220" width="100%"><path d="M16 8V188H624 M320 8V188 M16 98H624" fill="none" stroke="#ccd4d7"/>
    {band(old, "#b8543a")}{band(now, "#007a79")}
    <g fill="#515962" font-size="13"><text x="16" y="207">0%</text><text x="304" y="207">50%</text><text x="588" y="207">100%</text></g></svg>
    <p>Red shows previous and green current. Horizontal axis is strength. Vertical axis gives the fraction of corner span open by at least a quarter of peak aperture at matched horizontal positions. Area fraction divides opening area by span times peak aperture. Contact width in the right table measures the frontal span from each corner where edges coincide even in depth.</p></section>
    <section><table><tr><th>Strength</th><th>Width fraction</th><th>Area fraction</th><th>Left and right contact mm</th></tr>{span_rows}</table></section></article>"""
    return (
        span
        + f"""<article><section><b>33 steps from closed to fully open</b>
    <svg viewBox="0 0 650 220" width="100%"><path d="M16 8V188H624 M320 8V188" fill="none" stroke="#ccd4d7"/>
    <path d="M16 98H624" stroke="#b8bbc0" stroke-dasharray="3 3"/>
    {plot(old, "#b8543a")}{plot(now, "#007a79")}
    <g fill="#515962" font-size="13"><text x="16" y="207">0%</text><text x="304" y="207">50%</text><text x="588" y="207">100%</text><text x="620" y="92">90°</text></g></svg></section>
    <section><b>Skin curvature outward from each edge</b><p>Red shows previous and green current. Horizontal axis is strength. Vertical axis is peak turn above the upper lip, below the lower lip and outward from corners toward cheeks. Exclude angles across the groove. Dots indicate perpendicular segments. Inspect inside and outside the mouth before deciding.</p>
    <p>Peak at 50% strength  {max(old[16]["tissueTurns"]):.1f}° → {max(now[16]["tissueTurns"]):.1f}°. Current peak excluding full strength  {max(max(t["tissueTurns"]) for t in now[1:-1]):.1f}°.</p></section></article>
    <details><summary>Curvature by interval and center opening in front</summary><table><tr><th>Strength</th><th>Previous 5 / 10 / 20%</th><th>Current 5 / 10 / 20%</th><th>Center height mm</th></tr>{rows}</table></details>"""
    )


def compare(label, before, after, mood, out):
    old, now = map(read, (before, after))
    a = now["support"]["anatomy"]
    for k in ("origin", "radius"):
        if not np.allclose(old["support"]["anatomy"][k], a[k]):
            raise ValueError("Use the same subject and rest frame")
    out.mkdir(parents=True, exist_ok=False)
    passes = PASSES.copy()
    sweep = now["states"][mood].get("intermediate", [])
    event = ""
    if sweep:
        metric = "tissueTurns" if "tissueTurns" in sweep[0] else "turns"
        caption = "Skin sections" if metric == "tissueTurns" else "Profile including groove"
        worst = max(sweep, key=lambda s: max(s[metric]))
        drive = worst["strength"]
        passes["critical"] = (f"Intermediate peak {drive:.1%}", drive, False)
        passes["critical_normal"] = (f"{drive:.1%}  normals", drive, True)
        event = f"""<p>Checked  {len(sweep)}  intermediate samples. {caption} peak at {drive:.2%} strength ({max(worst[metric]):.1f}°). Use the buttons above to compare this instant at matching strength. Sampling times differ from the evenly spaced report.</p>"""
    cams = cameras(a, mood, passes)
    (out / "cameras.json").write_text(json.dumps(cams, indent=2), encoding="utf8")
    for tag, glb in zip(("previous", "current"), (before, after), strict=True):
        render(out, glb, tag, cams)
    prev, cur = (q["states"][mood] for q in (old, now))
    eq = now["support"]["equilibrium"][mood]
    links = " ".join(
        f'<a href="{p.as_uri()}">{caption}</a>'
        for p, caption in [
            (after.with_suffix(".html"), "Current model"),
            (after.parent / "oral.html", "Dental and jaw design"),
        ]
        if p.is_file()
    )
    title = html.escape(label)
    contact = eq.get("lipContact")
    note = (
        f"Open span as a fraction of corner distance  {contact['fraction']:.1%} (estimated)." if contact else ""
    )
    buttons = "".join(
        f'<button value="{k}">{name}</button>' for k, (name, *_) in passes.items()
    )
    grid = "<span></span><span>Front</span><span>−45°</span><span>+45°</span><span>Side</span>"
    for tag, name in [("previous", "Before"), ("current", "Current")]:
        grid += f"<strong>{name}</strong>"
        for angle in VIEWS:
            base = f"{tag}-color-{angle}.png"
            grid += f'<a href="{base}"><img alt="{name} {angle}" src="{base}" data-src="{base}"></a>'
    origin = np.array(a["origin"])
    r = a["radius"]

    def line(yz, col, dash=""):
        pts = " ".join(
            f"{170 + z * 88:.2f},{115 + y * 88:.2f}"
            for y, z in (np.array(yz) - origin[1:]) / r
        )
        return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.8" stroke-dasharray="{dash}"/>'

    profiles = "".join(
        line(record["profileYZ"], color)
        for record, color in [
            (old["states"]["rest"], "#abb5bd"),
            (prev, "#b8543a"),
            (cur, "#007a79"),
        ]
    )

    def peak(t):
        return max((t["increasing"], t["decreasing"]), key=lambda p: abs(p["degrees"]))

    rows = ""
    for s, t in zip(prev["profileTurns"], cur["profileTurns"], strict=True):
        first, last = peak(s), peak(t)
        w = last.get("witness")
        loc = ""
        if w:
            x, y, _ = (np.array(w["posed"]) - origin) / r
            loc = f"{'Lip edge' if w['onRim'] else 'Skin'} {x:+.2f}  /  {y:+.2f}"
        rows += f"<tr><td>{t['spanOverRadius']:.0%}</td><td>{abs(first['degrees']):.1f}°</td><td>{abs(last['degrees']):.1f}°</td><td>{loc}</td></tr>"
    diagnostic = " / ".join(now["review"] + now["errors"]) or "Inspect visually"
    stage = eq.get("rimStages")
    layers = ""
    if stage:
        layers = "".join(
            line(np.array(stage[k] + [stage[k][0]])[:, 1:], color, dash)
            for k, color, dash in [
                ("intent", "#5265b9", "4 2"),
                ("delivered", "#007a79", ""),
            ]
        )
    chart = '<svg viewBox="0 0 232 304"><rect width="232" height="304" fill="url(#grid)"/><path d="M0 115H232 M170 0V304" stroke="#c4c6c6"/>'
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width"><title>{title}</title>
    <style>body{{background:#f6f4ef;color:#20323c;font:15px/1.6 system-ui;margin:2vw auto;width:94%;max-width:1320px}}h1{{font-size:24px;margin:0}}a{{color:#086863}}header,nav{{display:flex;align-items:center;gap:8px;flex-wrap:wrap}}header{{justify-content:space-between}}nav{{margin:16px 0}}
    button{{font:inherit;border-radius:6px;border:1px solid #b4c5c2;background:white;cursor:pointer;padding:5px 14px}}button[aria-pressed=true]{{background:#155e5a;color:white}}main{{display:grid;grid-template-columns:4em repeat(4,minmax(0,1fr));gap:6px;align-items:center;text-align:center}}img{{width:100%;display:block}}article{{display:flex;flex-wrap:wrap;gap:18px;padding:16px;background:white;margin-top:18px}}figure{{margin:0;flex:1;min-width:175px;max-width:250px}}section{{min-width:min(380px,100%);flex:2}}td,th{{border-bottom:1px solid #ddd;padding:5px}}table{{border-collapse:collapse;width:100%;text-align:left}}aside{{color:#914329;overflow-wrap:anywhere}}small{{font-size:13px}}</style>
    <header><h1>{title}</h1><div>{links}</div></header>
    <nav>{buttons}<small>Click to enlarge. Grid shows the profile at full strength.</small></nav>
    <main>{grid}</main>{path_report(out, before, after, mood)}
    <svg height="0"><defs><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse" x="170" y="115"><path d="M0 22V0H22" fill="none" stroke="#dadddf"/></pattern></defs></svg>
    <article><figure><b>Frontmost skin</b>{chart}{profiles}</svg><small>Gray shows neutral, <span style="color:#b8543a">red previous</span>, <span style="color:#007a79">green current</span></small></figure>
    <figure><b>Current lip edge</b>{chart}{layers}</svg><small>Dashed blue shows design, green the solved surface</small></figure>
    <section><b>Profile including groove</b>
    <table><tr><th>Interval</th><th>Before</th><th>Current</th><th>Current position X /  Y</th></tr>{rows}</table>
    <p>Origin at mouth center, half closed width = 1, +Y down. Grid spacing is 0.25. Compare absolute angle changes between adjacent segments. The leading point shifts from lip to recessed corner with height. Inspect the surface before classifying a fold.{note}</p>
    {event}<aside>All expressions pending review {html.escape(diagnostic)}</aside></section></article>"""
    page += """<script>const btn=[...document.querySelectorAll('button')];for(const b of btn)b.onclick=()=>{for(const a of btn)a.setAttribute('aria-pressed',a===b);for(const img of document.querySelectorAll('main img')){img.src=img.parentNode.href=img.dataset.src.replace('-color-','-'+b.value+'-')}};btn.find(b=>b.value==='third').click()</script></html>"""
    (out / "index.html").write_text(page, encoding="utf8")
    (out / "source.json").write_text(
        json.dumps(
            {
                "label": label,
                "mood": mood,
                "assets": [
                    {
                        "path": str(f),
                        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    }
                    for f in (before, after)
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("mood", choices=["happy", "laugh"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare(
        args.label,
        args.before.resolve(),
        args.after.resolve(),
        args.mood,
        args.out.resolve(),
    )
