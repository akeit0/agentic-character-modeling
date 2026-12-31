"""Compare the continuous lip design with the actual exported profile."""

import html

import numpy as np

from .oral_mechanics import Rest, chin_tangent, depth_profile


def write(folder, relations):
    support = relations.get("support") or {}
    if not support.get("anatomy"):
        return None
    spec = support["anatomy"]
    a = Rest(
        **{
            k: np.asarray(v) if isinstance(v, list) else v
            for k, v in spec["rest"].items()
        }
    )
    o = np.array(spec["origin"])[1:]
    r = spec["radius"]
    states = relations["states"]
    flags = sorted(set(relations.get("review", []) + relations.get("errors", [])))
    header = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Opening design and profile</title><style>
    body{background:#f6f4ee;color:#233445;font:15px/1.7 system-ui,sans-serif;max-width:1200px;margin:auto;padding:3vw}
    h1{font-size:26px}h2{margin:0;font-size:20px}section{background:white;border:1px solid #ddd9ce;border-radius:12px;padding:18px}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(445px,100%),1fr));gap:18px}svg{width:100%;display:block}
    b{color:#a43355}strong{color:#096e69}em{font-style:normal;color:#b15b0a}aside{font-family:monospace;color:#953f28}
    li{margin:.3em}ul{padding-left:18px}</style><h1>Opening design and profile</h1>
    <p>Gray shows neutral. <strong>Green marks the opening before transfer to skin</strong>.<b>Magenta traces frontmost exported skin at each height</b>. Front is right. Dots show incisor motion, blue the chin skin and orange an estimated internal jaw anchor. Grid spacing is one eighth of neutral mouth width.</p>
    <p>Lip edge and leading skin point may differ. Preserve that distinction. Locate the first bend in the green design or during transfer to cheeks and chin. Check oblique normals, visible teeth and intermediate poses.</p>
    <aside>Pending FLAGS</aside><p>Angles below locate peak profile turns at intervals of 5%, 10% and 20% of half the neutral mouth width. As the mouth opens, the leading point shifts among upper lip, corner and lower lip. Angles across the groove describe the outline. Check outward sections from each edge for skin steps.</p>
    <svg style="height:0"><defs><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse" x="355" y="132"><path d="M0 22V0H22" fill="none" stroke="#dcdfe4"/></pattern></defs></svg><main>"""
    page = header.replace("FLAGS", html.escape(" / ".join(flags) or "Visual comparison"))

    def project(yz):
        return np.array([355.0, 132.0]) + np.asarray(yz)[..., ::-1] * 88

    def trace(q, color, dash="", width=2.5):
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in project(q))
        return f'<polyline points="{pts}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" stroke-linejoin="round" fill="none"/>'

    def arrow(q, color, dash=""):
        x, y = project(q[-1])
        return (
            trace(q, color, dash, 1.8)
            + f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.6" fill="{color}"/>'
        )

    def surface(key):
        return (np.array(states[key]["profileYZ"]) - o) / r

    for key, label in [("happy", "Smile"), ("laugh", "Laugh")]:
        if key not in support["equilibrium"]:
            continue
        row = support["equilibrium"][key]
        acting = row["acting"]
        state = states[key]
        _, u, b, l, p, d, q, _, _, lower, chin, chinback = row["control"]
        v = np.linspace(0.0, 1.0, 65)
        top = depth_profile(v, u, b, l, p, d, lower, q)
        bottom = depth_profile(
            v,
            u,
            b,
            l,
            p,
            d,
            lower,
            q,
            True,
            end=chin_tangent(a, l, lower, chin, chinback),
        )
        line = np.vstack(
            (np.c_[v * b - u, -top], np.c_[b - u + v * (l + u - b), -bottom])
        )
        contact = row.get("lipContact")
        if contact:
            # Preserve the design recorded by older runs, even though
            # current generators no longer infer a lateral lip seal.
            intent = row.get("rimStages", {}).get("intent")
            line = None if intent is None else (np.asarray(intent)[:, 1:] - o) / r
        fixed = a.crown - np.array([support["lift"], support["setback"]]) / r
        path = trace(surface("rest"), "#9aa4b5") + trace(surface(key), "#ac345b")
        if line is not None:
            path += trace(line, "#007870", "6 3")
        path += trace(fixed, "#54416b", "", 3.3)
        path += arrow(
            [a.lower, (np.array(acting["lowerEdge"]) - o) / r], "#54416b", "4 2"
        )
        path += arrow([a.mental, (np.array(acting["bonePoint"]) - o) / r], "#c17b27")
        before = (np.array(row["chinRest"])[1:] - o) / r
        path += arrow([before, before + np.array(row["chinTravel"]) / r], "#2852ac")
        turns = []
        for t in state["profileTurns"]:
            v1, v2 = t["increasing"], t["decreasing"]
            turns.append(
                f"<li>{100 * t['spanOverRadius']:.0f}% {v1['degrees']:+.1f}° {v2['degrees']:+.1f}°</li>"
            )
        source = (
            "Registered upper edge"
            if row["intent"].get(
                "registered_arch",
                row["acting"].get("upper", {}).get("source") == "trace",
            )
            else "Provisional expression input"
        )
        if contact:
            source += f" / open fraction of corner span  {contact['fraction']:.0%} (estimated)"
        page += f"""<section><h2>{label} {source}</h2>
        <svg viewBox="0 0 465 492"><rect x="3" y="6" width="458" height="480" fill="url(#grid)"/>
        <path d="M3 132H461 M355 6V486" stroke="#c9cfd4"/>{path}</svg>
        <strong>Tooth motion and chin sliding</strong>
        <p>Forward motion of dental pivot {acting["jointSlide"][1] / r:.2f} Vertical chin motion relative to jaw  {acting["mentalSlip"][0] / r:+.2f}  / depth  {acting["mentalSlip"][1] / r:+.2f}. Half the closed mouth width equals 1.</p>
        <ul>{"".join(turns)}</ul></section>"""
    (folder / "oral.html").write_text(page + "</main></html>", encoding="utf8")
    return dict(status="hold", report="oral.html", review=flags)
