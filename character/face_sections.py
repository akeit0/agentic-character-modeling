"""Measure the exported face and the *inputs* of its single surface solve."""

import json

import numpy as np

from core.face.silhouette import Surface
from tools.foundation.surface_review import Review

from .visibility import DIRECTIONS, chord_peak

STAGES = {
    "base": "Base mesh",
    "registration": "Front position",
    "profile": "Profile support",
    "orbit": "Eye support",
    "surface": "Facial surface",
    "assembly": "Assembly",
    "export": "GLB",
}


def sections(mesh, eye=280, chin=418):
    """Relative falloff, in hundredths of the registered eye-to-chin distance."""
    surf = Surface([mesh])
    unit = abs(chin - eye) / 100
    if not unit:
        raise ValueError("Invalid eye to chin height")

    def hit(x, y):
        return surf.hit(x * unit, eye + np.sign(chin - eye) * y * unit)

    y = np.arange(17, 55, 0.25)
    center = hit(0, y)
    if not np.isfinite(center).all() or np.argmax(center) in (0, len(y) - 1):
        raise ValueError("Missing nasal tip in the registered head")
    tip = y[center.argmax()]
    x = np.arange(-18, 19, dtype=float)
    heights = np.array([-15, -7, 0, 6, 13])
    z = hit(x, (tip + heights)[:, None])
    if not np.isfinite(z).all():
        raise ValueError("Incomplete nose sections")
    drop = (z[:, 18:19] - z).astype(float) / unit
    return {
        "tip": float(tip),
        "x": x.tolist(),
        "offset": heights.tolist(),
        "drop": drop.round(4).tolist(),
        "fallAt6": ((drop[:, 12] + drop[:, 24]) / 2).round(3).tolist(),
    }


def windows(rows, side):
    """Intersect the apertures once, so XY cannot drift across stages."""
    boxes = np.array([r["cheeks"][side]["bounds"] for r in rows])
    low, top = boxes[:, :2].max(0)
    high, bottom = boxes[:, 2:].min(0)
    # cheek_windows starts one unit below the lowest rim vertex.
    x = np.arange(low, high + 0.25, 0.5)
    if side == "left":
        x = x[::-1]
    return np.meshgrid(x, np.arange(top + 2, bottom, 0.5))


def stations(meshes, rows, side):
    x, y = windows(rows, side)
    planes = {name: Surface([m]).hit(x, y) for name, m in meshes.items()}
    good = np.logical_and.reduce([np.isfinite(z) for z in planes.values()])
    data = {}
    for name, z in planes.items():
        z = np.where(good, z, np.nan)
        data[name] = {k: chord_peak(z, x, y, *axis) for k, axis in DIRECTIONS.items()}
    # Track the same chord through all stages as well as each stage's maximum.
    peak = max(data["registration"], key=lambda key: data["registration"][key]["peak"])
    u, v = data["registration"][peak]["at"]
    dy, dx = DIRECTIONS[peak]
    if side == "left":
        dx = -dx
    q = np.linspace(-1, 1, 41)
    a, b = u + dx * q * 0.5, v + dy * q * 0.5
    for name, m in meshes.items():
        z = Surface([m]).hit(a, b)
        if not np.isfinite(z).all():
            raise ValueError("Missing depth along common cheek chord")
        data[name]["signed"] = round(float((z[0] + z[-1]) / 2 - z[len(z) // 2]), 4)
        if (
            name == "registration"
            and abs(max(0, data[name]["signed"]) - data[name][peak]["peak"]) > 0.0002
        ):
            raise ValueError("Fixed chord disagrees with peak on registration")
        data[name]["trace"] = z.round(4).tolist()
    return {
        "stages": data,
        "axis": peak,
        "at": [u, v],
        "x": a.round(3).tolist(),
        "y": b.round(3).tolist(),
        "window": [float(k) for k in (x.min(), y.min(), x.max(), y.max())],
    }


def aperture_shift(before, after):
    """Measure the entire lip and lid boundaries despite GLB vertex reordering."""
    from scipy.spatial import cKDTree

    from core.face.skindisk import loops

    def boundaries(mesh):
        rows = {}
        for ids in loops(mesh.f):
            p = mesh.p[ids]
            if p[:, 2].mean() <= 45:
                continue
            label = (
                "left" if p[:, 0].max() < 0 else "right" if p[:, 0].min() > 0 else "lip"
            )
            if label in rows:
                raise ValueError("Ambiguous aperture boundary")
            rows[label] = p
        if set(rows) != {"lip", "left", "right"}:
            raise ValueError("Need both openings and the lip boundary")
        return rows

    a, b = boundaries(before), boundaries(after)
    return {
        key: round(
            float(
                max(
                    cKDTree(a[key]).query(b[key])[0].max(),
                    cKDTree(b[key]).query(a[key])[0].max(),
                )
            ),
            7,
        )
        for key in a
    }


class FaceReview(Review):
    """Retain just the triangles, including the untouched foundation."""

    def __init__(self):
        super().__init__()
        self.skins = {}

    def add(self, stage, part, mesh, stored=None, seam=()):
        from core.mesh import Mesh

        super().add(stage, part, mesh, stored, seam)
        if part == "Skin" and stage in STAGES:
            self.skins[stage] = Mesh(mesh.p.copy(), mesh.f.copy(), None)

    def save(self, folder):
        super().save(folder)
        steps = [self.rows["Skin_" + s] for s in self.skins]
        if "surface" not in self.skins or "registration" not in self.skins:
            raise ValueError("A registered face is required to trace the cheek")
        report = {
            "sha256": steps[-1].get("sha256"),
            "cheeks": {s: stations(self.skins, steps, s) for s in ("left", "right")},
            "nose": {k: sections(m) for k, m in self.skins.items()},
        }
        if (folder / "recipe.json").is_file():
            recipe = json.loads((folder / "recipe.json").read_bytes())
            guide = recipe.get("projection", {}).get("profile", {}).get("volume")
            if guide:
                from .volume import measure_volume

                report["volume"] = {
                    k: measure_volume(m, guide)[0] for k, m in self.skins.items()
                }
                if "orbit" in self.skins:
                    report["apertureShift"] = {
                        k: aperture_shift(self.skins["orbit"], m)
                        for k, m in self.skins.items()
                        if k in ("surface", "assembly", "export")
                    }
                    report["review"] = [
                        f"apertureShift.{stage}.{label}"
                        for stage, shifts in report["apertureShift"].items()
                        for label, value in shifts.items()
                        if value > 0.0001
                    ]
        (folder / "face-sections.json").write_text(
            json.dumps(report, allow_nan=False, indent=2), encoding="utf8"
        )
        write_page(report, folder)


def graph(values, scale=14, zero=36):
    """In the cheek plot, positive sag goes down. Nose graphs have equal XY scales."""
    coords = " ".join(
        f"{i * 144 / (len(values) - 1):.1f},{zero + scale * q:.1f}"
        for i, q in enumerate(values)
    )
    return f'<svg viewBox="0 0 144 78" width="144" height="78"><path d="M0 {zero}h144 M72 0v78" stroke="#ccd5d3" fill="none"/><polyline points="{coords}" fill="none" stroke="#056863" stroke-width="2"/></svg>'


def locate(report, folder):
    """Identify the measured chords on this export, in the render camera."""
    if not all(
        (folder / f).is_file()
        for f in ("views.json", "model-jaw0.png", "projection-review.json")
    ):
        return ""
    frame = json.loads((folder / "views.json").read_bytes()).get("jaw0", {}).get("view")
    if not frame or frame["yaw"] or frame["pitch"]:
        return ""
    rows = json.loads((folder / "projection-review.json").read_bytes())
    row = list(rows.values())[-1]
    measured = row.get("visibility", {}).get("observed", {}).get("cheek")
    if not measured:
        return ""
    size = frame["frame"]
    left, top = np.array(frame["at"][:2]) - size / 2
    svg = f'<svg viewBox="{left} {top} {size} {size}" style="width:100%"><image href="model-jaw0.png" x="{left}" y="{top}" width="{size}" height="{size}"/><g id="marks">'
    table = "<table><thead><tr><th>Screen</th><th>Depth</th><th>Probe</th></tr></thead>"
    for label, side in (("Left", "left"), ("Right", "right")):
        a = report["cheeks"][side]
        x0, y0, x1, y1 = a["window"]
        svg += f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="none" stroke="#04655e" stroke-width=".5" stroke-dasharray="2,2"/>'
        svg += f'<path d="M{a["x"][0]} {a["y"][0]} L{a["x"][-1]} {a["y"][-1]}" stroke="#04655e" stroke-width="1.35"/>'
        peak = max((measured[side][k] for k in DIRECTIONS), key=lambda v: v["peak"])
        x, y = peak["at"]
        if peak["peak"] > 0:
            svg += f'<circle cx="{x}" cy="{y}" r="2.3" fill="#bd451e" stroke="white" stroke-width=".8"/>'
        site = f"({x:g}, {y:g})" if peak["peak"] > 0 else "—"
        table += f"<tr><th>{label}</th><td>{peak['peak']:.4f}</td><td>{site}</td></tr>"
    table += "</table>"
    svg += "</g></svg>"
    text = """<h2>Exported face probes</h2><p>Dashed green lines mark the common region. Solid lines mark the chord measured at each stage. Orange marks the deepest valley in an expanded area based on final eye corners and mouth position. Only the current shape is shown.</p>"""
    text += (
        table
        + "<p><label><input type=\"checkbox\" checked onchange=\"document.getElementById('marks').style.display=this.checked?'':'none'\"> Show probes and chords</label></p>"
    )
    if all(k in row for k in ("IrisLToLashDepth", "IrisRToLashDepth")):
        text += f"<p>Depth from iris centre to upper lashes, screen left  {row['IrisRToLashDepth']:.2f}, right  {row['IrisLToLashDepth']:.2f}  drawing units. Review the profile and closed lids together.</p>"
    text += (
        '<p><a href="model-jaw-45.png">Left oblique</a> <a href="model-jaw45.png">Right oblique</a> <a href="model-eyeClosed.png">Eyes closed</a></p>'
        if (folder / "model-eyeClosed.png").is_file()
        else ""
    )
    return (
        "<section><article>"
        + svg
        + "</article><article>"
        + text
        + "</article></section>"
    )


def relief_panel(folder, stages):
    """Use the post-export measurements. Flat surfaces can pass the dip test."""
    if not stages:
        return paint_panel(folder)
    from .volume import cameras

    results = list(stages.values())[-1]
    page = """<h2>Cheek and forehead at an angle</h2>
<p>Even a smooth cheek can lack projection. Join the visible skin endpoints and measure outward distance at each height. The horizontal axis runs from under the eye to the chin. The vertical axis shows source pixels.<b style="color:#ad4925">Orange · drawing</b>, <b style="color:#056863">Green · current</b>. Angles are estimates.</p><section>"""
    for key, title in (("fit", "Fitting reference"), ("check", "Validation only")):
        row = results[key]
        heights = np.array(row["heights"])
        x = 24 + 350 * (heights - heights[0]) / np.ptp(heights)
        lo = min(0, np.floor(min(row["reference"] + row["model"])))
        hi = max(1, np.ceil(max(row["reference"] + row["model"])))
        scale = 106 / (hi - lo)
        page += f'<article><h3>{title} <small>Peak projection · drawing  {row["goal"]:.2f}  / current  {row["peak"]:.2f} px</small></h3><svg viewBox="0 0 394 143" style="width:100%;background:white">'
        for tick in np.linspace(lo, hi, 5):
            y = 15 + scale * (hi - tick)
            page += f'<path stroke="#d6dedc" d="M24 {y}H376"/><text x="1" y="{y + 3}" font-size="9">{tick:g}</text>'
        for values, color in ((row["reference"], "#ad4925"), (row["model"], "#056863")):
            coords = " ".join(
                f"{u:.3f},{15 + scale * (hi - v):.3f}"
                for u, v in zip(x, values, strict=True)
            )
            page += f'<polyline points="{coords}" stroke="{color}" stroke-width="2.6" fill="none"/>'
        page += "</svg></article>"
    vault = results["vault"]
    page += f"</section><p>Exposed forehead and temple projection at ±45°  {vault['left']:.2f}  /  {vault['right']:.2f}  drawing units, from the chord at heights 120–280. The base guides the shape hidden by hair.</p>"
    page += "<article><table><thead><tr><th>Stage</th><th>Cheek · fit px</th><th>Cheek · check px</th><th>Forehead · left</th><th>Forehead · right</th></tr></thead>"
    for name, stage in stages.items():
        page += f"<tr><th>{STAGES[name]}</th><td>{stage['fit']['peak']:.2f}</td><td>{stage['check']['peak']:.2f}</td><td>{stage['vault']['left']:.2f}</td><td>{stage['vault']['right']:.2f}</td></tr>"
    page += "</table></article><p>Compare peak cheek projection across angles. The check view is excluded from fitting.</p>"
    for key, label in (("fit", "Fit side"), ("check", "Check side")):
        row = results[key]
        angle = abs(row["yaw"])
        low, high = row["peakAtYawMinusPlus5"]
        page += f"<p>{label} {angle - 5:g}° at  {low:.2f} px, {angle:g}° at  {row['peak']:.2f} px, {angle + 5:g}° at  {high:.2f} px</p>"
    page += "<aside>"
    for angle in cameras(results):
        for layer, label in (("face", "Hair hidden"), ("all", "Hair visible")):
            file = f"model-arc{angle:g}{layer}.png"
            if (folder / file).exists():
                page += f'<a href="{file}"><img src="{file}" alt="{angle}°">{angle}° {label}</a>'
    return page + "</aside>" + paint_panel(folder)


def paint_panel(folder):
    page = ""
    if (folder / "nose-paint.json").is_file():
        paint = json.loads((folder / "nose-paint.json").read_bytes())
        page += "<h2>Nose position in front view</h2><p>The nose mark and highlight were measured again in the front render without hair. Values use source coordinates. Judge the nose tip in profile separately.</p><table><thead><tr><th>Mark</th><th>Drawing</th><th>Render</th><th>Distance</th></tr></thead>"
        for key, label in (("shade", "Nose dot"), ("light", "White highlight")):
            m = paint["observed"][key]
            if m.get("missing"):
                page += f'<tr><th>{label}</th><td colspan="3">Undetected</td></tr>'
            else:
                page += f"<tr><th>{label}</th><td>{m['target']}</td><td>{m['center']}</td><td>{m['distancePx']:.3f} px</td></tr>"
        page += "</table>"
    return page


def write_page(report, folder):
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trace facial sections</title><style>
body{font:15px/1.75 system-ui,sans-serif;background:#f5f5f2;color:#192e37;margin:30px auto;max-width:1160px;padding:0 18px}h1{font-size:26px}h2{margin:24px 0 6px}h3,p{margin:6px 0 14px}a{color:#07675d}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:20px}article{overflow:auto}
table{width:100%;border-collapse:collapse;background:white;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #dde6e3;text-align:right;padding:4px 8px}th:first-child{text-align:left}thead,tr:last-child{background:#e2efeb}svg{display:block;margin:auto}aside{display:flex;flex-wrap:wrap;gap:8px}aside a{flex:1;min-width:180px}img{width:100%;height:auto}small{font-size:13px;color:#445d64}
</style><h1>Trace facial sections</h1>
<p>Sample identical front regions from the base onward. Front, profile and eye support are joint inputs to the surface fit. Inspect relief from the facial surface stage onward.</p>
"""
    for file, title in (
        ("matched.html", "Drawing and current model"),
        ("projection.html", "Projection lines"),
        ("cheeks.png", "Normals and raking light"),
        ("face-sections.json", "Section data"),
    ):
        if (folder / file).exists():
            page += f'<a href="{file}">{title}</a>   '
    page += "<h2>Cheek valley</h2><p>At each stage measure the deepest inward deviation from a chord about 20 units long. Zero means no valley in that direction. The last column tracks the deepest chord from front registration. Positive means a hollow, negative means outward curvature. Vertical magnification is about 2×.</p><section>"
    for label, side in [("Screen left", "left"), ("Screen right", "right")]:
        item = report["cheeks"][side]
        page += f"<article><h3>{label} <small>Fixed midpoint {item['at']} {item['axis']}</small></h3>"
        page += "<table><thead><tr><th>Stage</th><th>Horizontal</th><th>Vertical</th><th>Oblique</th><th>Fixed point</th><th>Section and chord</th></tr></thead>"
        for key, row in item["stages"].items():
            diag = max(row[k]["peak"] for k in DIRECTIONS if not k.startswith("near_"))
            z = np.array(row["trace"])
            chart = graph(np.linspace(z[0], z[-1], len(z)) - z)
            page += f"<tr><th>{STAGES[key]}</th><td>{row['near_horizontal']['peak']:.3f}</td><td>{row['near_vertical']['peak']:.3f}</td><td>{diag:.3f}</td><td>{row['signed']:+.3f}</td><td>{chart}</td></tr>"
        page += "</table></article>"
    page += "</section><p><small>Sample in drawing units at 0.5 intervals from below the eye to just above the mouth. Projection checks also sample beyond that shared range using each model’s openings.</small></p>"
    page += locate(report, folder)
    page += relief_panel(folder, report.get("volume"))
    if report.get("apertureShift"):
        page += "<h2>Lid and lip edges</h2><p>Maximum displacement of both eye rims and lips since eye alignment. Measure each vertex to the nearest point on the corresponding rim in both directions, in drawing units.</p><table><thead><tr><th>Stage</th><th>Screen left</th><th>Screen right</th><th>Lips</th></tr></thead>"
        for stage, row in report["apertureShift"].items():
            page += f"<tr><th>{STAGES[stage]}</th><td>{row['left']:.6f}</td><td>{row['right']:.6f}</td><td>{row['lip']:.6f}</td></tr>"
        page += "</table>"
    page += "<h2>Bridge to underside of nose</h2><p>Set the eye-to-chin span to 100. Take sections above and below the tip. Values average the recession six units either side of centre. Inspect sides individually. Larger values suggest a narrower central ridge. The bottom row shows final sections. Hidden nostril wings are inferred.</p><article><table><thead><tr><th>Stage</th>"
    page += (
        "".join(
            f"<th>{label}</th>"
            for label in ("Nose bridge −15", "Nose bridge −7", "Nose tip 0", "Below tip +6", "Upper lip side +13")
        )
        + "</tr></thead>"
    )
    for key, cut in report["nose"].items():
        page += (
            f"<tr><th>{STAGES[key]}</th>"
            + "".join(f"<td>{q:.2f}</td>" for q in cut["fallAt6"])
            + "</tr>"
        )
    cut = list(report["nose"].values())[-1]
    page += (
        "<tr><th>Cross section</th>"
        + "".join(f"<td>{graph(line, 4, 4)}</td>" for line in cut["drop"])
        + "</tr></table></article><aside>"
    )
    for key, title in (
        ("Front", "Front"),
        ("ThreeQuarter", "Oblique"),
        ("Below", "From below"),
        ("Side", "Near profile"),
    ):
        file = "model-nose" + key + ".png"
        if (folder / file).exists():
            page += f'<a href="{file}"><img src="{file}" alt="{title}">{title}</a>'
    page += '</aside><h2>Normals and raking light from both sides</h2><a href="cheeks.png"><img src="cheeks.png" alt="Matched cameras across stages"></a></html>'
    (folder / "face-sections.html").write_text(page, encoding="utf8")
