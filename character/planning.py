"""Evidence and shared constraints. This module runs before making any 3D mesh."""

from copy import deepcopy
import numpy as np
from PIL import Image, ImageDraw
from .design import plate
from .survey import outline
from .fitting import table
from .hair import Meridian, NAMES

# These are sampling bands in the calibrated drawing plane. They identify
# visible borders, not materials. The creator decides what owns a border.
BANDS = [
    ("crown", 10, 157),
    ("temple", 157, 278),
    ("eyes", 278, 312),
    ("cheek", 312, 370),
    ("chin", 370, 429),
    ("neck", 429, 488),
    ("shoulder", 488, 569),
    ("arm", 569, 651),
    ("chest", 651, 765),
    ("waist", 765, 821),
]


def collect(image, book, folder):
    count = book["views"]
    columns = min(count, 4)
    atlas = Image.new(
        "RGB", (320 * columns, 504 * ((count + columns - 1) // columns)), "#f4f4f6"
    )
    pen = ImageDraw.Draw(atlas)
    bands = {}
    for i in range(count):
        pic = plate(image, book, i)
        fg = outline(np.asarray(pic, float))
        draw = ImageDraw.Draw(pic, "RGBA")
        if fg is not None:
            left = fg.argmax(1) - 320
            right = 319 - fg[:, ::-1].argmax(1)
            center = book["origin"][0] if i == 0 else image.width / (2 * count)
            lo, hi = (
                max(-320, -center / book["scale"]),
                min(319, (image.width / count - center) / book["scale"]),
            )
            rows = []
            for y in range(10, 821, 4):
                a, b = int(left[y + 80]), int(right[y + 80])
                if b - a < 18 or a < lo + 4 or b > hi - 4:
                    continue
                rows.append([y, a, b])
                for x in (320 + a, 320 + b):
                    draw.ellipse((x - 2, y + 78, x + 2, y + 82), fill="#028575")
            if rows:
                bands[i] = np.asarray(rows)
        for label, low, high in BANDS:
            draw.line((0, low + 80, 640, low + 80), fill=(27, 54, 101, 85), width=1)
            draw.text((8, low + 81), str(low), fill="#07345f")
        u, v = 320 * (i % columns), 504 * (i // columns)
        atlas.paste(pic.resize((320, 480), Image.Resampling.LANCZOS), (u, v + 24))
        pen.text(
            (u + 10, v + 5),
            f"#{i}   /   {len(bands.get(i, ()))} sections",
            fill="#263244",
        )
    atlas.save(folder / "atlas.png")
    book["visibleSections"] = {str(i): v.tolist() for i, v in bands.items()}
    return bands


def conflicts(bands, book):
    """Compare widths, which are invariant to horizontal translation of a tile."""
    if book["views"] != 8:
        return []
    out = []
    for i, j in [(2, 6), (3, 5)]:
        if i not in bands or j not in bands:
            continue
        y, a, b = np.intersect1d(bands[i][:, 0], bands[j][:, 0], return_indices=True)
        w = [np.diff(bands[k][ids, 1:], axis=1).ravel() for k, ids in [(i, a), (j, b)]]
        for label, lo, hi in BANDS:
            m = (y >= lo) & (y < hi)
            if m.sum() < 4:
                continue
            delta = abs(w[0][m] - w[1][m]) * book["scale"]
            out.append(
                dict(
                    tiles=[i, j],
                    area=label,
                    medianPx=round(float(np.median(delta)), 2),
                    range=[lo, hi],
                    count=int(m.sum()),
                )
            )
    return sorted(out, key=lambda a: -a["medianPx"])


def propose(bands, book, proposed):
    # Leave uncertain occlusions unassigned. In particular an earpiece is
    # often wider than the hair, and a sleeve is wider than the rib cage.
    def rows(tile, stations, fn, lo, hi):
        if tile not in bands:
            return []
        result = []
        for y in stations:
            a = bands[tile]
            q = a[abs(a[:, 0] - y) <= 4]
            if not len(q):
                continue
            v = round(float(np.median(fn(q))))
            if lo < v < hi:
                result.append([y, v])
        return result

    arms = rows(
        0, [569, 587, 609, 625, 637], lambda q: (q[:, 2] - q[:, 1]) / 2, 145, 290
    )
    if len(arms) >= 3:
        proposed.setdefault("arm", arms)
    if book["views"] == 8:
        for key, levels in [
            ("nose", [294, 310, 325, 336, 350, 369, 389, 404]),
            ("chest", [603, 630, 660, 690, 720, 750, 781]),
        ]:
            fitted = rows(
                6, levels, lambda q: -q[:, 1], 90, 215 if key == "nose" else 270
            )
            if len(fitted) >= 4:
                proposed.setdefault(key, fitted)
    book["candidates"] = deepcopy(proposed)


def diagnose(plan):
    """Return independent conflicts together, including unrelated regions."""
    from .eye_design import problems

    errors = problems(plan.get("eyes"))

    def need(ok, msg):
        if not ok:
            errors.append(msg)

    f = plan.get("face", {})
    for key, low, high in [
        ("breadth", 0.58, 1.24),
        ("eyeScale", 0.45, 1.15),
        ("jawScale", 0.78, 1.16),
        ("cornerLift", -1, 5),
        ("depthFairing", 0, 138),
    ]:
        if key in f:
            need(low <= f[key] <= high, f"face.{key} outside {low}..{high}")
    prop = plan.get("proportions", {})
    need(
        "armTurn" not in prop or len(prop.get("shoulderPivot", [])) == 2,
        "armTurn needs shoulderPivot",
    )
    valid = {}
    for key, rows in {**prop, **plan.get("observations", {})}.items():
        if key in ("neckRadius", "armTurn", "shoulderPivot"):
            continue
        try:
            valid[key] = table(rows)
        except ValueError:
            errors.append(f"{key} stations must increase")
    if "jaw" in valid:
        need(valid["jaw"][0, 1] > f.get("mouthY", 358), "jaw crosses mouth")
    if "shoulder" in valid:
        need(valid["shoulder"][:, 1].min() > 450, "shoulder enters head seam")
    if "torso" in valid and "arm" in valid:
        x, body = valid["torso"].T
        y, arm = valid["arm"].T
        common = np.unique(np.r_[x, y])
        common = common[(common >= max(x[0], y[0])) & (common <= min(x[-1], y[-1]))]
        need(
            (np.interp(common, x, body) < np.interp(common, y, arm)).all(),
            "arm outer edge lies inside torso",
        )
    h = plan.get("hair")
    if h:
        try:
            Meridian(h)
        except (ValueError, IndexError, KeyError, TypeError) as e:
            errors.append(f"hair envelope: {e}")
        for i, lock in enumerate(h.get("locks", [])):
            if len(lock) < 3:
                errors.append(f"root {i}: missing ends")
                continue
            role, fork, *tips = lock
            need(role in NAMES, f"root {i}: unknown role")
            if role == "hairline":
                continue
            for j, t in enumerate(tips):
                need(
                    len(t) == 5
                    and t[0] > 0
                    and t[1] > fork + 9
                    and t[1] <= h["sections"][-1][0],
                    f"root {i}/{j}: mass or release outside section",
                )
        for aim in h.get("aim", []):
            try:
                i, j = aim["root"], aim["tip"]
                target = h["locks"][i][j + 2]
                need(
                    len(target) == 5 and i >= 0 and j >= 0, f"invalid free tip {i}/{j}"
                )
            except (KeyError, IndexError, TypeError):
                errors.append(f"invalid tip {aim}")
    ids = set()
    for layer in plan.get("parts", []):
        name = layer.get("id", "")
        need(
            name.isidentifier() and name not in ids,
            "duplicate or invalid attachment " + name,
        )
        ids.add(name)
        need(
            layer.get("joint") in ("Head", "Chest", "Neck"), "invalid joint for " + name
        )
        for i, item in enumerate(layer.get("geometry", [])):
            need(
                int("path" in item or "pathPins" in item)
                + sum(k in item for k in ("radii", "panel", "sections", "rail", "shell"))
                == 1,
                f"{name}/{i}: choose one surface",
            )
            if isinstance(item.get("paint"), str):
                need(
                    item["paint"] in plan.get("colors", {}),
                    f"{name}/{i}: missing paint {item['paint']}",
                )
    return errors


def combine(plan, book=None):
    """One regularised solve for transverse size and centre from all accepted views.

    projected rows = [height, yaw, left, right, confidence]. All four edges
    (including both obliques) constrain the SAME section. Never fit each
    camera with a separate head size. End targets are inverted afterwards.
    """
    from scipy.optimize import minimize
    from scipy.interpolate import PchipInterpolator

    h = plan.get("hair")
    if not h:
        return {}
    base = Meridian(h)
    rows = np.array(h["sections"], float)
    original = rows[:, 1:]
    targets = plan.get("observations", {})
    projected = np.array(h.pop("projected", []), float).reshape(-1, 5)
    spans = []
    for i, angle, low, high, confidence in h.pop("bands", []):
        sections = (book or {}).get("visibleSections", {}).get(str(i), [])
        usable = [
            [y, angle, b - a, confidence] for y, a, b in sections if low <= y <= high
        ]
        if len(usable) < 3 or confidence <= 0:
            raise ValueError(f"Unobserved hair span in view {i} at {low}..{high}")
        spans.extend(usable)
    spans = np.asarray(spans, float).reshape(-1, 4)
    if len(projected) and (
        not np.isfinite(projected).all()
        or (projected[:, 2] >= projected[:, 3]).any()
        or (projected[:, 4] <= 0).any()
    ):
        raise ValueError("Invalid projected interval")
    # These are unordered observations. Accumulation order otherwise changes
    # finite-difference gradients and the stopping point of the constrained fit.
    for samples in (projected, spans):
        samples[:] = samples[np.lexsort(samples.T[::-1])]
    selected = {
        k: np.array(targets[k], float)
        for k in ("hairWidth", "hairFront", "hairBack")
        if k in targets
    }
    if not selected and not len(projected) and not len(spans):
        return {}
    # The material's outside face sits above the guiding surface. The
    # approximation is used only for the initial solve, never for validation.
    loft = np.median(base.lift) + base.start + 1

    def values(flat):
        radii = flat.reshape(-1, 3)
        curve = PchipInterpolator(rows[:, 0], radii)

        def section(y):
            c = np.clip((base.equator - y) / base.height, 0, 1)
            r = np.sqrt(1 - c * c)
            w, front, back = curve(np.clip(y, base.equator, base.bottom)).T
            shift = 1 - r * r * (3 - 2 * r)
            return (
                (w + loft) * r,
                ((front + back) / 2 + loft) * r,
                (front - back) * r / 2 + shift * base.part[2],
                shift * base.part[0],
            )

        e = {}
        for k, v in selected.items():
            y, target = v.T
            w, b, z, x = section(y)
            pred = {"hairWidth": w + abs(x), "hairFront": z + b, "hairBack": b - z}[k]
            e[k] = pred - target
        if len(projected):
            y, angle, l, u, weight = projected.T
            w, b, z, x = section(y)
            si, co = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
            center = x * co - z * si
            half = np.hypot(w * co, b * si)
            e["projected"] = np.r_[center - half - l, center + half - u]
        if len(spans):
            y, angle, width, weight = spans.T
            w, b, z, x = section(y)
            si, co = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
            e["spans"] = 2 * np.hypot(w * co, b * si) - width
        return e

    start = original.ravel()

    def metrics(x):
        return np.array([abs(v).mean() for v in values(x).values()])

    baseline = metrics(start)

    def cost(x):
        # Give each evidence family one vote. A denser sampling of the
        # same drawing must not overrule the other directions.
        error = values(x)
        terms = []
        for key, r in error.items():
            weight = 1.0
            if key == "spans":
                weight = spans[:, 3]
            if key == "projected":
                weight = np.tile(projected[:, 4], 2)
            terms.append(np.mean(weight * 25 * (np.sqrt(1 + (r / 5) ** 2) - 1)))
        d = (x - start).reshape(-1, 3)
        return (
            sum(terms) + 0.22 * np.mean(d * d) + 0.26 * np.mean(np.diff(d, axis=0) ** 2)
        )

    # Solve inside the intersection of existing observation bounds. An
    # infeasible improvement leaves the measured design intact and visible.
    result = minimize(
        cost,
        start,
        method="SLSQP",
        bounds=[(0.01, None)] * len(start),
        constraints=[dict(type="ineq", fun=lambda x: baseline - metrics(x))],
        options=dict(ftol=1e-7, maxiter=70),
    )
    joint = (
        result.x
        if result.success
        and np.all(metrics(result.x) <= baseline + 1e-6)
        and cost(result.x) < cost(start)
        else start
    )
    h["sections"] = np.c_[rows[:, 0], joint.reshape(-1, 3)].tolist()

    def report(x):
        return {k: round(float(np.abs(v).mean()), 3) for k, v in values(x).items()}

    return dict(
        before=report(start),
        after=report(joint),
        state="shared" if joint is not start else "kept-input",
        projectedRows=len(projected) + len(spans),
        stations=len(rows),
    )
