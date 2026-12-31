"""Build the measured face from rest, with projection and profile as independent data."""

from dataclasses import replace

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from core.face.skindisk import loops
from core.fair import operators
from core.mesh import smooth
from tools.foundation.apertures import seat_optics

from .fitting import delta, table
from .section_fit import polar


def broad_support(skin, guide):
    """Only slow changes in depth belong to the shared face, jaw and mouth.

    Resample in physical height before filtering the displacement. Dense
    nose observations still enter construct_depth unfiltered. The support
    length is the lip protection radius used in depth_field, in head units.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    from .fitting import profile

    h, z = table(guide).T
    radius = 14.0
    q = np.linspace(h.min(), h.max(), int(np.ceil(np.ptp(h))) + 1)
    source = profile(skin.p, skin.f, "nose", q)
    shift = PchipInterpolator(h, z)(q) - source
    coarse = gaussian_filter1d(shift, radius / (q[1] - q[0]), mode="nearest")
    ids = (
        np.linspace(0, len(q) - 1, int(np.ceil(np.ptp(h) / radius)) + 1)
        .round()
        .astype(int)
    )
    return np.c_[q, source + coarse][ids]


def depth_field(skin, guide, mouth):
    """Fit a single symmetric thin plate to changes from the registered profile.

    The scalar shifts are inferred from an envelope, not 3D feature points.
    Bilateral ties attenuate profile detail towards the temples. A small
    regularizer (squared drawing units) avoids exact fits to adjacent samples.
    """
    line = delta(skin.p, skin.f, "nose", guide)
    rigid = float(line(mouth))
    # Hold the lip seal together. Other samples correspond to the measured profile.
    stations = table(guide)[:, 0]
    stations = stations[abs(stations - mouth) > 14]
    x, y = np.meshgrid(np.linspace(-32, 32, 7), mouth + np.array([-12, 0, 12]))
    fixed = np.c_[x.ravel(), y.ravel()]
    side = np.array([[-155, 210], [155, 210], [-155, 405], [155, 405], [0, 190]])
    anchors = np.vstack([fixed, side, np.c_[stations * 0, stations]])
    offsets = np.r_[np.zeros(len(fixed) + len(side)), line(stations) - rigid]
    sheet = RBFInterpolator(anchors, offsets, smoothing=8, kernel="thin_plate_spline")

    def field(p):
        u, v, z = p.T
        q = p.copy()
        w = smooth(8, 108, z) * smooth(442, 408, v) * smooth(115, 235, v)
        residual = sheet(p[:, :2])
        seal = smooth(12, 6, abs(v - mouth)) * smooth(32, 22, abs(u))
        q[:, 2] += w * (rigid + (1 - seal) * residual)
        return q

    return field


def point_jaw(meshes, guide, profile):
    """Register symmetric jaw stations on the same envelope used in fitting.profile."""
    from scipy.interpolate import PchipInterpolator

    from .section_fit import directions, radii

    skin = meshes["Skin"]
    x, y = table(guide).T
    center = [0, 280]
    axes = [1, 1]
    angle = np.arctan2(x, y - 280)
    if x[0] < 0 or np.any(np.diff(angle) <= 0) or angle[-1] >= np.pi:
        raise ValueError("Jaw stations must run from chin towards the outer cheek")
    stations = angle.copy()
    observed = np.hypot(x, y - 280)
    # Continue the last measured cheek to the unmodified temple. Extending
    # the last radial offset as a constant would create a second cheekbone.
    from .fitting import cross

    if y[-1] > 280 and (np.diff(y) < 0).all():
        levels = [260, 240]
        width = [
            q[:, 0].max() for q in cross(skin.p, skin.f, 1, levels, skin.p[:, 2] > 72)
        ]
        width = np.maximum(width, x[-1])
        f = PchipInterpolator(np.r_[y, levels][::-1], np.r_[x, width][::-1])
        h = np.linspace(y[-1], levels[-1], 49)[1:]
        y = np.r_[y, h]
        x = np.r_[x, f(h)]
        angle = np.arctan2(x, y - 280)
    arc = PchipInterpolator(angle, np.hypot(x, y - 280))
    a = np.linspace(-angle[-1], angle[-1], 161)
    a = np.unique(np.r_[a, angle, -angle])
    xy = skin.p[:, :2]
    z = skin.p[:, 2]
    before = radii(skin.p, skin.f, center, axes, a, (z > 72) & (xy[:, 1] < 432))
    desired = arc(np.maximum(abs(a), angle[0]))
    if (
        not np.isfinite(before).all()
        or abs(desired - before).max() > 0.32 * desired.mean()
    ):
        raise ValueError("Unsupported jaw projection. Check the outline and camera.")

    def project(q):
        u, r = polar(q[:, :2], center, axes)
        shift = np.interp(u, a, desired - before)
        w = (
            smooth(angle[-1] + 0.25, angle[-1], abs(u))
            * smooth(10, 72, q[:, 2])
            * smooth(0.76, 0.96, r / np.interp(u, a, before))
        )
        w *= 1 - smooth(390, 370, q[:, 1]) * smooth(59, 32, abs(q[:, 0]))
        return np.c_[q[:, :2] + directions(u, axes) * (w * shift)[:, None], q[:, 2]]

    # Fit the projected constraints against the actual piecewise linear
    # edges. Each evaluation starts at the same landmark template. No step
    # is accumulated on skin, depth or expressions.
    for _ in range(2):
        proposal = project(skin.p)
        achieved = radii(
            proposal, skin.f, center, axes, stations, (z > 72) & (proposal[:, 1] < 432)
        )
        diff = observed - achieved
        if not np.isfinite(diff).all() or abs(diff).max() > 0.32 * desired.mean():
            raise ValueError("Jaw targets outside the projected surface")
        if angle[-1] > stations[-1]:
            desired += np.interp(abs(a), np.r_[stations, angle[-1]], np.r_[diff, 0])
        else:
            desired += np.interp(abs(a), stations, diff)
    for key in ("Skin", "Tongue", "Contact", "Oral"):
        if key not in meshes:
            continue
        meshes[key].deform(project, profile["parents"])
    marks = profile["marks"]
    marks["chin"] = project(np.array([marks["chin"]]))[0].tolist()
    return {"center": center, "axes": axes, "angles": a, "radius": desired}


def register(skin, source, chart, *, center_ridge=False):
    """Minimum bending displacement in the metric of the foundation.

    Only read the registration at landmarks. Interior samples of the eye,
    frame and mandibular maps are deliberately absent from the objective.
    The same linear operator commutes with corrective-key combinations.
    """
    rest = source.p
    # Support zones in the calibrated asset's drawing frame, before fitting.
    # Preserve scalp, posterior, lip articulation, tip, jaw rim and open seams.
    x, y, z = rest.T
    rim = np.concatenate(loops(skin.f))
    free = (z > 68) & (y > 157) & (y < 398) & ~((abs(x) < 34) & (y > 340))
    free &= z < z.max() - 3
    if chart:
        a, r = polar(skin.p[:, :2], chart["center"], chart["axes"])
        edge = np.interp(a, chart["angles"], chart["radius"])
        free &= ~(
            (r >= edge - 4) & (a >= chart["angles"][0]) & (a <= chart["angles"][-1])
        )
    free[rim] = False
    fixed = ~free
    free = np.flatnonzero(free)
    lap, mass = operators(rest, skin.f)
    # Open boundaries supply position but no exterior slope.
    interior = np.setdiff1d(np.arange(len(rest)), rim)
    l = lap[interior]
    energy = l.T @ diags(1 / mass[interior]) @ l
    rows = energy[free]
    solve = splu(rows[:, free].tocsc()).solve

    # A measured central profile fixes the material meridian. Taper this
    # constraint out before the apertures, preserving their exact targets.
    meridian = (
        smooth(162, 263, y)
        * smooth(352, 322, y)
        * smooth(35, 0, abs(x))
        * smooth(80, 135, z)
    )
    meridian[fixed] = 0

    def place(original, target):
        d = np.zeros_like(original[:, :2])
        d[fixed] = target[fixed, :2] - original[fixed, :2]
        d[free] = solve(-(rows @ d))
        if center_ridge:
            d[:, 0] *= 1 - meridian
        out = original.copy()
        out[:, :2] += d
        return out

    return replace(
        source,
        p=place(rest, skin.p),
        n=None,
        morph={k: place(value, skin.morph[k]) for k, value in source.morph.items()},
    )


def socket_support(model, rig, view, field, mouth):
    """Determine the broad orbital support the observed iris needs before fairing.

    No projection of the cheek onto the sphere. Each opening contributes
    one smooth degree of freedom. The upper lid and its liner inherit it.
    """
    from scipy.optimize import minimize

    from .eye_rig import banks
    from .projection import calibrated

    target = calibrated(view, [view["iris"]])[0, 1]
    skin = model.meshes["Skin"]
    ref = field(skin.p)
    plans = []
    for key, _, pos in rig["joints"]:
        if key not in ("EyeL", "EyeR"):
            continue
        side = key[-1]
        sign = 1 if side == "L" else -1
        c = np.asarray(pos)
        pupil = model.meshes["Iris" + side].p[0]
        radius = np.linalg.norm(pupil - c)
        opening = np.vstack(banks(skin, sign))
        width = np.ptp(opening[:, 0])
        top, bottom = opening[:, 1].min(), opening[:, 1].max()

        def strength(q, sign=sign, width=width, top=top, bottom=bottom):
            x, y, z = q.T
            return (
                # Let the inner rim share the support. The outer corner
                # needs the full lift, the upper arc above the iris less.
                smooth(0, 0.8 * width, sign * x) ** 2
                * (1 - 0.35 * smooth((top + bottom) * 0.5, top, y))
                * smooth(32, 82, z)
                * smooth(top - 1.15 * width, top - 0.2 * width, y)
                * smooth(mouth, bottom - 0.12 * width, y)
            )

        use = (ref[:, 0] * sign > 0) & (ref[:, 2] > 45)
        u, v, z = ref[use].T
        weight = strength(ref[use])

        def required(a, u=u, v=v, z=z, weight=weight, radius=radius, pupil=pupil):
            disk = radius**2 - (u - a[0]) ** 2 - (v - a[1]) ** 2
            visible = disk > (0.32 * radius) ** 2
            if not np.any(visible):
                raise ValueError("No skin samples around the iris")
            dz = target - np.sqrt(radius**2 - np.sum((pupil[:2] - a) ** 2))
            need = dz + np.sqrt(disk[visible]) + 0.6 - z[visible]
            return max(0.0, float(np.max(need / np.maximum(0.01, weight[visible]))))

        def cost(a, required=required, c=c, radius=radius):
            return required(a) + 0.65 / radius * np.sum((a - c[:2]) ** 2)

        bounds = [(v - 0.1 * radius, v + 0.1 * radius) for v in c[:2]]
        result = minimize(cost, c[:2], method="Powell", bounds=bounds)
        lift = required(result.x)
        if not result.success or lift > 0.18 * radius:
            raise ValueError(
                "Iris depth incompatible with measured opening and profile"
            )
        plans.append((strength, lift))
        rig["profile"].setdefault("orbitalSupport", {})[side] = {
            "lift": lift,
            "target": float(target),
        }

    def place(p):
        q = field(p)
        q[:, 2] += sum(lift * strength(q) for strength, lift in plans)
        return q

    return place


def support_lids(model, rig, view):
    """Choose the nearest feasible globe from the open socket, preserving its radius.

    The measured pupil is a bound. The skin is immutable, including the lower
    lid and cheek. A second constraint in seat_optics checks the closed poses.
    """
    from scipy.optimize import minimize

    from core.mesh import BASIS, unit

    from .projection import calibrated

    target = calibrated(view, [view["iris"]])[0, 1]
    profile = rig["profile"]
    marks = profile["marks"]
    joints = []
    meshes = model.meshes
    skin = meshes["Skin"].p
    white = meshes["Sclera"]
    for key, parent, p in rig["joints"]:
        if key not in ("EyeL", "EyeR"):
            joints.append((key, parent, p))
            continue
        side = key[-1]
        sign = 1 if side == "L" else -1
        c = np.asarray(p)
        iris = meshes["Iris" + side]
        pupil = iris.p[0].copy()
        radius = np.linalg.norm(pupil - c)
        if abs(target - pupil[2]) > 0.24 * radius:
            raise ValueError(
                "Profile iris outside socket. Recheck the side registration."
            )
        x, y, z = skin[(skin[:, 2] > 45) & (skin[:, 0] * sign > 0)].T
        ids = white.p[:, 0] * sign > 0

        def sag(x, y, u, v, radius=radius):
            return np.sqrt(np.maximum(radius**2 - (x - u) ** 2 - (y - v) ** 2, 0))

        def height(a, x=x, y=y, z=z, pupil=pupil, radius=radius, sag=sag):
            cap = sag(x, y, *a)
            return min(
                target - sag(*pupil[:2], *a),
                np.min((z - cap)[cap > 0.32 * radius]) - 0.6,
            )

        def cost(a, pupil=pupil, radius=radius, c=c, height=height, sag=sag):
            depth = height(a) + sag(*pupil[:2], *a)
            return target - depth + 0.65 / radius * np.sum((a - c[:2]) ** 2)

        bounds = [(v - 0.10 * radius, v + 0.10 * radius) for v in c[:2]]
        result = minimize(cost, c[:2], method="Powell", bounds=bounds)
        if not result.success:
            raise ValueError("No stable optical support")
        a = result.x
        pivot = np.r_[a, height(a)]
        for part, mask in [(white, ids), (iris, slice(None))]:
            src = part.p[mask]
            r = np.median(np.linalg.norm(src - c, axis=1))
            d = r**2 - np.sum((src[:, :2] - a) ** 2, axis=1)
            if d.min() <= 0:
                raise ValueError("Eye support would truncate the visible cap")
            part.p[mask, 2] = pivot[2] + np.sqrt(d)
            if part.n is not None:
                part.n[mask] = unit(part.p[mask] - pivot)
        shadow = meshes["Overhang" + side]
        u, v = shadow.p[:, :2].T
        shadow.p[:, 2] += pivot[2] + sag(u, v, *a) - c[2] - sag(u, v, *c[:2])
        marks["pupil" + side] = iris.p[0].tolist()
        profile["gaze"][side]["axis"] = (unit(iris.p[:1] - pivot)[0] * BASIS).tolist()
        joints.append((key, parent, pivot))
    rig["joints"] = joints
    # Only the moving lid needs to travel around the sphere. Stationary
    # vertices have zero delta. Preserve the entire neutral surface exactly.
    balls = [
        (p, np.linalg.norm(meshes["Iris" + key[-1]].p[0] - p))
        for key, _, p in joints
        if key in ("EyeL", "EyeR")
    ]

    def close_over_sphere(p):
        q = p.copy()
        for pivot, radius in balls:
            x, y, z = p.T
            disk = radius**2 - (x - pivot[0]) ** 2 - (y - pivot[1]) ** 2
            gap = pivot[2] + np.sqrt(np.maximum(0, disk)) + 0.01 * radius - z
            support = (
                smooth(50, 80, z)
                * smooth(0.12, 0.33, disk / radius**2)
                * smooth(0, 30, x * np.sign(pivot[0]))
            )
            q[:, 2] += support * np.logaddexp(0, gap * 1.6) / 1.6
        return q

    for key in ("Skin", "Kohl", "Lashes"):
        part = meshes[key]
        original = part.p
        if view.get("cheekSurface") == "continuous":
            # A closed expression includes the speech-suppressed cheek
            # movement. Carry its periocular part on the blink corrective
            # so that the contact solve sees the whole moving lid at once.
            for name, expression in profile["expressions"].items():
                upper = name + "Upper"
                if (
                    expression.get("Blink") != 1
                    or upper not in part.morph
                    or name not in part.morph
                ):
                    continue
                if not all(
                    profile["parents"].get(upper, {}).get("Blink" + s) == 1
                    for s in "LR"
                ):
                    continue
                lower = min(marks["mouth"][1], max(p[1] + r for p, r in balls))
                band = smooth(
                    lower, max(p[1] + 0.63 * r for p, r in balls), original[:, 1]
                )
                share = part.morph[name] * band[:, None]
                part.morph[upper] += share
                part.morph[name] -= share
        part.deform(close_over_sphere, profile["parents"])
        part.p = original


def construct(model, rig, contours, rest, review, view=None, registered_jaw=None):
    profile = rig["profile"]
    marks = profile["marks"]
    guide = contours.get("nose")
    targets = model.meshes["Skin"]
    # The inferred continuation is also a boundary of the material solve.
    # Only the observed portion belongs in the exported measurement record.
    chart = registered_jaw or profile.get("silhouettes", {}).get("jaw")
    if chart is None and "jaw" in contours:
        chart = point_jaw(model.meshes, contours["jaw"], profile)
    skin = register(
        targets,
        rest,
        chart,
        center_ridge=bool(
            view and view.get("cheekSurface") == "continuous" and guide is not None
        ),
    )
    model.meshes["Skin"] = skin
    if review and guide is not None:
        review.add("registration", "Skin", skin)
    if guide is not None:
        if view and view.get("cheekSurface") == "continuous":
            from .projection import calibrated

            guide = broad_support(skin, calibrated(view, view["nose"]))
        elif view and view.get("frame"):
            from .projection import calibrated, measured_profile

            line = calibrated(view, view["nose"])
            frame = calibrated(view, view["frame"])
            if (
                np.max(abs(np.interp(frame[:, 0], *line.T) - frame[:, 1]))
                * abs(view["pxPerUnit"][0])
                > 1.5
            ):
                raise ValueError("Broad frame contradicts measured profile")
            guide = measured_profile(dict(view, nose=view["frame"])).tolist()
        field = depth_field(skin, guide, marks["mouth"][1])
        if view and "volume" in view:
            from .volume import retain_vault

            field = retain_vault(field, view["volume"]["retainVault"])
        if view and view.get("cheekSurface") == "continuous":
            if review:
                review.add("profile", "Skin", replace(skin, p=field(skin.p), n=None))
            if "iris" in view:
                field = socket_support(model, rig, view, field, marks["mouth"][1])
                if review:
                    review.add("orbit", "Skin", replace(skin, p=field(skin.p), n=None))
        for key in ("Skin", "Contact", "Oral", "Tongue", "Lashes", "Kohl"):
            part = model.meshes[key]
            if view:
                # Profile measurements belong to neutral material points.
                # Re-sampling at a lowered lip would pull it into the chin
                # depth while the rigid incisors travel with the jaw.
                support = field(part.p)
                if key == "Skin" and view.get("cheekSurface") == "continuous":
                    from .cheek import construct_depth

                    support = construct_depth(
                        part, rest, support, view, marks["mouth"][1]
                    )
                part.p = support
                part.n = None
            else:
                part.deform(field, profile["parents"])
        model.meshes["Teeth"].p += field(np.array([marks["mouth"]])) - marks["mouth"]
        for key in ("nose", "chin", "mouth"):
            marks[key] = field(np.array([marks[key]]))[0].tolist()
        if view and view.get("cheekSurface") == "continuous":
            points = model.meshes["Skin"].p
            candidates = points[
                (abs(points[:, 0]) < 3)
                & (points[:, 1] > marks["nose"][1] - 20)
                & (points[:, 1] < marks["mouth"][1] - 12)
            ]
            marks["nose"] = candidates[np.argmax(candidates[:, 2])].tolist()
    # Constrain optics from the closed skin, never transfer sphere sag to cheeks.
    if view and "iris" in view:
        support_lids(model, rig, view)
    for k in ("pupilL", "pupilR"):
        model.marks[k] = np.array(marks[k])
    retreat = seat_optics(model, rig)
    rig["joints"] = [
        (k, parent, np.asarray(p).tolist()) for k, parent, p in rig["joints"]
    ]
    profile["globeRetreat"] = retreat
