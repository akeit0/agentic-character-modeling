"""Seat the dental arches in the fitted face, keeping the bite rigid."""

from dataclasses import replace

import numpy as np

from tools.portrait.oral_layout import (
    DentalArch,
    OralFrame,
    enamel_shade,
    rebind_lower,
    seat_tongue,
)

COLUMNS = 61


def section_front(mesh, heights):
    from core.face.silhouette import sections

    return np.array([max(row[:, 2]) for row in sections(mesh, heights)])


def bite_levels(teeth):
    upper = replace(teeth, f=teeth.f[(teeth.f < len(teeth.p) // 2).all(axis=1)])
    y = upper.p[: len(teeth.p) // 2, 1]
    h = np.linspace(y.min(), y.max(), 51)[1:-1]
    return h, section_front(upper, h)


def support_weights(lower, constraints):
    """Smallest set of cheek movements satisfying all interpolated sections.

    The coefficients blend ordinary morph targets. No pose-dependent
    changes to the teeth, extra targets, or run-time corrections.
    """
    from scipy.optimize import LinearConstraint, minimize

    lower = np.asarray(lower, dtype=float)
    if not constraints:
        return lower
    A, b = (np.asarray(x, float) for x in zip(*constraints, strict=True))
    if np.any(A < 0) or not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError("Invalid jaw mixture")
    use = A @ lower < b
    if not use.any():
        return lower
    if (A[use].sum(axis=1) <= 0).any():
        raise ValueError("Missing support at rest")
    opt = minimize(
        lambda x: (float(x @ x), 2 * x),
        lower,
        jac=True,
        method="SLSQP",
        bounds=[(v, None) for v in lower],
        constraints=[LinearConstraint(A[use], b[use], np.inf)],
        options={"ftol": 1e-10},
    )
    if not opt.success or np.any(A @ opt.x < b - 1e-7):
        raise ValueError("No feasible interpolated cheek support")
    return opt.x


def rigid_binding(source, dest):
    dest.material = source.material
    for name, values in source.attrs.items():
        if not np.allclose(values, values[0]):
            raise ValueError("Expected a single rigid head binding")
        dest.attrs[name] = np.repeat(values[:1], len(dest.p), axis=0)


def palate_surface(source, frame):
    from core.mesh import grid
    from tools.portrait.oral_layout import roll_tongue

    cols = int(np.sort(source.quads[0])[2])

    def loft(p):
        return roll_tongue(p.reshape(-1, cols, 3), np.linspace(0, 1, 25), frame.reach)

    points, basis = loft(source.p)
    colors = np.einsum("ij,jkl->ikl", basis, source.rgb.reshape(-1, cols, 3))
    motion = {k: loft(source.p + v)[0] - points for k, v in source.morph.items()}
    tongue = grid(points, color=colors, morph=motion)
    rigid_binding(source, tongue)
    return tongue


def dentition(frame, source, span, rims, jaw, spec, lining):
    """Retain the fitted jaw trajectory and skinning, rebuild the enamel."""
    from core.mesh import grid, join

    half = len(source.p) // 2
    _, lower = np.split(frame.local(source.p), 2)
    lead = half + np.argmax(lower[:, 2])
    advance = frame.dental_depth(spec["inset"]) - source.p[:half, 2].max()
    upper = DentalArch(span / frame.reach, spec["inset"], 0.0, 0.84, spec["return"])
    edge = (
        spec["edge"]
        if "edge" in spec
        else incisal_level(frame, lining, upper, spec["hidden"], spec["clearance"])
    )
    height = max(0.4, edge - frame.local(rims)[..., 1].min() + 0.10)
    profiles = (
        replace(upper, edge=edge, height=height),
        DentalArch(1.22, -lower[:, 2].max(), lower[:, 1].min(), 0.99, 0.24),
    )
    grids = []
    for down, profile in enumerate(profiles):
        points, h = profile.pose(frame, COLUMNS, lower=bool(down))
        x = abs(points[..., 0] - frame.origin[0]) / (frame.reach * profile.span)
        shade = enamel_shade(h, down)
        # Carry the actor's original enamel and gum colours onto both sides.
        palette = np.split(source.rgb, 2)[down]
        bright = palette[np.argmax(palette[:, 1])]
        gum = palette[np.argmin(palette[:, 1])]
        flank = bright + (gum - bright) * (0.65 * x**2)[..., None]
        interior = lining.rgb[np.argmin(lining.rgb[:, 1])]
        colour = flank + (interior - flank) * shade[..., None]
        grids.append(grid(points, color=colour, reverse=bool(down)))
    teeth = join(grids)
    rigid_binding(source, teeth)
    # The reference glide at the incisor already includes jaw translation.
    for key in jaw["turns"]:
        teeth.morph[key] = np.broadcast_to(
            source.morph[key][lead], teeth.p.shape
        ).copy()
    rebind_lower(teeth, jaw, advance)
    return teeth, advance, edge


def incisal_limits(frame, lining, cut, poses):
    """Upward clearance at the actual X/Z of every cutting point, in lip radii."""
    from core.groom.fibre_contact import Support

    axis = np.array([0.0, -1.0, 0.0])
    result = {}
    for k in poses:
        points = frame.local(lining.p + lining.morph[k])
        ceiling = -Support([(points, lining.f)]).depth(cut, axis)
        if not np.isfinite(ceiling[len(cut) // 2]):
            raise ValueError(f"Missing central lip lining in {k}")
        result[k] = float(np.min(ceiling - cut[:, 1]))
    return result


def incisal_level(frame, lining, arch, hidden, clearance):
    """Fit a fixed incisor to the inner lip wall, including the side cusps."""
    if not hidden or not 0 <= clearance < 1:
        raise ValueError("Invalid incisor coverage")
    courses, heights = replace(arch, edge=0.0).courses(COLUMNS)
    cut = courses[heights[:, 0].argmin()]
    return min(incisal_limits(frame, lining, cut, hidden).values()) - clearance


def place(model, profile, lips, spec):
    lips = np.asarray(lips)
    skin = model.meshes["Skin"]
    teeth = model.meshes["Teeth"]
    frame = OralFrame.read(skin.p[lips[0]])
    radius = frame.reach
    # Derive one fixed arch from neutral and the full range of openings.
    # The far ends return behind the corners, and the top is hidden even
    # at the highest lift. No independent pose changes to the upper teeth.
    jaw = profile["jaw"]
    rims = np.stack([skin.p[lips[0]] + skin.morph[k][lips[0]] for k in jaw["turns"]])
    span = np.max(np.ptp(rims[:, :, 0], axis=1)) * 0.5
    inset = spec["inset"] * radius
    if not 0 < inset < radius or span <= 0:
        raise ValueError("Invalid dental span or inset")
    teeth, advance, edge = dentition(
        frame, teeth, span, rims, jaw, spec, model.meshes["Contact"]
    )
    model.meshes["Teeth"] = teeth
    model.meshes["Tongue"] = palate_surface(model.meshes["Tongue"], frame)
    from .motion_support import foundation_support

    seat = foundation_support(model.meshes, profile, lips)
    profile["oralSupport"] = seat
    return {
        "incisalEdge": float(edge - seat["lift"] / radius),
        "advance": float(advance - seat["setback"]),
        "inset": float(inset + seat["setback"]),
        "span": float(span),
        "fixedSeat": seat,
        "tongue": seat_tongue(
            frame,
            teeth,
            model.meshes["Tongue"],
            reserve=spec["reserve"],
            behind=spec["tongueBehind"],
        ),
    }
