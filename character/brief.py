"""Write the decisions, missing evidence and contradictions before tessellation."""

import json
from .planning import conflicts, diagnose


def brief(plan, book, bands, folder, phase, errors=None):
    h = plan.get("hair") or {}
    p = plan.get("proportions", {})
    obs = plan.get("observations", {})
    profile = {**p, **obs}
    arcs = plan.get("silhouettes", {})
    if "jaw" in arcs:
        profile["jaw"] = arcs["jaw"]
    if {"left", "right"} <= arcs.keys():
        profile.update(shoulder=arcs, arm=arcs)
    fibres = {
        name: len(e["fibres"]) if "fibres" in e else None
        for name, e in (plan.get("eyes") or {}).items()
        if name in ("left", "right")
    }
    groups = [
        (
            "Face and expressions",
            ["jaw", "nose"],
            "Set eye width, sockets, mouth height, tooth depth and jaw motion together.",
        ),
        (
            "Neck, shoulders and upper arms",
            ["neckRadius", "shoulder", "arm"],
            "Use the front width and arm angle together with clavicle and neck positions in profile.",
        ),
        (
            "Torso and clothing",
            ["torso", "chest"],
            "Separate sleeves from the torso. Fit garment contact to the same chest section.",
        ),
    ]
    if h or phase == "survey":
        groups.extend(
            [
                (
                    "Crown to temple",
                    ["hairWidth", "hairFront", "hairBack"],
                    "Separate the hair and accessory outlines. Solve width and depth at matching heights.",
                ),
                (
                    "Hair flow and exits",
                    ["fringe", "rearEdge"],
                    "Match root order, visible forks, tip positions and depth relative to the ears.",
                ),
            ]
        )
    missing = {name: [k for k in keys if k not in profile] for name, keys, _ in groups}
    opposing = conflicts(bands, book)
    from .eye_design import normalize

    try:
        problems = (
            diagnose(dict(plan, eyes=normalize(plan.get("eyes"), book)))
            if errors is None
            else errors
        )
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        problems = [f"Invalid coordinate data: {exc}"]
    if phase == "plan" and not plan.get("eyes"):
        problems.append(
            "Missing eyes: use survey and mark both apertures, lashes, iris and brows"
        )
    state = dict(
        preflight=book.get("preflight"),
        eyes="unmeasured"
        if not plan.get("eyes")
        else "proposal"
        if phase == "survey"
        else "design",
        pins=book.get("mounts", {}),
        silhouettes=list(arcs),
        lashTips=fibres,
        phase=phase,
        source=book["sha256"],
        errors=problems,
        unassigned=missing,
        mirrorDifferences=opposing,
        estimated=book["inferred"],
        acceptedRootCount=len(h.get("locks", [])),
        contactPaths=sum(
            "on" in g or "around" in g
            for layer in plan.get("parts", [])
            for g in layer["geometry"]
        ),
        curves=book.get("curves", {}),
        sectionSolve=book.get("sectionSolve", {}),
        tipSolve=book.get("tipSolve", {}),
        boundTips=len(book.get("fittedTips", [])),
        boundStrokes=len(book.get("fittedEdges", [])),
    )
    (folder / "plan.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf8"
    )
    lines = [
        "# Design review before generation",
        "",
        "[Past omissions and outstanding checks](preflight.md)  /  [Drawing observations](front-review.json)",
        "",
        "[Measurements from all angles](atlas.png)  /  [Edit design](edit.html)  /  [Design data](design.json)",
        "",
        "Green marks the visible outer edge, including clothes and ornaments. Record inferred areas instead of copying the opposite view into gaps.",
        "",
        "## Decisions to make together",
        "",
        "|Region|"
        + ("Candidate measurements" if phase == "survey" else "Configured")
        + "|Missing or unchanged defaults|Check alongside|",
        "|---|---|---|---|",
    ]
    for name, keys, why in groups:
        lines.append(
            "|"
            + "|".join(
                [
                    name,
                    ", ".join(k for k in keys if k in profile) or "None",
                    ", ".join(missing[name]) or "None",
                    why,
                ]
            )
            + "|"
        )
    lines.extend(
        [
            "",
            "## Contour segments and individual lashes",
            "",
            "Trace each cheek to the chin and each shoulder to the upper arm. Exclude ears, nape and garment edges. Check the turn under the chin at an oblique angle.",
            "Continuous measurement ranges "
            + (", ".join(arcs) or "No contours registered. Set silhouettes for exposed edges."),
        ]
    )
    if (folder / "silhouettes.png").exists() and arcs:
        lines.append("[Measurement lines on the drawing](silhouettes.png)")
    for name, n in fibres.items():
        lines.append(
            "- "
            + name
            + " "
            + (
                "Individual lashes need review. Trace corner returns and flicks separately from the main arc."
                if n is None
                else f"Lash flicks  {n} . Check that the fine lower line stops at the outer corner."
            )
        )
    lines.extend(["", "## Conflicts before generation", ""])
    lines.extend(
        ["- " + x for x in problems]
        or ["- The inputs pass the static consistency check. Visual review is pending."]
    )
    if opposing:
        lines.extend(
            [
                "",
                "## Largest width discrepancies between opposite views",
                "",
                "Median row-wise difference in outer span, in source pixels. Deliberate asymmetry is included.",
                "",
                "|View|Height|Region|Difference|",
                "|---|---|---|---|",
            ]
        )
        for item in opposing:
            lines.append(
                "|{} / {}|{}–{}|{}|{} px|".format(
                    *item["tiles"], *item["range"], item["area"], item["medianPx"]
                )
            )
    else:
        lines.extend(
            [
                "",
                "No comparable contours in the opposite view. Unobserved profiles and back views are inferred.",
            ]
        )
    lines.extend(
        [
            "",
            "## Shared design parameters",
            "",
            f"Observations projected onto common sections  {state['sectionSolve'].get('projectedRows', 0)}  rows, roots  {state['acceptedRootCount']} , tip targets  {state['boundTips']} , intervals using traced lines  {state['boundStrokes']} , surface-following garments and fittings  {state['contactPaths']} .",
        ]
    )
    lines.extend(["", "## Front design", ""])
    if (folder / "eye-targets.png").is_file():
        lines.extend(
            [
                "[Drawing and landmarks](eye-targets.png)  /  [Shape before meshing](eye-drawing.png)",
                "Green marks the opening, purple the upper lashes, red the iris and blue the brows. Hidden lid openings and brows behind hair include estimates.",
            ]
        )
    if state["eyes"] == "proposal":
        lines.append(
            "Automatic measurements. Use edit.html to overlay them on the drawing and check occluded edges and highlights."
        )
    if state["eyes"] == "unmeasured":
        lines.append("Both eye contours are required before replacing the base eyes.")
    if state["pins"]:
        lines.extend(["", "[Accessory landmarks and reprojections](coordinates.md)"])
        for kind in ("triangulated", "profile-depth", "surface", "inferred-depth"):
            lines.append(
                f"- {kind}  {sum(v['kind'] == kind for v in state['pins'].values())} points"
            )
    if state["curves"]:
        lines.extend(
            [
                "",
                "## Both edges of each traced band",
                "",
                "[Drawing and curves](curves.png)  / Green marks the edges. Orange marks visible gaps. Widths in hidden spans are estimates.",
                "",
                "|Curve|Detection rate|Mean difference px|95th percentile (px)|Minimum radius of curvature px|",
                "|---|---|---|---|---|",
            ]
        )
        for name, c in state["curves"].items():
            lines.append(
                f"|{name}|{c['coverage']:.1%}|{c['meanPx']}|{c['p95Px']}|{c['minRadiusPx']}|"
            )
    if state["sectionSolve"]:
        lines.extend(
            [
                "",
                "Predicted error in hair sections. Measure generated tips and accessories separately.",
                "",
                "|Item|Initial design|After joint fitting|",
                "|---|---|---|",
            ]
        )
        solve = state["sectionSolve"]
        for k, v in solve["before"].items():
            lines.append(f"|{k}|{v}|{solve['after'][k]}|")
    if state["tipSolve"]:
        lines.extend(
            [
                "",
                "Lower edge predicted from branch boundaries with fixed tip targets and fork positions.",
                "",
                "|Lower edge|Initial design|After path fitting|Observations|Unobserved x|",
                "|---|---|---|---|---|",
            ]
        )
        for k, v in state["tipSolve"].items():
            lines.append(f"|{k}|{v['before']}|{v['after']}|{v['rays']}|{v['missing']}|")
    lines.extend(
        [
            "",
            "## Hidden regions and decisions",
            "",
            "Record off-frame anatomy, garment backs and hidden hairlines separately. For each blank, give the basis for an estimate or mark it outside the reference or inapplicable.",
            "",
        ]
    )
    lines.extend("- " + s for s in plan.get("notes", []))
    (folder / "plan.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return problems
