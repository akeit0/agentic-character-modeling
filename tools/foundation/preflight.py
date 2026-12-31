"""Compare source observations against recurring omissions before fitting a mesh."""

import hashlib
import json
import math
from pathlib import Path

CATALOG = Path(__file__).with_name("prevention.json")


def record(folder, source, camera, size, risks, review=None, *, head_only=False):
    rules = json.loads(CATALOG.read_bytes())
    if head_only:
        rules = [r for r in rules if r["id"] not in ("body", "attachments")]
    ids = {r["id"] for r in rules}
    if len(ids) != len(rules) or set(risks) - ids:
        raise ValueError("Inconsistent prevention rules")
    binding = dict(source=source, camera=camera, size=list(size))
    if review is None:
        review = dict(**binding, observations=[])
    if any(review.get(k) != v for k, v in binding.items()):
        raise ValueError(
            "Review belongs to another source or camera. Re-register on the original."
        )
    rows = review["observations"]
    width, height = size
    if not isinstance(rows, list):
        raise ValueError("Expected frontReview.observations array")
    for row in rows:
        state = row.get("state")
        if row.get("area") not in ids or state not in (
            "observed",
            "inferred",
            "unresolved",
            "absent",
        ):
            raise ValueError("Unknown review area or evidence state")
        if not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("feature", "reason")
        ):
            raise ValueError("Name the feature and its evidence or uncertainty")
        points = row.get("points", [])
        if state == "observed" and (
            not points or not str(row.get("target") or "").strip()
        ):
            raise ValueError(
                "Observed features need source pixels and a target. Use unresolved for unsupported shapes."
            )
        for x, y in points:
            if not (
                math.isfinite(x)
                and math.isfinite(y)
                and 0 <= x < width
                and 0 <= y < height
            ):
                raise ValueError("Review point outside front image")
    items = []
    lines = [
        "# Check the drawing before modeling",
        "",
        "List visible details at native front resolution. Include lines and joins without matching input fields. Verify registered shapes separately.",
        "Defer unexplained relief or unsupported shapes. Compare against a base with the suspected cause removed and resolve before visual approval.",
        "",
        "## Measurement cautions",
        "",
    ]
    for rule in rules:
        key = rule["id"]
        evidence = [r for r in rows if r["area"] == key]
        alerts = list(risks.get(key, []))
        alerts.extend(
            "Unresolved " + r["feature"] for r in evidence if r["state"] == "unresolved"
        )
        items.append(dict(**rule, alerts=alerts, evidence=evidence))
        lines.extend("- **" + rule["area"] + "** " + s for s in alerts)
    pending = [i["id"] for i in items if not i["evidence"] or i["alerts"]]
    lines.extend(
        [
            "",
            "Missing records or pending checks for " + (", ".join(pending) or "None"),
            "",
            "## Pair protected shapes with likely omissions",
            "",
        ]
    )
    for item in items:
        lines += [
            f"### {item['area']} ({item['id']})",
            "",
            item["history"],
            "",
            "1. " + item["measure"],
            "2. " + item["verify"],
            "3. Control shape " + item["control"],
            "",
        ]
        for row in item["evidence"]:
            lines.append(f"- {row['state']} {row['feature']} {row['reason']}")
        lines += ["", "Prior record " + item["source"], ""]
    report = dict(
        **binding,
        catalog=hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
        pending=pending,
        items=items,
        visualReview="pending",
    )
    for name, data in [("preflight", report), ("front-review", review)]:
        (folder / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )
    (folder / "preflight.md").write_text("\n".join(lines), encoding="utf8")
    return dict(
        report="preflight.md",
        pending=pending,
        alerts=sum(len(i["alerts"]) for i in items),
        visualReview="pending",
    )


def head(root, folder, book, inputs, hair):
    """First-fit sheets keep the camera and image identity separate from the template."""
    view = book["views"]["front"]
    x, y, u, v = view["crop"]
    features = book.get("features", {})
    risks = {}
    for key, field in [("eyes", "eye"), ("mouth", "lips"), ("outline", "jaw")]:
        if not features.get(field):
            risks[key] = [f"Check registration of features.{field}."]
    if not view.get("ear"):
        risks["ears"] = ["Visible ear range in front unchecked."]
    if hair != "groom":
        risks["hair"] = [
            "Fringe only. Full head unverified."
            if hair
            else "Head only. Hair occlusion unverified."
        ]
    review = root / "front-review.json"
    camera = {k: view[k] for k in ("crop", "scale", "origin", "yaw")}
    return record(
        folder,
        inputs[book["sheet"]],
        camera,
        (u - x, v - y),
        risks,
        json.loads(review.read_bytes()) if review.exists() else None,
        head_only=True,
    )
