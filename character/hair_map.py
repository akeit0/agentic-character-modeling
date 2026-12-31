"""Compile an annotated reference into reusable SVG paths and a local comparison."""

import argparse
import base64
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


def parse(text):
    tokens = re.findall(r"[MLQCZ]|-?(?:\d*\.)?\d+", text)
    if "".join(tokens) != "".join(text.split()):
        raise ValueError(f"Only absolute M, L, Q, C, Z paths are supported: {text}")
    commands = []
    while tokens:
        cmd = tokens.pop(0)
        count = {"M": 2, "L": 2, "Q": 4, "C": 6, "Z": 0}[cmd]
        if len(tokens) < count or (cmd == "M") != (not commands):
            raise ValueError(f"Broken path: {text}")
        commands.append((cmd, list(map(float, tokens[:count]))))
        del tokens[:count]
    if len(commands) < 2:
        raise ValueError(f"Empty path: {text}")
    return commands


def outline(edges, chain):
    """Reverse the handles as well as the ends. Both regions use the same curve."""
    parts = []
    for ref in chain.split():
        path = parse(edges[ref.lstrip("-")])
        if any(cmd == "Z" for cmd, _ in path):
            raise ValueError("Close a region by joining its observed edges")
        if ref.startswith("-"):
            rev = [("M", path[-1][1][-2:])]
            for i in range(len(path) - 1, 0, -1):
                cmd, pts = path[i]
                handles = pts[:-2]
                if cmd == "C":
                    handles = handles[2:] + handles[:2]
                rev.append((cmd, handles + path[i - 1][1][-2:]))
            path = rev
        if parts and parts[-1][1][-2:] != path[0][1]:
            raise ValueError(f"Gap before {ref} in {chain}")
        parts.extend(path[1:] if parts else path)
    if not parts or parts[-1][1][-2:] != parts[0][1]:
        raise ValueError(f"Open region: {chain}")
    return " ".join(cmd + " ".join(f"{v:g}" for v in pts) for cmd, pts in parts) + " Z"


def compile_view(view, groups, dest):
    edges = view["edges"]
    x, y, w, h = view["box"]
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"{x} {y} {w} {h}",
        width=str(w * 4),
        height=str(h * 4),
    )

    def layer(key, **attrs):
        return ET.SubElement(svg, "g", id=key, **attrs)

    def path(parent, curve, **attrs):
        parse(curve)
        return ET.SubElement(parent, "path", d=curve, **attrs)

    defs = ET.SubElement(svg, "defs")
    if view.get("masks"):
        mask = ET.SubElement(
            defs,
            "mask",
            id="accessories",
            maskUnits="userSpaceOnUse",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
        )
        ET.SubElement(
            mask, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill="white"
        )
        for item in view["masks"]:
            path(mask, item, fill="black")
    surface = layer("hair")
    if view.get("masks"):
        surface.set("mask", "url(#accessories)")
    paints = ET.SubElement(surface, "g", id="colors")
    used = {}
    for k, chains in view["faces"].items():
        label, color, _ = groups[k]
        # A terminal lock can be clearly visible where the place it
        # separates from its neighbour is not. The fill transition has
        # no corresponding stroke, sample or 3D fork.
        if k in view.get("fadeFrom", {}):
            parent, top, bottom = view["fadeFrom"][k]
            if parent == k or parent not in view["faces"] or not top < bottom:
                raise ValueError("Expected a visible neighbour and a descending span")
            ramp = ET.SubElement(
                defs,
                "linearGradient",
                id=f"fade-{k}",
                gradientUnits="userSpaceOnUse",
                x1="0",
                x2="0",
                y1=str(top),
                y2=str(bottom),
            )
            ET.SubElement(
                ramp,
                "stop",
                offset="0",
                **{"stop-color": groups[parent][1], "data-from": parent},
            )
            ET.SubElement(ramp, "stop", offset="1", **{"stop-color": color})
            color = f"url(#fade-{k})"
        region = ET.SubElement(paints, "g", fill=color, id=k)
        ET.SubElement(region, "title").text = label
        for chain in [chains] if isinstance(chains, str) else chains:
            path(region, outline(edges, chain))
            for key in chain.split():
                used.setdefault(key.lstrip("-"), []).append(k)
    if set(used) != set(edges):
        raise ValueError(f"Unattached edges: {set(edges) - set(used)}")
    width = w / 610
    for kind, stroke, coef in [
        ("lines", "#272044", 1),
        ("uncertain", "#ae481d", 1.1),
        ("detail", "#504074", 0.72),
    ]:
        lines = ET.SubElement(
            surface,
            "g",
            id=kind,
            fill="none",
            stroke=stroke,
            **{
                "stroke-width": str(width * coef),
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            },
        )
        if kind == "detail":
            lines.set("opacity", "0.7")
            for item in view.get(kind, []):
                path(lines, item)
        if kind == "uncertain":
            lines.set("stroke-dasharray", f"{width * 3} {width * 3}")
        for key, item in edges.items():
            if key.startswith("_") or kind != (
                "uncertain" if key.startswith("~") else "lines"
            ):
                continue
            path(lines, item, **{"data-edge": key, "data-regions": " ".join(used[key])})
    under = layer(
        "hidden",
        stroke="#cc3b2a",
        fill="none",
        **{
            "stroke-width": str(width * 1.3),
            "stroke-dasharray": f"{width * 6} {width * 3}",
            "display": "none",
        },
    )
    for item in view.get("hidden", []):
        path(under, item)
    samples = layer(
        "points",
        fill="#fff",
        stroke="#b70049",
        display="none",
        **{"stroke-width": str(width)},
    )
    for key, coords in view.get("samples", {}).items():
        if key.startswith(("~", "_")) or key not in edges or len(coords) % 2:
            raise ValueError("A source sample must refer to a visible edge")
        for a, b in zip(coords[::2], coords[1::2], strict=True):
            point = ET.SubElement(
                samples,
                "circle",
                cx=str(a),
                cy=str(b),
                r=str(width * 1.9),
                **{"data-regions": " ".join(used[key])},
            )
            ET.SubElement(point, "title").text = f"{a}, {b} px"
    doc = ET.tostring(svg, encoding="unicode")
    (dest / (view["id"] + ".svg")).write_text(doc, encoding="utf8")
    return {
        "id": view["id"],
        "name": view["name"],
        "note": view["note"],
        "evidence": view.get("sampleSource", ""),
        "box": view["box"],
        "file": view["file"],
        "svg": doc,
    }


def build(source, dest):
    data = json.loads(source.read_bytes())
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    views = []
    ids = set()
    for v in data["views"]:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", v["id"]) or v["id"] in ids:
            raise ValueError("Each view needs a distinct local name")
        ids.add(v["id"])
        f = v["file"]
        if f not in files:
            name = source.parent / f
            if not name.resolve().is_relative_to(source.parent.resolve()):
                raise ValueError("Use drawings in the character directory")
            with Image.open(name) as im:
                files[f] = [
                    im.width,
                    im.height,
                    "data:"
                    + Image.MIME[im.format]
                    + ";base64,"
                    + base64.b64encode(name.read_bytes()).decode(),
                ]
        views.append(compile_view(v, data["groups"], dest))
    result = {
        "title": data["title"],
        "groups": data["groups"],
        "views": views,
        "images": files,
    }
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    (dest / "index.html").write_text(
        template.replace(
            "/*DATA*/", json.dumps(result, ensure_ascii=False).replace("<", "\\u003c")
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    build(args.source, args.out)
