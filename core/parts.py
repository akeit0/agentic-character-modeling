"""Take the selected rigged parts of an existing model, without a mesh round trip."""

from copy import deepcopy
from functools import cache

import numpy as np

from .glb import container, write

HEAD = (
    "Skin",
    "Kohl",
    "Lashes",
    "IrisL",
    "IrisR",
    "OverhangL",
    "OverhangR",
    "Sclera",
    "Brows",
    "Return",
    "Contact",
    "Oral",
    "Teeth",
    "Tongue",
    "Ears",
)


def copy_parts(asset, names, put, view, accessor, *, guide=None, convert=None):
    """Copy only the material, view and accessor closure of named surfaces.

    These sources are authored in a shared unscaled space. The caller
    supplies the target skeleton and can remap its joint slots explicitly.
    """
    doc = asset.doc
    selected = set(names)
    index = {m.get("name"): i for i, m in enumerate(doc["meshes"])}
    if selected - index.keys():
        raise ValueError(f"Missing parts: {sorted(selected - index.keys())}")
    extensions = set()

    @cache
    def block(i):
        old = doc["bufferViews"][i]
        if "byteStride" in old:
            raise ValueError("Separate packed attributes to extract parts")
        return view(asset.block(i), old.get("target"))

    @cache
    def copy_array(i):
        a = deepcopy(doc["accessors"][i])
        for field in [
            a,
            *([a["sparse"]["indices"], a["sparse"]["values"]] if "sparse" in a else []),
        ]:
            if "bufferView" in field:
                field["bufferView"] = block(field["bufferView"])
        return put("accessors", a)

    @cache
    def texture(i):
        tex = deepcopy(doc["textures"][i])
        img = deepcopy(doc["images"][tex["source"]])
        img["bufferView"] = block(img["bufferView"])
        tex["source"] = put("images", img)
        if "sampler" in tex:
            tex["sampler"] = put("samplers", doc["samplers"][tex["sampler"]])
        return put("textures", tex)

    def visit(obj):
        for field, item in obj.items():
            if isinstance(item, dict):
                if field == "extensions":
                    extensions.update(item)
                if field.endswith("Texture") and "index" in item:
                    item["index"] = texture(item["index"])
                visit(item)

    @cache
    def material(i):
        item = deepcopy(doc["materials"][i])
        visit(item)
        return put("materials", item)

    mesh_ids = {}
    for name in names:
        old = doc["meshes"][index[name]]
        item = {"name": name, "primitives": []}
        if name != guide:
            for k in ("weights", "extras"):
                if k in old:
                    item[k] = deepcopy(old[k])
        for part in old["primitives"]:
            new = {"indices": copy_array(part["indices"]), "attributes": {}}
            for k, i in part["attributes"].items():
                if name == guide and k not in ("POSITION", "NORMAL"):
                    continue
                values = convert(name, k, i) if convert else None
                if values is None:
                    new["attributes"][k] = copy_array(i)
                else:
                    new["attributes"][k] = accessor(
                        values, "<H" if k == "JOINTS_0" else "<f", bounds=k == "POSITION"
                    )
            if name != guide:
                new["material"] = material(part["material"])
                if "targets" in part:
                    if convert:
                        raise ValueError("Transform morphs with the mesh before attaching parts")
                    new["targets"] = [
                        {k: copy_array(i) for k, i in t.items()} for t in part["targets"]
                    ]
            item["primitives"].append(new)
        mesh_ids[name] = put("meshes", item)
    return mesh_ids, extensions


def take(asset, path, names, joints, profile, *, guide=None, license_id=None):
    """Extract a rig, keeping the original joint order and source float data."""
    src = asset.doc
    doc, binary, put, view, accessor = container(license_id)
    meshes, ext = copy_parts(asset, names, put, view, accessor, guide=guide)
    if ext:
        doc["extensionsUsed"] = sorted(ext)
    doc["extras"] = {"portrait": profile}
    roots = doc["scenes"][0]["nodes"]
    (rig,) = src["skins"]
    keep = rig["joints"][:joints]
    new_ids = {n: i for i, n in enumerate(keep)}
    for i in keep:
        node = deepcopy(src["nodes"][i])
        if "children" in node:
            children = [new_ids[c] for c in node.pop("children") if c in new_ids]
            if children:
                node["children"] = children
        put("nodes", node)
    root = new_ids[rig["skeleton"]]
    roots.append(root)
    ib = asset.array(rig["inverseBindMatrices"])[:joints]
    put(
        "skins",
        {
            "joints": list(range(joints)),
            "skeleton": root,
            "inverseBindMatrices": accessor(ib, target=None),
        },
    )
    for n in src["nodes"]:
        if "mesh" not in n:
            continue
        mesh = src["meshes"][n["mesh"]]
        name = mesh["name"]
        if name not in meshes:
            continue
        node = {"name": name, "mesh": meshes[name]}
        if name != guide:
            if n.get("skin") != 0:
                raise ValueError(f"Expected a bound mesh ({name})")
            for part in mesh["primitives"]:
                if np.max(asset.array(part["attributes"]["JOINTS_0"])) >= joints:
                    raise ValueError(f"Missing joint needed by {name}")
            node["skin"] = 0
        roots.append(put("nodes", node))
    path.parent.mkdir(exist_ok=True, parents=True)
    write(path, doc, binary)


# The first rig has independent skin and throat, and moves the lens
# with shapes. Do not assume that eyes need additional rotation bones.
SPLIT_HEAD = (
    "Face",
    "ChinInk",
    "KohlR",
    "KohlL",
    "Lip",
    "Mouth",
    "Teeth",
    "Tongue",
    "Sclera",
    "IrisR",
    "Brows",
    "IrisL",
    "NoseInk",
    "Throat",
    "Ears",
)


def separate(asset, path, license_id=None):
    """Keep only functional surfaces and the joints that move them."""
    from .source import registered

    base = registered(asset)
    profile = base.profile()
    if "Joy" in asset.names(base.binding["skin"][0]):
        profile.update(split_profile())
        names, count = SPLIT_HEAD, 3
    else:
        profile["id"] = "botan"
        names, count = HEAD, 5
    take(asset, path, names, count, profile, license_id=license_id)


def split_profile():
    """The original expression recipes, including the upper lid follow rule."""
    return {
        "id": "fujisuzu",
        "neckFraction": 0.32,
        "expressions": {
            "relaxed": {"Smile": 0.81, "Soft": 0.17, "BrowLift": 0.13},
            "happy": {"Grin": 1, "Soft": 0.18, "BrowLift": 0.49},
            "surprised": {"Round": 1, "Wide": 1, "BrowLift": 1},
            "angry": {"Press": 1, "Glare": 1, "BrowKnit": 1},
            "sad": {"Sigh": 1, "Worried": 1, "BrowAche": 1, "LookDown": 0.31},
            "laugh": {"Laugh": 1, "Joy": 1, "BrowLift": 0.6},
            "pout": {"Pout": 1, "BrowKnit": 0.48, "Glare": 0.48},
        },
        "speech": ["aa", "ih", "ou", "ee", "oh"],
        "mouthKeys": ["Smile", "Grin", "Laugh", "Round", "Sigh", "Press", "Pout"],
        "vowels": ["A", "I", "U", "E", "O"],
        "gaze": {},
    }


def remove_rear_print(asset):
    """Remove a known through-projection, retaining the source face colours.

    In this rig the original pigment function evaluates both lids, blush
    and lips in x/y alone. It applied eye make-up on the far side of
    the skull as well. Restore its original *unpainted* height ramp there.
    """
    from .mesh import linear, smooth
    from .source import registered

    if asset.doc.get("extras", {}).get("portrait", {}).get("id") != "fujisuzu":
        return
    s = registered(asset)
    part = asset.doc["meshes"][s.binding["skin"][0]]["primitives"][0]
    a = part["attributes"]["COLOR_0"]
    pos = asset.array(s.index)
    # Source ramp defined in the registered 720-pixel plate coordinates.
    t = smooth(246, 385, 744 - pos[:, 1] / 0.00064)[:, None]
    base = linear([248, 220, 208] + t * [-7, -8, -5])
    rgb = asset.attribute(a)
    start = 0.5 * (np.max(pos[:, 2]) + np.min(pos[:, 2]))
    end = np.min(pos[np.r_[s.rims["L"], s.rims["R"]], 2])
    depth = smooth(start, end, pos[:, 2])
    rgb[:, :3] = base + (rgb[:, :3] - base) * depth[:, None]
    asset.color(a, rgb)
