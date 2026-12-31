"""Extract registered layers from the shipped portraits with no geometry edits."""

import argparse
import json
from pathlib import Path

from core.asset import Asset

from .portraits import PROFILES, subset


def extract(source, folder):
    asset = Asset(source / "portrait.glb")
    report = json.loads((source / "report.json").read_bytes())
    if asset.sha != report["files"]["portrait"]["sha256"]:
        raise ValueError("Unexpected source portrait")
    groups = {m["name"]: m["extras"]["layer"] for m in asset.doc["meshes"]}
    folder.mkdir(parents=True, exist_ok=False)
    for name in sorted(set(groups.values())):
        if not name.isidentifier():
            raise ValueError("Invalid layer")
        # Preserve the release's generator label for byte-identical layer downloads.
        stats = subset(
            asset, groups, {}, name, folder / (name + ".glb"),
            generator=asset.doc["asset"]["generator"],
        )
        if stats != report["files"][name]:
            raise ValueError("Layer mismatch: " + name)
        print(source.name, name, stats["triangles"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--character", choices=PROFILES)
    args = parser.parse_args()
    for key in [args.character] if args.character else PROFILES:
        extract(Path("portraits") / key, args.out / key)
