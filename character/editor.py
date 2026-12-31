"""A portable drawing tool, including the exact calibration used by survey."""

import base64
import json
from io import BytesIO
from pathlib import Path
from .design import plate


def save(image, book, controls, dest):
    images = []
    for view in [0, 6] if book["views"] == 8 else [0]:
        data = BytesIO()
        plate(image, book, view).save(data, format="PNG")
        images.append(
            "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")
        )
    html = Path(__file__).with_name("editor.html").read_text(encoding="utf8")
    values = json.dumps(
        [controls, images, dict(origin=book["origin"], scale=book["scale"])],
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    (dest / "edit.html").write_text(html.replace("__DATA__", values), encoding="utf8")
