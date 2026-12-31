"""Register the whole head once, then transfer every moving component to it."""

from dataclasses import dataclass

import numpy as np

from .face.aperture import eyes, optical_globe
from .face.articulation import arc_profile, register_arch, seat_mandible
from .face.benchmark import evaluate
from .face.brows import features
from .face.cage import conform
from .face.canthus import wing
from .face.cervical import continuous
from .face.clearance import arc_key, shield
from .face.corners import seat_roll
from .face.finish import transfer
from .face.lashfan import lift
from .face.makeup import cosmetics
from .face.malar import fair as fair_cheeks
from .face.mandibular import fair as fair_jaw
from .face.meridians import Chart
from .face.ocular import calibrate
from .face.pairing import Pairing
from .face.pigment import enamel
from .face.register import Placement, register
from .face.retopology import build, flow_jaw
from .face.review import eye_views, jaw_views, landmarks, lip_trace
from .face.skindisk import chart as unfold
from .face.smile import fit as fit_smile
from .face.speech import fit_lips, palate, roll_lower_lip
from .face.tailoring import Block
from .face.temple import widen
from .face.topology import minimum, structure
from .fair import settle_lids
from .mesh import Mesh
from .reference import PORTRAIT, load_book, read, settings, source


@dataclass
class Blockout:
    skin: Mesh
    chart: Chart
    frame: Placement
    cranium: dict
    diameter: np.ndarray
    paint: dict
    plan: dict
    pairing: Pairing | None
    mirror: dict


def blockout(model, obs, root):
    """Unfitted prototype. Keep observations and editable topology separate."""
    src = PORTRAIT
    paint = settings(root, "paint")
    face, neck, plan, cranium = (
        read(src / f"{key}.json")
        for key in ("face", "neck", "high" if model.high else "compact", "cranium")
    )
    face["form"]["planes"] = read(src / "planes.json")
    frame, diameter, profiles = register(face, paint, obs, cranium)
    chart = Chart(face, profiles)
    field = continuous(chart, Block(neck), neck)
    fit_lips(chart, field.source)
    skin, chart = build(field, chart, plan)
    pairing = None
    mirror = {}
    if model.recipe["head"].get("bilateral", False):
        pairing = Pairing.trace(skin.quads, len(skin.p), np.asarray(chart.rims)[:, 0])
        mirror["cage"] = pairing.balance(skin)
        pairing.triangulate(skin, chart.parents)
    settle_lids(skin, chart, chart.cfg["eye"]["flex"])
    roll_lower_lip(skin, chart)

    return Blockout(skin, chart, frame, frame.cranium, diameter, paint, plan, pairing, mirror)


def portrait(model, obs, root):
    source_head = blockout(model, obs, root)
    skin, chart, frame = source_head.skin, source_head.chart, source_head.frame
    paint, plan, cranium = source_head.paint, source_head.plan, source_head.cranium
    pairing, mirror = source_head.pairing, source_head.mirror
    face = chart.cfg
    m, materials, images = model.meshes, model.materials, model.images
    m["Skin"] = skin
    fit = conform(frame, skin, chart, obs, cranium)
    globe = optical_globe(face["eye"], source_head.diameter)
    temple = widen(skin, chart, frame, globe, cranium)
    sockets = eyes(chart, m, materials, paint, plan["eye"], globe, frame)
    relax = transfer(model, chart, frame, sockets)
    margin = seat_roll(m["Kohl"], chart.rims, chart.parents)
    fans = lift(m, chart.parents, frame.scale)
    drive, openings = seat_mandible(skin, chart, frame, obs["acting"])
    corners = fit_smile(skin, chart.lips, obs)
    malar = fair_cheeks(skin, chart, frame)
    contact = shield(skin, chart.rims, chart.parents, sockets)
    flick = wing(m, chart.parents, obs, paint["eye"], frame.scale * plan["eye"]["lash"][1])
    arc_key(m, chart.parents, sockets)
    submental = fair_jaw(skin, chart, frame, obs["underJaw"])
    flow_jaw(skin, chart, pairing is not None)
    if pairing is not None:
        mirror["fitted"] = pairing.balance(skin)
    skin.uv = unfold(skin)
    cosmetics(model, chart, frame, obs, paint, plan["eye"])
    drive, bite = register_arch(skin, drive, paint["mouth"])
    palate(drive, m, materials, paint["mouth"], plan["mouth"]["teeth"], plan["mouth"]["tongue"])
    for name in ("Contact", "Oral", "Teeth", "Tongue"):
        model.attachments[name] = "Head"

    images["Iris"], pigments = enamel(m, source(root, load_book(root)), obs["front"], paint["iris"])
    optics = calibrate(m, sockets, face["eye"]["stroke"])
    gaze = {
        side: {
            "axis": (np.asarray(socket["forward"]) * [1, -1, 1]).tolist(),
            "stroke": (np.array(optics[side]["travel"]) / socket["irisRadius"]).tolist(),
        }
        for side, socket in sockets.items()
    }
    profile = {
        "parents": chart.parents,
        "speech": list(face["speech"]),
        "expressions": features(chart),
        "jaw": arc_profile(drive),
        "gaze": gaze,
    }
    marks = landmarks(skin, frame.eye, skin.p[chart.lips[0]], m["IrisL"].p[0], m["IrisR"].p[0])
    model.marks.update(marks)
    normalized = Mesh((skin.p - [0, frame.eye[1], frame.nose]) * 100 / frame.crown, skin.f, None)
    angles = [35, 45, 53.514, 60, 75, 90]
    groups = {
        "mouth": ["", *face["moods"], *face["speech"]],
        "lidL": chart.lid_keys("L"),
        "lidR": chart.lid_keys("R"),
    }
    report = {
        "skin": structure(skin),
        "asymmetryBeforeProjection": mirror,
        "motion": {k: minimum(skin, names, chart.parents) for k, names in groups.items()},
        "reference": jaw_views(root, skin, marks, skin.p[chart.lips[0]]),
        "lipTrace": lip_trace(obs, skin.p[chart.lips[0]]),
        "volume": dict(angles=angles, **evaluate(normalized, angles)),
        "temple": temple,
        "cheekShift": malar,
        "lashes": fans,
        "canthus": flick,
        "margin": margin,
        "opticalDepth": frame.optics,
        "irisViews": eye_views(m, obs, marks),
        "pigments": pigments,
        "optics": optics,
        "sockets": sockets,
        "contact": contact,
        "arch": openings,
        "turn": corners,
        "teeth": bite,
        "jawLift": submental,
        "solve": fit,
        "fairing": relax,
        "loops": {"eyes": np.array(chart.rims), "mouth": np.array(chart.lips)},
    }
    return profile, sockets, report
