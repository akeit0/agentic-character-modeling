"""A covered scalp and editable locks. Broad caps and thin flyaways share one loft."""

import numpy as np

from .groom.bundle import gather
from .groom.combing import measure, mismatch, observations, score, seams, solve
from .groom.dome import cap
from .mesh import gaussian, smooth
from .reference import load_book


def cap_map(bands, field=None, colors=None):
    t, u = np.mgrid[0:1:512j, 0:1:1024j]
    t = abs(t * 2.4 - 1.2)
    a = u * 1.16 - 0.08
    k = a * bands
    gap = abs(k - k.round())
    stroke = 0.22 * np.sin(t * np.pi + u * 17) + 0.52
    mask = smooth(-0.28, 0.03, k) * smooth(bands, bands - 0.38, k) * smooth(1.13, 1.0, t)
    relief = 0.009 * np.cos((k - 0.53) * np.pi * 2)
    pen = 0.17 + 0.83 * smooth(0.0, 0.125, t)
    strokes = (gaussian(gap, 0.022) * 0.071 + gaussian(gap, 0.007) * 0.28) * pen
    strokes += gaussian(k - np.floor(k) - stroke, 0.009) * 0.082 * smooth(0.24, 0.61, t)
    base = (1 + (relief - strokes) * mask)[..., None] * np.array([250, 241, 236])
    if field is not None:
        from .groom.tones import evaluate

        shade = evaluate(field, a, t)
        amount = 0.72 * smooth(0.41, 0.59, shade) + 0.28 * np.clip(shade, 0, 1)
        amount *= 0.86 + 0.14 * smooth(0.0, 0.46, t)
        amount += (1 - amount) * 0.85 * smooth(0.986, 1.045, a)
        lit, dark = np.array(colors, float)
        base *= 1 + amount[..., None] * (dark / lit - 1.0)
    return base


def strand_map():
    s, u = np.mgrid[0:1:512j, -1:1:256j]
    # Texture coordinates run across and along the lock, so the drawn crease
    # retains its width as the sampling budget changes.
    line = 0.50 + 0.18 * np.sin(7 * s + 1)
    f = 1 - 0.173 * smooth(0.70, 1, abs(u)) - 0.46 * smooth(0.959, 1, abs(u))
    f -= 0.105 * gaussian(u - line, 0.021) * smooth(0.25, 0.45, s) * smooth(0.98, 0.56, s)
    f += 0.005 * np.sin(u * 96 + 3 * np.sin(6 * s)) + 0.009 * np.sin(u * 26 - 2 * np.sin(4 * s))
    f += 0.06 * gaussian(u + 0.4, 0.15)
    return f[..., None] * np.array([247, 237, 231])


def hair(model, spec, root, profile):
    high = model.high
    base = model.palette["hair"]
    f = spec["cap"]
    profile["comb"] = len(f["shape"])
    hints = measure(root, f["comb"])
    master = cap(f, True, base)
    initial = observations(master, hints)
    w = np.vstack(list(initial.values()))
    d = w[(abs(w[:, 2]) < 2) & (abs(w[:, 3]) < 0.95)]
    guides = f.get("guides")
    bands = len(f["shape"])
    marks = seams(master, hints, guides, bands) if guides else None
    field = solve(d, 0.102, minimum=0.40, marks=marks, shape=(11, 12), gain=8.0)
    final = model.add("Cap", cap(f, high, base, field, model.meshes["Skin"]), map="Combed")
    report = {
        "combing": {k: [score(initial[k]), score(v)] for k, v in observations(final, hints).items()}
    }
    if guides:
        report["guides"] = [mismatch(marks), mismatch(seams(final, hints, guides, bands))]
    field_tone = None
    if "tones" in f:
        from .groom.tones import density

        field_tone, report["tone"] = density(cap(f, True, base, field), root, f)
    model.images["Combed"] = cap_map(len(f["shape"]), field_tone, f.get("tones"))
    if "openings" in spec:
        report["openings"] = spec["openings"]
    report["controls"] = field
    final.uv[:] = (final.uv + [0.08, 1.2]) / [1.16, 2.4]
    model.images["Fibre"] = strand_map()
    from .groom.strand import banks

    report["locks"] = banks(model, spec["locks"], profile, load_book(root)["views"])
    report["groups"] = sorted({k["part"] for k in spec["locks"]})
    if "tails" in spec:
        report["tails"] = gather(model, spec["tails"])
    return report
