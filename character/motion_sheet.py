"""Offline comparison of one actor's neutral, moving tissue and dental arch."""

import json
from dataclasses import replace

import numpy as np

from core.expressions import mix
from core.face.ocular import displaced
from core.face.silhouette import Surface
from tools.foundation.dentition import section_front
from tools.foundation.face_checks import decode
from tools.foundation.motion_review import (
    band_motion,
    incisor_seat,
    jaw_border,
    lip_arcs,
    lip_loop,
    profile_turns,
    profile_witness,
    rigid_motion,
    tissue_turns,
)


def jaw_cameras(marks):
    cameras = {}
    mouth = marks["mouth"]
    size = abs(marks["chin"][1] - mouth[1])
    for k, angle in (
        ("jawFront", 0),
        ("jawOblique", 40),
        ("jawSide", 90),
        ("jawSmile", 0),
    ):
        cameras[k] = dict(
            view=dict(
                at=[mouth[0], mouth[1] - 0.28 * size, mouth[2] - 0.7 * size],
                yaw=angle,
                pitch=0,
                frame=5.5 * size,
            ),
            mood="happy" if k == "jawSmile" else "laugh",
            layer="face",
            size=720,
        )
    for k, mood, yaw, pitch, near in (
        ("lowerRest", "", 0, 0, False),
        ("lowerHappy", "happy", 0, 0, False),
        ("lowerLaugh", "laugh", 0, 0, False),
        ("lowerAa", "", 0, 0, False),
        ("lowerSide", "laugh", 90, 0, False),
        ("biteLaugh", "laugh", 0, 0, True),
        ("biteSlope", "laugh", 35, -22, True),
        ("biteBelow", "laugh", 35, 22, True),
    ):
        cameras[k] = dict(
            view=dict(
                at=[
                    mouth[0],
                    mouth[1] + (0.1 if near else -0.23) * size,
                    mouth[2] - (0.2 if near else 0.55) * size,
                ],
                yaw=yaw,
                pitch=pitch,
                frame=(1.86 if near else 4.2) * size,
            ),
            mood=mood,
            layer="face",
            size=560,
            framing="head",
        )
        if k == "lowerAa":
            cameras[k]["speech"] = "aa"
    return cameras


def page(folder):
    parts, profile = decode(folder / "model.glb")
    s = parts["Skin"]
    loop = lip_loop(s)
    origin = profile["marks"]["mouth"]
    radius = np.ptp(s.p[loop, 0]) / 2
    if not (folder / "relations.json").exists():
        return
    report = json.loads((folder / "relations.json").read_bytes())
    captures = [
        ("neutralCheek", "Neutral · normals"),
        ("smileCheek", "Smile"),
        ("laughHalfCheek", "Laugh 50%"),
        ("laughCheek", "Laugh"),
        ("laughCheekReverse", "Opposite side"),
        ("laughCheekFront", "Front"),
        ("laughCheekGrazing", "Near profile 60°"),
        ("laughCheekSpeech", "Laugh + Aa 50%"),
        ("smileCheekColor", "Smile · hair and colour"),
        ("laughCheekColor", "Laugh · hair and colour"),
        ("jawFront", "Jaw and neck · front"),
        ("jawOblique", "Jaw and neck · oblique"),
        ("jawSide", "Jaw and neck · side"),
        ("jawSmile", "Jaw and neck · smile"),
        ("lowerRest", "Neutral · lower face"),
        ("lowerHappy", "Smile · lower face"),
        ("lowerLaugh", "Laugh · lower face"),
        ("lowerAa", "Aa · lower face"),
        ("lowerSide", "Laugh · profile"),
        ("biteLaugh", "Lower teeth · front"),
        ("biteSlope", "Lower teeth · high oblique"),
        ("biteBelow", "Lower teeth from below at an angle"),
        ("sideNeutral", "Neutral profile"),
        ("sideHalf", "Smile 50%"),
        ("sideSmile", "Smile"),
        ("sideLaugh", "Laugh"),
        ("sideSurprise", "Surprised"),
        ("sideAaHalf", "Ah 50%"),
        ("sideAa", "Ah"),
        ("sideOu", "Oo"),
        ("mouthaa", "Three-quarter, Ah"),
        ("laughNormal", "Laugh normals"),
        ("restMouth", "Neutral"),
        ("smileQuarter", "25%"),
        ("smileHalf", "50%"),
        ("smileThree", "75%"),
        ("smileMouth", "Smile"),
        ("smileFront", "Front"),
        ("smileProfile", "Near profile"),
        ("smileNormal", "Deformed normals"),
        ("laughMouth", "Laugh"),
        ("smileSpeech", "Smile + Ah 50%"),
        ("smileLeft", "Left outline"),
        ("smileRight", "Right outline"),
        ("smileLower", "Low angle"),
        ("smileHair", "Hair only"),
        ("full", "Full body"),
    ]
    figures = "".join(
        f'<a href="model-{k}.png"><img src="model-{k}.png" alt="{label}">{label}</a>'
        for k, label in captures
        if (folder / f"model-{k}.png").exists()
    )
    upper, lower = lip_arcs(s, loop)
    mid = [np.argmin(abs(s.p[i, 0] - origin[0])) for i in (upper, lower)]
    data = {}
    ends = loop[[s.p[loop, 0].argmin(), s.p[loop, 0].argmax()]]
    heights = origin[1] + radius * np.linspace(-1.25, 1.8, 93)
    h = np.column_stack((heights, section_front(s, heights)))

    # A profile of the outer contour alone misses the cheek around a hole.
    # Use the same physical rows at every strength. A ray through the cut
    # is a break in the line, never a sample on the rear skull.
    heights_xz = np.r_[
        np.linspace(
            (
                profile["marks"]["nose"][1]
                + max(profile["marks"][k][1] for k in ("pupilL", "pupilR"))
            )
            / 2,
            profile["marks"]["nose"][1],
            5,
        ),
        origin[1] + radius * np.linspace(-0.65, 1.30, 13),
    ]
    stations = np.linspace(-4.5, 4.5, 145)

    def rows(points):
        surface = Surface([replace(s, p=points)])
        z = (
            surface.hit(origin[0] + radius * stations[None, :], heights_xz[:, None])
            - origin[2]
        ) / radius
        return [
            [round(float(v), 5) if np.isfinite(v) and v > -5 else None for v in row]
            for row in z
        ]

    def median_cut(name, weights):
        """Intersect the actual lining and tongue without bridging gaps."""
        points, triangles = displaced(parts[name], weights)
        tri = (points[triangles] - origin) / radius
        x = tri[:, :, 0]
        keep = (x.min(axis=1) < 0) & (x.max(axis=1) >= 0)
        tri = tri[keep]
        opposite = np.roll(tri, -1, axis=1)
        cross = (tri[:, :, 0] < 0) != (opposite[:, :, 0] < 0)
        a, b = tri[cross], opposite[cross]
        u = a[:, 0] / (a[:, 0] - b[:, 0])
        segments = (a[:, 1:] + u[:, None] * (b - a)[:, 1:]).reshape(-1, 2, 2)
        return segments.round(5).tolist()

    def sample(key, level):
        speech = key in profile["speech"]
        weights = mix(
            profile,
            {} if speech else {key: level},
            {key: level} if speech else {},
            [0, 0],
            0,
        )
        skin = displaced(s, weights)[0]
        p = skin[loop]
        points = skin[[upper[mid[0]], lower[mid[1]]]]
        teeth = displaced(parts["Teeth"], weights)[0]
        half = len(teeth) // 2
        lower_rest = s.p[lower[mid[1]]]
        rigid = lower_rest + rigid_motion(
            parts["Teeth"].p[half:], teeth[half:], lower_rest
        )
        outline = h.copy()
        outline[:, 1] = section_front(replace(s, p=skin), h[:, 0])
        tongue = replace(parts["Tongue"], p=displaced(parts["Tongue"], weights)[0])
        valid = (h[:, 0] > tongue.p[:, 1].min()) & (h[:, 0] < tongue.p[:, 1].max())
        inside = section_front(tongue, h[valid, 0])
        exposed = float(np.max(inside - outline[valid, 1])) if len(inside) else None
        peak = np.argmax(outline[:, 1] - h[:, 1])
        witness = profile_witness(s, skin, h[peak, 0])
        trail = (np.array([witness["rest"], witness["posed"]]) - origin) / radius
        # Central courses of the actual authored crowns. The points
        # are ordered from gum to edge and back to the oral return.
        crowns = []
        for arch in np.split(teeth, 2):
            distance = abs(arch[:, 0] - origin[0])
            col = arch[distance <= distance.min() + radius * 1e-4]
            crowns.append(((col[:, 1:] - origin[1:]) / radius).round(6).tolist())
        layers = profile.get("oralSupport", {}).get("equilibrium", {})
        columns = []
        if level == 1:
            for v in layers.get(key, {}).get("layer", {}).get("columns", []):
                columns.append(
                    ((np.array(v[3:]) - [origin[1], origin[2], 0]) / radius).tolist()
                )
        return dict(
            jaw=jaw_border(
                s, skin, np.array(origin), radius, parts["Teeth"].p[half:], teeth[half:]
            ),
            crowns=crowns,
            seat=incisor_seat(
                parts["Contact"], weights, teeth[half:], points[1], origin[0], radius
            ),
            lining=median_cut("Contact", weights),
            tongue=median_cut("Tongue", weights),
            columns=columns,
            sections=rows(skin),
            cheeks=report["states"][key].get("sections") if level in (0, 1) else None,
            witness=witness,
            trail=trail.tolist(),
            edge=((p - origin) / radius).round(5).tolist(),
            arch=[
                ((a[a[:, 2].argmax()] - origin) / radius).round(5).tolist()
                for a in [teeth[:half], teeth[half:]]
            ],
            bands=[band_motion(s.p, skin, ids, origin[0]) for ids in (upper, lower)],
            marks=((np.vstack((points, rigid)) - origin) / radius).round(5).tolist(),
            outline=((np.c_[np.zeros(len(outline)), outline] - origin) / radius)
            .round(5)
            .tolist(),
            corners=(skin[ends] - s.p[ends]).tolist(),
            slip=(points[1] - rigid).tolist(),
            tongueAdvance=exposed,
            sideAdvance=float((outline[:, 1] - h[:, 1]).max()),
        )

    for key in report["states"]:
        data[key] = (
            [sample(key, level) for level in (0.25, 0.5, 0.75, 1)]
            if key != "rest"
            else [sample(key, 0)] * 4
        )
    (folder / "opening.json").write_text(
        json.dumps(data, allow_nan=False, indent=1), encoding="utf8"
    )
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Motion from neutral</title>
<style>
body{max-width:1250px;margin:auto;padding:24px;color:#242d38;background:#f9f7f4;font:15px/1.7 system-ui}
nav,.plots{display:flex;gap:16px;flex-wrap:wrap}h1{font-size:26px;margin:8px 0}h2{font-size:18px;margin:20px 0 6px}a{color:#164c6b;text-decoration:none}
section{display:grid;grid-template-columns:repeat(5,minmax(95px,1fr));gap:10px;overflow-x:auto;text-align:center}
img{display:block;width:100%}select{padding:5px;background:white;font-size:16px}svg{width:100%;background:#fff;border:1px solid #eee}article{flex:1;min-width:250px}p{margin:.6em 0}
</style><nav><a href="model.html#laugh-normal">Rotate laugh normals</a><a href="model.html#laugh">Rotate laugh</a><a href="model.html#happy">Rotate smile</a><a href="relations.json">Motion measurements</a><a href="opening.json">Intermediate shapes</a><a href="checks.json">Contact and inversion</a><a href="review.png">Overview</a></nav>
<h1>Motion from neutral</h1><p><a href="#selection">Switch expressions to track the jaw and teeth</a> <a href="#cutPanel">Cross sections of the cheeks and mouth</a></p>
<p>Compare the same head at the same scale. Click an image for full size.</p><section>FIGURES</section>
<h2 id="selection">Compare lip and jaw motion separately against the neutral face</h2><select aria-label="Action"></select> <label>Strength <input type="range" id="phase" min="0" max="4" value="4" step="1"></label> <output id="pct"></output>
<span style="color:#2365a3"> Blue shows neutral</span> <span style="color:#b14622">Orange shows the selected action</span> Dots mark the front of each dental arch. Thick profile lines show skin and thin lines show lip edges. Adjust strength to update the plots below.
<section id="wholeJaw" style="display:block;text-align:left">
<h2>Track the chin and both contours at the same scale</h2>
<p>Blue shows neutral and orange the selected action. The dashed green line predicts the edge if it rotated with the lower teeth. Look for changes in displacement away from the chin. The vertical scan traces the lower skin boundary without the neck, so it stops short of the ears.</p>
<div id="jawPlots" class="plots"></div>
<p id="jawDelta"></p>
</section>
<div class="plots"><article id="teethPlot"></article>
<article style="align-self:center"><h2>Distance between teeth and mouth</h2>
<p>Front is left. <b style="color:#007d77">Green shows incisors</b>, <b style="color:#613686">Purple shows the inner lips</b>, <b style="color:#cc4662">Red shows the tongue</b> in midline section. Blue and orange show the skin outline. Even with the mouth open, the cheeks define the visible profile.</p><p id="seatNote"></p><p id="layerNote"></p>
<p>Tissue and attachment zones are drawing assumptions. Separate triangle tests check for tooth intersections. Intermediate expressions interpolate the exported shapes.</p></article></div>
<h2>Lip opening and sliding relative to the jaw</h2>
<div class="plots" id="lipPlots"></div>
<p id="values"></p><p>Each grid square spans a quarter of the neutral mouth width. Distances use head construction units. Front is down in plan and left in profile. White dots on orange mark the lip centers. The white dot on green predicts the lower lip if fixed to the jaw. The gap between the lower dots measures sliding. Purple traces the skin at the greatest profile depth change back to neutral. Skin moving down can appear ahead of the original outline at that height. Dental markers indicate position only. Use the renders above to judge contours, mouth corners and tongue exposure.</p>
<h2>Surface from mouth corner to cheek</h2>
<div id="cutPanel" style="display:flex;flex-wrap:wrap;gap:20px;align-items:center">
<div style="flex:1.6;min-width:min(100%,345px)">
<label>Section height <input type="range" id="slice" min="0" max="17" step="1" value="9"> <output id="height"></output></label>
<div id="sectionPlot"></div></div>
<div style="flex:1;min-width:250px">
<p>Skin section seen from above. Front is down. <span style="color:#2365a3">Blue shows neutral</span>, <span style="color:#b14622">Orange shows the selected action</span>. Grid spacing is a quarter of the neutral mouth width. Gaps indicate the mouth opening or hidden skin.</p>
<p>Move the section from below the eyes to the chin. Watch for isolated bulges beside the mouth or sudden changes in cheek slope. This view also reveals skin beside the mouth corners that the profile hides.</p>
<p id="projection"></p></div></div>
<script>
const states=PAYLOAD;
const rowHeights=CUT_DATA;
const slider=document.querySelector('#slice');
function transverse(target){
const j=Number(slider.value);
document.querySelector('#height').textContent=(j<5?'Under eyes to nose':j<9?'Below nose':j===9?'Mouth level':'Below mouth to chin')+' Y '+rowHeights[j].toFixed(1);
let plot='<svg viewBox="0 0 760 420" aria-label="Neutral and active cross sections">';
for(let n=0;n<=18;n++){
const x=20+40*n,y=18+40*n;
plot+='<path d="M '+x+' 0v420 M0 '+y+'h760" stroke="#ebe9e4"/>';
}
plot+='<path d="M380 0v420 M0 338h760" stroke="#c8c4bb"/>';
for(const [row,color] of [[states.rest[0],'#2365a3'],[target,'#b14622']]){
let path='',cmd='M';
row.sections[j].forEach((z,i)=>{
 if(z===null){cmd='M';return}
 path+=cmd+(20+5*i)+' '+(338+80*z);
 cmd='L';
});
plot+='<path d="'+path+'" fill="none" stroke="'+color+'" stroke-width="3"/>';
}
document.querySelector('#sectionPlot').innerHTML=plot+'</svg>';
const witness=target.cheeks;
document.querySelector('#projection').textContent=witness?'Gap from far lip to cheek outline at ±45° '+witness.farLip.map(d=>d.margin.toFixed(2)).join('  /  ')+' Max cheek angle change '+witness.sides.map(d=>d.peakTurn.toFixed(1)+'°').join('  /  '):'';
}
const select=document.querySelector('select');
const labels={rest:'Neutral',happy:'Smile',laugh:'Laugh',pout:'Pout',relaxed:'Soft',angry:'Angry',sad:'Sad',surprised:'Surprised',aa:'Ah',ih:'Ee',ou:'Oo',ee:'Eh',oh:'Oh'};
for (const k of Object.keys(states))select.add(new Option(labels[k]||k,k));
select.value='laugh';
function jawPlots(row){
const rest=states.rest[0].jaw,pose=row.jaw;
const r=pose.height;
const charts=pose.views.map((v,i)=>{
const title=i===0?'Front':'Oblique '+v.yaw+'°';
let g='<svg viewBox="0 0 410 235">';
for(let t=0;t<11;t++){
const a=5+40*t,b=22+40*t;
g+='<path d="M '+a+' 0v235 M 0 '+b+'h410" stroke="#edf0f2"/>';
}
for(const [curve,c,d] of [[rest.views[i].skin,'#2365a3',''],[v.rigid,'#007d77','5 3'],[v.skin,'#c14c29','']]){
const xy=curve.map(([x,y])=>(205+99*x/r)+','+(58+99*y/r)).join(' ');
g+='<polyline fill="none" stroke="'+c+'" stroke-width="2.1" stroke-dasharray="'+(d||'none')+'" points="'+xy+'"/>';
}
return '<article>'+title+g+'</svg></article>';
});
document.querySelector('#jawPlots').innerHTML=charts.join('');
const signed=v=>(v*MM_SCALE).toFixed(2);
document.querySelector('#jawDelta').textContent='Lower lip center down  '+signed(row.bands[1].center[1])+' mm, back  '+signed(-row.bands[1].center[2])+' mm / chin down  '+signed(pose.travel[1])+' mm, back  '+signed(-pose.travel[2])+' mm / if locked to teeth, down  '+signed(pose.rigidTravel[1])+' mm, back  '+signed(-pose.rigidTravel[2])+' mm';
const columns=row.columns||[];
let g='<svg viewBox="0 0 420 345">';
for(let t=0;t<12;t++){
const a=10+36*t;
g+='<path d="M '+a+' 0v345 M 0 '+a+'h420" stroke="#edf0f2"/>';
}
const X=z=>138-72*z,Y=y=>105+72*y;
for (const [points,c] of [[states.rest[0].outline,'#2365a3'],[row.outline,'#c14c29']]){
 g+='<polyline fill="none" stroke="'+c+'" stroke-width="2" points="'+points.map(a=>X(a[2])+','+Y(a[1])).join(' ')+'"/>';
}
for (const [y,z,t] of columns){
 g+='<path d="M '+X(z)+' '+Y(y)+'H'+X(z-t)+'" stroke="#dc8242" stroke-width="3.5" opacity=".75"/><circle cx="'+X(z-t)+'" cy="'+Y(y)+'" r="2.5" fill="#7f4b77"/>';
}
for(const [lines,color] of [[row.tongue,'#cc4662'],[row.lining,'#613686']]){
 const path=lines.map(line=>line.map(([y,z],i)=>(i?'L':'M')+X(z)+' '+Y(y)).join('')).join('');
 g+='<path stroke-linecap="round" fill="none" d="'+path+'" stroke="'+color+'" stroke-width="2.2"/>';
}
const seat=row.seat;
document.querySelector('#seatNote').textContent=seat.baseBurial===null||seat.exposed===null?'Cannot measure mouth floor at tooth position.':'Lower incisors, floor to tip  '+signed(seat.exposed)+' mm, root depth  '+signed(seat.baseBurial)+' mm, back from lower lip  '+signed(seat.lipSetback)+' mm. Negative values place the tip below the floor.';
for(const points of row.crowns){
 g+='<polyline fill="none" stroke="#007d77" stroke-width="3.5" points="'+points.map(([y,z])=>X(z)+','+Y(y)).join(' ')+'"/>';
}
document.querySelector('#teethPlot').innerHTML=g+'</svg>';
document.querySelector('#layerNote').textContent=columns.length?'Orange bars show computed thickness from central skin to the purple support layer.':'Thickness has not been solved for this pose. Bars are hidden.';
}
function graph(){
const t=Number(document.querySelector('#phase').value);
const target=t?states[select.value][t-1]:states.rest[0];
document.querySelector('#pct').textContent=(t*25)+'%';
transverse(target);
jawPlots(target);
let charts='';
for(const [title,i,j] of [['Front',0,1],['From above',0,2],['Profile',2,1]]){
let svg='<svg viewBox="0 0 400 300">';
const X=a=>200+(i===2?-80:80)*a[i]-(i===2?55:0),Y=a=>150+80*a[j]+(j===2?55:-28);
for(let t=-6;t<=6;t++){
const a=X([0,0,0])+40*t,b=Y([0,0,0])+40*t;
svg+='<path d="M '+a+' 0v300 M 0 '+b+'h400" stroke="'+(t?'#eceef0':'#bbb')+'"/>';
}
for(const [row,color] of [[states.rest[0],'#2365a3'],[target,'#b14622']]){
if(i===2){
svg+='<polyline points="'+row.outline.map(a=>X(a)+','+Y(a)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="3.4"/>';
}
svg+='<polygon points="'+row.edge.map(a=>X(a)+','+Y(a)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2"/>';
for(const a of row.arch)svg+='<circle cx="'+X(a)+'" cy="'+Y(a)+'" r="3.5" fill="'+color+'"/>';
}
if(i===2){
const [upper,lower,jaw]=target.marks;
const [a,b]=target.trail;
svg+='<path d="M '+X(a)+' '+Y(a)+' L '+X(b)+' '+Y(b)+'" stroke="#8136aa" stroke-width="2"/>';
for (const p of [a,b]) svg+='<rect x="'+(X(p)-2.4)+'" y="'+(Y(p)-2.4)+'" width="4.8" height="4.8" fill="#8136aa"/>';
for(const [a,b,c] of [[states.rest[0].marks[0],upper,'#b14622'],[states.rest[0].marks[1],lower,'#b14622'],[states.rest[0].marks[1],jaw,'#007d77']]){
svg+='<line x1="'+X(a)+'" y1="'+Y(a)+'" x2="'+X(b)+'" y2="'+Y(b)+'" stroke="'+c+'" stroke-dasharray="4 3" stroke-width="2"/>';
svg+='<circle cx="'+X(b)+'" cy="'+Y(b)+'" r="4" fill="white" stroke="'+c+'" stroke-width="2"/>';
}
}
charts+='<article>'+title+svg+'</svg></article>';
}
document.querySelector('#lipPlots').innerHTML=charts;
const dz=n=>(n>0?'+':'')+n.toFixed(2);
const [up,low]=target.bands;
document.querySelector('#values').textContent='Depth change (+ forward), upper lip center  '+dz(up.center[2])+' lower lip center  '+dz(low.center[2])+' lower lip relative to jaw  '+dz(target.slip[2])+' mouth corners  '+target.corners.map(a=>dz(a[2])).join('  /  ')+' / arc length relative to neutral, upper  '+up.lengthRatio.toFixed(2)+' × lower  '+low.lengthRatio.toFixed(2)+' × / maximum profile depth change at equal height  '+dz(target.sideAdvance)+' skin displacement there  '+dz(target.witness.travel[2])+' (down  '+dz(target.witness.travel[1])+')'+(target.tongueAdvance>0?' The tongue may project beyond the outline.':'');
}
slider.oninput=graph;select.onchange=graph;document.querySelector('#phase').oninput=graph;graph();
</script></html>"""
    (folder / "motion.html").write_text(
        html.replace("CUT_DATA", json.dumps(heights_xz.tolist()))
        .replace("MM_SCALE", str(profile["scale"] * 1000))
        .replace("FIGURES", figures)
        .replace("PAYLOAD", json.dumps(data, allow_nan=False).replace("<", "\\u003c")),
        encoding="utf8",
    )


def overview(folder):
    """One simultaneous read of the jaw, mouth and cheek at peak load."""
    import html

    from tools.foundation.motion_review import profile_change

    pair = json.loads((folder / "comparison.json").read_bytes())
    notes = []
    for key, label in (("laugh", "Laugh"), ("happy", "Smile")):
        levels = profile_change(
            pair["before"][key]["tissueTurns"], pair["after"][key]["tissueTurns"]
        )
        items = []
        for row in levels:
            attr = ' class="check"' if row["sharper"] else ""
            a, b = row["before"], row["after"]
            tag = " Check" if row["sharper"] else ""
            items.append(
                f"<span{attr}>{row['spanOverRadius']:.2f} r {abs(a['degrees']):.1f}° → {abs(b['degrees']):.1f}°{tag}</span>"
            )
        notes.append(f"<div><b>{label}</b>{''.join(items)}</div>")
    cards = []
    for label, title in (("before", "Before"), ("after", "After")):
        figures = []
        for key, caption in (
            ("jawFront", "Front"),
            ("laughCheek", "45° normals"),
            ("jawSide", "Profile"),
            ("laughCheekColor", "Hair and mouth interior"),
        ):
            name = f"{label}-{key}.png"
            if not (folder / name).is_file():
                raise ValueError(f"Missing comparison image {name}")
            figures.append(
                f'<a href="{name}"><img alt="{title} {caption}" src="{name}"></a>'
            )
        cards.append(
            f"<article><strong>{html.escape(title)}</strong>{''.join(figures)}</article>"
        )
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Laugh contour and mouth</title>
<style>
body{max-width:1490px;margin:auto;padding:20px 24px;background:#f9f8f5;color:#202f3b;font:15px/1.6 system-ui,sans-serif}
header,nav{display:flex;align-items:center;gap:18px;flex-wrap:wrap}header{justify-content:space-between;border-bottom:1px solid #d7d9d9;padding-bottom:12px}
h1{font-weight:650;letter-spacing:.04em;font-size:22px;margin:0}a{color:#116577}
article,aside{display:grid;grid-template-columns:60px repeat(4,minmax(152px,1fr));gap:9px;align-items:center;margin-top:9px}
section{overflow-x:auto}strong{font-size:15px}aside{color:#546575;font-size:14px;text-align:center}img{display:block;width:100%;border-radius:5px}
p{font-size:14px;margin:12px 0 0}
footer{margin-top:16px;border-top:1px solid #d7d9d9;font-size:14px}footer div{display:flex;gap:12px;flex-wrap:wrap;margin:8px 0;align-items:center}
footer span{padding:3px 10px;background:#eef1f1;border-radius:4px}footer b{min-width:55px}.check{background:#fbe7d9;color:#873716}
</style>
<header><h1>Laugh contour and mouth</h1><nav><a href="acting.html">Lower lip and teeth</a><a href="comparison.html">Other angles and intermediate expressions</a><a href="motion.html#selection">Jaw and teeth overlay</a><a href="model.html#laugh-normal">Rotate normals</a></nav></header>
<section><aside><span></span><span>Front, both sides of chin</span><span>45° cheek and mouth normals</span><span>Profile, upper lip to under chin</span><span>45° hair and mouth interior</span></aside>
CARDS</section>
<p>Compare opening from the same neutral face. Each column uses a fixed view and scale. Click an image for full size.</p>
<footer><p><b>Skin sections that avoid the lip groove</b> Let r be half the neutral mouth width. Compare different sampling intervals outward from each lip and from each corner to the cheek. Peak locations may change between versions.</p>
NOTES<p>Review intervals where the angle increased.<a href="comparison.json">Sample positions and views</a> <a href="motion.html#selection">Track corresponding skin</a></p></footer></html>"""
    (folder / "overview.html").write_text(
        page.replace("CARDS", "".join(cards)).replace("NOTES", "".join(notes)),
        encoding="utf8",
    )


def acting_overview(folder, data, mm):
    """Same framing for all openings, with a separate view of the mouth floor."""
    blocks = []
    for heading, views in (
        (
            "Lower lip and chin",
            (
                ("lowerRest", "Neutral"),
                ("lowerHappy", "Smile"),
                ("lowerLaugh", "Laugh"),
                ("lowerAa", "Speech, Ah"),
            ),
        ),
        (
            "Lower tooth visibility and lip depth",
            (
                ("biteLaugh", "Laugh, front"),
                ("biteSlope", "From above at an angle"),
                ("biteBelow", "From below at an angle"),
                ("lowerSide", "Laugh · profile"),
            ),
        ),
    ):
        labels = "".join(f"<span>{title}</span>" for _, title in views)
        rows = []
        for version, title in (("before", "Before"), ("after", "After")):
            images = "".join(
                f'<a href="{version}-{key}.png"><img alt="{title} {caption}" src="{version}-{key}.png"></a>'
                for key, caption in views
            )
            rows.append(f"<article><b>{title}</b>{images}</article>")
        blocks.append(
            f"<h2>{heading}</h2><section><aside><span></span>{labels}</aside>{''.join(rows)}</section>"
        )
    figures = []
    for key, label in (("happy", "Smile"), ("laugh", "Laugh")):
        a, b = [data[tag][key] for tag in ("before", "after")]

        def positions(row):
            lip = row["lowerTravel"]
            chin = row["mandible"]["travel"]
            return (lip[1], -lip[2], chin[1], -chin[2])

        values = "".join(
            f"<td>{v * mm:.2f} → {w * mm:.2f}</td>"
            for v, w in zip(positions(a), positions(b), strict=True)
        )
        figures.append(f"<tr><th>{label}</th>{values}</tr>")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lower lip and chin during opening</title>
<style>
body{max-width:1240px;margin:auto;padding:16px 24px;background:#fbfaf8;color:#253344;font:15px/1.6 system-ui,sans-serif}
header,nav{display:flex;align-items:center;gap:18px;flex-wrap:wrap}header{justify-content:space-between;border-bottom:1px solid #d7d9d9;padding-bottom:10px}
h1,h2{font-weight:650;letter-spacing:.04em;font-size:22px;margin:0}h2{font-size:18px;margin:15px 0 0}a{color:#116577}
article,aside{display:grid;grid-template-columns:60px repeat(4,minmax(152px,1fr));gap:8px;align-items:center;margin-top:6px}
aside{color:#546575;font-size:14px;text-align:center}img{display:block;width:100%;border-radius:4px}
p{font-size:14px;margin:8px 0}section{overflow-x:auto}
table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;white-space:nowrap;text-align:center}th,td{padding:6px 10px;border-bottom:1px solid #d8dfe2}thead{background:#edf2f2}
</style><header><h1>Lower lip and chin during opening</h1><nav><a href="model.html#laugh">Rotate the laugh pose</a><a href="motion.html#selection">Intermediate sections and paths</a><a href="overview.html">Contours and normals</a></nav></header>
<p>Displacement of corresponding skin points from neutral (mm), before → after. Click an image for full size.</p>
<section><table><thead><tr><th>Expression</th><th>Lower lip drop</th><th>Lower lip retreat</th><th>Chin drop</th><th>Chin retreat</th></tr></thead><tbody>VALUES</tbody></table></section>
BLOCKS</html>"""
    (folder / "acting.html").write_text(
        page.replace("VALUES", "".join(figures)).replace("BLOCKS", "".join(blocks)),
        encoding="utf8",
    )


def compare(previous, folder):
    """Optional same-person regression viewer. Both runs use today's renderer."""
    import hashlib
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from tools.foundation.motion_review import facial_sections

    current = folder / "model.glb"
    parts, g = decode(current)
    old, prior = decode(previous)
    skin = parts["Skin"]
    if not np.array_equal(old["Skin"].p, skin.p) or not np.array_equal(
        old["Skin"].f, skin.f
    ):
        raise ValueError("Expected two motions on the same neutral skin and topology")
    if not np.allclose(g["marks"]["mouth"], prior["marks"]["mouth"]):
        raise ValueError("The mouth frames differ")
    loop = lip_loop(skin)
    radius = np.ptp(skin.p[loop, 0]) / 2
    names = {
        "laughCheek": "Laugh, normals",
        "laughCheekColor": "Laugh, color",
        "laughHalfCheek": "Laugh 50%",
        "laughCheekSpeech": "Laugh + Aa 50%",
        "laughCheekReverse": "Laugh, opposite side",
        "laughCheekFront": "Laugh, front",
        "laughCheekGrazing": "Laugh, near profile",
        "sideLaugh": "Laugh, profile",
        "smileCheek": "Smile, normals",
        "smileCheekColor": "Smile, color",
        "sideSmile": "Smile, profile",
        "neutralCheek": "Neutral · normals",
        "jawFront": "Laugh, front jaw and neck",
        "jawOblique": "Laugh, oblique lower face",
        "jawSide": "Laugh, profile jaw and neck",
        "jawSmile": "Smile, front jaw and neck",
        "lowerRest": "Neutral · lower face",
        "lowerHappy": "Smile · lower face",
        "lowerLaugh": "Laugh · lower face",
        "lowerAa": "Aa · lower face",
        "lowerSide": "Laugh · profile",
        "biteLaugh": "Laugh, teeth and tongue",
        "biteSlope": "Laugh from above",
        "biteBelow": "Laugh from below",
    }
    root = Path(__file__).resolve().parents[1]
    cameras = json.loads((folder / "views.json").read_bytes())
    cameras.update(jaw_cameras(g["marks"]))
    views = {k: cameras[k] for k in names}
    data = {"views": views}
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "views.json").write_text(json.dumps(views), encoding="utf8")
        for label, model, mesh, rig in [
            ("before", previous, old["Skin"], prior),
            ("after", current, skin, g),
        ]:
            filename = work / (label + ".glb")
            shutil.copyfile(model, filename)
            env = dict(os.environ, OUTPUT_DIR=temp, CHARACTER_ROOT=str(root))
            for args in (["pack", label], ["render", label, str(work / "views.json")]):
                module, *params = args
                subprocess.run(
                    ["node", f"tools/view/{module}.js", *params],
                    check=True,
                    cwd=root,
                    env=env,
                )
            for k in names:
                name = f"{label}-{k}.png"
                shutil.copyfile(work / name, folder / name)
            report = data[label] = dict(
                sha256=hashlib.sha256(filename.read_bytes()).hexdigest()
            )
            for key in ("rest", "happy", "laugh"):
                w = mix(rig, {key: 1}, {}, [0, 0], 0)
                p = displaced(mesh, w)[0]
                report[key] = facial_sections(mesh, p, loop, rig, radius)
                teeth = (parts if label == "after" else old)["Teeth"]
                half = len(teeth.p) // 2
                report[key]["mandible"] = jaw_border(
                    mesh,
                    p,
                    np.array(rig["marks"]["mouth"]),
                    radius,
                    teeth.p[half:],
                    displaced(teeth, w)[0][half:],
                )
                report[key]["profileTurns"] = profile_turns(
                    replace(mesh, p=p), np.array(rig["marks"]["mouth"]), radius
                )
                if key != "rest":
                    report[key]["tissueTurns"] = tissue_turns(
                        replace(mesh, p=p), lip_arcs(mesh, loop), radius
                    )
                lower = lip_arcs(mesh, loop)[1]
                report[key]["lowerTravel"] = band_motion(
                    mesh.p, p, lower, rig["marks"]["mouth"][0]
                )["center"]
                report[key]["frontCut"] = p[loop, :2].tolist()
    (folder / "comparison.json").write_text(
        json.dumps(data, indent=1, allow_nan=False), encoding="utf8"
    )
    overview(folder)
    acting_overview(folder, data, g["scale"] * 1000)
    write_comparison_page(folder, names)


def write_comparison_page(folder, names):
    options = "".join(
        f'<option value="{key}">{name}</option>' for key, name in names.items()
    )
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Compare motion on the same face</title><style>
body{margin:auto;max-width:1130px;background:#faf9f6;color:#223549;font:16px/1.6 system-ui;padding:18px}
header,main,nav{display:flex;gap:16px;align-items:center}header{justify-content:space-between;flex-wrap:wrap}
h1{font-size:22px;margin:0}nav{flex-wrap:wrap}a{color:#135c76}select{font:inherit;padding:5px;border-radius:4px}
main{margin:14px auto}figure{margin:0;flex:1;min-width:0}figcaption{padding-bottom:5px;font-weight:600}
img{display:block;width:100%;border-radius:4px}p{margin:10px 0;font-size:14px}
</style><header><h1>Compare motion on the same face</h1><select aria-label="Display">OPTIONS</select></header>
<main><figure><figcaption>Before</figcaption><a><img alt="Before"></a></figure>
<figure><figcaption>After</figcaption><a><img alt="After"></a></figure></main>
<nav><a href="acting.html">Lower lip and teeth</a><a href="overview.html">Full laugh comparison</a><a href="motion.html#selection">Jaw and tooth motion</a><a href="model.html#laugh-normal">Rotate normals</a><a href="model.html#laugh">Rotate in color</a>
<a href="motion.html#cutPanel">Cross sections against neutral</a><a href="comparison.json">Measurements and cameras</a></nav>
<p>Neutral skin and face connectivity match. Camera and render settings are fixed. Click an image for full size.</p>
<script>const view=document.querySelector('select');
function draw(){document.querySelectorAll('img').forEach((node,i)=>{
 const file=(i?'after-':'before-')+view.value+'.png';
 node.src=file;node.parentElement.href=file
})}
view.onchange=draw;draw()</script></html>"""
    (folder / "comparison.html").write_text(
        html.replace("OPTIONS", options), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Inspect the exported actor in head coordinates"
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--previous",
        type=Path,
        help="Optional previous GLB on this actor's neutral skin",
    )
    args = parser.parse_args()
    page(args.folder)
    if args.previous:
        compare(args.previous, args.folder)
