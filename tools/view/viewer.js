import { mobilePigment } from '../../studio/ink.js';
import { stage, features, loadRig, setCamera } from '@stage';
import { examiner } from '../../web/lib/portrait-examiner.js';
import { hairMode, hairLegend } from '../../web/lib/hair-ids.js';
import '../../web/lib/hair-key.css';
import { Float32BufferAttribute, WebGLRenderer } from 'three';
const $ = (s) => document.getElementById(s);
const canvas = document.querySelector('canvas');
const renderer = new WebGLRenderer({
  canvas,
  antialias: true,
  alpha: true,
  preserveDrawingBuffer: true,
});
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const defaults = {
  yaw: 0,
  pitch: 0,
  zoom: 1,
  framing: 'head',
  mode: 'cel',
  layer: 'all',
  blink: 0,
  gaze: 0,
  rise: 0,
  turn: 0,
  mood: '',
  expressionLevel: 1,
  speechLevel: 1,
  speech: '',
};
const state = { ...defaults };
const poses = new Map([
  ['#happy', { mood: 'happy', yaw: 38, zoom: 1.25 }],
  ['#laugh', { mood: 'laugh', yaw: 45, pitch: 4, zoom: 1.45 }],
  ['#laugh-normal', { mood: 'laugh', yaw: 45, pitch: 4, zoom: 1.45, mode: 'recompute', layer: 'face' }],
]);
// Keep ordinary pose bookmarks. A percent suffix opens a front review
// at exactly the same strength as the manual slider (e.g. #laugh@33).
function poseFromHash(hash) {
  const match = /^(#(?:happy|laugh|laugh-normal))@(100|[0-9]{1,2})$/.exec(hash);
  if (!match) return poses.get(hash);
  return { ...poses.get(match[1]), yaw: 0, pitch: 0, expressionLevel: Number(match[2]) / 100 };
}
Object.assign(state, poseFromHash(location.hash));
async function main() {
  const url = URL.createObjectURL(
    new Blob([Uint8Array.from(atob($('asset').textContent), (c) => c.charCodeAt(0))]),
  );
  const asset = await loadRig(url);
  const rig = stage(renderer, asset);
  const pressure = await mobilePigment(asset, rig);
  const check = examiner();
  const preview = rig.profile.fringeIds;
  const groom = rig.profile.groom;
  const actor = { id: preview ? 'fringePreview' : (groom || rig.profile.id), model: rig.root };
  const hasHair = rig.parts.some((p) => p.material.defines?.HAIR);
  if (preview || groom || !hasHair) {
    const name = rig.profile.id;
    document.title = name + '  / Head modeling';
    document.querySelector('h1').textContent = name;
    document.querySelector('aside small').textContent = preview ? 'Partial fringe prototype' : groom ? 'Head and hair' : 'Head and expressions from drawings';
  }
  if (rig.profile.body) {
    document.title = rig.profile.id + '  / Character';
    document.querySelector('aside small').textContent = 'Face, hair, expressions and full body';
    $('framing').hidden = false;
    defaults.framing = 'bust';
    if (!poseFromHash(location.hash)) state.framing = 'bust';
  }
  if (!hasHair) {
    for (const b of document.querySelectorAll('button[value^="hair"], #layer button[value="face"]')) b.hidden = true;
  }
  const legend = hairLegend(canvas, document.querySelector('.hair-key'));
  // Neighbouring parts of one curl can straddle the cel-light threshold.
  // Keep the reflection, soften only the diffuse transition between banks.
  const hairShaders = new Set(rig.parts.filter((p) => p.material.defines?.HAIR).map((p) => p.material));
  for (const layer of hairShaders) {
    const bands = asset.userData.portrait.fibreBands;
    if (bands && !('CAP' in layer.defines)) {
      layer.uniforms.fibreBands = { value: bands };
      layer.fragmentShader = 'uniform float fibreBands;\n' + layer.fragmentShader.replace(
        'float a=flow.x;', 'float a=flow.x*fibreBands;',
      );
    }
    layer.fragmentShader = layer.fragmentShader.replace(
      'float high=stepAA(.17,key);', 'float high=smoothstep(-.06,.40,key);',
    );
  }
  URL.revokeObjectURL(url);
  // The silhouette pass expands back faces. A constant expansion past a
  // narrowing lock draws a round bead even when the GLB ends at a point.
  for (const part of rig.parts) {
    if (part.material.name !== 'Locks') continue;
    // A wisp emerges from a wider surface. Its ink starts fine and
    // gains weight gradually instead of drawing a pair of blunt bars.
    const uv = part.geometry.getAttribute('uv');
    const weight = new Float32Array(uv.count);
    for (let i = 0; i < weight.length; ++i) {
      const v = uv.getY(i);
      const k = clamp((v - 0.18) / 0.48, 0, 1);
      const release = k * k * (3 - 2 * k);
      weight[i] = part.name === 'Wisp' ? 0.08 + 0.42 * release : 0.54 + 0.43 * release;
    }
    if (asset.userData.portrait.comb) {
      const gain = part.name === 'Nape' ? 0.19 : part.name === 'Temple' ? 0.48 : 0.68;
      for (let i = 0; i < weight.length; ++i) weight[i] *= gain;
    }
    part.geometry.setAttribute('inkWeight', new Float32BufferAttribute(weight, 1));
    const original = part.onBeforeRender;
    part.onBeforeRender = function (...args) {
      original.apply(this, args);
      const mat = args[4];
      if (!mat.uniforms?.breadth || mat.userData.taper) return;
      mat.userData.taper = true;
      mat.onBeforeCompile = (shader) => {
        const rule = 'float amount=breadth;';
        if (!shader.vertexShader.includes(rule)) throw Error('Unexpected outline shader');
        shader.vertexShader = 'attribute float inkWeight;\n' + shader.vertexShader.replace(
          rule, 'float amount=breadth*inkWeight*(1.-smoothstep(.74,1.,uv.y));',
        );
      };
    };
  }
  const layers = {
    face: rig.profile.body ? [...features, 'Torso', 'Straps', 'Sleeves'] : features,
    skin: rig.profile.body ? ['Skin', 'Ears', 'Torso'] : ['Skin', 'Ears'],
    hair: rig.parts.filter((p) => p.material.defines?.HAIR).map((p) => p.name),
  };
  function draw({
    yaw,
    pitch,
    zoom,
    framing,
    mode,
    layer,
    blink,
    gaze,
    rise,
    turn,
    mood,
    expressionLevel,
    speechLevel,
    speech,
    view,
    background,
    light,
    lines,
    omit = [],
  }) {
    const weights = rig.manual({
      face: mood ? { [mood]: expressionLevel } : {},
      mouth: speech ? { [speech]: speechLevel } : {},
      blink: [blink, blink],
      gaze: [gaze, rise],
      turn: [turn, 0, 0],
    });
    pressure(weights);
    const aspect = canvas.width / canvas.height;
    const width = 604 + 50 * Math.abs(Math.sin((pitch * Math.PI) / 180));
    const frame =
      Math.max(558 + 90 * Math.abs(Math.sin((pitch * Math.PI) / 180)), width / aspect) / zoom;
    const framingView = framing === 'body' && rig.profile.body
      ? { frame: Math.max(rig.profile.body.floor + 210, 1170 / aspect)/zoom, at: [0, rig.profile.body.floor*.49, 0] }
      : framing === 'bust'
      ? { frame: Math.max(914, 815 / aspect)/zoom, at: [0, 388, 0] }
      : { frame, at: [0, 242 + 50 * (1 - 1 / zoom), 0] };
    const cameraView = view || { yaw, pitch, ...framingView };
    const parts = omit.length
      ? (layers[layer] || rig.parts.map((p) => p.name)).filter((name) => !omit.includes(name))
      : layers[layer];
    if (hairMode(mode) || mode === 'recompute') {
      setCamera(rig.camera, aspect, rig.profile, cameraView);
      const visible = parts ? new Set(parts) : 'all';
      const prior = rig.root.visible;
      try {
        const mesh = check.draw(renderer, rig.root.parent, rig.camera, actor, mode, visible);
        legend(hairMode(mode) ? [{ x: 0, w: canvas.width, mesh }] : []);
      } finally {
        rig.root.visible = prior;
      }
      return;
    }
    legend([]);
    rig.render({
      mode, parts, view: cameraView,
      background,
      light,
      lines,
    });
  }
  let pending = false;
  window.addEventListener('hashchange', () => {
    const pose = poseFromHash(location.hash);
    if (!pose && location.hash) return;
    Object.assign(state, defaults, pose && { framing: 'head', ...pose });
    refresh();
  });
  function refresh() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      for (const [id, key] of [
        ['angle', 'yaw'], ['framing', 'framing'],
        ['material', 'mode'],
        ['layer', 'layer'],
      ])
        for (const b of $(id).children)
          b.classList.toggle('active', b.value === String(state[key]));
      for (const field of document.querySelectorAll('input,select')) field.value = state[field.id];
      draw(state);
    });
  }
  for (const [id, key] of [
    ['angle', 'yaw'], ['framing', 'framing'],
    ['material', 'mode'],
    ['layer', 'layer'],
  ])
    for (const b of $(id).children)
      b.onclick = () => {
        if (key === 'yaw') state.pitch = 0;
        if (key === 'framing') state.zoom = 1;
        if (key === 'mode' && hairMode(b.value)) state.layer = 'all';
        if (key === 'layer' && ['skin', 'face'].includes(b.value) && hairMode(state.mode)) state.mode = 'cel';
        state[key] = key === 'yaw' ? +b.value : b.value;
        refresh();
      };
  for (const f of document.querySelectorAll('input,select'))
    f.oninput = () => {
      state[f.id] = f.tagName === 'INPUT' ? +f.value : f.value;
      refresh();
    };
  let previous = 'hair';
  document.addEventListener('keydown', (e) => {
    if (!hasHair || e.isComposing || e.repeat || e.ctrlKey || e.metaKey || e.altKey ||
        e.target.matches('input,select,textarea') || e.key.toLowerCase() !== 'h') return;
    if (hairMode(state.mode)) previous = state.mode;
    state.mode = hairMode(state.mode) ? 'cel' : previous;
    state.layer = 'all';
    refresh();
  });
  $('reset').onclick = () => {
    Object.assign(state, defaults);
    refresh();
  };
  let drag;
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY, state.yaw, state.pitch];
  };
  canvas.onlostpointercapture = () => {
    drag = null;
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    state.yaw = (drag[2] - (e.clientX - drag[0]) * 0.45 + 360) % 360;
    state.pitch = clamp(drag[3] - (e.clientY - drag[1]) * 0.4, -87, 87);
    refresh();
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    state.zoom = clamp(state.zoom * Math.exp(-e.deltaY * 0.001), 0.75, 3);
    refresh();
  };
  canvas.ondblclick = () => {
    state.zoom = 1;
    refresh();
  };
  new ResizeObserver(() => {
    const factor = Math.min(2, devicePixelRatio || 1);
    renderer.setSize(
      Math.max(1, Math.round(canvas.clientWidth * factor)),
      Math.max(1, Math.round(canvas.clientHeight * factor)),
      false,
    );
    refresh();
  }).observe(canvas);
  window.capture = ({ size = 640, ...opts }) => {
    renderer.setSize(size, size, false);
    draw({ ...defaults, ...opts });
    return canvas.toDataURL('image/png').split(',')[1];
  };
}
main().catch((err) => {
  document.querySelector('footer').textContent = String(err);
  console.error(err);
});
