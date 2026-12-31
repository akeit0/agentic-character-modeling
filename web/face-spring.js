import { WebGLRenderer } from 'three';
import { stage, loadRig } from '../studio/stage.js';
import { mobilePigment } from '../studio/ink.js';
import { FaceSpring, PoseTransition, defaults, clamp } from './lib/face-spring.js';
import { springMaterials, cheekPicker } from './lib/spring-materials.js';
import { dressBob } from './lib/bob.js';

const $ = (id) => document.getElementById(id);
const canvas = document.querySelector('canvas');
const setup = JSON.parse($('setup').textContent);
const { displayName, reading, romanized } = setup.character;
const fullName = `${displayName}（${reading}）`;
document.title = `Face Spring ・ ${fullName} · Agentic Character Modeling`;
$('characterName').textContent = displayName;
$('characterReading').textContent = `　${reading}`;
canvas.setAttribute('aria-label', `${fullName}のプレビュー`);
$('sheet').alt = `${fullName}の正面原画`;
const presets = [
  // label, face, left eye, right eye, preset closure, mouth, iris scale
  ['通常', '', 0, 0, 0, 'surprised', 1],
  ['にっこり', 'laugh', 1, 1, 0, '', 1],
  ['きらきら', 'happy', 0, 0, 0, '', 1.07],
  ['うっとり', 'relaxed', 2, 2, 0.48, '', 1.04],
  ['びっくり', 'surprised', 3, 3, 0, '', 0.88],
  ['てへ', 'happy', 0, 1, 0, '', 1],
  ['すやすや', 'relaxed', 4, 4, 1, '', 1],
  ['うるうる', 'sad', 3, 3, 0.04, '', 1.06],
  ['むー', 'pout', 2, 2, 0.12, '', 0.97],
];
function icon([name, mood, a, b]) {
  const eye = [
    'M0 8v4',
    'M-4 12q4-7 8 0',
    'M-4 10h8',
    'M-2 10a2 3 0 1 0 4 0a2 3 0 1 0 -4 0',
    'M-4 10q4 4 8 0',
  ];
  const lip = ['laugh', 'happy'].includes(mood)
    ? 'M19 16q5 8 10 0'
    : ['sad', 'pout'].includes(mood)
      ? 'M20 20q4-5 8 0'
      : 'M22 18a2 2 0 1 0 4 0a2 2 0 1 0 -4 0';
  return (
    '<svg viewBox="0 0 48 26" aria-hidden="true"><path transform="translate(11)" d="' +
    eye[a] +
    '"/><path transform="translate(37)" d="' +
    eye[b] +
    '"/><path d="' +
    lip +
    '"/></svg>' +
    name
  );
}
const initial = {
  ...defaults,
  hairSwing: 1,
  yaw: 0,
  pitch: 0,
  roll: 0,
  lookX: 0,
  lookY: 0,
  left: 0,
  right: 0,
};
const state = { ...initial },
  sliders = new Map();
function slider(container, key, label, min = 0, max = 2, step = 0.01) {
  const path = document.createElement('label');
  path.className = 'row';
  path.innerHTML =
    '<span>' +
    label +
    '</span><input id="' +
    key +
    '" type="range" min="' +
    min +
    '" max="' +
    max +
    '" step="' +
    step +
    '"><output></output>';
  $(container).append(path);
  const range = $(key);
  sliders.set(key, (v) => {
    range.value = v;
    state[key] = Number(range.value);
    path.lastChild.textContent =
      state[key].toFixed(step === 1 ? 0 : 2) + (key === 'transition' ? '×' : '');
  });
  range.oninput = () => sliders.get(key)(range.value);
  sliders.get(key)(state[key]);
}
slider('level', 'expression', '表情の強さ', 0, 1);
slider('level', 'transition', '遷移速度', 0.25, 2.5, 0.05);
slider('cheekControls', 'air', '空気の量', 0, 1);
slider('cheekControls', 'cheeks', '頬の揺れ');
for (const args of [
  ['bounce', '揺れの量'],
  ['speed', '揺れの速さ', 0.4, 1.8],
  ['damping', '減衰', 0.18, 1],
  ['hairSwing', '髪の揺れ'],
  ['lids', 'まぶたの揺れ'],
  ['lashes', 'まつ毛'],
])
  slider('sliders', ...args);
for (const args of [
  ['size', '虹彩サイズ', 0.82, 1.08],
  ['iris', '虹彩の揺れ'],
  ['pupil', '瞳孔の伸縮'],
  ['shine', '反射光'],
])
  slider('layers', ...args);
for (const args of [
  ['yaw', '左右', -60, 60, 1],
  ['pitch', '上下', -30, 30, 1],
  ['roll', '傾き', -25, 25, 1],
  ['lookX', '視線 横', -1, 1],
  ['lookY', '視線 縦', -1, 1],
  ['left', '左目を閉じる', 0, 1],
  ['right', '右目を閉じる', 0, 1],
])
  slider('manual', ...args);
let selected = 0,
  mode = 'turn',
  running = true,
  enabled = true,
  zoom = 1,
  clock = 0,
  autoAt = 3.4;
let blinkPhase = 1,
  breath = 1,
  shakeAt = -10,
  drag = null,
  poke = [null, null],
  pickCheek,
  spin = 0,
  tilt = 0;
const sim = new FaceSpring();
let hairMotion;
const transition = new PoseTransition();
const goalFor = (i) => (i === selected ? state.expression : i === 0 ? 1 - state.expression : 0);
function choose(i) {
  selected = i;
  [...$('presets').children].forEach((b, j) => {
    b.classList.toggle('active', i === j);
    b.setAttribute('aria-pressed', i === j);
  });
}
function resetMix() {
  transition.step(
    presets.map((_, i) => goalFor(i)),
    0,
    0,
  );
}
resetMix();
presets.forEach((row, i) => {
  const b = document.createElement('button');
  b.innerHTML = icon(row);
  b.onclick = () => {
    choose(i);
    resume();
  };
  $('presets').append(b);
});
choose(0);
function resume() {
  running = true;
  $('pause').textContent = '一時停止';
}
$('pause').onclick = () => {
  if (!running) return resume();
  running = false;
  $('pause').textContent = '再生';
};
$('spring').onclick = () => {
  enabled = !enabled;
  $('spring').textContent = '揺れ ' + (enabled ? 'ON' : 'OFF');
  $('spring').classList.toggle('active', enabled);
  sim.reset();
  hairMotion?.reset();
};
$('blink').onclick = () => {
  if (blinkPhase >= 0.255) blinkPhase = 0;
  autoAt = clock + 4;
  resume();
};
$('shake').onclick = () => {
  shakeAt = clock;
  resume();
};
$('inflate').onclick = () => {
  if (breath >= 1) breath = 0;
  resume();
};
$('ref').onclick = () => {
  $('reference').style.display = $('ref').classList.toggle('active') ? 'block' : 'none';
};
let lockColours;
function showHair(visible) {
  if ($('hair').hidden) return;
  hairMotion.reset();
  lockColours.value = false;
  $('hair').setAttribute('aria-pressed', String(visible));
  $('hair').classList.toggle('active', visible);
}
$('hair').onclick = () => showHair(!$('hair').classList.contains('active'));
$('front').onclick = () => {
  spin = tilt = 0;
  for (const key of ['yaw', 'pitch', 'roll', 'lookX', 'lookY']) sliders.get(key)(0);
  shakeAt = -10;
  $('idle').checked = false;
  resume();
};
$('close').onclick = () => {
  zoom = zoom > 1.4 ? 1 : 1.78;
  $('close').classList.toggle('active', zoom > 1.4);
};
$('modes').onclick = (e) => {
  if (!e.target.dataset.mode) return;
  mode = e.target.dataset.mode;
  $('cheekTools').hidden = mode !== 'poke';
  for (const b of $('modes').children) b.classList.toggle('active', b === e.target);
};
for (const button of [$('pull'), $('depth')]) {
  button.onclick = () => {
    for (const other of [$('pull'), $('depth')]) {
      other.classList.toggle('active', button === other);
      other.setAttribute('aria-pressed', String(button === other));
    }
    $('gesture').textContent = button === $('depth') ? '↑ ふくらます　↓ 押す' : '頬をつまんで離す';
  };
}
window.onkeydown = (e) => {
  if (
    e.code === 'KeyH' &&
    lockColours &&
    $('hair').classList.contains('active') &&
    !e.repeat &&
    !e.ctrlKey &&
    !e.metaKey &&
    !e.altKey
  ) {
    lockColours.value = !lockColours.value;
  }
  if (e.code === 'Space' && e.target === document.body) {
    e.preventDefault();
    $('pause').click();
  }
};
canvas.oncontextmenu = (e) => e.preventDefault();
canvas.onpointerdown = (e) => {
  if (drag || !pickCheek) return;
  canvas.setPointerCapture(e.pointerId);
  resume();
  const orbit = e.button === 2 || e.shiftKey;
  const grip =
    mode === 'poke' && !orbit
      ? pickCheek(e, canvas, $('depth').classList.contains('active'))
      : null;
  if (grip) poke[grip.side] = [0, 0, 0];
  drag = {
    x: e.clientX,
    y: e.clientY,
    id: e.pointerId,
    grip,
    from: { ...state },
    spin,
    tilt,
    orbit,
  };
};
canvas.onpointermove = (e) => {
  if (!drag || drag.id !== e.pointerId) return;
  const dx = (e.clientX - drag.x) / canvas.clientWidth,
    dy = (e.clientY - drag.y) / canvas.clientHeight;
  if (drag.orbit) {
    spin = drag.spin - dx * 240;
    tilt = clamp(drag.tilt + dy * 150, -70, 70);
  } else if (drag.grip) {
    poke[drag.grip.side] = drag.grip.pull(e.clientX - drag.x, e.clientY - drag.y);
  } else if (mode === 'turn') {
    sliders.get('yaw')(drag.from.yaw + dx * 145);
    sliders.get('pitch')(drag.from.pitch - dy * 100);
  } else if (mode === 'look') {
    sliders.get('lookX')(drag.from.lookX + dx * 4);
    sliders.get('lookY')(drag.from.lookY - dy * 4);
  }
};
canvas.onlostpointercapture =
  canvas.onpointerup =
  canvas.onpointercancel =
    (e) => {
      if (!drag || drag.id !== e.pointerId) return;
      drag = null;
      poke.fill(null);
    };
canvas.onwheel = (e) => {
  e.preventDefault();
  zoom = clamp(zoom * Math.exp(-e.deltaY * 0.001), 0.7, 3);
  $('close').classList.toggle('active', zoom > 1.4);
};
$('reset').onclick = () => {
  for (const k in initial) sliders.get(k)(initial[k]);
  if (!enabled) $('spring').click();
  $('auto').checked = true;
  $('stickers').checked = true;
  showHair(true);
  breath = 1;
  $('front').click();
  $('speech').value = '';
  zoom = 1;
  $('close').classList.remove('active');
  choose(0);
  resetMix();
  document.querySelector('[data-mode="turn"]').click();
  $('pull').click();
  if ($('ref').classList.contains('active')) $('ref').click();
  blinkPhase = 1;
  autoAt = clock + 3;
  sim.reset();
};
$('save').onclick = () => {
  const a = document.createElement('a');
  const record = {
    version: 1,
    state,
    selected,
    enabled,
    auto: $('auto').checked,
    stickers: $('stickers').checked,
    hair: $('hair').classList.contains('active'),
    idle: $('idle').checked,
    speech: $('speech').value,
  };
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(record, null, 2)], { type: 'application/json' }),
  );
  a.download = `${romanized.toLowerCase()}-spring.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};
$('load').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    // The first settings files predate independent transition and lid controls.
    data.state = {
      transition: defaults.transition,
      lids: defaults.lids,
      air: 0,
      hairSwing: initial.hairSwing,
      ...data.state,
    };
    if (data.stickers === undefined) data.stickers = false;
    if (
      data.version !== 1 ||
      !Number.isInteger(data.selected) ||
      !presets[data.selected] ||
      !Object.keys(initial).every((k) => Number.isFinite(data.state[k])) ||
      ![data.enabled, data.auto, data.idle, data.stickers].every((v) => typeof v === 'boolean') ||
      ![...$('speech').options].some((o) => o.value === data.speech)
    )
      throw Error('invalid');
    for (const k in initial) sliders.get(k)(data.state[k]);
    if (enabled !== data.enabled) $('spring').click();
    $('auto').checked = data.auto;
    $('stickers').checked = data.stickers;
    showHair(data.hair !== false);
    breath = 1;
    $('idle').checked = data.idle;
    $('speech').value = data.speech;
    choose(data.selected);
    resetMix();
    blinkPhase = 1;
    shakeAt = -10;
    autoAt = clock + 3;
    resume();
    sim.reset();
  } catch {
    $('status').textContent = '設定ファイルを確認してください';
    setTimeout(() => ($('status').textContent = ''), 2800);
  } finally {
    e.target.value = '';
  }
};

function pose(dt, profile) {
  if ($('auto').checked && clock > autoAt) {
    blinkPhase = 0;
    autoAt = clock + 3.6 + 0.7 * Math.sin(clock * 1.7);
  }
  const b = blinkPhase;
  blinkPhase += dt * state.transition;
  const blink =
    b < 0 || b > 0.255
      ? 0
      : b < 0.082
        ? Math.sin(((b / 0.082) * Math.PI) / 2)
        : b < 0.12
          ? 1
          : Math.cos((((b - 0.12) / 0.135) * Math.PI) / 2) ** 2;
  const t = clock - shakeAt;
  const swing = t >= 0 && t < 0.86 ? Math.sin(t * 15) * Math.sin((Math.PI * t) / 0.86) * 18 : 0;
  const idle = $('idle').checked ? 1 : 0;
  const turn = [
    state.yaw + swing + idle * 8 * Math.sin(clock * 1.8),
    state.pitch + idle * 4 * Math.cos(clock * 2.2),
    state.roll + 0.24 * swing,
  ];
  const gaze = [
    clamp(state.lookX + idle * 0.32 * Math.sin(clock * 2.2)),
    clamp(state.lookY + idle * 0.25 * Math.cos(clock * 1.5)),
  ];
  const goals = presets.map((_, i) => goalFor(i));
  const weights = transition.step(goals, dt, 0.16 / state.transition);
  const face = {},
    mouth = {},
    extra = [0, 0];
  let size = 1,
    available = 1;
  // A laugh closes the lids through the rig, sleep through the preset.
  // Mix the remaining open fraction so that a closed-to-closed transition
  // cannot create a temporary gap between the two banks.
  weights.forEach((v, i) => {
    if (!v) return;
    const [, key, , , closure, lip, scale] = presets[i];
    if (lip) mouth[lip] = (mouth[lip] || 0) + v;
    size += (scale - 1) * v;
    if (!key) return;
    face[key] = (face[key] || 0) + v;
    const closed = profile.expressions[key].Blink;
    available -= v * closed;
    extra[0] += v * (1 - closed) * (i === 5 ? 1 : closure);
    extra[1] += v * (1 - closed) * closure;
  });
  const eyes = [state.left, state.right].map((manual, i) => {
    const close = available > 1e-8 ? clamp(extra[i] / available, 0, 1) : 0;
    return 1 - (1 - Math.max(blink, manual)) * (1 - close);
  });
  // The resting open mouth uses the rig's surprise lip shape without
  // raising the eyebrows. It is assigned after expression blending.
  const speech = $('speech').value;
  return {
    face,
    mouth: speech ? { [speech]: 1 } : {},
    rest: speech ? 0 : mouth.surprised || 0,
    blink: eyes,
    turn,
    gaze,
    size,
  };
}
async function start() {
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true, stencil: true });
  const { glb, sheet, loops, layers, locks } = setup;
  $('sheet').src = 'data:image/png;base64,' + sheet;
  const url = URL.createObjectURL(new Blob([Uint8Array.from(atob(glb), (c) => c.charCodeAt(0))]));
  const asset = await loadRig(url);
  URL.revokeObjectURL(url);
  if (setup.profile) {
    // The collection exporter names nodes by layer and strips editor extras.
    asset.userData.portrait = setup.profile;
    asset.scene.traverse(m => {
      if (m.isMesh) m.name = m.name.replace(/^(Base|Hair)_/, '');
    });
    Object.assign(asset.scene.getObjectByName('Bob').userData, setup.bob);
  }
  const bob = asset.scene.getObjectByName('Bob');
  bob?.removeFromParent();
  const rig = stage(renderer, asset);
  if (bob) {
    hairMotion = dressBob(rig, bob, locks);
    lockColours = bob.material.uniforms.identify;
    $('hair').hidden = false;
    showHair(true);
  } else $('hairSwing').parentElement.style.display = 'none';
  pickCheek = cheekPicker(rig);
  const pigment = await mobilePigment(asset, rig, setup.pigment);
  const bind = await springMaterials(rig, loops, layers);
  const targets = rig.parts.filter((m) => m.morphTargetInfluences);
  function resize() {
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
  }
  new ResizeObserver(resize).observe(canvas);
  resize();
  let last = performance.now(),
    startTime = last,
    frames = 0,
    total = 0;
  function frame(now) {
    const elapsed = running ? Math.max(0, (now - last) / 1000) : 0;
    const dt = Math.min(0.1, elapsed);
    last = now;
    clock += dt;
    const begin = performance.now();
    const p = pose(dt, rig.profile),
      w = rig.manual(p);
    if (p.rest) {
      const lip = rig.profile.restLip;
      w[lip] = (w[lip] || 0) + p.rest;
      let x = 1,
        y = 0;
      for (const [name, [c, s]] of Object.entries(rig.profile.jaw.turns)) {
        x += (c - 1) * (w[name] || 0);
        y += s * (w[name] || 0);
      }
      w.JawArc = (Math.sqrt(Math.max(0, 1 - y * y)) - x) / rig.profile.jaw.amplitude;
      for (const part of targets)
        for (const name of [lip, 'JawArc']) {
          const i = part.morphTargetDictionary[name];
          if (i !== undefined) part.morphTargetInfluences[i] = w[name];
        }
    }
    pigment(w);
    breath = Math.min(1, breath + (dt * state.transition) / 1.45);
    const motion = sim.update(
      dt,
      {
        turn: p.turn,
        gaze: p.gaze,
        blink: [w.BlinkL, w.BlinkR],
        smile: (w.happy || 0) + (w.laugh || 0),
        pout: p.face.pout || 0,
        puff: 0.35 * (w.ou || 0),
        jaw:
          (w.laugh || 0) + 0.62 * (w.happy || 0) + 0.34 * (w.surprised || 0) + 0.55 * (w.aa || 0),
        poke,
        breath,
      },
      { ...state, bounce: enabled ? state.bounce : 0, size: state.size * p.size },
    );
    bind(motion, $('stickers').checked);
    const dressed = bob && $('hair').classList.contains('active');
    if (bob) bob.visible = dressed;
    if (dressed) {
      if (enabled) hairMotion.update(bob.matrixWorld, elapsed, state);
      for (const [i, [x, , z]] of motion.cheek.entries()) {
        const pressure = motion.air + 0.41 * Math.max(0, i ? -x : x) + 0.55 * Math.max(0, z);
        bob.morphTargetInfluences[i] = Math.min(1, pressure + hairMotion.clearance(i));
      }
    }
    total += performance.now() - begin;
    const span =
      Math.max(
        dressed ? 565 : 503,
        ((dressed ? 588 : 395) * canvas.clientHeight) / canvas.clientWidth,
      ) / zoom;
    const centerY = dressed ? 208 : 243;
    const at = [0, centerY + clamp((zoom - 1) * 1.4, 0, 1) * (292 - centerY), dressed ? -20 : 26];
    rig.render({ view: { at, frame: span, yaw: spin, pitch: tilt } });
    frames++;
    if (now - startTime > 640) {
      $('fps').textContent = Math.round((1000 * frames) / (now - startTime)) + ' FPS';
      $('cpu').textContent = 'CPU ' + (total / frames).toFixed(2) + ' ms';
      $('timing').textContent =
        $('fps').textContent +
        '　' +
        $('cpu').textContent +
        ' / frame　' +
        sim.channels.size +
        ' 個のバネ' +
        (dressed && hairMotion.ready ? ' ＋ 髪 ' + locks.length + ' 束' : '');
      total = frames = 0;
      startTime = now;
    }
    requestAnimationFrame(frame);
  }
  $('status').textContent = '';
  requestAnimationFrame(frame);
}
start().catch((e) => {
  $('status').textContent = '読み込み失敗　' + e.message;
  console.error(e);
});
