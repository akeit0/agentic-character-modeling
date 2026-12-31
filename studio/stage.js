/** Minimal scene shared by interactive review and reproducible renders. */
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { controls } from './pose.js';
import { toon } from './toon.js';
import { ink } from './ink.js';
import { cage, relief } from './geometry.js';

export const features = [
  'Skin',
  'Face',
  'Throat',
  'ChinInk',
  'KohlR',
  'KohlL',
  'NoseInk',
  'Lip',
  'Mouth',
  'Return',
  'Kohl',
  'Lashes',
  'IrisL',
  'IrisR',
  'OverhangL',
  'OverhangR',
  'Sclera',
  'Brows',
  'Fold',
  'Contact',
  'Oral',
  'Teeth',
  'Tongue',
  'Ears',
];
export const hair = ['Cap', 'Locks', 'Under', 'Band', 'Ribbons'];
export const layout = { yaw: -18, pitch: 0, roll: 0, frame: 654, at: [0, 302, 0], offset: [0, 0] };

export function setCamera(camera, aspect, profile, view) {
  const { yaw, pitch, roll, frame, at, offset } = { ...layout, ...view };
  const [a, b, t] = [yaw, pitch, roll].map(T.MathUtils.degToRad);
  const right = new T.Vector3(Math.cos(a), 0, -Math.sin(a));
  const normal = new T.Vector3(Math.sin(a) * Math.cos(b), -Math.sin(b), Math.cos(a) * Math.cos(b));
  const up = new T.Vector3().crossVectors(normal, right);
  const r = right.clone().multiplyScalar(Math.cos(t)).addScaledVector(up, Math.sin(t));
  const v = up.multiplyScalar(Math.cos(t)).addScaledVector(right, -Math.sin(t));
  const { scale, origin } = profile;
  const target = new T.Vector3(...at)
    .sub(new T.Vector3(...origin))
    .multiply(new T.Vector3(scale, -scale, scale));
  target.addScaledVector(r, offset[0] * scale).addScaledVector(v, -offset[1] * scale);
  camera.position.copy(target).addScaledVector(normal, 1.4);
  camera.up.copy(v);
  camera.lookAt(target);
  camera.top = (scale * frame) / 2;
  camera.bottom = -camera.top;
  camera.right = aspect * camera.top;
  camera.left = -camera.right;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
}

export function sheetView(reg, rect) {
  const [x, y, w, h] = rect;
  return {
    ...reg,
    at: [0, 0, 0],
    frame: h / reg.scale,
    offset: [(x + w / 2 - reg.origin[0]) / reg.scale, (y + h / 2 - reg.origin[1]) / reg.scale],
  };
}

export const loadRig = (url) => new GLTFLoader().loadAsync(url);

export function stage(renderer, gltf) {
  const root = gltf.scene,
    profile = gltf.userData.portrait;
  if (!profile?.marks?.chin)
    throw Error('No landmarks in this GLB. Regenerate with the current code.');
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 5);
  const key = new T.DirectionalLight(0xfff2ea, 1.46);
  scene.add(root, key, new T.HemisphereLight(0xfffaf8, 0xffd6c4, 2.04));
  const parts = [];
  // Adapt material roles for the viewer without changing source meshes.
  const roles = { Face: 'Skin', IrisL: 'Iris', IrisR: 'Iris', KohlL: 'Kohl', KohlR: 'Kohl' };
  root.traverse((o) => {
    if (o.isMesh) {
      o.frustumCulled = false;
      const name = o.material.name;
      o.material.name = roles[name] || name;
      parts.push(o);
    }
  });
  const skin = root.getObjectByName('Skin') || root.getObjectByName('Face');
  const mixer = new T.AnimationMixer(root),
    pose = controls(gltf);
  const brush = toon(root, profile);
  const options = { eyes: 1 };
  const stroke = ink(renderer, root, brush, options);
  const wires = new Map();
  const porcelain = [0, 2].map(
    (side) =>
      new T.MeshStandardMaterial({
        side,
        color: 0xfff7ea,
        roughness: 0.93,
        metalness: 0,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
  );
  const normals = [0, 2].map((side) => new T.MeshNormalMaterial({ side }));
  const heat = new T.MeshBasicMaterial({ vertexColors: true, side: T.DoubleSide });
  const clips = gltf.animations;
  const size = new T.Vector2();
  let action = null,
    analysis = null;

  function manual(settings) {
    if (action) {
      action.stop();
      action = null;
    }
    analysis?.paint(null);
    analysis = null;
    return pose(settings);
  }
  function seek(clip, time) {
    if (analysis) {
      analysis.paint(null);
      analysis = null;
    }
    if (action?.getClip() !== clip) {
      manual();
      action = mixer.clipAction(clip);
      action.setLoop(T.LoopOnce, 1);
      action.clampWhenFinished = true;
      action.play();
    }
    action.time = Math.min(clip.duration, Math.max(0, time));
    action.paused = true;
    mixer.update(0);
    root.updateMatrixWorld(true);
  }

  function render({
    view = layout,
    mode = 'cel',
    parts: keep,
    eyes = 1,
    lines = true,
    light = [-0.42, 0.83, 1.38],
    lamp = null,
    background = null,
  } = {}) {
    renderer.getDrawingBufferSize(size);
    setCamera(camera, size.x / size.y, profile, view);
    scene.background = background === null ? null : new T.Color(background);
    key.position.set(...light);
    const U = brush.uniforms;
    U.sun.value.copy(key.position).normalize();
    U.power.value = lamp?.power ?? 0;
    if (lamp) {
      U.lamp.value.set(...lamp.position);
      U.radius.value = lamp.radius;
      U.lampColor.value.set(lamp.color);
    }
    options.eyes = eyes;
    brush.active(mode === 'cel' || mode === 'color');
    U.withHair.value = !keep || keep.includes('Fringe') ? 1 : 0;
    U.noLight.value = mode === 'color' ? 1 : 0;
    U.opacity.value = 0;
    brush.update();
    const metric = mode === 'dip' || mode === 'crest';
    if (metric && !analysis) analysis = relief(skin, profile);
    analysis?.paint(metric ? mode : null);
    for (const w of wires.values()) w.lines.visible = false;
    for (const part of parts) {
      const layer = part.material.name;
      part.visible = (!keep || keep.includes(part.name)) && (!metric || part === skin);
      if (!part.visible) continue;
      if (metric) {
        part.material = heat;
        continue;
      }
      const slot = part.material.side === T.DoubleSide ? 1 : 0;
      if (['clay', 'normal', 'wire'].includes(mode)) {
        if (layer === 'Overhang') {
          part.visible = false;
          continue;
        }
        part.material = mode === 'normal' ? normals[slot] : porcelain[slot];
        if (mode === 'wire') {
          if (!wires.has(part)) {
            const w = cage(part);
            wires.set(part, w);
            scene.add(w.lines);
          }
          const w = wires.get(part);
          w.lines.visible = true;
          w.refresh();
        }
      }
    }
    if (lines && mode === 'cel') stroke.render(scene, camera);
    else {
      if (mode === 'cel') brush.layer.render(renderer, camera, eyes);
      renderer.render(scene, camera);
    }
  }
  function dispose() {
    manual();
    mixer.uncacheRoot(root);
    stroke.dispose();
    brush.dispose();
    for (const w of wires.values()) w.dispose();
    const assets = new Set([...porcelain, ...normals, heat]);
    for (const m of parts) {
      assets.add(m.material);
      assets.add(m.geometry);
      if (m.skeleton) assets.add(m.skeleton);
      for (const value of Object.values(m.material)) if (value?.isTexture) assets.add(value);
    }
    for (const a of assets) {
      a.dispose();
      a.image?.close?.();
    }
    scene.clear();
  }
  function pick(ndc, mode) {
    return analysis?.sample(ndc, camera, mode);
  }
  return { root, profile, parts, clips, camera, render, manual, seek, pick, dispose };
}
