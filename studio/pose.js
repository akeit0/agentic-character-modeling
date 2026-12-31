/** Match core/expressions.py when the user poses a rig without a clip. */
import { Euler, Quaternion, Vector3, MathUtils } from 'three';

// Piecewise linear sampling in the space of active oral drives.
// Same parent channels and intervals as tools/foundation/smile_path.py.
function sampleLipPath(profile, weights) {
  if (!profile.lipPaths) return;
  const total = Object.keys(profile.jaw.turns).reduce(
    (v, k) => v + Math.max(0, weights[k] || 0), 0,
  );
  if (total <= 0 || total >= 1) return;
  for (const [key, names] of Object.entries(profile.lipPaths)) {
    const share = (weights[key] || 0) / total;
    if (share <= 0) continue;
    const order = Object.keys(names).sort((a,b) => names[a] - names[b]);
    const times = [0, ...order.map((k) => names[k]), 1];
    order.forEach((name, i) => {
      const [before, at, after] = times.slice(i, i + 3);
      const t = Math.min((total - before) / (at - before), (after - total) / (after - at));
      if (t > 0) weights[name] = share * t;
    });
  }
}

export function mix(profile, face = {}, mouth = {}, blink = [0, 0], vertical = 0, horizontal = 0) {
  const amount = MathUtils.clamp(
    Object.values(mouth).reduce((a, b) => a + b, 0),
    0,
    1,
  );
  const result = {};
  if (profile.vowels) {
    for (const [label, w] of Object.entries(face)) {
      for (const [k, n] of Object.entries(profile.expressions[label] ?? {})) {
        result[k] = (result[k] ?? 0) + w * n * (profile.mouthKeys.includes(k) ? 1 - amount : 1);
      }
    }
    profile.speech.forEach((k, i) => {
      result[profile.vowels[i]] = mouth[k] || 0;
    });
    const available = 1 - Math.max(...blink);
    result.Joy = Math.min(result.Joy || 0, available);
    const moods = ['Soft', 'Glare', 'Wide', 'Worried'];
    const total = moods.reduce((s, k) => s + (result[k] || 0), 0);
    for (const k of moods)
      result[k] = (result[k] || 0) * Math.min(1, (available - result.Joy) / Math.max(1e-12, total));
    for (const [a, b, v] of [
      ['Up', 'Down', vertical - (result.LookDown || 0)],
      ['Left', 'Right', horizontal],
    ]) {
      result['Look' + a] = MathUtils.clamp(v, 0, 1);
      result['Look' + b] = MathUtils.clamp(-v, 0, 1);
    }
    ['L', 'R'].forEach((s, i) => {
      result['Blink' + s] = blink[i];
      for (const d of ['Up', 'Down'])
        result['Follow' + d + s] = result['Look' + d] * (1 - blink[i] - result.Joy);
    });
    return result;
  }
  let squint = 0,
    wide = 0,
    closing = 0;
  for (const [name, value] of Object.entries(face)) {
    const feature = profile.expressions[name];
    if (!feature) continue;
    result[name + 'Upper'] = value;
    result[name] = (1 - amount) * value;
    squint += feature.Squint * value;
    wide += feature.Wide * value;
    closing += feature.Blink * value;
  }
  for (const name of profile.speech) result[name] = mouth[name] ?? 0;
  for (const [i, side] of ['L', 'R'].entries()) {
    const open = MathUtils.clamp((1 - closing) * (1 - blink[i]), 0, 1);
    result['Blink' + side] = 1 - open;
    result['Half' + side] = 4 * (1 - open) * open;
    result['Squint' + side] = squint * open;
    result['Wide' + side] = wide * open;
    result['LookUp' + side] = Math.max(0, vertical) * open * (1 - wide);
    result['LookDown' + side] = Math.max(0, -vertical) * open * (1 - squint);
  }
  const joy = face.laugh || 0;
  result.LaughArc = 4 * joy * (1 - joy) * (1 - 0.5 * (blink[0] + blink[1]));
  if (profile.jaw) {
    let x = 1,
      y = 0;
    for (const [key, [c, s]] of Object.entries(profile.jaw.turns)) {
      x += (c - 1) * (result[key] || 0);
      y += s * (result[key] || 0);
    }
    result[profile.jaw.target] = (Math.sqrt(Math.max(0, 1 - y * y)) - x) / profile.jaw.amplitude;
  }
  sampleLipPath(profile, result);
  return result;
}

export function look({ axis, stroke }, x, y) {
  const a = axis[0] + stroke[0] * x,
    b = axis[1] + stroke[y > 0 ? 1 : 2] * y;
  const z2 = 1 - a * a - b * b;
  if (z2 <= 0) throw RangeError('Gaze outside the calibrated eyeball');
  return new Quaternion().setFromUnitVectors(new Vector3(...axis), new Vector3(a, b, Math.sqrt(z2)));
}

export function controls({ scene, userData }) {
  const profile = userData.portrait;
  const attached = [],
    bones = {};
  scene.traverse((o) => {
    if (o.isBone) bones[o.name] = { o, rest: o.quaternion.clone() };
    if (o.morphTargetInfluences) attached.push([o, Object.entries(o.morphTargetDictionary)]);
  });
  return ({ face, mouth, blink, gaze = [0, 0], turn = [0, 0, 0] } = {}) => {
    const weights = mix(profile, face, mouth, blink, gaze[1], gaze[0]);
    for (const [o, targets] of attached)
      for (const [k, i] of targets) o.morphTargetInfluences[i] = weights[k] || 0;
    for (const item of Object.values(bones)) item.o.quaternion.copy(item.rest);
    const [yaw, rise, roll] = turn.map(MathUtils.degToRad);
    const q = new Quaternion().setFromEuler(new Euler(-rise, yaw, roll, 'YXZ'));
    bones.Neck.o.quaternion.slerp(q, profile.neckFraction);
    bones.Head.o.quaternion.slerp(q, 1 - profile.neckFraction);
    for (const side of Object.keys(profile.gaze))
      bones['Eye' + side].o.quaternion.copy(look(profile.gaze[side], ...gaze));
    scene.updateMatrixWorld(true);
    return weights;
  };
}
