// One damped oscillator per control. Exact solution with a held target.
// State is in normalized pose units, never a buffer of vertex positions.
export class Spring {
  constructor(value = 0) {
    this.x = value;
    this.v = 0;
  }
  step(target, dt, hz, damping) {
    if (dt > 0.25 || hz <= 0) {
      this.x = target;
      this.v = 0;
      return target;
    }
    const w = 2 * Math.PI * hz,
      d = damping * w;
    const f = Math.sqrt(Math.max(0, w * w - d * d));
    const e = Math.exp(-d * dt),
      c = Math.cos(f * dt);
    const s = f < 1e-6 ? dt : Math.sin(f * dt) / f;
    const x = this.x - target;
    this.x = target + e * (x * c + (this.v + d * x) * s);
    this.v = e * (this.v * c - (d * this.v + w * w * x) * s);
    return this.x;
  }
}

export const defaults = {
  transition: 1,
  lids: 1,
  bounce: 1,
  speed: 1,
  damping: 0.39,
  cheeks: 1,
  air: 0,
  lashes: 1,
  iris: 1,
  pupil: 1,
  shine: 1,
  size: 1,
  expression: 1,
};
export const clamp = (v, lo = -1, hi = 1) => Math.min(hi, Math.max(lo, v));

// Travel once between preset targets. A new pose interrupts at the current
// aperture, without inheriting the velocity of the expression springs.
export class PoseTransition {
  step(target, dt, duration) {
    if (!this.current || duration <= 0) {
      this.current = this.target = target;
      this.time = 1;
    } else if (target.some((v, i) => v !== this.target[i])) {
      this.from = this.current;
      this.target = target;
      this.time = 0;
    }
    if (this.time < 1) {
      this.time = Math.min(1, this.time + dt / duration);
      const t = this.time * this.time * (3 - 2 * this.time);
      this.current =
        this.time === 1 ? target : target.map((end, i) => this.from[i] + (end - this.from[i]) * t);
    }
    return this.current;
  }
}

// A second, faster follower cancels most of the steady tracking lag.
export class FaceSpring {
  channels = new Map();
  reset() {
    this.channels.clear();
  }
  update(dt, input, settings = defaults) {
    if (settings !== defaults) settings = { ...defaults, ...settings };
    const { speed, damping, bounce } = settings;
    const follow = (name, value, hz, pin = false, resistance = damping) => {
      if (!this.channels.has(name)) this.channels.set(name, new Spring(value));
      return this.channels.get(name).step(value, dt, pin ? 0 : hz * speed, resistance);
    };
    const move = (name, value, rate) =>
      clamp(follow(name, value, rate) - follow(name + 'F', value, rate * 2.3));
    const { turn, gaze, blink, smile, jaw, puff = 0, poke = [], breath = 1 } = input;
    // The pout fills the available space above the user's baseline. Use the
    // transitioned expression weight so leaving the preset also releases air.
    const phase = clamp(Math.min(breath / 0.28, (1 - breath) / 0.43), 0, 1);
    const held = settings.air + (1 - settings.air) * 0.92 * (input.pout ?? 0);
    const volume = held + (1 - held) * phase * phase * (3 - 2 * phase);
    const pressure = follow('air', volume, 3.2, !bounce || !settings.cheeks || !dt);
    const air = clamp(
      volume + (pressure - volume) * Math.min(0.55, 0.3 * settings.cheeks * bounce),
      0,
      1.08,
    );
    const nod = move('nod', turn[1] / 15, 4.3),
      yaw = move('turn', turn[0] / 20, 4.9);
    const mouth = move('jaw', jaw, 5.8),
      smileLag = move('smile', smile, 5.4),
      puffLag = move('puff', puff, 4.8);
    const cheek = [0, 1].map((i) => {
      // While held, the input controls the tissue even with inertia off.
      // Only the return is spring driven. All three axes use head space.
      const gain = settings.cheeks * bounce;
      const resistance = clamp(damping / Math.sqrt(Math.max(0.01, gain)), 0.14, 1);
      const [x, y, z] = [0, 1, 2].map((axis) =>
        follow('poke' + i + axis, poke[i]?.[axis] ?? 0, 3.8, !!poke[i] || !gain, resistance),
      );
      const side = i ? -1 : 1;
      return [
        side * clamp(side * x + (side * yaw * 0.25 + smileLag * 0.32) * gain, -0.58, 1),
        clamp(y + 0.19 * smile + (nod * 0.42 - mouth * 0.45 + smileLag * 0.32) * gain),
        clamp(
          z + 0.18 * smile + 0.55 * puff + (smileLag * 0.22 - mouth * 0.17 + puffLag * 0.34) * gain,
        ),
      ];
    });
    const eyes = blink.map((amount, i) => {
      const kick = move('lid' + i, amount, 7.2);
      const lens = move('lens' + i, amount - 0.35 * jaw, 5.6);
      const glint = move('light' + i, amount + 0.4 * gaze[1], 4.5);
      const side = move('look' + i, gaze[0] + turn[0] / 25, 5.8);
      const up = move('up' + i, gaze[1] + turn[1] / 18, 6.2);
      return {
        lid: clamp((kick * 1.85 + nod * 0.38 + smileLag * 0.42) * bounce * settings.lids),
        lash: clamp(
          (kick * 1.65 + nod * 0.48 + yaw * 0.21 + smileLag * 0.4) * bounce * settings.lashes,
        ),
        x: clamp(side * bounce * settings.iris),
        y: clamp((up - lens) * bounce * settings.iris),
        size: clamp(
          settings.size *
            (1 + 0.13 * clamp((lens + 0.35 * nod + side * 0.24) * bounce * settings.iris)),
          0.78,
          1.1,
        ),
        pupil: clamp((lens + 0.37 * nod + 0.34 * side) * bounce * settings.pupil),
        shine: clamp((glint + side * 0.37 + nod * 0.47) * bounce * settings.shine),
      };
    });
    return { cheek, eyes, air };
  }
}
