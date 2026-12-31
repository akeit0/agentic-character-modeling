import { Matrix4, Vector3 } from 'three';
import { Spring, clamp } from './face-spring.js';

// A guide follows the actual head and neck in world space. Convert the lag
// into a small rotation around the head so locks slide along its surface.
const basis = new Vector3(1, -1, 1);
const world = new Vector3(),
  late = new Vector3();

class Follower {
  constructor(point, pivot, hz, gain, limit) {
    this.point = point;
    this.radius = point.clone().sub(pivot);
    this.hz = hz;
    this.gain = gain / this.radius.lengthSq();
    this.limit = limit;
    this.xyz = [new Spring(), new Spring(), new Spring()];
    this.previous = new Vector3();
    this.bend = new Vector3();
  }
  update(matrix, inverse, dt, rate, damping, strength, reset) {
    world.copy(this.point).applyMatrix4(matrix);
    if (reset) {
      this.bend.set(0, 0, 0);
      this.xyz.forEach((s, i) => s.step(world.getComponent(i), 0, 0, 1));
    } else {
      // Integrate a moving target at the midpoint of short steps, including
      // on slower displays. Never advance a paused frame.
      const steps = Math.ceil(dt * 120 - 1e-8);
      for (let j = 0; j < steps; j++) {
        late.lerpVectors(this.previous, world, (j + 0.5) / steps);
        for (let i = 0; i < 3; i++) {
          this.xyz[i].step(late.getComponent(i), dt / steps, this.hz * rate, damping);
        }
      }
      late.set(this.xyz[0].x, this.xyz[1].x, this.xyz[2].x).applyMatrix4(inverse).sub(this.point);
      this.bend.crossVectors(this.radius, late).multiplyScalar(this.gain * strength);
      const angle = this.bend.length();
      if (angle > 1e-7)
        this.bend.multiplyScalar((this.limit * Math.tanh(angle / this.limit)) / angle);
      else this.bend.set(0, 0, 0);
    }
    this.previous.copy(world);
  }
}

export class BobSpring {
  ready = false;
  inverse = new Matrix4();
  followers = [];
  temples = [];
  constructor(locks, profile, headPosition) {
    const origin = new Vector3(...profile.origin);
    const local = (p) =>
      new Vector3(...p).sub(origin).multiply(basis).multiplyScalar(profile.scale).sub(headPosition);
    this.pivot = local([0, 208, -20]);
    for (const [i, { guide, name }] of locks.entries()) {
      let length = 0;
      for (let j = 1; j < guide.length; j++)
        length += local(guide[j]).distanceTo(local(guide[j - 1]));
      const long = clamp((length / profile.scale - 315) / 350, 0, 1);
      const fringe = /^(sweep|split|petal|wing)/.test(name);
      const cheek = /^(temple|wisp)/.test(name);
      const inner = name.startsWith('inner');
      // Small deterministic differences keep adjacent locks in phase at the
      // crown but give their ends slightly different recovery times.
      const hz = (5.3 - 1.65 * long) * (1 + 0.065 * Math.sin(i * 2.4 + 0.8));
      const gain = fringe ? 0.26 : cheek ? 0.31 : inner ? 0.21 : 0.49;
      const limit = fringe ? 0.054 : cheek ? 0.056 : inner ? 0.04 : 0.109;
      for (const [t, rate, weight] of [
        [0.62, 1.44, 0.78],
        [0.9, 1, 1],
      ]) {
        const at = local(guide[Math.round(t * (guide.length - 1))]);
        this.followers.push(new Follower(at, this.pivot, hz * rate, gain * weight, limit * weight));
      }
      if (name.startsWith('temple'))
        this.temples[guide.at(-1)[0] > 0 ? 0 : 1] = this.followers.at(-1);
    }
    this.bends = this.followers.map((f) => f.bend);
  }
  reset() {
    this.ready = false;
    for (const b of this.bends) b.set(0, 0, 0);
  }
  clearance(side) {
    // Rolling the head can bring the hooked end against the cheek. Blend
    // in the existing lift gradually as the lock approaches its limit.
    const tip = this.temples[side];
    return tip ? (0.34 * tip.bend.lengthSq()) / (tip.limit * tip.limit) : 0;
  }
  update(matrix, dt, settings) {
    const strength = settings.hairSwing * settings.bounce;
    if (!strength) {
      if (this.ready) this.reset();
      return;
    }
    if (this.ready && !dt) return;
    const pin = !this.ready || dt > 0.25;
    this.inverse.copy(matrix).invert();
    for (const f of this.followers)
      f.update(matrix, this.inverse, dt, settings.speed, settings.damping, strength, pin);
    this.ready = true;
  }
}
