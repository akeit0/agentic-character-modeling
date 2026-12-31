import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Spring, FaceSpring, PoseTransition, defaults } from '../web/lib/face-spring.js';

const neutral = { turn: [0, 0, 0], gaze: [0, 0], blink: [0, 0], smile: 0, jaw: 0 };
test('pout fills the cheeks in proportion to the expression and retains manual air', () => {
  const sim = new FaceSpring();
  const air = (pout, baseline = 0.25) =>
    sim.update(1 / 60, { ...neutral, pout }, { air: baseline, bounce: 0 }).air;
  const full = air(1);
  assert.ok(full > 0.9 && full <= 1);
  assert.ok(Math.abs(air(0.5) - (0.25 + full) / 2) < 1e-6);
  assert.equal(air(1, 1), 1);
  assert.equal(air(0), 0.25);
});
test('air holds without inertia and a breath returns to the set volume', () => {
  for (const bounce of [0, 1, 2]) {
    const sim = new FaceSpring();
    const advance = (breath) => sim.update(1 / 60, { ...neutral, breath }, { bounce, air: 0.35 });
    assert.equal(advance(0).air, 0.35);
    const frames = Array.from({ length: 180 }, (_, i) => advance(Math.min(1, i / 87)));
    assert.ok(frames.every((f) => f.air >= 0 && f.air <= 1.08));
    assert.ok(Math.max(...frames.map((f) => f.air)) > 0.99);
    assert.ok(Math.abs(frames.at(-1).air - 0.35) < 0.001);
    assert.deepEqual(frames[38].eyes, frames[0].eyes);
    assert.deepEqual(frames[38].cheek, frames[0].cheek);
    assert.equal(sim.update(0, neutral, { air: 1, bounce }).air, 1);
  }
});
function response(changes, settings = {}) {
  const sim = new FaceSpring();
  sim.update(0, neutral);
  return sim.update(1 / 60, { ...neutral, ...changes }, { ...defaults, ...settings });
}

test('held target has the same response at 30, 60 and 120 Hz', () => {
  for (const damping of [0.18, 0.39, 1]) {
    const direct = new Spring().step(1, 0.1, 5.4, damping);
    for (const fps of [30, 60, 120]) {
      const spring = new Spring();
      for (let i = 0; i < fps / 10; i++) spring.step(1, 1 / fps, 5.4, damping);
      assert.ok(Math.abs(spring.x - direct) < 1e-12);
      for (let i = 0; i < 4 * fps; i++) spring.step(0, 1 / fps, 5.4, damping);
      assert.ok(Math.abs(spring.x) < 1e-8);
    }
  }
});
test('a wink excites only its own lash and optics', () => {
  const [left, right] = response({ blink: [1, 0] }).eyes;
  for (const k of ['lash', 'y', 'size', 'pupil', 'shine']) assert.notEqual(left[k], right[k]);
  assert.deepEqual(right, response({}).eyes[1]);
  const masked = response({ blink: [1, 0] }, { iris: 0, pupil: 0 }).eyes[0];
  assert.equal(masked.size, 1);
  assert.equal(Math.abs(masked.pupil), 0);
  assert.equal(masked.shine, left.shine);
});
test('motion, cheek release, expression and bypass', () => {
  const turn = { turn: [16, 10, 0] };
  const moving = response(turn);
  assert.ok(moving.eyes.every((e) => e.x && e.y && e.lash && e.size !== 1));
  assert.ok(response({ smile: 1 }).cheek[0][1]);
  const tug = response({ poke: [null, [0, 1, 0]] });
  assert.ok(tug.cheek[1][1] && !tug.cheek[0][1]);
  const off = response(turn, { bounce: 0, size: 0.9 });
  for (const e of off.eyes) {
    assert.equal(e.size, 0.9);
    assert.ok(!e.x && !e.y && !e.lash && !e.pupil && !e.shine);
  }
  assert.ok(off.cheek.flat().every((v) => v === 0));
});
test('eye closure is monotone, holds and can change direction without overshoot', () => {
  for (const hz of [30, 60, 120]) {
    const lids = new PoseTransition();
    lids.step([1, 0], 0, 0);
    let previous = 0;
    for (let i = 0; i < hz; i++) {
      const [, now] = lids.step([0, 1], 1 / hz, 0.115);
      assert.ok(now >= previous && now <= 1);
      previous = now;
    }
    assert.equal(previous, 1);
    const [, opening] = lids.step([1, 0], 1 / hz, 0.115);
    assert.ok(opening < 1 && opening > 0);
    const [, closing] = lids.step([0, 1], 1 / hz, 0.115);
    assert.ok(closing > opening && closing <= 1);
  }
});

test('holding is direct, only release has inertia', () => {
  const pull = [-0.9, 0.6, 0];
  for (const bounce of [0, 1]) {
    const sim = new FaceSpring();
    const advance = (poke) => sim.update(1 / 60, { ...neutral, poke }, { bounce }).cheek[1];
    advance();
    const held = advance([null, pull]);
    assert.equal(held[0], pull[0]);
    assert.equal(held[1], pull[1]);
    const released = Array.from({ length: 100 }, () => advance()[0]);
    if (bounce) {
      assert.ok(released[0] < -0.6 && Math.max(...released) > 0.05);
      assert.ok(Math.abs(released.at(-1)) < 1e-5);
    } else assert.ok(released.every((v) => v === 0));
  }
});
