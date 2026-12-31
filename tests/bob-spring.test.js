import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Matrix4, Vector3 } from 'three';
import { BobSpring } from '../web/lib/bob-spring.js';

const config = { bounce: 1, hairSwing: 1, damping: 0.39, speed: 1 };
function rig() {
  const guide = [
    [0, 0, 0],
    [0, 90, 150],
    [0, 165, 190],
    [0, 248, 180],
  ];
  const locks = [
    { name: 'petal', guide },
    { name: 'split', guide },
    {
      name: 'temple',
      guide: [
        [0, 0, 0],
        [150, 100, 100],
        [183, 270, 69],
        [110, 351, 130],
      ],
    },
  ];
  const sim = new BobSpring(locks, { scale: 1, origin: [0, 208, -20] }, new Vector3());
  sim.update(new Matrix4(), 1 / 60, config);
  return sim;
}
test('tips lag independently, pass rest and settle', () => {
  const sim = rig(),
    m = new Matrix4().makeRotationY(0.12);
  const values = [];
  for (let i = 0; i < 100; i++) {
    sim.update(m, 1 / 60, config);
    values.push(sim.bends[1].y);
    if (i === 2) {
      assert.ok(sim.bends[1].y < sim.bends[0].y);
      assert.notEqual(sim.bends[3].y, sim.bends[1].y);
    }
  }
  assert.ok(values[0] < 0 && values.slice(1, 16).some((v) => v > 0.001));
  assert.equal(values.at(-1), 0);
});
test('high gain, pause, disable, resume and dropped frames', () => {
  const sim = rig(),
    m = new Matrix4().makeRotationZ(1);
  sim.update(m, 1 / 60, { ...config, hairSwing: 2, bounce: 2 });
  const pose = sim.bends.map((x) => x.clone());
  assert.ok(sim.clearance(0) > 0.2 && sim.clearance(0) <= 0.34 + 1e-9);
  assert.equal(sim.clearance(1), 0);
  sim.update(m, 0, config);
  assert.deepEqual(sim.bends, pose);
  sim.update(m, 0, { ...config, hairSwing: 0 });
  assert.ok(sim.bends.every((v) => !v.length()));
  sim.update(m, 1 / 60, config);
  assert.ok(sim.bends.every((v) => !v.length()));
  sim.update(new Matrix4(), 0.6, config);
  assert.ok(sim.bends.every((v) => !v.length()));
});
test('equivalent linear turns at 30 and 120 fps', () => {
  const sample = (hz) => {
    const sim = rig();
    for (let i = 1; i <= hz / 3; i++)
      sim.update(new Matrix4().makeRotationX((0.9 * i) / hz), 1 / hz, config);
    return sim.bends[1];
  };
  assert.ok(sample(30).distanceTo(sample(120)) < 0.0001);
});
