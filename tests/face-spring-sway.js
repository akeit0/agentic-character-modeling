// Deterministic cuts of the actual viewer. --frames also saves a 30 fps preview.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';

const dir = resolve(process.argv[2]);
const captures = join(dir, 'hair', 'sway');
mkdirSync(captures, { recursive: true });
const opts = { args: ['--enable-unsafe-swiftshader'] };
const browser = await chromium
  .launch(opts)
  .catch(() => chromium.launch({ ...opts, channel: 'msedge' }));
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 746 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text().slice(-800));
  });
  await page.addInitScript(() => {
    let callbacks = [],
      now;
    window.requestAnimationFrame = (fn) => callbacks.push(fn);
    const canvas = document.createElement('canvas');
    canvas.width = 800;
    canvas.height = 680;
    const g = canvas.getContext('2d');
    const el = (id) => document.getElementById(id);
    window.frame = ({ values = {}, clicks = [], n = 1, save = true }) => {
      for (const id of clicks) el(id).click();
      for (const [id, v] of Object.entries(values)) {
        el(id).value = v;
        el(id).dispatchEvent(new Event('input'));
      }
      now ??= performance.now();
      for (let i = 0; i < n; i++) {
        now += 1000 / 60;
        const pending = callbacks;
        callbacks = [];
        pending.forEach((fn) => fn(now));
      }
      if (!save) return;
      const model = document.querySelector('canvas');
      const bg = g.createLinearGradient(0, 0, 0, 680);
      bg.addColorStop(0, '#f8f6ff');
      bg.addColorStop(1, '#ebe9ff');
      g.fillStyle = bg;
      g.fillRect(0, 0, 800, 680);
      g.drawImage(model, Math.round((800 - model.width) / 2), 0);
      return canvas.toDataURL().split(',')[1];
    };
  });
  await page.goto(pathToFileURL(join(dir, 'FaceSpring.html')).href);
  await page.waitForFunction(() => document.querySelector('#status').textContent === '', null, {
    polling: 50,
    timeout: 20000,
  });
  const frame = async (opts) => {
    const data = await page.evaluate((o) => window.frame(o), opts);
    if (data) return Buffer.from(data, 'base64');
  };
  const neutral = await frame({ clicks: ['auto'], n: 3 });
  const turn = { yaw: 31, pitch: 8, roll: 5 };
  const delayed = await frame({ values: turn, n: 2 });
  const paused = await frame({ clicks: ['pause'] });
  // WebGL can round a few antialiased samples differently on repeated draws.
  // Check every channel, and bound the total change as well as the peak.
  // bob-spring.test.js checks the paused bend vectors exactly.
  const before = PNG.sync.read(paused).data;
  const after = PNG.sync.read(await frame({ n: 4 })).data;
  assert.equal(before.length, after.length);
  let drift = 0;
  for (let i = 0; i < before.length; i++) {
    const delta = Math.abs(before[i] - after[i]);
    assert.ok(delta <= 8, 'pause advances sway');
    drift += delta;
  }
  assert.ok(drift < 512, 'paused frame drifted');
  const rebound = await frame({ clicks: ['pause'], n: 6 });
  const settled = await frame({ n: 84 });
  const rigid = await frame({ values: { hairSwing: 0 } });
  const region = (png, y0, y1) => {
    const { data, width } = PNG.sync.read(png);
    return data.subarray(y0 * width * 4, y1 * width * 4);
  };
  const changes = (a, b, y0, y1) => {
    const x = region(a, y0, y1),
      y = region(b, y0, y1);
    let total = 0;
    for (let j = 0; j < x.length; j += 4) if (Math.abs(x[j] - y[j]) > 8) total++;
    return total;
  };
  const counts = [delayed, rebound, settled].map((buf) => changes(buf, rigid, 140, 355));
  console.log('Hair pixels differing from rigid pose at 33, 133 and 1533 ms', counts);
  assert.ok(counts[0] > 500 && counts[1] > 100 && counts[2] < 30);
  assert.ok(changes(delayed, rigid, 0, 70) < 100, 'crown drift');
  const still = await frame({ clicks: ['reset', 'auto'], n: 3 });
  assert.ok(changes(neutral, still, 0, 680) < 20);
  for (const [name, png] of Object.entries({ delayed, rebound, settled, rigid }))
    writeFileSync(join(captures, name + '.png'), png);
  if (process.argv.includes('--frames')) {
    for (let i = 0; i < 120; i++) {
      const s = Math.min(1, Math.max(0, (i - 5) / 10)),
        t = Math.min(1, Math.max(0, (i - 32) / 13));
      const d = s * s * (3 - 2 * s) - 2 * t * t * (3 - 2 * t);
      const r = Math.min(1, Math.max(0, (i - 60) / 12));
      const h = d + r * r * (3 - 2 * r);
      const values = {
        yaw: Math.round(33 * h),
        pitch: Math.round(-9 * h),
        roll: Math.round(-8 * h),
      };
      const png = await frame({
        values,
        clicks: i === 78 ? ['shake'] : i === 48 ? ['blink'] : [],
        n: 2,
      });
      writeFileSync(join(captures, 'frame' + String(i).padStart(3, '0') + '.png'), png);
    }
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
