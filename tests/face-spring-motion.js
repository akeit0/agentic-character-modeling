// Measure the rendered face on consecutive frames, including while holding a pointer.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { resolve, join } from 'node:path';
const dir = resolve(process.argv[2]);
const opts = { args: ['--enable-unsafe-swiftshader'] };
const browser = await chromium
  .launch(opts)
  .catch(() => chromium.launch({ ...opts, channel: 'msedge' }));
try {
  const page = await browser.newPage({ viewport: { width: 1260, height: 880 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text().slice(-700));
  });
  await page.addInitScript(() => {
    let previous,
      queue = [],
      time;
    const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
    window.requestAnimationFrame = (fn) => queue.push(fn);
    window.advance = (n = 1) => {
      const canvas = document.querySelector('canvas');
      time ??= performance.now() + 150;
      for (let i = 0; i < n; i++) {
        time += 1000 / 60;
        const callbacks = queue;
        queue = [];
        callbacks.forEach((fn) => fn(time));
      }
      ctx.canvas.width = canvas.width;
      ctx.canvas.height = canvas.height;
      ctx.drawImage(canvas, 0, 0);
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const pixel = (x, y) => 4 * (x + canvas.width * y);
      // Count bright sclera or cyan/blue iris in the centre of each eye.
      const eyes = [327, 588].map((cx) => {
        let count = 0;
        for (let y = 392; y < 526; y++)
          for (let x = cx - 65; x < cx + 65; x++) {
            const k = pixel(x, y);
            if (data[k + 1] >= 172 && data[k + 2] >= 249) count++;
          }
        return count;
      });
      // Meet the outline moving from the under-eye skin towards the ear.
      const outline = (height, samples = 16) =>
        [-1, 1].map((sign) => {
          let sum = 0;
          for (let y = height; y < height + samples * 3; y += 3) {
            let d = 90;
            while (d < 316 && data[pixel(458 + sign * d, y) + 1] > 165) d++;
            sum += d;
          }
          return sum / samples;
        });
      const edges = outline(569),
        outer = outline(524);
      const arc = [535, 565, 599].map((y) => outline(y, 3));
      let left = 520,
        right = 395,
        sumY = 0,
        count = 0;
      for (let y = 540; y < 634; y++)
        for (let x = 395; x <= 520; x++) {
          const k = pixel(x, y);
          if (data[k + 1] < 178 && data[k] > 120 && data[k + 2] > 110) {
            left = Math.min(x, left);
            right = Math.max(x, right);
            sumY += y;
            count++;
          }
        }
      const mouth = { left, right, width: right - left, y: sumY / count };
      let moment = 0,
        ink = 0;
      for (let y = 387; y < 530; y++)
        for (let x = 567; x < 606; x++) {
          if (data[pixel(x, y) + 1] < 150) {
            moment += y;
            ink++;
          }
        }
      // Compare identical poses with the sticker layer toggled. Measuring
      // the pixel difference avoids assumptions about a particular palette.
      let changed = 0,
        centroid = 0;
      if (previous)
        for (let y = 532; y < 632; y++)
          for (let x = 236; x < 420; x++) {
            const k = pixel(x, y);
            if (Math.abs(data[k + 1] - previous[k + 1]) > 12) {
              changed++;
              centroid += x;
            }
          }
      previous = data;
      // At an 83 degree yaw, follow the visible nose tip from the background.
      let nose = 0;
      for (let y = 542; y < 554; y++) {
        let x = 160;
        while (x < 315 && data[pixel(x, y) + 3] < 128) x++;
        nose += x / 12;
      }
      return {
        eyes,
        edges,
        outer,
        arc,
        mouth,
        nose,
        changed,
        markX: centroid / changed,
        lashY: moment / ink,
      };
    };
  });
  await page.goto(pathToFileURL(join(dir, 'FaceSpring.html')).href);
  await page.waitForFunction(() => document.querySelector('#status').textContent === '', null, {
    polling: 50,
    timeout: 15000,
  });
  const step = (n = 1) => page.evaluate((n) => window.advance(n), n);
  const click = (selector) => page.evaluate((s) => document.querySelector(s).click(), selector);
  const preset = (i) => click('#presets button:nth-child(' + (i + 1) + ')');
  const set = (id, value) =>
    page.evaluate(
      ([id, value]) => {
        const range = document.getElementById(id);
        range.value = value;
        range.dispatchEvent(new Event('input'));
      },
      [id, value],
    );
  // This test measures the original face camera in pixels.
  if (await page.locator('#hair').isVisible()) await click('#hair');
  await click('#auto');
  await step(3);
  await click('#stickers');
  const rest = await step(3);
  assert.ok(rest.changed > 100, 'sticker toggle did not change pigment');
  await click('#inflate');
  const inhaled = await step(33);
  const exhaled = await step(88);
  await set('air', 1);
  const inflated = await step(55);
  console.log('air', rest.edges, inhaled.edges, exhaled.edges, inflated.edges);
  for (const i of [0, 1]) {
    assert.ok(inhaled.edges[i] > rest.edges[i] + 20 && inflated.edges[i] > rest.edges[i] + 20);
    assert.ok(Math.abs(exhaled.edges[i] - rest.edges[i]) < 1);
    assert.ok(Math.abs(inflated.eyes[i] - rest.eyes[i]) < 15);
  }
  assert.equal(inflated.mouth.width, rest.mouth.width);
  await set('air', 0);
  await step(60);
  await preset(8);
  const pout = await step(55);
  // The previous puff had a straight side from the lower eyelid to the
  // mouth. The middle must extend beyond both ends of the cheek arc.
  for (const frame of [inhaled, inflated, pout]) {
    const [upper, peak, lower] = frame.arc;
    for (const i of [0, 1]) {
      assert.ok(
        peak[i] > upper[i] + 4 && peak[i] > lower[i] + 4,
        'rounded cheek outline ' + JSON.stringify(frame.arc),
      );
    }
  }
  assert.equal(await page.inputValue('#air'), '0');
  await preset(0);
  const deflated = await step(60);
  assert.ok(
    deflated.edges.every((d, i) => Math.abs(d - rest.edges[i]) < 1),
    'pout release',
  );
  await click('[data-mode="poke"]');
  await page.mouse.move(310, 641);
  await page.mouse.down();
  await page.mouse.move(238, 641);
  const horizontal = await step(14);
  const shot = (name) =>
    page.screenshot({
      path: join(dir, name + '.png'),
      clip: { x: 125, y: 334, width: 665, height: 457 },
    });
  await shot('cheek-horizontal');
  await click('#stickers');
  const shifted = await step();
  await shot('stickers-pull');
  assert.ok(
    shifted.changed > 100 && shifted.markX < rest.markX - 15,
    'the stickers should follow the cheek',
  );
  await click('#stickers');
  await page.mouse.move(310, 716);
  const vertical = await step(18);
  await shot('cheek-vertical');
  await page.mouse.up();
  const released = await step(60);
  console.log({ rest, horizontal, vertical, released });
  await click('#depth');
  await page.mouse.move(318, 642);
  await page.mouse.down();
  await page.mouse.move(318, 564);
  const puff = await step(2);
  await shot('cheek-out');
  await page.mouse.move(318, 714);
  const press = await step(2);
  await shot('cheek-in');
  await page.mouse.up();
  await click('#pull');
  console.log('depth, outward and inward', puff.edges, press.edges);
  assert.ok(puff.edges[0] > rest.edges[0] + 1 && press.edges[0] < rest.edges[0] - 1);
  const orbit = async (angle) => {
    const rect = await page.locator('canvas').boundingBox();
    await page.mouse.move(570, 440);
    await page.mouse.down({ button: 'right' });
    await page.mouse.move(570 - (rect.width * angle) / 240, 440);
    await page.mouse.up({ button: 'right' });
  };
  await orbit(83);
  const angled = await step(60);
  await page.mouse.move(350, 644);
  await page.mouse.down();
  await page.mouse.move(271, 644);
  const tug = await step(8);
  await shot('cheek-nose');
  await page.mouse.up();
  const settle = await step(60);
  console.log('nose silhouette', angled.nose, tug.nose, settle.nose);
  assert.ok(tug.nose < angled.nose - 1 && Math.abs(settle.nose - angled.nose) < 0.5);
  await orbit(-83);
  await step(2);
  const samples = [];
  for (const i of [6, 1, 5]) {
    await preset(0);
    await step(50);
    await preset(i);
    const counts = [];
    for (let f = 0; f < 26; f++) counts.push((await step()).eyes[1]);
    console.log(i, counts.join(','));
    samples.push(counts);
  }
  // The eye should remain sealed when transferring from wink to sleep
  // to laugh, including under strong secondary motion.
  await set('damping', 0.18);
  await set('lids', 2);
  for (const i of [6, 1, 6]) {
    await preset(i);
    for (let f = 0; f < 13; f++)
      assert.ok((await step()).eyes[1] < 10, 'gap during closed-to-closed transfer');
  }
  await click('#spring');
  await preset(0);
  await step(14);
  await set('transition', 0.5);
  await preset(6);
  const halfway = await step(10);
  assert.ok(
    halfway.eyes[1] > 900 && halfway.eyes[1] < 4800,
    'spring off must not skip a transition',
  );
  assert.ok((await step(10)).eyes[1] < 10);
  await page.mouse.move(603, 640);
  await page.mouse.down();
  await page.mouse.move(695, 640);
  const right = await step();
  assert.ok(
    right.edges[1] > rest.edges[1] + 3 &&
      Math.abs(right.edges[0] - rest.edges[0]) < 1 &&
      right.mouth.right > rest.mouth.right + 10,
    'right cheek without inertia',
  );
  await page.mouse.up();
  await click('#spring');
  await set('transition', 1);
  await set('lashes', 0);
  await set('speed', 0.65);
  // Compare lid ink motion with the same transition and lash tips disabled.
  const spread = [];
  for (const amount of [0, 2]) {
    await set('lids', amount);
    await preset(0);
    await step(60);
    await preset(6);
    await step(9);
    const positions = [];
    for (let f = 0; f < 12; f++) {
      const frame = await step();
      assert.ok(frame.eyes[1] < 10, 'lid bounce opened the aperture');
      positions.push(frame.lashY);
    }
    spread.push(Math.max(...positions) - Math.min(...positions));
  }
  console.log('closed lid motion in pixels, zero vs strong', spread);
  assert.ok(spread[0] < 0.2 && spread[1] > 2);
  // A slow blink still has one closed interval with the springs enabled.
  await preset(0);
  await step(50);
  await set('transition', 0.5);
  await click('#blink');
  const blink = [];
  for (let i = 0; i < 35; i++) blink.push((await step()).eyes[1] < 10);
  assert.ok(blink[12] && !blink[4] && !blink[30]);
  assert.equal(blink.filter((closed, i) => closed && !blink[i - 1]).length, 1);
  await set('left', 1);
  for (let i = 0; i < 25; i++) {
    const { eyes } = await step();
    assert.ok(eyes[1] < 10 && eyes[0] > 1500, 'manual wink reopened');
  }
  assert.deepEqual(errors, []);
  assert.ok(rest.eyes.every((n) => n > 1500));
  assert.ok(
    horizontal.edges[0] > rest.edges[0] + 3 && horizontal.outer[0] - rest.outer[0] < 3,
    'pull moves the lower cheek but fades near the ear',
  );
  assert.ok(
    horizontal.mouth.width > rest.mouth.width + 7 && horizontal.mouth.left < rest.mouth.left - 12,
    'the near corner travels farther and widens the mouth',
  );
  assert.ok(
    vertical.edges[0] > rest.edges[0] + 1 && vertical.mouth.y > rest.mouth.y + 4,
    'downward pull should move both cheek and lips',
  );
  assert.ok(
    Math.abs(released.mouth.left - rest.mouth.left) < 1 &&
      Math.abs(released.mouth.y - rest.mouth.y) < 1,
  );
  assert.ok(Math.abs(horizontal.edges[1] - rest.edges[1]) < 1, 'opposite cheek stays put');
  assert.ok(Math.abs(released.edges[0] - rest.edges[0]) < 1, 'release should settle');
  for (const counts of samples) {
    const shut = counts.findIndex((n) => n < 10);
    assert.ok(
      shut >= 0 && shut < 15 && counts.slice(shut).every((n) => n < 10),
      'closed eye reopened',
    );
  }
} finally {
  await browser.close();
}
