// Run after tools/spring-pack.js with the same high/ directory.
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { pathToFileURL } from 'node:url';
import { resolve, join } from 'node:path';
import { PNG } from 'pngjs';

const dir = resolve(process.argv[2]);
const opts = { args: ['--enable-unsafe-swiftshader'] };
const browser = await chromium
  .launch(opts)
  .catch(() => chromium.launch({ ...opts, channel: 'msedge' }));
try {
  const page = await browser.newPage({ viewport: { width: 1260, height: 880 } });
  const errors = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text().slice(-800));
  });
  page.on('pageerror', (m) => errors.push(m.message));
  await page.goto(pathToFileURL(join(dir, 'FaceSpring.html')).href);
  assert.equal(await page.title(), 'Face Spring ・ 雫（しずく） · Agentic Character Modeling');
  assert.equal(await page.textContent('#characterName'), '雫');
  await page.waitForFunction(
    () => document.getElementById('timing').textContent.includes('FPS'),
    null,
    { timeout: 15000 },
  );
  const shot = (name) => page.screenshot({ path: join(dir, name + '.png') });
  await page.waitForTimeout(1300);
  console.log(await page.locator('#timing').textContent());
  await page.locator('#auto').uncheck();
  await shot('spring');
  const hair = page.locator('#hair');
  const hasHair = await hair.isVisible();
  if (hasHair) await hair.click();
  const preset = (i) => page.locator('#presets button').nth(i).click();
  const setValue = (name, v) =>
    page.locator('#' + name).evaluate((el, v) => {
      el.value = String(v);
      el.dispatchEvent(new Event('input'));
    }, v);
  await preset(5);
  await setValue('size', 0.92);
  await setValue('air', 0.63);
  if (hasHair) await setValue('hairSwing', 1.35);
  await page.locator('#stickers').uncheck();
  const download = page.waitForEvent('download');
  await page.click('#save');
  const saved = await download;
  assert.equal(saved.suggestedFilename(), 'shizuku-spring.json');
  const settings = await saved.path();
  await page.click('#reset');
  if (hasHair) assert.equal(await hair.getAttribute('aria-pressed'), 'true');
  assert.equal(await page.inputValue('#size'), '1');
  assert.equal(await page.inputValue('#air'), '0');
  assert.equal(await page.isChecked('#stickers'), true);
  await page.setInputFiles('#load', settings);
  await page.waitForFunction(() => document.querySelector('#size').value === '0.92');
  assert.equal(await page.locator('#presets button.active').textContent(), 'てへ');
  assert.equal(await page.isChecked('#auto'), false);
  assert.equal(await page.isChecked('#stickers'), false);
  assert.equal(await page.inputValue('#air'), '0.63');
  if (hasHair) assert.equal(await page.inputValue('#hairSwing'), '1.35');
  if (hasHair) assert.equal(await hair.getAttribute('aria-pressed'), 'false');
  const { readFileSync } = await import('node:fs');
  const legacy = JSON.parse(readFileSync(settings, 'utf8'));
  delete legacy.stickers;
  delete legacy.hair;
  delete legacy.state.air;
  delete legacy.state.hairSwing;
  await page.click('#reset');
  await page.setInputFiles('#load', {
    name: 'legacy.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(legacy)),
  });
  await page.waitForFunction(() => document.querySelector('#size').value === '0.92');
  assert.equal(await page.inputValue('#air'), '0');
  assert.equal(await page.isChecked('#stickers'), false);
  if (hasHair) assert.equal(await hair.getAttribute('aria-pressed'), 'true');
  if (hasHair) assert.equal(await page.inputValue('#hairSwing'), '1');
  await page.click('#reset');
  await page.locator('#auto').uncheck();
  if (hasHair) await hair.click();

  await page.click('#spring');
  // Settled presets on the actual canvas. Render each once without inertia.
  const gallery = new PNG({ width: 3 * 618, height: 3 * 470 });
  const clip = { x: 149, y: 322, width: 618, height: 470 };
  const frames = new Set();
  for (let i = 0; i < 9; i++) {
    await preset(i);
    await page.waitForTimeout(350);
    const png = await page.screenshot({ clip });
    frames.add(png.toString('base64'));
    PNG.bitblt(PNG.sync.read(png), gallery, 0, 0, 618, 470, (i % 3) * 618, Math.floor(i / 3) * 470);
  }
  assert.equal(frames.size, 9);
  const { writeFileSync } = await import('node:fs');
  writeFileSync(join(dir, 'expressions.png'), PNG.sync.write(gallery));
  const canvas = await page.locator('canvas').boundingBox();
  for (const mood of [0, 1]) {
    await preset(mood);
    const views = new PNG({ width: 3 * clip.width, height: 2 * clip.height });
    for (const [i, yaw] of [-25, -45, -65, 25, 45, 65].entries()) {
      await page.click('#front');
      await page.mouse.move(430, 430);
      await page.mouse.down({ button: 'right' });
      await page.mouse.move(430 - (yaw * canvas.width) / 240, 430);
      await page.mouse.up({ button: 'right' });
      await page.waitForTimeout(110);
      const capture = PNG.sync.read(await page.screenshot({ clip }));
      PNG.bitblt(
        capture,
        views,
        0,
        0,
        clip.width,
        clip.height,
        (i % 3) * clip.width,
        Math.floor(i / 3) * clip.height,
      );
    }
    writeFileSync(join(dir, mood ? 'laugh-turn.png' : 'turn.png'), PNG.sync.write(views));
  }
  await page.click('#front');
  await preset(0);
  await page.click('#spring');

  await page.mouse.move(430, 430);
  await page.mouse.down();
  await page.mouse.move(675, 455, { steps: 6 });
  await page.mouse.up();
  await page.waitForTimeout(700);
  await shot('angle');
  await page.click('[data-mode=poke]');
  await page.click('#depth');
  await page.mouse.move(482, 635);
  await page.mouse.down();
  await page.mouse.move(482, 568, { steps: 5 });
  await shot('depth');
  await page.mouse.up();
  await page.click('#pull');
  await page.click('#front');
  await page.click('#blink');
  await page.click('#shake');
  await page.click('[data-mode=poke]');
  await page.mouse.move(326, 600);
  await page.mouse.down();
  await page.mouse.move(326, 545, { steps: 6 });
  await page.mouse.up();
  await page.click('#reset');
  await page.locator('#auto').uncheck();
  await page.click('summary:text("顔の向き")');
  for (const label of ['aa', 'ih', 'ou', 'ee', 'oh', '']) {
    await page.selectOption('#speech', label);
    await page.waitForTimeout(130);
  }
  await page.click('#pause');
  await page.setViewportSize({ width: 390, height: 840 });
  assert.ok(await page.isVisible('#characterName'));
  await page.waitForTimeout(350);
  await shot('phone');
  await page.click('[data-mode=poke]');
  await page.click('#depth');
  await shot('phone-depth');
  await page.setViewportSize({ width: 320, height: 740 });
  const fitsHeader = await page.locator('header').evaluate((header) =>
    [...header.querySelectorAll('.brand, nav button, .load')].every(
      (el) => el.offsetHeight <= 38 && el.getBoundingClientRect().right <= innerWidth,
    ),
  );
  assert.ok(fitsHeader, 'Name and controls should fit the narrow header');
  assert.deepEqual(errors, []);
  console.log('OK - nine poses, settings, drag, blink, nod, vowels, mobile layout');
} finally {
  await browser.close();
}
