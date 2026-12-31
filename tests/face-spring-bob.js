// Compare the standalone viewer with registered sheet views, using the same
// orthographic projection for both the normal and lock-ID passes.
import assert from 'node:assert/strict';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';
import validator from 'gltf-validator';

const dir = resolve(process.argv[2]);
const folder = join(dir, 'hair');
mkdirSync(folder, { recursive: true });
const output = (name) => join(folder, name + '.png');
const data = (name) => JSON.parse(readFileSync(join('models/shizuku', name + '.json'), 'utf8'));
const { views } = data('views');
const { fit, check, back } = data('bob');
views.back = back;
const report = await validator.validateBytes(readFileSync(join(dir, 'groom.glb')));
writeFileSync(join(dir, 'groom-validation.json'), JSON.stringify(report, null, 2));
assert.equal(report.issues.numErrors, 0);
const opts = { args: ['--enable-unsafe-swiftshader'] };
const browser = await chromium
  .launch(opts)
  .catch(() => chromium.launch({ ...opts, channel: 'msedge' }));
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 745 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text().slice(-500));
  });
  await page.goto(pathToFileURL(join(dir, 'FaceSpring.html')).href);
  await page.waitForFunction(
    () => document.querySelector('#timing').textContent.includes('FPS'),
    null,
    { timeout: 20000 },
  );
  await page.locator('#auto').uncheck();
  assert.equal(await page.getAttribute('#hair', 'aria-pressed'), 'true');
  const sheet = await page.locator('#sheet').getAttribute('src');
  const box = await page.locator('canvas').boundingBox();
  const style = await page.addStyleTag({ content: 'section>div{display:none!important}' });
  let yaw = 0,
    pitch = 0;
  const aim = async (a, b = 0) => {
    const delta = ((a - yaw + 540) % 360) - 180;
    const x = delta > 0 ? box.width - 40 : 40;
    const y = box.y + box.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down({ button: 'right' });
    await page.mouse.move(x - (box.width * delta) / 240, y + (box.height * (b - pitch)) / 150);
    await page.mouse.up({ button: 'right' });
    yaw = a;
    pitch = b;
  };
  const shoot = async () => {
    await page.evaluate(
      () =>
        new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
        ),
    );
    return 'data:image/png;base64,' + (await page.screenshot({ clip: box })).toString('base64');
  };
  const figures = {},
    flow = {};
  for (const key of [...fit, ...check]) {
    await aim(views[key].yaw);
    figures[key] = await shoot();
    await page.keyboard.press('h');
    flow[key] = await shoot();
    assert.notEqual(flow[key], figures[key]);
    await page.keyboard.press('h');
  }
  const board = await browser.newPage();
  const tile = (src, w, h, x, y, k = 1) =>
    `<div style="position:relative;overflow:hidden;width:${w}px;height:${h}px"><img style="position:absolute;left:${x}px;top:${y}px;transform-origin:0 0;transform:scale(${k})" src="${src}"></div>`;
  async function layout(name, rows) {
    await board.setContent(
      '<!doctype html><style>body{margin:0;background:white;width:max-content}section{display:flex;justify-content:center}</style>' +
        rows.map((row) => '<section>' + row.join('') + '</section>').join(''),
    );
    await board.evaluate(() => Promise.all(Array.from(document.images, (x) => x.decode())));
    await board.locator('body').screenshot({ path: output(name) });
  }
  const compare = (key, source) => {
    const { scale, origin, crop, yaw } = views[key];
    const x = origin[0] - crop[0],
      y = origin[1] - crop[1];
    const w = crop[2] - crop[0],
      h = crop[3] - crop[1];
    const k = (565 * scale) / box.height;
    if (!source) return tile(sheet, w, h, -crop[0], -crop[1]);
    return tile(
      source[key],
      w,
      h,
      x + 20 * scale * Math.sin((yaw * Math.PI) / 180) - (box.width * k) / 2,
      y + 208 * scale - (box.height * k) / 2,
      k,
    );
  };
  const pairs = (keys) => [
    keys.map((key) => compare(key)),
    keys.map((key) => compare(key, figures)),
  ];
  await layout('groom', pairs(fit));
  await layout('flow', [
    fit.map((key) => compare(key, flow)),
    check.map((key) => compare(key, flow)),
  ]);
  await layout('turn', pairs(check));
  const focus = (src, x, y, w = 364, h = 326) =>
    tile(src, w, h, w / 2 - box.width / 2 - x, h / 2 - box.height / 2 - y);
  const extra = [];
  for (const [a, b] of [
    [135, 0],
    [10, 35],
    [-15, -42],
  ]) {
    await aim(a, b);
    extra.push(
      tile(await shoot(), 420, 422, 210 - box.width * 0.31, 211 - box.height * 0.31, 0.62),
    );
  }
  await layout('detail', [
    [focus(figures.front, 0, -108), focus(figures.angle, -160, 78), focus(figures.back, 0, 118)],
    extra,
  ]);
  await layout('front', [[focus(figures.front, 0, 0, 748, 660)]]);
  await style.evaluate((el) => el.remove());
  await page.click('#front');
  const expressions = [];
  for (const n of [1, 8, 5]) {
    await page.locator('#presets button').nth(n).click();
    await page.waitForTimeout(850);
    const hide = await page.addStyleTag({ content: 'section>div{display:none!important}' });
    expressions.push(
      tile(await shoot(), 420, 414, 210 - box.width * 0.3, 207 - box.height * 0.3, 0.6),
    );
    await hide.evaluate((el) => el.remove());
  }
  await layout('expressions', [expressions]);
  const motion = [];
  for (const yaw of [-45, 0, 45]) {
    await page.locator('#yaw').evaluate((el, value) => {
      el.value = value;
      el.dispatchEvent(new Event('input'));
    }, yaw);
    await page.waitForTimeout(600);
    const hide = await page.addStyleTag({ content: 'section>div{display:none!important}' });
    motion.push(tile(await shoot(), 420, 414, 210 - box.width * 0.3, 207 - box.height * 0.3, 0.6));
    await hide.evaluate((el) => el.remove());
  }
  await layout('motion', [motion]);
  await page.click('#reset');
  await page.locator('#auto').uncheck();
  await page.click('[data-mode=poke]');
  await page.addStyleTag({ content: 'section>div{display:none!important}' });
  await page.waitForTimeout(900);
  const pulls = [];
  for (const sign of [-1, 1]) {
    const x = box.x + box.width / 2 + sign * 91;
    const y = box.y + box.height / 2 + 168;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + sign * 66, y, { steps: 5 });
    pulls.push(focus(await shoot(), 0, 110, 526, 352));
    await page.mouse.up();
    await page.waitForTimeout(800);
  }
  await layout('pull', [pulls]);
  assert.deepEqual(errors, []);
  console.log(
    'GLB, sheet registration, lock colours, additional views and expressions captured.',
    report.issues.numWarnings,
    'GLB warnings',
  );
} finally {
  await browser.close();
}
