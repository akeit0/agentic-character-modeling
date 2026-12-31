// Run after face-spring-bob.js on both builds. Crops are in the drawing's
// pixel coordinates. No per-model recentering or scaling of the features.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { PNG } from 'pngjs';
const [before, after] = process.argv.slice(2);
const sheet = PNG.sync.read(readFileSync('models/shizuku/reference/sheet.png'));
const camera = JSON.parse(readFileSync('models/shizuku/views.json')).views;
const bob = JSON.parse(readFileSync('models/shizuku/bob.json'));
camera.back = bob.back;
const boxes = [
  ['front', 'groom', bob.fit, 115, 158, 280, 150],
  ['reverse', 'turn', bob.check, 1483, 581, 140, 150],
];
function crop(dir, [key, file, order, x, y, w, h]) {
  const src = dir ? PNG.sync.read(readFileSync(join(dir, 'hair', file + '.png'))) : sheet;
  if (dir) {
    const crops = order.map((k) => camera[k].crop);
    const row = Math.max(...crops.map((c) => c[3] - c[1]));
    assert.equal(src.height, 2 * row);
    x +=
      crops.slice(0, order.indexOf(key)).reduce((a, c) => a + c[2] - c[0], 0) - camera[key].crop[0];
    y += row - camera[key].crop[1];
  }
  const out = new PNG({ width: w, height: h });
  PNG.bitblt(src, out, x, y, w, h, 0, 0);
  return (
    '<img width="' +
    w * 3 +
    '" src="data:image/png;base64,' +
    PNG.sync.write(out).toString('base64') +
    '">'
  );
}
const browser = await chromium.launch().catch(() => chromium.launch({ channel: 'msedge' }));
try {
  const page = await browser.newPage();
  const rows = [
    ['原画', null],
    ['修正前', before],
    ['修正後', after],
  ];
  await page.setContent(`<!doctype html><meta charset="utf-8"><style>
    body{background:#eeeafa;margin:0;width:max-content;color:#554677;font:bold 21px "Yu Gothic UI",sans-serif}
    article{display:grid;grid-template-columns:112px 840px 420px;gap:5px;align-items:center}
    span{text-align:center;padding:15px 0}</style><article>
    <span></span><span>正面</span><span>斜め 30°</span>
    ${rows.map(([title, dir]) => '<span>' + title + '</span>' + boxes.map((b) => crop(dir, b)).join('')).join('')}</article>`);
  await page.evaluate(() => Promise.all([...document.images].map((i) => i.decode())));
  await page.locator('body').screenshot({ path: join(after, 'eyes.png') });
} finally {
  await browser.close();
}
