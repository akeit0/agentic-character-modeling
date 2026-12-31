import { chromium } from 'playwright';
import { writeFileSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const dir = resolve(process.env.OUTPUT_DIR || 'out');
const name = process.argv[2] || 'Character';
const options = { args: ['--enable-unsafe-swiftshader'] };
const browser = await chromium
  .launch(options)
  .catch(() => chromium.launch({ ...options, channel: 'msedge' }));
try {
  const page = await browser.newPage({ viewport: { width: 1120, height: 820 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      errors.push(msg.text());
      console.error(msg.text().slice(0, 400));
    }
  });
  await page.goto(pathToFileURL(resolve(dir, name + '.html')).href);
  await page.waitForFunction(() => window.capture !== undefined, null, { timeout: 30000 });
  await page.waitForTimeout(700);
  if (name === 'Character') await page.screenshot({ path: resolve(dir, 'viewer.png') });
  const views = process.argv[3]
    ? JSON.parse(readFileSync(process.argv[3], 'utf8'))
    : {
        front: {},
        side: { yaw: 90 },
        rear: { yaw: 180 },
        oblique: { yaw: -42 },
        bare: { layer: 'face' },
        skin: { mode: 'clay', layer: 'skin', yaw: 36 },
      };
  for (const [key, v] of Object.entries(views)) {
    const result = await page.evaluate((v) => window.capture({ background: '#f5f1e9', ...v }), v);
    writeFileSync(resolve(dir, name + '-' + key + '.png'), Buffer.from(result, 'base64'));
  }
  if (errors.length) throw Error(errors[0]);
} finally {
  await browser.close();
}
