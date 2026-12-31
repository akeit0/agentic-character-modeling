// Exercise the offline editor with no network. Run after survey or plan.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const folder = resolve(process.argv[2]);
const browser = await chromium.launch().catch(() => chromium.launch({channel:'msedge'}));
try {
  const page = await browser.newPage({viewport:{width:1220,height:960}});
  const errors = [];
  page.on('pageerror', e=>errors.push(e.message));
  await page.goto(pathToFileURL(resolve(folder,'edit.html')).href);
  const field=page.locator('#data');
  const start=JSON.parse(readFileSync(resolve(folder,'design.json'),'utf8'));
  assert.deepEqual(JSON.parse(await field.inputValue()),start);
  const box=await page.locator('canvas').boundingBox();
  const [x,y]=start.proportions.jaw[0];
  await page.mouse.move(box.x+320+x,box.y+80+y);
  await page.mouse.down();
  await page.mouse.move(box.x+320+x,box.y+74+y,{steps:5});
  await page.mouse.up();
  const changed=JSON.parse(await field.inputValue());
  assert.equal(changed.proportions.jaw[0][1],y-6);
  await page.locator('#undo').click();
  assert.deepEqual(JSON.parse(await field.inputValue()),start);
  if(start.eyes){
    await page.selectOption('#mode','iris');
    const r=start.eyes.left.iris;
    const {origin:[ox,oy],scale}=JSON.parse(readFileSync(resolve(folder,'measurements.json'),'utf8'));
    const source=start.eyes.space==="source";
    const px=box.x+600+4*(source?(r[0]-ox)/scale:-r[0]);
    const py=box.y+4*((source?(r[1]-oy)/scale:r[1])-202);
    await page.mouse.move(px,py);
    await page.mouse.down();
    await page.mouse.move(px-12,py+4,{steps:4});
    await page.mouse.up();
    const edit=JSON.parse(await field.inputValue());
    assert.notEqual(edit.eyes.left.iris[0],r[0]);
    assert.deepEqual(edit.eyes.right,start.eyes.right);
    await page.locator('#undo').click();
    assert.deepEqual(JSON.parse(await field.inputValue()),start);
  }
  const [file]=await Promise.all([page.waitForEvent('download'),page.locator('#save').click()]);
  assert.deepEqual(JSON.parse(readFileSync(await file.path(),'utf8')),start);
  assert.deepEqual(errors,[]);
  console.log('Editor drag, undo, original file round trip OK');
} finally {
  await browser.close();
}
