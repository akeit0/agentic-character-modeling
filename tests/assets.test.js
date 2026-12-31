import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateBytes } from 'gltf-validator';

for (const base of ['assets/base','assets/botan','assets/fujisuzu','assets/baker']) {
  for (const q of ['compact','high']) {
    const file = base + '/' + q + '.glb';
    test(file,async () => {
      const bytes = await readFile(file);
      const { issues } = await validateBytes(new Uint8Array(bytes));
      assert.equal(issues.numErrors,0,JSON.stringify(issues.messages.slice(0,2)));
      assert.equal(issues.numWarnings,0);
    });
  }
}
