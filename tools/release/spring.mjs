import { build } from 'vite';
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

const read = (path) => readFileSync(path,'utf8');
export const digest = (path) => createHash('sha256').update(readFileSync(path)).digest('hex');
export async function writeSpring(path, setup) {
  const out = await build({
    configFile: false,
    logLevel: 'error',
    resolve: { dedupe: ['three'] },
    build: {
      write: false,
      lib: { formats: ['iife'], name: 'SpringLab', entry: 'web/face-spring.js' },
    },
  });
  const code = (Array.isArray(out) ? out[0] : out).output.find((c) => c.type === 'chunk').code;
  const html = read('web/face-spring.html').replace(
    '<!-- bundle -->',
    () =>
      '<!-- ' +
      read('node_modules/three/LICENSE') +
      ' -->' +
      '<script type="application/json" id="setup">' +
      JSON.stringify(setup).replaceAll('<', '\\u003c') +
      '</script>' +
      '<script>' +
      code.replace(/<\/script/gi, '<\\/script') +
      '</script>',
  );
  writeFileSync(path, html);
}

// The release GLB already contains the complete geometry. Keep only the
// additional motion controls and pigment layers with its export fingerprint.
export async function publishSpring(id, path) {
  const folder = join('portraits', id);
  const root = join('models', id);
  const extra = join(folder, 'spring');
  const { sha256, inputs, ...setup } = JSON.parse(read(join(extra, 'controls.json')));
  const portrait = join(folder, 'portrait.glb');
  if (sha256 !== digest(portrait) ||
      Object.entries(inputs).some(([name, hash]) => digest(join(root, name)) !== hash))
    throw Error('Rebuild the spring controls for the current portrait and drawing.');
  const data = (file) => readFileSync(file).toString('base64');
  await writeSpring(path, {
    ...setup,
    character: JSON.parse(read(join(root, 'character.json'))),
    sheet: data(join(root, JSON.parse(read(join(root, 'views.json'))).sheet)),
    glb: data(portrait),
    layers: ['iris', 'pupil', 'shine'].map(name => data(join(extra, name + '.png'))),
    pigment: data(join(extra, 'pigment.png')),
  });
}
