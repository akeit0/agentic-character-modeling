import { build } from 'vite';
import { resolve } from 'node:path';
import { readFileSync, writeFileSync } from 'node:fs';
const folder = resolve(process.env.OUTPUT_DIR || 'out');
const name = process.argv[2] || 'Character';
const project = resolve(process.env.CHARACTER_ROOT || '.');
const out = await build({
  configFile: false,
  logLevel: 'error',
  resolve: { alias: { '@stage': resolve(project, 'studio/stage.js') }, dedupe: ['three'] },
  build: {
    write: false,
    lib: { formats: ['iife'], name: 'Portrait', entry: 'tools/view/viewer.js' },
    minify: true,
  },
});
const assets = (Array.isArray(out) ? out[0] : out).output;
const code = assets.find((x) => x.type === 'chunk').code;
const css = assets.find((x) => x.fileName.endsWith('.css'))?.source ?? '';
const html = readFileSync('tools/view/viewer.html', 'utf8');
const data = readFileSync(resolve(folder, name + '.glb')).toString('base64');
const licence = readFileSync('node_modules/three/LICENSE', 'utf8');
writeFileSync(
  resolve(folder, name + '.html'),
  html.replace(
    '<!-- bundle -->',
    () =>
      '<style>' + css + '</style><!-- Three.js\n' +
      licence +
      '-->\n<script id="asset" type="application/octet-stream">' +
      data +
      '</script>\n<script>' +
      code.replace(/<\/script/gi, '<\\/script') +
      '</script>',
  ),
);
