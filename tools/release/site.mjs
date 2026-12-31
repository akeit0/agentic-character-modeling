// Keep paths relative so the viewer also runs under a GitHub project URL.
import { publishSpring } from './spring.mjs';
import { build } from 'vite';
import { copyFileSync, mkdirSync } from 'node:fs';
import lighting from '../../lighting.json' with { type: 'json' };

await build({ base: './', publicDir: false });
for (const id of Object.keys(lighting)) {
  const dir = 'portraits/' + id;
  mkdirSync('dist/' + dir, { recursive: true });
  copyFileSync(dir + '/portrait.glb', 'dist/' + dir + '/portrait.glb');
}
await publishSpring('shizuku', 'dist/FaceSpring.html');
copyFileSync(new URL('../LICENSE', import.meta.resolve('three')), 'dist/three-license.txt');
