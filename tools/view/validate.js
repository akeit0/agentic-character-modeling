import validator from 'gltf-validator';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const dir = resolve(process.env.OUTPUT_DIR || 'out');
const name = process.argv[2] || 'Character';
const bytes = new Uint8Array(readFileSync(resolve(dir, name + '.glb')));
const result = await validator.validateBytes(bytes);
writeFileSync(resolve(dir, name === 'Character' ? 'validation.json' : name + '-validation.json'), JSON.stringify(result, null, 2));
if (result.issues.numErrors || result.issues.numWarnings)
  throw Error(JSON.stringify(result.issues));
