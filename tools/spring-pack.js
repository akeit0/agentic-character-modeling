// Bundle one reviewed trial. Open the resulting file locally, no server needed.
import { writeSpring, digest } from './release/spring.mjs';
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { resolve, join } from 'node:path';
if (![4, 5].includes(process.argv.length)) throw Error('Expected character directory, high output directory and optional portrait export directory');
const root = resolve(process.argv[2]);
const folder = resolve(process.argv[3]);
const read = (path) => readFileSync(path, 'utf8');
const run = JSON.parse(read(join(folder, '..', 'run.json')));
const character = JSON.parse(read(join(root, 'character.json')));
if (run.status !== 'geometry-passed' || run.id !== character.id ||
    run.builds.high.head.sha256 !== digest(join(folder, 'head.glb')) ||
    Object.entries(run.inputs).some(([name, hash]) => digest(join(root, name)) !== hash))
  throw Error('Rebuild the head with these character inputs before packing.');
const { loops } = JSON.parse(read(join(folder, 'construction.json')));
const groom = join(folder, 'groom.glb');
const head = join(folder, 'head.glb');
let locks;
if (existsSync(groom)) {
  const manifest = JSON.parse(read(join(folder, 'groom.json')));
  if (manifest.head !== digest(head) || manifest.sha256 !== digest(groom) ||
      manifest.spec !== digest(join(root, 'bob.json')))
    throw Error('Rebuild the bob for this head before packing.');
  locks = manifest.paths.map(({ name, guide }) => ({ name, guide }));
}
const glb = readFileSync(existsSync(groom) ? groom : head).toString('base64');
const layers = ['iris', 'pupil', 'shine'].map((name) =>
  readFileSync(join(folder, name + '.png')).toString('base64'),
);
const { sheet: source } = JSON.parse(read(join(root, 'views.json')));
const sheet = readFileSync(join(root, source)).toString('base64');
await writeSpring(join(folder, 'FaceSpring.html'), { character, loops, glb, sheet, layers, locks });

if (process.argv[4]) {
  const release = resolve(process.argv[4]);
  const report = JSON.parse(read(join(release, 'report.json')));
  const sha256 = digest(join(release, 'portrait.glb'));
  if (!locks || report.sourceSHA256 !== digest(groom) || report.files.portrait.sha256 !== sha256)
    throw Error('Export this groom before publishing its controls.');
  const bytes = readFileSync(groom);
  const end = 20 + bytes.readUInt32LE(12);
  const doc = JSON.parse(bytes.subarray(20, end).toString());
  const image = doc.images.find(i => i.name === 'MobilePigment');
  const { byteOffset = 0, byteLength } = doc.bufferViews[image.bufferView];
  const start = end + 8 + byteOffset;
  const extra = join(release, 'spring');
  mkdirSync(extra);
  writeFileSync(join(extra, 'pigment.png'), bytes.subarray(start, start + byteLength));
  for (const name of ['iris', 'pupil', 'shine'])
    writeFileSync(join(extra, name + '.png'), readFileSync(join(folder, name + '.png')));
  const controls = {
    sha256, inputs: { ...run.inputs, 'bob.json': digest(join(root, 'bob.json')) },
    profile: doc.extras.portrait, bob: doc.nodes.find(n => n.name === 'Bob').extras,
    loops, locks,
  };
  writeFileSync(join(extra, 'controls.json'), JSON.stringify(controls) + '\n');
}
