import { build } from 'vite';
import { resolve } from 'node:path';
import { readFileSync, writeFileSync } from 'node:fs';
const dir = resolve(process.env.OUTPUT_DIR || 'out');
const flow = JSON.parse(readFileSync(resolve(dir, 'flow.json'), 'utf8'));
const glb = readFileSync(resolve(dir, 'model.glb'));
const n = glb.readUInt32LE(12);
const doc = JSON.parse(glb.toString('utf8', 20, 20 + n));
const hair = doc.meshes.find(m => m.name === 'Fringe').primitives[0];
function bytes(i) {
  const a = doc.accessors[i], view = doc.bufferViews[a.bufferView];
  if (view.byteStride || a.sparse) throw new Error('Expected dense hair attributes');
  const start = n + 28 + (view.byteOffset ?? 0) + (a.byteOffset ?? 0);
  const width = a.componentType === 5123 ? 2 : 4;
  return glb.subarray(start,start+a.count*width*(a.type === 'VEC3'?3:1)).toString('base64');
}
// The export stores the outer surface first, then its lining and rim.
const index16 = doc.accessors[hair.indices].componentType === 5123;
const faceBytes = Buffer.from(bytes(hair.indices), 'base64');
const indices = index16 ? new Uint16Array(faceBytes.buffer, faceBytes.byteOffset, faceBytes.length / 2)
                        : new Uint32Array(faceBytes.buffer, faceBytes.byteOffset, faceBytes.length / 4);
const outer = indices.findIndex(i => i >= doc.accessors[hair.attributes.POSITION].count / 2);
if (outer <= 0 || outer % 3) throw new Error('Expected outer sheet before lining');
const data = {outer, p: bytes(hair.attributes.POSITION), f: faceBytes.toString('base64'), index16, paths:flow.paths,regions:flow.regions,colors:flow.colors,families:flow.families};
const result = await build({ configFile:false, logLevel:'error',build:{
  write:false,lib:{formats:['iife'],name:'Mass',entry:'tools/view/mass.js'},minify:true}});
const js = (Array.isArray(result) ? result[0] : result).output.find(x=>x.type==='chunk').code;
const license = readFileSync('node_modules/three/LICENSE','utf8');
const html = readFileSync('tools/view/mass.html','utf8').replace('<!-- bundle -->',()=>
  '<!-- Three.js\n'+license+'-->\n<script type="application/json" id="geometry">'+JSON.stringify(data)+
  '</script><script>'+js.replace(/<\/script/gi,'<\\/script')+'</script>');
writeFileSync(resolve(dir,'index.html'),html);
