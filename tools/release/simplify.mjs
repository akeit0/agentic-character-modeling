// One indexed primitive. Keep the original vertex data and attribute seams.
import { MeshoptSimplifier as optimizer } from 'three/addons/libs/meshopt_simplifier.module.js';
import { readFileSync } from 'node:fs';
await optimizer.ready;
const bytes = readFileSync(0);
const {buffer,byteOffset} = bytes;
const [vertices, target] = new Uint32Array(buffer,byteOffset,2);
const points = new Float32Array(buffer,byteOffset+8,vertices*3);
const normals = new Float32Array(buffer,byteOffset+8+vertices*12,vertices*3);
const locks = new Uint8Array(new Uint32Array(buffer,byteOffset+8+vertices*24,vertices));
const faces = new Uint32Array(buffer,byteOffset+8+vertices*28,(bytes.length-8-vertices*28)/4);
const [indices] = optimizer.simplifyWithAttributes(faces,points,3,normals,3,[.026,.026,.026],locks,target*3,.018,['LockBorder','RegularizeLight']);
process.stdout.write(Buffer.from(indices.buffer,indices.byteOffset,indices.byteLength));
