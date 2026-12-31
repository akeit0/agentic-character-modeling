import * as T from 'three';

// Restrict by the exported semantic part names. VRM previews have no
// required naming convention; never guess by material colour or index.
const tissue = new Set(['Skin', 'Face', 'Ears', 'Auricle', 'Throat', 'Shoulders']);
const features = new Set([
  'Kohl',
  'KohlL',
  'KohlR',
  'Lashes',
  'Sclera',
  'Iris',
  'IrisL',
  'IrisR',
  'CorneaL',
  'CorneaR',
  'Ink',
  'LowerLid',
  'Brows',
  'OverhangL',
  'OverhangR',
  'Tongue',
  'Dental',
  'Contact',
  'OralCavity',
  'Teeth',
  'Oral',
  'Mouth',
  'Lip',
  'Fold',
]);
const ink = new Set([
  'CorneaL',
  'CorneaR',
  'Lenses',
  'NoseInk',
  'ChinInk',
  'Return',
  'Flush',
  'Sheen',
  'RimLight',
  'OverhangL',
  'OverhangR',
]);

export const finishes = [
  'material',
  'opaque',
  'standard',
  'clay',
  'hair',
  'hair-parts',
  'stored',
  'facets',
  'recompute',
  'cage',
  'triangles',
];
export const layers = ['all', 'features', 'skin'];

export function showPart(name, layer, finish) {
  if (!['material', 'standard', 'opaque'].includes(finish) && ink.has(name)) return false;
  if (layer === 'features') return tissue.has(name) || features.has(name);
  return layer !== 'skin' || tissue.has(name);
}

// Pose positions, then sum the areas of the current triangles.
// Skinning a rest normal with the bones cannot capture the derivatives
// of skin weights or arbitrary combinations of facial shape keys.
export function posedGeometry(mesh) {
  const geom = new T.BufferGeometry();
  const src = mesh.geometry,
    attributes = src.attributes;
  const count = attributes.position.count;
  const p = new T.BufferAttribute(new Float32Array(3 * count), 3);
  p.setUsage(T.DynamicDrawUsage);
  geom.setAttribute('position', p);
  if (attributes.uv) geom.setAttribute('uv', attributes.uv.clone());
  // Own the index so unloading a preview does not discard a shared GPU buffer.
  if (src.index) geom.setIndex(src.index.clone());
  const targets = src.morphAttributes.position ?? [];
  const dense = (a) => a.isBufferAttribute && !a.normalized && a.itemSize === 3;
  const simple =
    dense(attributes.position) &&
    (!targets.length || (src.morphTargetsRelative && targets.every(dense)));
  const matrix = new T.Matrix4();
  const palette = mesh.isSkinnedMesh ? new Float64Array(mesh.skeleton.bones.length * 16) : null;
  let skin;
  if (palette && simple) {
    const ids = attributes.skinIndex,
      w = attributes.skinWeight;
    const n = count * 4;
    const offset = new Uint32Array(n),
      weight = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      offset[i] = ids.getComponent(i >> 2, i & 3) * 16;
      weight[i] = w.getComponent(i >> 2, i & 3);
    }
    skin = { offset, weight };
  }
  function pose() {
    const q = p.array;
    if (!simple) {
      const point = new T.Vector3();
      for (let i = 0; i < count; i++) mesh.getVertexPosition(i, point).toArray(q, 3 * i);
      return;
    }
    q.set(attributes.position.array);
    targets.forEach((target, i) => {
      const factor = mesh.morphTargetInfluences[i];
      if (!factor) return;
      const d = target.array;
      for (let j = 0; j < q.length; j++) q[j] += factor * d[j];
    });
    if (!skin) return;
    const { bones, boneInverses } = mesh.skeleton;
    for (let i = 0; i < bones.length; i++) {
      matrix
        .copy(mesh.bindMatrixInverse)
        .multiply(bones[i].matrixWorld)
        .multiply(boneInverses[i])
        .multiply(mesh.bindMatrix)
        .toArray(palette, i * 16);
    }
    const { offset, weight } = skin;
    for (let j = 0, k = 0; j < q.length; j += 3, k += 4) {
      const x = q[j],
        y = q[j + 1],
        z = q[j + 2];
      let a = 0,
        b = 0,
        c = 0;
      for (let l = k; l < k + 4; l++) {
        const w = weight[l];
        if (!w) continue;
        const i = offset[l];
        a += w * (palette[i] * x + palette[i + 4] * y + palette[i + 8] * z + palette[i + 12]);
        b += w * (palette[i + 1] * x + palette[i + 5] * y + palette[i + 9] * z + palette[i + 13]);
        c += w * (palette[i + 2] * x + palette[i + 6] * y + palette[i + 10] * z + palette[i + 14]);
      }
      q[j] = a;
      q[j + 1] = b;
      q[j + 2] = c;
    }
  }
  return {
    geom,
    update() {
      pose();
      p.needsUpdate = true;
      geom.computeVertexNormals();
      return geom;
    },
    dispose() {
      geom.dispose();
    },
  };
}
