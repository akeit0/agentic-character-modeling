/** Read the same triangles as the renderer, including every joint and shape key. */
import * as T from 'three';
import { normalSections, inspectSections } from './sections.js';

export function posed(part, array, factor = 1) {
  const v = new T.Vector3();
  for (let i = 0; i < array.length / 3; i++) {
    part
      .getVertexPosition(i, v)
      .applyMatrix4(part.matrixWorld)
      .multiplyScalar(factor)
      .toArray(array, 3 * i);
  }
  return array;
}

// A pair of adjacent triangles comes from one quad only in the prefix
// explicitly marked in glTF. A shared edge elsewhere may be significant.
export function edges(indices, pairs, count) {
  const edges = new Map();
  for (let k = 0; k < indices.length; k += 3) {
    const other = k + (k % 6 === 0 ? 3 : -3);
    const includes = (i) =>
      indices[other] === i || indices[other + 1] === i || indices[other + 2] === i;
    for (let i = 0; i < 3; i++) {
      const a = indices[k + i],
        b = indices[k + ((i + 1) % 3)];
      if (k < 6 * pairs && includes(a) && includes(b)) continue;
      edges.set(Math.min(a, b) * count + Math.max(a, b), [a, b]);
    }
  }
  return [...edges.values()].flat();
}

export function cage(part) {
  const g = new T.BufferGeometry();
  const n = part.geometry.attributes.position.count;
  const p = new T.BufferAttribute(new Float32Array(3 * n), 3);
  g.setAttribute('position', p);
  g.setIndex(edges(part.geometry.index.array, part.userData.quadPairs || 0, n));
  const material = new T.LineBasicMaterial({ color: 0x064448, transparent: true, opacity: 0.63 });
  const lines = new T.LineSegments(g, material);
  lines.frustumCulled = false;
  lines.renderOrder = 5;
  return {
    lines,
    refresh() {
      posed(part, p.array);
      p.needsUpdate = true;
    },
    dispose() {
      g.dispose();
      material.dispose();
    },
  };
}

export function relief(part, profile) {
  const n = part.geometry.attributes.position.count;
  const tall = (profile.marks.chin[1] - profile.marks.pupilL[1]) * profile.scale;
  const p = posed(part, new Float64Array(3 * n), 100 / tall);
  const cuts = normalSections(p, part.geometry.index.array);
  const report = inspectSections(cuts, { directions: 16 });
  const colors = new T.BufferAttribute(new Float32Array(3 * n), 3);
  const low = new T.Color(0xc8e7e1),
    mid = new T.Color(0xffd472),
    high = new T.Color(0xc92f32);
  const c = new T.Color();
  const original = part.geometry.getAttribute('color');
  const ray = new T.Raycaster(),
    v = new T.Vector3();
  function sample(ndc, camera, kind) {
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObject(part, false)[0];
    if (!hit) return null;
    let index,
      distance = Infinity;
    for (const i of [hit.face.a, hit.face.b, hit.face.c]) {
      const delta = part
        .getVertexPosition(i, v)
        .applyMatrix4(part.matrixWorld)
        .distanceToSquared(hit.point);
      if (delta < distance) {
        index = i;
        distance = delta;
      }
    }
    const row = report[kind];
    return {
      index,
      depth: row.depth[index],
      radius: row.radius[index],
      turn: row.turn[index],
      score: row.score[index],
      count: report.counts[index],
    };
  }
  function paint(kind) {
    if (!kind) {
      if (original) part.geometry.setAttribute('color', original);
      else part.geometry.deleteAttribute('color');
      return;
    }
    for (let i = 0; i < n; i++) {
      const a = report[kind].score[i];
      if (!report.counts[i]) c.set(0x939ca3);
      else if (a < 1) c.lerpColors(low, mid, a * a);
      else c.lerpColors(mid, high, Math.min(1, (a - 1) / 1.34));
      colors.setXYZ(i, c.r, c.g, c.b);
    }
    colors.needsUpdate = true;
    part.geometry.setAttribute('color', colors);
  }
  return { sample, paint, report };
}
