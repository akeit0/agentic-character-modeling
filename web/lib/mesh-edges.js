// Only omit diagonals when the GLB explicitly certifies the two triangles.
// A topology check should never infer edge flow from coplanarity.
import { Vector3 } from 'three';

// GLB vertices are indexed. A shared position on a seam does not imply
// connection. Label by first vertex so the JS and Python inspectors agree.
export function componentLabels(f, n) {
  if (f.length % 3 || !Number.isInteger(n) || n < 0) throw Error('Incomplete triangle');
  const roots = Uint32Array.from({ length: n }, (_, i) => i);
  function root(v) {
    while (roots[v] !== v) {
      roots[v] = roots[roots[v]];
      v = roots[v];
    }
    return v;
  }
  for (let k = 0; k < f.length; k += 3) {
    const a = f[k],
      b = f[k + 1],
      c = f[k + 2];
    if (!(a >= 0 && a < n && b >= 0 && b < n && c >= 0 && c < n))
      throw Error('Out-of-range vertex');
    roots[root(b)] = roots[root(a)];
    roots[root(c)] = roots[root(a)];
  }
  const ids = new Int32Array(n).fill(-1);
  let count = 0;
  for (let k = 0; k < n; k++) {
    const v = root(k);
    if (ids[v] < 0) ids[v] = count++;
    ids[k] = ids[v];
  }
  return { ids, count };
}

export function pairCount(f, quadPairs) {
  // A fully paired mesh uses true. Mixed layouts give the number of
  // consecutive edit pairs before the remaining unpaired triangles.
  const count =
    quadPairs === true ? f.length / 6 : quadPairs == null || quadPairs === false ? 0 : quadPairs;
  if (!Number.isInteger(count) || count < 0 || count * 6 > f.length || quadPairs === 0)
    throw Error('Invalid quad pair count');

  return count;
}

export function checkedPairCount(f, quadPairs) {
  const count = pairCount(f, quadPairs);
  for (let i = 0; i < count * 6; i += 6) {
    if (
      f[i] !== f[i + 3] ||
      f[i + 2] !== f[i + 4] ||
      new Set([f[i], f[i + 1], f[i + 2], f[i + 5]]).size !== 4
    )
      throw Error('Invalid edit diagonal');
  }
  return count;
}

// A render overlay only needs the topology, not curvature or normal data.
// Check the diagonal and both corner pairs before hiding an edge.
export function wireIndex(f, quadPairs, vertexCount) {
  const count = checkedPairCount(f, quadPairs);
  const edges = new Set();
  const result = new Uint32Array(f.length * 2);
  let size = 0;
  for (let i = 0; i < f.length; i += 3) {
    for (let j = 0; j < 3; j++) {
      const side = i + j;
      if (i < count * 6 && (side % 6 === 2 || side % 6 === 3)) continue;
      const a = f[side],
        b = f[i + ((j + 1) % 3)];
      const key = Math.min(a, b) * vertexCount + Math.max(a, b);
      if (edges.has(key)) continue;
      edges.add(key);
      result[size++] = a;
      result[size++] = b;
    }
  }
  return result.slice(0, size);
}

export function inspectEdges(part, graph) {
  const { p, f, quadPairs } = part;
  const n = p.length / 3;
  const valence = new Uint32Array(n),
    incident = new Uint32Array(n);
  const { neighbor, rim } = graph;
  const index = new Uint32Array(f.length * 2);
  let end = 0;
  const count = pairCount(f, quadPairs);
  const diagonals = count ? new Uint32Array(count * 2) : null;
  const a = new Vector3(),
    b = new Vector3(),
    c = new Vector3(),
    d = new Vector3(),
    s = new Vector3(),
    t = new Vector3(),
    w = new Vector3(),
    v = new Vector3();

  const ratios = new Float64Array(f.length / 3);
  let invalid = 0,
    elongated = 0,
    worst = 0;
  for (let i = 0; i < f.length; i += 3) {
    a.fromArray(p, 3 * f[i]);
    b.fromArray(p, 3 * f[i + 1]);
    c.fromArray(p, 3 * f[i + 2]);
    const m = Math.max(a.distanceToSquared(b), b.distanceToSquared(c), a.distanceToSquared(c));
    const h = s.subVectors(b, a).cross(t.subVectors(c, a)).length();
    const ratio = m / Math.max(1e-12, h);
    ratios[i / 3] = ratio;
    if (ratio > 10) elongated++;
    if (ratio > ratios[worst]) worst = i / 3;
    if (i < 6 * count && i % 6 === 0) {
      if (
        f[i] !== f[i + 3] ||
        f[i + 2] !== f[i + 4] ||
        neighbor[i + 2] !== i + 3 ||
        f[i + 1] === f[i + 5]
      )
        throw Error('Invalid edit diagonal');
      diagonals[i / 3] = f[i];
      diagonals[i / 3 + 1] = f[i + 2];
      d.fromArray(p, 3 * f[i + 5]);
      // All four corner orientations in the plane of the two diagonals.
      v.subVectors(c, a).cross(t.subVectors(d, b));
      if (
        s.dot(v) <= 0 ||
        s.dot(t.subVectors(d, c).cross(w.subVectors(a, c))) <= 0 ||
        s.subVectors(c, b).cross(t.subVectors(d, b)).dot(v) <= 0 ||
        s.subVectors(d, c).cross(t.subVectors(a, c)).dot(v) <= 0 ||
        s.subVectors(a, d).cross(t.subVectors(b, d)).dot(v) <= 0
      )
        invalid++;
    }
    for (let j = i; j < i + 3; j++) {
      incident[f[j]]++;
      const k = neighbor[j];
      if (k >= 0 && k < j) continue;
      if (j < 6 * count && j % 6 === 2) continue;
      const x = f[j],
        y = f[j === i + 2 ? i : j + 1];
      valence[x]++;
      valence[y]++;
      index[end++] = x;
      index[end++] = y;
    }
  }
  let irregular = 0;
  const histogram = {};
  for (let i = 0; i < n; i++) {
    if (valence[i] !== (quadPairs ? 4 : 6) && !rim[i]) irregular++;
    histogram[valence[i]] = (histogram[valence[i]] ?? 0) + 1;
  }
  const max = (a) => a.reduce((a, b) => Math.max(a, b), 0);
  const info = {
    edges: end / 2,
    quads: count,
    unpaired: f.length / 3 - 2 * count,
    invalid,
    irregular,
    degree: max(valence),
    histogram,
    incident: max(incident),
    elongated,
    maximum: ratios[worst],
    triangle: worst,
    p95: ratios.sort()[Math.floor(0.95 * ratios.length)],
  };
  return { info, index: index.subarray(0, end), diagonals, valence };
}
