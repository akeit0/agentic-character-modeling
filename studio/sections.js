// Exact plane cuts through indexed triangles. Coordinates are right handed
// with CCW winding. No exported normals, UVs, material or camera are used.
import { Vector3 } from 'three';

const next = (i) => (i % 3 === 2 ? i - 2 : i + 1);
const prev = (i) => (i % 3 === 0 ? i + 2 : i - 1);
const degrees = 180 / Math.PI;

function connectivity(p, f) {
  const n = p.length / 3;
  if (!Number.isInteger(n) || !n || f.length % 3 || !f.length || !p.every(Number.isFinite))
    throw Error('Expected finite positions and triangle indices');
  const head = new Int32Array(n).fill(-1),
    link = new Int32Array(f.length);
  const neighbor = new Int32Array(f.length).fill(-1);
  const normal = new Float64Array(n * 3),
    area = new Float64Array(n);
  const edge = new Map();
  const a = new Vector3(),
    b = new Vector3(),
    c = new Vector3();
  let degenerate = 0,
    flipped = 0,
    branched = 0;
  for (let i = 0; i < f.length; i += 3) {
    for (let j = i; j < i + 3; j++) {
      const k = f[j];
      if (!(Number.isInteger(k) && k >= 0 && k < n)) throw Error('Triangle index outside the mesh');
      link[j] = head[k];
      head[k] = j;
      const l = f[next(j)],
        key = Math.min(k, l) * n + Math.max(k, l);
      const other = edge.get(key);
      if (other == null) edge.set(key, j);
      else if (neighbor[other] !== -1) {
        const t = neighbor[other];
        if (t >= 0) neighbor[t] = -2;
        neighbor[other] = neighbor[j] = -2;
        branched++;
      } else {
        if (f[other] === k) flipped++;
        neighbor[other] = j;
        neighbor[j] = other;
      }
    }
    a.fromArray(p, 3 * f[i]);
    b.fromArray(p, 3 * f[i + 1]).sub(a);
    c.fromArray(p, 3 * f[i + 2]).sub(a);
    b.cross(c);
    const size = b.length();
    if (size < 1e-12) degenerate++;
    for (let j = i; j < i + 3; j++) {
      const k = f[j];
      normal[3 * k] += b.x;
      normal[3 * k + 1] += b.y;
      normal[3 * k + 2] += b.z;
      area[k] += size / 6;
    }
  }
  let boundary = 0,
    missing = 0;
  const rim = new Uint8Array(n);
  for (let j = 0; j < f.length; j++)
    if (neighbor[j] === -1) {
      boundary++;
      rim[f[j]] = rim[f[next(j)]] = 1;
    }
  for (let i = 0; i < n; i++) {
    a.fromArray(normal, 3 * i);
    if (!a.lengthSq()) missing++;
    a.normalize().toArray(normal, 3 * i);
  }
  return {
    head,
    link,
    neighbor,
    normal,
    area,
    rim,
    summary: {
      vertices: n,
      triangles: f.length / 3,
      boundary,
      flipped,
      branched,
      degenerate,
      missing,
    },
  };
}

// A fold one edge wide or an open rim may not admit two complete arcs.
// Inspect each shared edge too, using the signed dihedral of its two faces.
function folds(p, f, neighbor) {
  const n = p.length / 3;
  const dip = new Float32Array(n),
    crest = new Float32Array(n);
  const atDip = new Int32Array(n).fill(-1),
    atCrest = new Int32Array(n).fill(-1);
  const a = new Vector3(),
    b = new Vector3(),
    c = new Vector3(),
    d = new Vector3(),
    r = new Vector3();
  for (let j = 0; j < f.length; j++) {
    const k = neighbor[j];
    if (k <= j || f[j] !== f[next(k)]) continue;
    const x = f[j],
      y = f[next(j)];
    a.fromArray(p, x * 3);
    b.fromArray(p, y * 3)
      .sub(a)
      .normalize();
    c.fromArray(p, f[prev(j)] * 3).sub(a);
    d.fromArray(p, f[prev(k)] * 3).sub(a);
    c.crossVectors(b, c).normalize();
    d.cross(b).normalize();
    const turn = degrees * Math.atan2(r.crossVectors(d, c).dot(b), d.dot(c));
    const value = Math.abs(turn);
    const row = turn > 0 ? dip : crest,
      opposite = turn > 0 ? atDip : atCrest;
    if (row[x] < value) {
      row[x] = value;
      opposite[x] = y;
    }
    if (row[y] < value) {
      row[y] = value;
      opposite[y] = x;
    }
  }
  return { dip, crest, atDip, atCrest };
}

// At the central vertex the plane passes through the vertex itself.
// Find the cuts on the opposite edges of its incident triangles. Continue
// on that same surface, even in a narrow fold or near two touching lips.
export function normalSections(p, f) {
  const graph = connectivity(p, f);
  const { head, link, neighbor, normal } = graph;
  graph.folds = folds(p, f, neighbor);
  const origin = new Vector3(),
    N = new Vector3(),
    A = new Vector3(),
    B = new Vector3();
  const U = new Vector3(),
    V = new Vector3();
  const cache = new Int32Array(head.length),
    distances = new Float64Array(head.length);
  let token = 0,
    center = -1,
    pos,
    neg;
  function height(i) {
    if (cache[i] !== token) {
      cache[i] = token;
      const d =
        (p[3 * i] - origin.x) * V.x +
        (p[3 * i + 1] - origin.y) * V.y +
        (p[3 * i + 2] - origin.z) * V.z;
      // Resolve an exactly coplanar edge consistently on both faces.
      distances[i] = Math.abs(d) < 1e-11 ? 1e-11 : d;
    }
    return distances[i];
  }

  function start(i, angle) {
    if (i !== center) {
      center = i;
      origin.fromArray(p, 3 * i);
      N.fromArray(normal, 3 * i);
      if (Math.abs(N.y) < 0.88) A.set(N.z, 0, -N.x);
      else A.set(0, -N.z, N.y);
      A.normalize();
      B.crossVectors(N, A);
    }
    token++;
    U.copy(A).multiplyScalar(Math.cos(angle)).addScaledVector(B, Math.sin(angle));
    V.crossVectors(N, U);
    pos = neg = -1;
    let max = 0,
      min = 0;
    for (let k = head[i]; k >= 0; k = link[k]) {
      const e = next(k),
        a = f[e],
        b = f[prev(k)],
        da = height(a),
        db = height(b);
      if (Math.sign(da) === Math.sign(db)) continue;
      const t = da / (da - db);
      const x = p[3 * a] + (p[3 * b] - p[3 * a]) * t - origin.x;
      const y = p[3 * a + 1] + (p[3 * b + 1] - p[3 * a + 1]) * t - origin.y;
      const z = p[3 * a + 2] + (p[3 * b + 2] - p[3 * a + 2]) * t - origin.z;
      const h = x * U.x + y * U.y + z * U.z;
      if (h > max) {
        pos = e;
        max = h;
      }
      if (h < min) {
        neg = e;
        min = h;
      }
    }
  }

  function walk(e, radii, out, points) {
    const sign = e === pos ? 1 : -1;
    let s = 0,
      u = 0,
      v = 0,
      m = 0;
    for (let k = 0; e >= 0 && k < Math.min(2048, f.length / 3); k++) {
      const a = f[e],
        b = f[next(e)],
        d = height(a),
        t = d / (d - height(b));
      const x = p[3 * a] + (p[3 * b] - p[3 * a]) * t - origin.x;
      const y = p[3 * a + 1] + (p[3 * b + 1] - p[3 * a + 1]) * t - origin.y;
      const z = p[3 * a + 2] + (p[3 * b + 2] - p[3 * a + 2]) * t - origin.z;
      const h = x * U.x + y * U.y + z * U.z;
      const w = x * N.x + y * N.y + z * N.z;
      // Stop when the section turns back on itself. A long sample
      // across an ear must not circle the rim and measure its back.
      if ((h - u) * sign < -1e-8) break;
      const delta = Math.sqrt((h - u) ** 2 + (w - v) ** 2);
      while (m < radii.length && radii[m] <= s + delta) {
        const a = (radii[m] - s) / delta;
        out[2 * m] = u + a * (h - u);
        out[2 * m + 1] = v + a * (w - v);
        m++;
      }
      if (m === radii.length) {
        if (points) points.push([out[2 * m - 2], out[2 * m - 1]]);
        break;
      }
      if (points) points.push([h, w]);
      s += delta;
      u = h;
      v = w;
      const j = neighbor[e];
      if (j < 0 || f[prev(j)] === center) break;
      e = Math.sign(height(f[prev(j)])) === Math.sign(height(f[j])) ? next(j) : prev(j);
    }
    return m;
  }
  function profile(i, angle, extent) {
    start(i, angle);
    const x = [],
      y = [],
      q = new Float64Array(2);
    walk(neg, [extent], q, x);
    walk(pos, [extent], q, y);
    return {
      points: [...x.reverse(), [0, 0], ...y],
      tangent: U.toArray(),
      normal: N.toArray(),
      origin: origin.toArray(),
    };
  }
  function probe(i, angle, radii, left, right) {
    start(i, angle);
    if (neg < 0 || pos < 0) return 0;
    return Math.min(walk(neg, radii, left), walk(pos, radii, right));
  }
  return { graph, profile, probe };
}

// Lengths are percentages of the eye-to-chin distance. The turn between
// two chords of a circular arc is proportional to the sampled arc length.
// Compare r and 2r to distinguish a bend concentrated near the centre
// from the smooth curvature of e.g. a forehead. Keep the raw value too.
export const sectionDefaults = {
  directions: 8,
  step: 1.5,
  inward: { peak: [6, 6, 7, 9], bend: [8, 10, 14, 21], basin: [3.75, 4, 5, 7] },
  outward: { peak: [9, 9, 11, 14], bend: [14, 19, 25, 36] },
};
function layer(n) {
  return Object.fromEntries(
    ['score', 'angle', 'turn', 'concentration', 'depth', 'radius'].map((k) => [
      k,
      new Float32Array(n),
    ]),
  );
}
// Supplying indices remeasures only those centres. Their rays still cross the full mesh.
export function inspectSections(sections, settings = {}, indices = null) {
  const { directions, step, inward, outward } = { ...sectionDefaults, ...settings };
  const n = indices?.length ?? sections.graph.summary.vertices;
  const bands = inward.peak.length;
  for (const cfg of [inward, outward])
    for (const arr of [cfg.bend, cfg.peak])
      if (arr.length !== bands || !arr.every((v) => Number.isFinite(v) && v > 0))
        throw Error('Invalid angle limits');
  if (
    inward.basin &&
    (inward.basin.length !== bands || !inward.basin.every((v) => Number.isFinite(v) && v > 0))
  )
    throw Error('Invalid basin limits');
  if (
    !bands ||
    !(
      Number.isInteger(directions) &&
      directions > 0 &&
      directions <= 64 &&
      Number.isFinite(step) &&
      step > 0
    )
  )
    throw Error('Invalid scan density');
  const radii = Array.from({ length: bands + 1 }, (_, i) => step * 2 ** i);
  const left = new Float64Array(radii.length * 2),
    right = new Float64Array(radii.length * 2);
  const dip = layer(n),
    crest = layer(n),
    counts = new Uint8Array(n),
    covered = new Uint32Array(bands);
  const detail = Array.from({ length: bands }, () => ({
    dip: { ...layer(n), floor: new Float32Array(n), basin: new Float32Array(n) },
    crest: layer(n),
    count: new Uint8Array(n),
  }));
  for (let i = 0; i < n; i++) {
    let support = 0;
    for (let j = 0; j < directions; j++) {
      const angle = ((j + 0.173) * Math.PI) / directions;
      const length = sections.probe(indices ? indices[i] : i, angle, radii, left, right);
      if (length < 2) continue;
      counts[i]++;
      let last = 0;
      for (let k = 0; k < length; k++) {
        const a = 2 * k;
        const turn =
          degrees * (Math.atan2(left[a + 1], -left[a]) + Math.atan2(right[a + 1], right[a]));
        if (k > 0) {
          const band = k - 1;
          const sign = last > 0 ? 1 : -1;
          const limit = last > 0 ? inward : outward,
            row = last > 0 ? dip : crest;
          // Clip side lobes. An opposite bend away from the centre
          // cannot create a depression on a flat central interval.
          const sharp = Math.max(0, Math.min(Math.abs(last), sign * (2 * last - turn)));
          const score = Math.max(sharp / limit.peak[band], Math.abs(last) / limit.bend[band]);
          const exact = last > 0 ? detail[band].dip : detail[band].crest;
          const entry = detail[band];
          // A trough has a weak or opposite axis. A local bowl can be
          // shallower but bends inward along *every* measured section.
          entry.dip.floor[i] = entry.count[i] ? Math.min(entry.dip.floor[i], last) : last;
          entry.count[i]++;
          if (score > exact.score[i]) {
            exact.score[i] = score;
            exact.angle[i] = angle;
            exact.turn[i] = Math.abs(last);
            exact.concentration[i] = sharp;
            exact.radius[i] = radii[band];
            exact.depth[i] = Math.abs(
              (right[a - 2] * left[a - 1] - left[a - 2] * right[a - 1]) /
                Math.max(1e-10, Math.hypot(right[a - 2] - left[a - 2], right[a - 1] - left[a - 1])),
            );
          }
          if (score > row.score[i]) {
            row.score[i] = exact.score[i];
            row.angle[i] = exact.angle[i];
            row.turn[i] = exact.turn[i];
            row.concentration[i] = exact.concentration[i];
            row.depth[i] = exact.depth[i];
            row.radius[i] = exact.radius[i];
          }
        }
        last = turn;
      }
      support = Math.max(support, length - 1);
    }
    for (let k = 0; k < bands; k++) {
      const { dip: row, count } = detail[k];
      if (k < support) covered[k]++;
      if (count[i] !== directions || directions < 4 || row.floor[i] <= 0) {
        row.floor[i] = 0;
        continue;
      }
      if (!inward.basin) continue;
      row.basin[i] = row.floor[i] / inward.basin[k];
      if (row.basin[i] > row.score[i]) {
        row.score[i] = row.basin[i];
        if (row.score[i] > dip.score[i]) {
          for (const key of Object.keys(dip)) dip[key][i] = row[key][i];
        }
      }
    }
  }
  return {
    dip,
    crest,
    counts,
    detail,
    coverage: radii.slice(0, -1).map((radius, j) => ({ radius, vertices: covered[j] })),
  };
}
