// The artist edits one cheek's terminators in head space. A texel holds
// distance to a drawn curve, not a final shade, light angle or photograph.
import * as T from 'three';
// Height is in eye-to-chin units. X is in half interpupillary distances.
// The first and last layer cover the whole face. Adjacent lights must
// keep the same ordering at every edit point.
export const layout = {
  heights: [-1.1, -0.6, -0.32, -0.12, 0.02, 0.18, 0.32, 0.46, 0.62, 0.79, 0.96, 1.1],
  terminators: [
    Array(12).fill(4.7),
    [3.3, 3.22, 3.05, 2.93, 2.87, 2.91, 2.82, 2.7, 2.58, 2.42, 2.28, 2.11],
    [2.2, 2.23, 2.04, 1.88, 1.82, 1.97, 2, 1.92, 1.78, 1.49, 1.21, 0.98],
    [0.98, 1.01, 1, 0.84, 0.67, 0.67, 0.78, 0.63, 0.52, 0.39, 0.28, 0.16],
    [0.14, 0.19, 0.16, 0.09, 0.04, -0.04, -0.09, -0.07, -0.06, -0.11, -0.18, -0.26],
    [-0.83, -0.8, -0.89, -1.04, -1.12, -0.96, -0.89, -0.86, -0.7, -0.46, -0.36, -0.29],
    [-1.96, -1.92, -1.85, -1.78, -1.72, -1.68, -1.54, -1.38, -1.2, -0.91, -0.68, -0.52],
    [-3.2, -3.13, -3.02, -2.92, -2.81, -2.68, -2.55, -2.41, -2.11, -1.9, -1.61, -1.32],
    Array(12).fill(-4.7),
  ],
};

const arc = 3.45; // approximately the visible half-head in eye half-widths
const vertical = 1.1;
const aspect = 2.5; // vertical scale of the canonical eye-to-chin interval

// Two passes of convex corner cutting round the handles, without ringing,
// moving an end point or letting an intermediate light overtake its neighbour.
// All layers share exactly the same increasing sequence of ordinate samples.
function round(points) {
  const out = [points[0]];
  for (let i = 1; i < points.length; ++i) {
    const a = points[i - 1],
      b = points[i];
    out.push(0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b);
  }
  out.push(points.at(-1));
  return out;
}
const fair = (points) => round(round(points));

// Exact signed Euclidean distance to each polyline, in canonical space.
// The same nine layers work across heads, expressions and levels of detail.
export function bakeShadows({ heights, terminators } = layout, w = 184, h = 136) {
  if (
    !Number.isSafeInteger(w) ||
    !Number.isSafeInteger(h) ||
    w < 2 ||
    h < 2 ||
    heights.length < 2 ||
    terminators.length < 3 ||
    heights[0] > -vertical ||
    heights.at(-1) < vertical ||
    heights.some((y, i) => !Number.isFinite(y) || (i > 0 && y <= heights[i - 1])) ||
    terminators.some(
      (r, i) =>
        r.length !== heights.length ||
        r.some(
          (x, j) =>
            !Number.isFinite(x) ||
            (i > 0 && x > terminators[i - 1][j]) ||
            (!i && x <= arc) ||
            (i === terminators.length - 1 && x >= -arc),
        ),
    )
  ) {
    throw Error('Face-shadow curves must cover the head and move monotonically from front to back');
  }
  const count = terminators.length;
  const samples = new Uint16Array(w * h * count);
  const y = fair(heights).map((t) => t * aspect);
  for (const [k, control] of terminators.entries()) {
    const line = fair(control);
    const edges = line.slice(1).map((x, i) => {
      const dx = x - line[i],
        dy = y[i + 1] - y[i];
      return { px: line[i], py: y[i], dx, dy, inverse: 1 / (dx * dx + dy * dy) };
    });
    let segment = 0;
    for (let j = 0; j < h; j++) {
      const v = vertical * aspect * ((2 * (j + 0.5)) / h - 1);
      while (v > y[segment + 1]) segment++;
      const a = edges[segment];
      const border = a.px + (a.dx * (v - a.py)) / a.dy;
      for (let i = 0; i < w; i++) {
        const u = arc * ((2 * (i + 0.5)) / w - 1);
        let nearest = Infinity;
        for (const { px, py, dx, dy, inverse } of edges) {
          const x = u - px,
            z = v - py;
          const t = Math.min(1, Math.max(0, (x * dx + z * dy) * inverse));
          const p = x - t * dx,
            q = z - t * dy;
          nearest = Math.min(nearest, p * p + q * q);
        }
        samples[(k * h + j) * w + i] = T.DataUtils.toHalfFloat(
          (border >= u ? 1 : -1) * Math.sqrt(nearest),
        );
      }
    }
  }
  return { samples, w, h, count };
}

export function distanceMap(config = layout) {
  const { samples, w, h, count } = bakeShadows(config);
  const map = new T.Data3DTexture(samples, w, h, count);
  map.format = T.RedFormat;
  map.type = T.HalfFloatType;
  map.minFilter = map.magFilter = T.LinearFilter;
  map.needsUpdate = true;
  return map;
}

// Use an angular coordinate at the sides, planar across the nose.
// Linear interpolation between signed distances follows the rotating light.
export const faceLibrary = /* glsl */ `
uniform highp sampler3D cheek;
uniform vec3 dome, radial;
float faceShade(vec3 b, vec3 dir, float t){
  float x=atan(b.x,max(.002,2.2+min(0.,b.z)))/atan(1.,2.2);
  x*=dir.x>0.?-1.:1.;
  float az=atan(abs(dir.x)+.00001,dir.z)/3.14159265;
  float layers=float(textureSize(cheek,0).z);
  vec2 uv=.5+.5*vec2(x/${arc},t/${vertical});
  float d=texture(cheek,vec3(uv,(.5+az*(layers-1.))/layers)).r;
  d-=dir.y*(t-.15)*.205;
  // Continue the signed field into the cranial volume before thresholding.
  // The face map ends at the temples and cannot describe the back.
  vec3 r=(b-dome)/radial;
  float crown=smoothstep(.28,.82,r.y);
  float back=1.-smoothstep(.06,.64,r.z);
  float weight=1.-(1.-back)*(1.-crown);
  float orbital=dot(normalize(r/radial),dir);
  float width=smoothstep(.09,.38,length(dir.xz));
  float field=mix(d,2.2*orbital,weight);
  float shade=1.-stepAA(0.,field);
  return mix(.5-.5*dir.y,shade,mix(width,1.,weight));
}
`;
