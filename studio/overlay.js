/** Rasterize the actual posed mesh at the drawing camera. Work in sheet pixels.
 *  The z buffer is independent of material, outlines and production lighting.
 */
import { Vector3 } from 'three';

export function registration(profile, view, [left, top, width, height], pixels) {
  const a = (view.yaw * Math.PI) / 180,
    s = Math.sin(a),
    c = Math.cos(a);
  const b = ((view.pitch || 0) * Math.PI) / 180,
    r = ((view.roll || 0) * Math.PI) / 180;
  const k = view.scale,
    intercept = view.origin;
  const [u, v] = [pixels[0] / width, pixels[1] / height];
  return (p) => {
    const x = p.x / profile.scale + profile.origin[0],
      y = profile.origin[1] - p.y / profile.scale,
      z = p.z / profile.scale + profile.origin[2];
    const X = x * c - z * s,
      D = s * x + c * z,
      Y = y * Math.cos(b) - D * Math.sin(b);
    const dx = X * Math.cos(r) - Y * Math.sin(r),
      dy = X * Math.sin(r) + Y * Math.cos(r);
    return [
      u * (dx * k + intercept[0] - left),
      v * (dy * k + intercept[1] - top),
      y * Math.sin(b) + D * Math.cos(b),
    ];
  };
}

export function raster(parts, project, w, h) {
  const depth = new Float32Array(w * h).fill(-Infinity),
    lines = new Float32Array(w * h),
    label = new Uint16Array(w * h);
  const v = new Vector3();
  for (const [id, part] of parts.entries()) {
    const { index, attributes } = part.geometry;
    if (!index) throw Error('Need indexed geometry');
    const p = Array.from({ length: attributes.position.count }, (_, i) =>
      project(part.getVertexPosition(i, v).applyMatrix4(part.matrixWorld)),
    );
    const f = index.array,
      limit = (part.userData.quadPairs || 0) * 6;
    for (let k = 0; k < f.length; k += 3) {
      const a = f[k],
        b = f[k + 1],
        c = f[k + 2];
      const [x0, y0, z0] = p[a],
        [x1, y1, z1] = p[b],
        [x2, y2, z2] = p[c];
      const dx = x1 - x0,
        dy = y1 - y0,
        ex = x2 - x0,
        ey = y2 - y0;
      const det = dx * ey - dy * ex;
      if (Math.abs(det) < 1e-6) continue;
      const l = Math.max(0, Math.floor(Math.min(x0, x1, x2))),
        t = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
      const r = Math.min(w, Math.ceil(Math.max(x0, x1, x2))),
        bot = Math.min(h, Math.ceil(Math.max(y0, y1, y2)));
      if (l >= r || t >= bot) continue;
      let h0 = Math.abs(det) / Math.hypot(x2 - x1, y2 - y1),
        h1 = Math.abs(det) / Math.hypot(ex, ey),
        h2 = Math.abs(det) / Math.hypot(dx, dy);
      // In a quad pair skip only the diagonal that is shared by the two triangles.
      if (k < limit) {
        const z = k + (k % 6 === 0 ? 3 : -3);
        const inNext = (i) => f[z] === i || f[z + 1] === i || f[z + 2] === i;
        if (!inNext(a)) h0 = 1e10;
        if (!inNext(b)) h1 = 1e10;
        if (!inNext(c)) h2 = 1e10;
      }
      for (let y = t; y < bot; y++)
        for (let x = l; x < r; x++) {
          const u = x + 0.5 - x0,
            v = y + 0.5 - y0;
          const one = (u * ey - v * ex) / det,
            two = (v * dx - u * dy) / det,
            zero = 1 - one - two;
          if (one < 0 || two < 0 || zero < 0) continue;
          const j = x + y * w,
            z = z0 * zero + z1 * one + z2 * two;
          if (z <= depth[j]) continue;
          depth[j] = z;
          label[j] = id + 1;
          lines[j] = Math.max(0, 1 - Math.min(h0 * zero, h1 * one, h2 * two));
        }
    }
  }
  return { depth, lines, label, width: w, height: h };
}

export function overlay(
  ctx,
  group,
  profile,
  view,
  rect,
  { wire = 0.38, parts = ['Skin'], color = [0, 87, 95], edge = [0, 162, 169], step = 8 } = {},
) {
  group.updateMatrixWorld(true);
  const objects = parts.map((n) => group.getObjectByName(n)).filter((o) => o?.isMesh);
  if (!objects.length) throw Error('No requested meshes in model');
  const { width: w, height: h } = ctx.canvas;
  const project = registration(profile, view, rect, [w, h]);
  const { depth, lines, label } = raster(objects, project, w, h);
  const draw = ctx.getImageData(0, 0, w, h);
  for (let j = 0; j < label.length; j++) {
    if (!label[j]) continue;
    let outline = 0;
    for (const d of [-w, -1, 1, w]) {
      if (label[j] !== label[j + d] || depth[j] - depth[j + d] > step) outline = 1;
    }
    const a = outline ? 0.97 : wire * lines[j];
    const pigment = outline ? edge : color;
    for (let k = 0; k < 3; k++) draw.data[j * 4 + k] += (pigment[k] - draw.data[j * 4 + k]) * a;
    if (a > 0) draw.data[j * 4 + 3] = 255;
  }
  ctx.putImageData(draw, 0, 0);
}
