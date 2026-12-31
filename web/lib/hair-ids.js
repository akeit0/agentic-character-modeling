// Same component order as shapes.labels: increasing first vertex, independent
// of triangle order, camera, pose and lighting. Never weld coincident seams.
import { BufferAttribute, Color, Raycaster } from 'three';
import palette from './hair-palette.json' with { type: 'json' };

export const hairMode = (finish) => finish === 'hair' || finish === 'hair-parts';

export function components(count, faces) {
  const roots = Uint32Array.from({ length: count }, (_, i) => i);
  function find(i) {
    while (roots[i] !== i) {
      roots[i] = roots[roots[i]];
      i = roots[i];
    }
    return i;
  }
  function unite(a, b) {
    const i = find(a), j = find(b);
    roots[Math.max(i, j)] = Math.min(i, j);
  }
  for (let i = 0; i < faces.length; i += 3) {
    unite(faces[i], faces[i + 1]);
    unite(faces[i], faces[i + 2]);
  }
  const ids = new Uint32Array(count);
  let next = 0;
  for (let i = 0; i < count; i++) {
    const r = find(i);
    ids[i] = r === i ? next++ : ids[r];
  }
  return ids;
}

export function pigment(role, index) {
  const [, r, g, b] = palette.roles[role];
  const base = [r, g, b];
  if (index < palette.values.length) return base.map((c) => Math.floor(c * palette.values[index]));
  // Vary lightness and tint independently. Don't wrap #7 onto #0.
  const value = 77 + (97 * index) % 170;
  const tint = 12 + (29 * index) % 55;
  return base.map((c, channel) => {
    const shift = (index + channel) % 3 === 0 ? -tint : tint;
    return Math.floor((c * value + shift * (shift < 0 ? c : 255 - c)) / 255);
  });
}

export function paintHair(shell, actor, name, finish) {
  const role = palette[actor]?.[name];
  const g = shell.geometry;
  if (!role) return false;
  if (!shell.userData.hair) {
    const n = g.attributes.position.count;
    const faces = g.index?.array ?? Uint32Array.from({ length: n }, (_, i) => i);
    const ids = components(n, faces);
    shell.userData.hair = { role, ids, name };
    g.setAttribute('color', new BufferAttribute(new Float32Array(n * 3), 3));
  }
  const data = shell.userData.hair;
  if (data.finish !== finish) {
    const colors = [];
    const color = g.attributes.color;
    for (let i = 0; i < color.count; i++) {
      const id = finish === 'hair' ? data.ids[i] : 0;
      if (!colors[id]) {
        const [r, g, b] = pigment(role, id);
        colors[id] = new Color((r << 16) + (g << 8) + b);
      }
      colors[id].toArray(color.array, i * 3);
    }
    color.needsUpdate = true;
    data.finish = finish;
  }
  return true;
}

// Freeze the camera per panel. Raycast against all posed shells, including
// opaque skin and ornaments. A covered strand must not be selectable.
export function hairPanel(actor, camera, group, finish) {
  const view = camera.clone();
  const items = group.children.slice();
  return {
    actor,
    finish,
    pick(x, y) {
      const ray = new Raycaster();
      ray.setFromCamera({ x, y }, view);
      const [hit] = ray.intersectObjects(items, false);
      const data = hit?.object.userData.hair;
      if (!data) return null;
      return { actor, role: data.role, name: data.name, id: data.ids[hit.face.a] };
    },
  };
}

function swatch(role, id, title) {
  const tag = document.createElement('span');
  const chip = document.createElement('i');
  chip.style.background = 'rgb(' + pigment(role, id).join(',') + ')';
  tag.append(chip, title);
  return tag;
}

export function hairLegend(canvas, box) {
  const readout = document.createElement('output');
  const list = document.createElement('section');
  const hint = 'Click hair for lock ID. Press H for normal view.';
  box.append(readout, list);
  let views = [], start, key;
  canvas.addEventListener('pointerdown', (e) => { start = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', (e) => {
    if (!views.length || !start || Math.hypot(start[0] - e.clientX, start[1] - e.clientY) > 4) return;
    const rect = canvas.getBoundingClientRect();
    const px = canvas.width * (e.clientX - rect.left) / rect.width;
    const panel = views.find(({ x, w }) => px >= x && px < x + w);
    if (!panel) return;
    const hair = panel.mesh.hair;
    const hit = hair.pick(2 * (px - panel.x) / panel.w - 1, 1 - 2 * (e.clientY - rect.top) / rect.height);
    if (!hit) {
      readout.textContent = hint;
      return;
    }
    const label = palette.roles[hit.role][0];
    readout.replaceChildren(swatch(hit.role, hair.finish === 'hair' ? hit.id : 0,
      label + ' ' + hit.name + ' #' + hit.id));
  });
  return (panels) => {
    views = panels.filter((p) => p.mesh?.hair);
    const sig = views.map(({ mesh: { hair } }) => hair.actor + '/' + hair.finish).join(',');
    if (key === sig) return;
    key = sig;
    box.hidden = !key;
    readout.textContent = hint;
    list.replaceChildren();
    const roles = new Set(views.flatMap((p) => Object.values(palette[p.mesh.hair.actor] ?? {})));
    for (const role of roles) list.append(swatch(role, 0, palette.roles[role][0]));
  };
}
