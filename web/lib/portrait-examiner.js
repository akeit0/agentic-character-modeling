// An independent inspection scene. No changes to the original rig,
// its skin weights, materials, geometry or the exported animation.
import * as T from 'three';
import { hairMode, hairPanel, paintHair } from './hair-ids.js';
import { posedGeometry, showPart } from './portrait-pass.js';
import { wireIndex, pairCount } from './mesh-edges.js';

function prepared(mesh, tag) {
  const pose = posedGeometry(mesh);
  const { geom } = pose;
  const shell = new T.Mesh(geom, null);
  shell.matrixAutoUpdate = false;
  shell.frustumCulled = false;
  const positions = geom.attributes.position;
  const f = geom.index?.array ?? Uint32Array.from({ length: positions.count }, (_, i) => i);
  const wires = new Map();
  return {
    shell,
    v: positions.count,
    t: f.length / 3,
    q: pairCount(f, tag),
    wire(editable) {
      const paired = editable && tag;
      const key = paired || false;
      if (!wires.has(key)) {
        const lines = new T.BufferGeometry();
        lines.setAttribute('position', positions);
        lines.setIndex(new T.BufferAttribute(wireIndex(f, paired, positions.count), 1));
        const edges = new T.LineSegments(lines, null);
        edges.matrixAutoUpdate = false;
        edges.frustumCulled = false;
        edges.renderOrder = 1;
        wires.set(key, edges);
      }
      return wires.get(key);
    },
    update() {
      pose.update();
      shell.matrix.copy(mesh.matrixWorld);
    },
    dispose() {
      for (const item of wires.values()) item.geometry.dispose();
      pose.dispose();
    },
  };
}

export function examiner() {
  const scene = new T.Scene();
  const dye = new T.MeshBasicMaterial({ vertexColors: true, toneMapped: false });
  const blocker = new T.MeshBasicMaterial({ color: 0, toneMapped: false });
  const normal = new T.MeshNormalMaterial();
  const flat = new T.MeshNormalMaterial({ flatShading: true });
  const clay = new T.MeshStandardMaterial({ color: 0xe9e3df, roughness: 0.81 });
  const offset = clay.clone();
  Object.assign(offset, { polygonOffset: true, polygonOffsetFactor: 1.25, polygonOffsetUnits: 2 });
  const line = new T.LineBasicMaterial({
    color: 0x382c43,
    transparent: true,
    opacity: 0.77,
    depthWrite: false,
  });
  const key = new T.DirectionalLight(0xfff8f3, 2.55);
  const rim = new T.DirectionalLight(0xe9dcff, 0.26);
  rim.position.set(0.31, 0.41, -0.84);
  const group = new T.Group();
  scene.add(
    key,
    rim,
    new T.AmbientLight(0xffffff, 0.61),
    new T.HemisphereLight(0xfff9fd, 0xf2defb, 0.19),
    group,
  );

  function draw(renderer, source, camera, actor, finish, layer) {
    const { model } = actor;
    const coloring = hairMode(finish);
    let hair;
    const original = finish === 'material' || finish === 'stored' || finish === 'facets';
    const wire = finish === 'cage' || finish === 'triangles';
    let vertices = 0,
      triangles = 0,
      quads = 0;
    const hidden = [];
    group.clear();
    const prev = source.overrideMaterial;
    model.visible = true;
    try {
      model.updateMatrixWorld(true);
      model.traverseVisible((mesh) => {
        if (!mesh.isMesh) return;
        if (layer instanceof Set ? !layer.has(mesh.name) : !showPart(mesh.name, layer, finish)) {
          hidden.push(mesh);
          mesh.visible = false;
          return;
        }
        const tag = actor.tags?.get(mesh.name);
        if (original) {
          vertices += mesh.geometry.attributes.position.count;
          triangles += (mesh.geometry.index?.count ?? mesh.geometry.attributes.position.count) / 3;
          quads += pairCount(mesh.geometry.index?.array ?? [], tag);
          return;
        }
        const cache = (actor.inspection ??= new Map());
        if (!cache.has(mesh)) cache.set(mesh, prepared(mesh, tag));
        const item = cache.get(mesh);
        vertices += item.v;
        triangles += item.t;
        quads += item.q;
        item.update();
        item.shell.material = wire ? offset : finish === 'recompute' ? normal : clay;
        if (coloring) {
          item.shell.material = paintHair(item.shell, actor.id, mesh.name, finish) ? dye : blocker;
          item.shell.geometry.boundingSphere = null;
        }
        group.add(item.shell);
        if (wire) {
          const edges = item.wire(finish === 'cage');
          edges.material = line;
          edges.matrix.copy(item.shell.matrix);
          group.add(edges);
        }
      });
      if (original) {
        source.overrideMaterial = finish === 'material' ? null : finish === 'facets' ? flat : normal;
        if (finish === 'material') actor.shade?.prepare?.(renderer, camera);
        renderer.render(source, camera);
      } else {
        key.position.set(-0.67, 0.72, 0.66).applyQuaternion(camera.quaternion);
        scene.background = source.background;
        renderer.render(scene, camera);
        if (coloring) hair = hairPanel(actor.id, camera, group, finish);
      }
    } finally {
      for (const mesh of hidden) mesh.visible = true;
      model.visible = false;
      source.overrideMaterial = prev;
      group.clear();
    }
    return { vertices, triangles, quads, hair };
  }
  return { draw };
}
