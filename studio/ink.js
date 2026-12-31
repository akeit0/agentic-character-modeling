import * as T from 'three';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

// The edge of an open pattern is not a back face. Only count edges with
// one incident face; the triangle diagonals and folded seams stay hidden.
function hem(mesh, unit, color) {
  const { position, skinIndex, skinWeight } = mesh.geometry.attributes;
  const n = position.count,
    f = mesh.geometry.index.array;
  const edges = new Map();
  const bone = skinIndex.getX(0);
  for (let i = 0; i < n; i++) {
    if (skinIndex.getX(i) !== bone || skinWeight.getX(i) !== 1) return;
  }
  for (let i = 0; i < f.length; i++) {
    const a = f[i],
      b = f[i % 3 === 2 ? i - 2 : i + 1];
    const key = Math.min(a, b) * n + Math.max(a, b);
    if (edges.has(key)) edges.delete(key);
    else edges.set(key, [a, b]);
  }
  const points = [];
  for (const [a, b] of edges.values()) {
    if (Math.max(position.getY(a), position.getY(b)) < 0.12 * unit) continue;
    for (const j of [a, b]) points.push(position.getX(j), position.getY(j), position.getZ(j));
  }
  if (!points.length) return;
  const geometry = new LineSegmentsGeometry().setPositions(points);
  const material = new LineMaterial({
    color,
    linewidth: 1.32 * unit,
    worldUnits: true,
    alphaToCoverage: true,
    polygonOffset: true,
    polygonOffsetFactor: -0.8,
    polygonOffsetUnits: -1,
  });
  const line = new LineSegments2(geometry, material);
  line.matrixAutoUpdate = false;
  line.frustumCulled = false;
  const boneFrame = mesh.skeleton.bones[bone],
    attachment = mesh.skeleton.boneInverses[bone].clone().multiply(mesh.bindMatrix);
  line.userData.update = () => {
    line.visible = mesh.visible;
    line.matrix.multiplyMatrices(boneFrame.matrixWorld, attachment);
    line.matrixWorldNeedsUpdate = true;
  };
  return line;
}

const vertex = /* glsl */ `
 #include <common>
 #include <morphtarget_pars_vertex>
 #include <skinning_pars_vertex>
 uniform float breadth, push, unit;
 uniform vec3 eye;
 uniform mat3 head;
 void main(){
   #include <beginnormal_vertex>
   #include <morphnormal_vertex>
   #include <skinbase_vertex>
   #include <skinnormal_vertex>
   #include <begin_vertex>
   #include <morphtarget_vertex>
   #include <skinning_vertex>
   vec3 n=normalize(normalMatrix*objectNormal);
   vec4 pos=modelViewMatrix*vec4(transformed,1.);
   float amount=breadth;
   #ifdef SKIN
     vec3 ref=(position-eye)/unit;
     float profile=1.-smoothstep(.35,.76,abs(dot(head[2],vec3(0.,0.,1.)*mat3(viewMatrix))));
     float around=1.-smoothstep(.42,.85,length((ref.xy+vec2(0.,.68))*vec2(1.,.74)));
     amount*=1.-around*(1.-profile)*smoothstep(-.2,.5,ref.z);
   #endif
   pos.xy+=n.xy*amount;
   pos.z-=push;
   gl_Position=projectionMatrix*pos;
 }`;
const fragment = /* glsl */ `
 uniform vec3 colour;
 void main(){
   gl_FragColor=vec4(colour,1.);
   #include <colorspace_fragment>
 }
`;
export function ink(renderer, group, brush, config = {}) {
  const cloth = new T.Scene();
  const saved = new Map(),
    materials = new Map();
  const specs = {
    Skin: [1.55, 0x874237, 17],
    Ears: [1.24, 0x894131, 6],
    Cap: [1.52, 0x693431, 3],
    Locks: [1.24, 0x67302b, 3],
    Under: [1.5, 0x63332e, 2.5],
    Collar: [1.24, 0x804636, 2],
    Blouse: [1.26, 0x804636, 2],
    Sleeves: [1.24, 0x804636, 2],
    Bow: [1.64, 0x6b2623, 2],
    Ribbons: [1.5, 0x6b2623, 2],
    Band: [1.5, 0x6b2623, 2],
    Button: [1.28, 0x734222, 1],
    Apron: [1.35, 0x7d3934, 2],
  };
  const unit = brush.uniforms.unit.value / 60;
  for (const [name, [size, colour, z]] of Object.entries(specs)) {
    const mat = new T.ShaderMaterial({
      side: T.BackSide,
      defines: name === 'Skin' ? { SKIN: 1 } : {},
      vertexShader: vertex,
      fragmentShader: fragment,
      uniforms: {
        unit: brush.uniforms.unit,
        head: brush.uniforms.head,
        eye: brush.uniforms.eye,
        breadth: { value: size * unit * (config.width ?? 1) },
        push: { value: z * unit },
        colour: { value: new T.Color(colour) },
      },
    });
    materials.set(name, mat);
  }
  group.traverse((m) => {
    if (!m.isMesh || !['Apron', 'Bow', 'Collar', 'Ribbons'].includes(m.material.name)) return;
    const edge = hem(m, unit * (config.width ?? 1), specs[m.material.name][1]);
    if (edge) cloth.add(edge);
  });
  return {
    render(scene, camera) {
      brush.layer.render(renderer, camera, config.eyes);
      renderer.render(scene, camera);
      const bg = scene.background,
        ac = renderer.autoClear;
      scene.background = null;
      renderer.autoClear = false;
      try {
        group.traverseVisible((m) => {
          if (!m.isMesh) return;
          saved.set(m, m.material);
          const mat = materials.get(m.material.name);
          if (mat) m.material = mat;
          else m.visible = false;
        });
        renderer.render(scene, camera);
      } finally {
        for (const [m, mat] of saved) {
          m.material = mat;
          m.visible = true;
        }
        saved.clear();
        renderer.autoClear = ac;
        scene.background = bg;
      }
      try {
        renderer.autoClear = false;
        for (const m of cloth.children) m.userData.update();
        renderer.render(cloth, camera);
      } finally {
        renderer.autoClear = ac;
      }
    },
    dispose() {
      for (const m of cloth.children) {
        m.geometry.dispose();
        m.material.dispose();
      }
      for (const mat of materials.values()) mat.dispose();
    },
  };
}
