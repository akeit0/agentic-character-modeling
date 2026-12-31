import {
  Quaternion,
  Vector3,
  Vector4,
  Float32BufferAttribute,
  TextureLoader,
  SRGBColorSpace,
} from 'three';
import { cheekStickers } from './cheek-stickers.js';

// One projected anchor per side is enough to pick the nearer cheek. The
// pointer stays attached to the same side when it crosses the face centre.
export function cheekPicker(rig) {
  const { camera, profile } = rig;
  const head = rig.root.getObjectByName('Head');
  const bindInverse = head.matrixWorld.clone().invert();
  const anchors = ['L', 'R'].map((side) => {
    const p = new Vector3(...profile.marks['pupil' + side]).sub(new Vector3(...profile.origin));
    const mouth = new Vector3(...profile.marks.mouth).sub(new Vector3(...profile.origin));
    p.x *= 0.76;
    p.y = mouth.y - 6;
    p.z = mouth.z - 28;
    return p
      .multiply(new Vector3(1, -1, 1))
      .multiplyScalar(profile.scale)
      .applyMatrix4(bindInverse);
  });
  return (event, canvas, depth) => {
    const { width, height } = canvas.getBoundingClientRect();
    const distances = anchors.map((anchor) => {
      const screen = anchor.clone().applyMatrix4(head.matrixWorld).project(camera);
      return Math.hypot(
        ((1 + screen.x) * width) / 2 - event.offsetX,
        ((1 - screen.y) * height) / 2 - event.offsetY,
      );
    });
    const units = (camera.top - camera.bottom) / (height * profile.scale);
    const rotation = head.getWorldQuaternion(new Quaternion()).invert().multiply(camera.quaternion);
    return {
      side: distances[0] < distances[1] ? 0 : 1,
      pull(dx, dy) {
        if (depth) return [0, 0, Math.tanh((-dy * units) / 27)];
        const p = new Vector3(dx, -dy, 0).multiplyScalar(units).applyQuaternion(rotation);
        p.divide(new Vector3(24, 24, 22));
        const length = p.length();
        return p.multiplyScalar(length ? Math.tanh(length) / length : 1).toArray();
      },
    };
  };
}

// GPU bindings are installed once. Keep the same displacement on the
// silhouette pass, so the line follows the projected cheek.
export async function springMaterials(rig, loops, layers) {
  const profile = rig.profile,
    scale = profile.scale;
  const point = ([x, y, z]) => new Vector3(x, -y, z).multiplyScalar(scale);
  const local = (p) => point(p).sub(point(profile.origin));
  const center = local(profile.marks.pupilL);
  const state = {
    cheekL: new Vector4(),
    cheekR: new Vector4(),
    lensL: new Vector4(),
    lensR: new Vector4(),
    lightL: new Vector4(),
    lightR: new Vector4(),
    pupilPos: center,
    mouthPos: local(profile.marks.mouth),
    nosePos: local(profile.marks.nose),
    unitLength: scale,
  };
  const uniforms = Object.fromEntries(Object.entries(state).map(([k, value]) => [k, { value }]));
  const loader = new TextureLoader();
  const [irisMap, pupil, shine] = await Promise.all(
    layers.map(async (data) => {
      const texture = await loader.loadAsync('data:image/png;base64,' + data);
      texture.flipY = false;
      texture.colorSpace = SRGBColorSpace;
      return texture;
    }),
  );
  uniforms.pupilMap = { value: pupil };
  uniforms.shineMap = { value: shine };
  uniforms.stickerMap = { value: cheekStickers() };
  uniforms.showStickers = { value: false };
  uniforms.air = { value: 0 };
  const declarations = `
    uniform vec4 cheekL,cheekR,lensL,lensR,lightL,lightR;
    uniform vec3 pupilPos, mouthPos, nosePos;
    uniform float unitLength, air;
  `;
  const cheek = `
    // Sample the posed surface on both banks of the mouth. Cross-fade
    // sides through the lips and spread the smaller pull over the nose.
    vec3 u = (transformed-mouthPos)/unitLength;
    float tip = (nosePos.y-mouthPos.y)/unitLength;
    float a = abs(u.x);
    float lip = 1.-smoothstep(5.,tip,abs(u.y));
    float span = mix(27.,15.,lip);
    vec3 bend = mix(cheekR.xyz,cheekL.xyz,smoothstep(-span,span,u.x));
    float pad = smoothstep(21.,60.,a);
    float band = (u.y-6.)/52.;
    float sideDepth = (transformed.z-pupilPos.z)/unitLength;
    float flank = smoothstep(-108.,20.,sideDepth)*(1.-smoothstep(72.,165.,a));
    float support = mix(smoothstep(-22.,-5.,u.z),flank,pad);
    support = max(support,smoothstep(20.,46.,a)*flank);
    float bridge = 1.-smoothstep(tip,tip+30.,u.y);
    float cheekWeight = exp(-band*band)*eyeGuard*support
        * mix(mix(.32,.61,lip)*bridge,1.,pad)
        * smoothstep(-64.,-32.,u.y);
    // The pad rolls forwards, the nose yields a little, and the mouth
    // slides tangentially. Keep the deep end of the contact wall fixed.
    float front = smoothstep(-60.,22.,sideDepth);
    vec3 delta = bend * vec3(24.,20.+4.*pad,22.);
    delta.x += sign(u.x)*pad*bend.z*mix(12.,4.,front);
    delta.y += pad*bend.z*5.*front;
    float central = mix(6.*max(0.,bend.z-.2),10.*bend.z,smoothstep(8.,tip,u.y));
    float roll = smoothstep(7.,81.,a);
    delta.z = mix(central,delta.z*mix(.32,.8,front) + front*(3.*length(bend.xy)+2.*bend.y),roll);
    // Let the pulled lip turn into the cheek rather than hovering in
    // front of it. Blend the slope at the centre line and stop at the pad.
    delta.z -= (1.-pad)*lip*.34*max(0.,delta.x*clamp(u.x/9.,-1.,1.));
    // Avoid bunching the upper pad into the pinned lower lid when
    // pulling an already inflated cheek upwards.
    delta.xy *= 1. - air*pad*vec2(.24,.38);
    delta.y = min(delta.y, mix(24.,16.,smoothstep(-30.,-7.,u.y)));
    transformed += unitLength * delta * cheekWeight;
    // Air pushes the entire pad outwards, wrapping around the silhouette.
    // Preserve the lips and the inner lining, eyelid attachments and chin.
    float lateral = smoothstep(65.,141.,a);
    // Round both shoulders of the bulge. Its broadest section is above
    // the mouth in projection because the uninflated jaw narrows below it.
    float h = (u.y+7.5)/mix(56.,50.,lateral);
    float dome = max(0.,1.-h*h);
    float fullness = air * eyeGuard * smoothstep(22.,78.,a)
        * smoothstep(-145.,-71.,sideDepth) * dome*dome;
    vec3 outward = vec3(sign(u.x)*(6.+25.*lateral), .32*(u.y+3.), 24.-16.*lateral);
    transformed += unitLength * fullness * outward;
  `;
  // Move both lid banks, liner and lashes by the same field *after*
  // posing. Coincident points stay coincident throughout the rebound.
  const lid = `
    vec3 rel = (vec3(abs(transformed.x),transformed.yz)-pupilPos)/unitLength;
    float lift = (transformed.x>0. ? lightL : lightR).z;
    float cover = (1.-smoothstep(26.,55.,abs(rel.x)))
      * (1.-smoothstep(34.,65.,abs(rel.y))) * smoothstep(-44.,-8.,rel.z);
    transformed.y += unitLength * 5.5 * lift * cover;
  `;
  const lash = `
    float swing = (position.x>0. ? lightL : lightR).x;
    transformed.y += unitLength*lashWeight * swing*7.;
    transformed.x += unitLength*lashWeight * swing*2.4*sign(position.x);
    transformed.z += unitLength*lashWeight * abs(swing)*1.8;
  `;
  const iris = `
    vec4 optics = position.x>0. ? lensL : lensR;
    vec3 c = vec3(sign(position.x)*pupilPos.x,pupilPos.yz);
    vec3 pole = position.x>0. ? springPivotL : springPivotR;
    vec3 shift = vec3(optics.xy*unitLength*3.2,0.);
    vec3 cap = c + (position-c)*optics.z + shift;
    transformed = pole + normalize(cap-pole)*length(position-pole);
    layerMotion = vec2(optics.w,(position.x>0. ? lightL : lightR).y);
  `;
  // The UV centre, glint and the rest of the iris keep independent phase.
  const lensPaint = `
    vec2 st = vMapUv * 2.-1.;
    vec2 pupilUV = st / (1.+.23*layerMotion.x);
    vec2 lightUV = (st - vec2(.04,.085)*layerMotion.y) / (1.+.065*layerMotion.y);
    vec3 baseInk = texture2D(map,vMapUv).rgb;
    vec4 pupilInk = texture2D(pupilMap,pupilUV*.5+.5);
    vec4 lightInk = texture2D(shineMap,lightUV*.5+.5);
    vec3 paint = mix(baseInk, pupilInk.rgb, pupilInk.a);
    diffuseColor.rgb *= mix(paint,lightInk.rgb,lightInk.a);
  `;
  for (const side of ['L', 'R']) {
    const bone = rig.root.getObjectByName('Eye' + side);
    uniforms['springPivot' + side] = { value: bone.getWorldPosition(new Vector3()) };
  }
  const skin = rig.root.getObjectByName('Skin').geometry.attributes.position;
  const rim = loops.eyes
    .flatMap((pair) => pair[0])
    .map((i) => new Vector3().fromBufferAttribute(skin, i));
  // Broaden the cheek pull along the side of the face while pinning
  // both lid margins. Distances are needed only once at bind time.
  const allRim = [
    ...rim,
    ...loops.eyes.flatMap((pair) => pair[1]).map((i) => new Vector3().fromBufferAttribute(skin, i)),
  ];
  const clearance = new Float32Array(skin.count);
  const pointOnSkin = new Vector3();
  for (let i = 0; i < skin.count; i++) {
    pointOnSkin.fromBufferAttribute(skin, i);
    let d2 = Infinity;
    for (const p of allRim) d2 = Math.min(d2, p.distanceToSquared(pointOnSkin));
    const t = Math.max(0, Math.min(1, (Math.sqrt(d2) / scale - 4) / 39));
    const below = Math.max(0, Math.min(1, ((center.y - pointOnSkin.y) / scale + 44) / 84));
    clearance[i] = t * t * (3 - 2 * t) * below * below * (3 - 2 * below);
  }
  rig.root
    .getObjectByName('Skin')
    .geometry.setAttribute('rimClearance', new Float32BufferAttribute(clearance, 1));
  function patch(mat, role) {
    if (mat.userData.springRole) return;
    mat.userData.springRole = role;
    mat.customProgramCacheKey = () => 'spring-' + role;
    mat.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, uniforms);
      let header = declarations;
      if (role === 'skin') {
        header += 'attribute float rimClearance; varying vec2 cheekLight;\n';
        // Carry a soft blush highlight with the front surface under
        // compression. The outline is displaced by the same vertices.
        if (!mat.uniforms.colour) {
          shader.fragmentShader =
            'varying vec2 cheekLight; uniform sampler2D stickerMap; uniform bool showStickers;\n' +
            shader.fragmentShader.replace(
              '/* spring-cheeks */',
              `float pressure = cheekLight.x * cheekLight.y;
             paint = mix(paint, vec3(1.,.48,.67), .24*abs(pressure));
             paint += vec3(.034,.059,.054)*pressure;
             if(showStickers && rest.z > -.8) {
               // Pupil centres on the design are 589 pixels apart. The
               // texture contains just the strip starting at row 520.
               vec2 uvMark = (vec2(rest.x,-rest.y)*294.5+vec2(756.5,-66.5))/vec2(1513.,320.);
               vec4 sticker = texture2D(stickerMap,uvMark);
               paint = mix(paint, sticker.rgb, .89*sticker.a);
             }
`,
            );
        }
      }
      if (role === 'lash') header += 'attribute float lashWeight;\n';
      if (role === 'iris') {
        header += 'uniform vec3 springPivotL,springPivotR; varying vec2 layerMotion;\n';
        shader.fragmentShader =
          'uniform sampler2D pupilMap, shineMap; varying vec2 layerMotion;\n' +
          shader.fragmentShader.replace('#include <map_fragment>', lensPaint);
      }
      const code = {
        skin:
          lid +
          'float eyeGuard=rimClearance;' +
          cheek +
          'cheekLight=cheekWeight*vec2(delta.z/22.,front)+fullness*vec2(.52,.45);',
        contact: 'float eyeGuard=1.;' + cheek,
        lash: lid + lash,
        lid,
        iris,
      }[role];
      shader.vertexShader =
        header +
        shader.vertexShader.replace(
          '#include <skinning_vertex>',
          code + '\n#include <skinning_vertex>',
        );
    };
  }
  for (const part of rig.parts) {
    const mat = part.material;
    if (part.name === 'Skin') {
      // The outline pass shares the cheek displacement.
      const original = part.onBeforeRender;
      part.onBeforeRender = function (...args) {
        original.apply(this, args);
        const material = args[4];
        if (material.uniforms?.colour) patch(material, 'skin');
      };
      patch(mat, 'skin');
    } else if (part.name === 'Contact') {
      patch(mat, 'contact');
    } else if (part.name === 'Lashes' || part.name === 'Kohl') {
      // Distance from the supporting upper lid, in the bind pose.
      const pos = part.geometry.attributes.position;
      const weights = new Float32Array(pos.count);
      const tmp = new Vector3();
      for (let i = 0; i < weights.length; i++) {
        tmp.fromBufferAttribute(pos, i);
        let dist = Infinity;
        for (const p of rim) dist = Math.min(dist, p.distanceTo(tmp) / scale);
        const upper = (tmp.y - center.y) / scale;
        const outer = (Math.abs(tmp.x) - center.x) / scale;
        const t = Math.min(1, Math.max(0, (dist - 4) / 14));
        weights[i] =
          t * t * (3 - 2 * t) * Math.min(1, Math.max(0, Math.max(upper / 9, (outer - 48) / 13)));
      }
      part.geometry.setAttribute('lashWeight', new Float32BufferAttribute(weights, 1));
      patch(mat, 'lash');
    } else if (part.name.startsWith('Overhang')) {
      patch(mat, 'lid');
    } else if (part.name.startsWith('Iris')) {
      mat.map = irisMap;
      patch(mat, 'iris');
    }
  }
  return (motion, stickers) => {
    uniforms.showStickers.value = stickers;
    uniforms.air.value = motion.air;
    for (const [i, side] of ['L', 'R'].entries()) {
      const e = motion.eyes[i];
      state['cheek' + side].set(...motion.cheek[i], 0);
      state['lens' + side].set(e.x, e.y, e.size, e.pupil);
      state['light' + side].set(e.lash, e.shine, e.lid, 0);
    }
  };
}
