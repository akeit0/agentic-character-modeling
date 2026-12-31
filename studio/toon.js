/** Cel materials for rigged GLBs. Position and hue remain in the asset.
 *  All spatial masks use the character's own eye, crown and jaw coordinates. */
import * as T from 'three';
import { distanceMap, faceLibrary } from './shadows.js';
import { above, details } from './details.js';
import { raster } from './overlay.js';

const vertex = /* glsl */ `
  #include <common>
  #include <morphtarget_pars_vertex>
  #include <skinning_pars_vertex>
  #include <color_pars_vertex>
  uniform vec3 eye;
  uniform float unit;
  varying vec3 rest,where,N;
  varying vec2 flow;
  varying vec2 dyeUV;
  #if defined(DYE_UV1) && !defined(USE_UV1)
    attribute vec2 uv1;
  #endif
  varying vec4 tint;
  void main(){
    #include <color_vertex>
    tint=vec4(1.);
    #ifdef USE_COLOR
      tint=vColor;
    #endif
    #include <beginnormal_vertex>
    #include <morphnormal_vertex>
    #include <skinbase_vertex>
    #include <skinnormal_vertex>
    #include <defaultnormal_vertex>
    #include <begin_vertex>
    #include <morphtarget_vertex>
    #include <skinning_vertex>
    #include <project_vertex>
    rest=(position-eye)/unit;
    where=(modelMatrix*vec4(transformed,1.)).xyz;
    N=transformedNormal;
    flow=uv;
    #ifdef DYE_UV1
      dyeUV=uv1;
    #else
      dyeUV=uv;
    #endif
  }`;

const fragment = /* glsl */ `
  #include <common>
  uniform vec3 paper, sun, eyeWorld, lamp, lampColor;
  uniform mat3 head;
  uniform float power, radius, unit, height, tip, crown, knots, noLight, withHair;
  uniform sampler2D dye, fringe, pigment;
  uniform vec4 bounds;
  uniform vec2 center;
  uniform float radiusHair, softGroom;
  uniform float opacity;
  uniform float useFaceField;
  varying vec3 rest,where,N;
  varying vec2 flow;
  varying vec2 dyeUV;
  varying vec4 tint;
  float stepAA(float t,float d){
    float dx=max(.0003,fwidth(d)*.57);
    return smoothstep(t-dx,t+dx,d);
  }
  float sq(float x){return x*x;}
  float triangle(float x){return 1.-abs(fract(x)*2.-1.);}
  #ifdef SKIN
    ${faceLibrary}

    // A cast from the *front locks*, stored in head space. No camera
    // movement, mouth poses or near/far clip planes enter this texture.
    float hairShade(vec3 b){
      vec2 uv=(b.xy-b.z*vec2(-.12,.43))/vec2(7.,7.)+.5;
      float blocker=texture2D(fringe,uv).r-b.z;
      return stepAA(.025,blocker)*smoothstep(-1.04,.24,b.y)*smoothstep(-2.,-.31,b.z);
    }
    float skinShade(vec3 b,vec3 L){
      // One continuous surface covers the point of the chin, throat and neck.
      float t=-b.y/height;
      float dy=b.y+height;
      float zone=tip-.625-b.z-.82*dy-1.21*sq(max(0.,dy));
      float throat=stepAA(0.,zone);
      float shadow=faceShade(b,L,t);
      float loss=shadow*.52+hairShade(b)*.59*withHair;
      // One rounded cast. Shade the receiver in posed head space so the
      // pointed shadow can follow the head as the neck bends.
      vec3 q=(where-eyeWorld)*head/unit;
      float level=q.y+height+.43-.37*sqrt(sq(q.x+.18*L.x)+.012)-.22*q.x*L.x;
      float under=mix(.21,.95,stepAA(0.,level));
      under*=mix(.42,1.,smoothstep(-1.46,-.68,b.z))*smoothstep(.46,.86,t)*(1.-smoothstep(1.38,1.76,t));
      under=max(under,.52*(1.-smoothstep(-.12,.22,L.z)));
      // The nape receives the same broad light as the exposed scalp.
      // Let the jaw cast continue around the throat, without a cut at the ear.
      float rear=smoothstep(0.,.72,(dome.z-b.z)/radial.z);
      under=max(under,shadow*.52*rear);
      return mix(min(1.,loss),under,throat);
    }
  #endif
  #ifdef HAIR
    // A broad overhead reflection follows the camera around the crown.
    // Combed coordinates break up the edges and keep the cuts on the hair.
    float streak(vec3 b,vec3 L,vec3 V,float face){
      #ifdef CORE
        return 0.;
      #else
        vec2 v=V.xz+.103*L.xz;
        float width=length(v);
        vec2 across=vec2(v.y,-v.x)/max(.001,width);
        float side=dot(b.xz-center,across)/radiusHair;
        float a=flow.x;
        #ifdef CAP
          a=(a*1.16-.08)*knots;
        #endif
        float s=fract(a);
        float edge=triangle(a);
        float move=.073*sin(4.*a+.9*b.z);
        float wave=triangle(2.*s+.12+move);
        float spike=pow(triangle(3.*s-.13+move),6.);
        float comb=.028*wave-.214*spike;
        float near=.5+.5*V.z;
        float arch=.451+.075*near+(.672-.361*near)*sq(side);
        arch+=.035*V.y+.038*(L.y-.46);
        float d=b.y-arch*crown+.041*edge;
        if (softGroom>.5) {
          float gloss=exp(-sq((b.y-arch*crown)/.23));
          return .43*gloss*smoothstep(.04,.45,face)*(1.-smoothstep(.66,1.,abs(side)))*smoothstep(.17,.62,width);
        }
        float band=stepAA(-.18+.094*near+.04*wave,d)*(1.-stepAA(0.,d-.174+.068*near+comb-.096*sq(1.-edge)));
        float gain=smoothstep(.108+.16*near,.209+.18*near,edge)*smoothstep(.035,.246,face);
        #ifdef CAP
          gain*=smoothstep(.003,.039,abs(flow.y-.5));
        #endif
        return band*gain*(1.-smoothstep(.82,1.,abs(side)))*smoothstep(.17,.62,width);
      #endif
    }
  #endif
  void main(){
    vec3 n=normalize(N);
    #ifdef DOUBLE_SIDED
      if (!gl_FrontFacing) n=-n;
    #endif
    vec3 facing=vec3(0.,0.,1.)*mat3(viewMatrix);
    vec3 normal=n*mat3(viewMatrix);
    vec3 L=sun*head;
    vec3 base=paper*tint.rgb;
    #ifdef HAS_MAP
      base*=texture2D(dye,dyeUV).rgb;
    #endif
    float key=dot(normal,sun);
    float rim=1.-smoothstep(.04,.56,n.z);
    float spec=dot(normal,normalize(facing+sun+vec3(.0,.001,.0)));
    vec3 paint=base;
    #ifdef SKIN
      float shade=mix(1.-stepAA(.12,key),skinShade(rest,L),useFaceField);
      paint*=mix(vec3(1.),vec3(.79,.51,.48),shade);
      float glow=smoothstep(-.12,.36,normal.y);
      paint+=base*(.055*rim*glow+.028*(glow-.31));
    #elif defined(EAR)
      paint*=vec3(1.035,1.11,1.08)*mix(vec3(.88,.74,.74),vec3(1.),smoothstep(-.4,.36,key));
    #elif defined(HAIR)
      float band=streak(rest,L,facing*head,n.z);
      float high=mix(stepAA(.17,key),smoothstep(-.39,.73,key),softGroom);
      float lift=smoothstep(-.6,.92,key);
      float angle=dot(normal,normalize(vec3(-sun.x,.7,-1.)));
      float sky=smoothstep(.01,.335,rest.y/crown);
      #ifdef CAP
        float diffuse=.94+.046*lift+.012*high;
        diffuse=mix(diffuse,.994+.037*lift,sky);
        paint*=diffuse*vec3(1.,1.02,1.032);
      #else
        paint*=mix(vec3(.924,.873,.875),vec3(.993,1.054,1.042),.44*high+.56*lift);
      #endif
      float hairLine=mix(stepAA(.61,angle),smoothstep(.37,.85,angle),softGroom)*rim;
      float gain=1.+.13*hairLine+.055*smoothstep(.63,.89,spec);
      paint*=gain;
      vec3 light=vec3(.317,.181,.118)*(1.-.61*lift);
      paint+=light*band;
      // A restrained warm rim on the taller part of the silhouette.
      float crownRim=smoothstep(.61,.89,rest.y/crown)*rim;
      paint+=vec3(.156,.096,.060)*crownRim;
      paint+=vec3(.116,.054,.021)*hairLine*smoothstep(.1,.86,normal.y);
    #elif defined(BUTTON)
      float point=stepAA(.972,spec);
      paint=base*(.86+.48*stepAA(.18,key))+.76*vec3(1.,.78,.31)*point+vec3(.09,.047,.01)*rim;
    #else
      float fold=stepAA(.24,key);
      float lift=smoothstep(-.88,.95,key);
      float satin=stepAA(.87,spec);
      #ifdef RIBBON
        paint*=mix(vec3(.7,.5,.6),vec3(1.47,1.45,1.41),.39*fold+.61*lift);
        paint+=vec3(.04,.017,.012)*satin;
      #else
        paint*=mix(vec3(.81,.66,.59),vec3(1.12,1.09,1.06),.61*fold+.39*lift);
      #endif
    #endif
    // A practical light is local and additive. It never replaces the Sun
    // direction used for face distances.
    vec3 delta=lamp-where;
    float local=sq(max(0.,1.-dot(delta,delta)/sq(radius)));
    float wrap=smoothstep(-.65,1.,dot(normal,normalize(delta+vec3(0.,0.,.000001))));
    paint+=lampColor*local*power*(.56+.44*wrap)*(.22+.78*base);
    #ifdef BANG
      if(opacity>0.){
        vec2 st=(gl_FragCoord.xy-bounds.xy)/bounds.zw;
        vec4 src=texture2D(pigment,st);
        vec3 value=sqrt(max(paint,vec3(0.)))*(1.-src.a*opacity)+src.rgb*opacity;
        paint=value*value;
      }
    #endif
    gl_FragColor=vec4(mix(paint,base,noLight),1.);
    #include <colorspace_fragment>
  }`;

const groups = {
  Skin: 'SKIN',
  Throat: 'SKIN',
  Ears: 'EAR',
  Cap: 'HAIR',
  Locks: 'HAIR',
  Under: 'HAIR',
  Blouse: 'CLOTH',
  Sleeves: 'CLOTH',
  Apron: 'CLOTH',
  Collar: 'CLOTH',
  Bow: 'RIBBON',
  Ribbons: 'RIBBON',
  Band: 'RIBBON',
  Button: 'BUTTON',
};

function overhang(root, eye, unit) {
  const parts = ['Fringe', 'Temple', 'Curtain', 'Wings']
    .map((k) => root.getObjectByName(k))
    .filter(Boolean);
  const size = 384;
  const { depth } = raster(
    parts,
    (p) => {
      const { x, y, z } = p.sub(eye).divideScalar(unit);
      return [((x + 0.12 * z + 3.5) * size) / 7, ((y - 0.43 * z + 3.5) * size) / 7, z];
    },
    size,
    size,
  );
  const d = Uint16Array.from(depth, (v) => T.DataUtils.toHalfFloat(Math.max(-8, v)));
  const map = new T.DataTexture(d, size, size, T.RedFormat, T.HalfFloatType);
  map.minFilter = map.magFilter = T.LinearFilter;
  map.needsUpdate = true;
  return map;
}

function shader(material, uniforms, type, bang) {
  const defines = { [type]: 1 };
  if (bang) defines.BANG = 1;
  if (material.name === 'Cap') defines.CAP = 1;
  if (material.name === 'Under') defines.CORE = 1;
  if (material.map) defines.HAS_MAP = 1;
  if (material.map?.channel === 1) defines.DYE_UV1 = 1;
  return new T.ShaderMaterial({
    name: material.name,
    side: material.side,
    defines,
    vertexColors: material.vertexColors,
    vertexShader: vertex,
    fragmentShader: fragment,
    uniforms: { ...uniforms, paper: { value: material.color }, dye: { value: material.map } },
  });
}
// Approximate the upper skull from the actual rest mesh. A bound on the
// whole skin would include shoulders and the tip of the nose.
function vault(geometry, eye, unit) {
  const p = new T.Vector3(),
    limits = new T.Box3();
  const attr = geometry.getAttribute('position');
  for (let i = 0; i < attr.count; i++) {
    p.fromBufferAttribute(attr, i).sub(eye).divideScalar(unit);
    if (p.y >= 0) limits.expandByPoint(p);
  }
  const dome = limits.getCenter(new T.Vector3());
  const radial = limits.getSize(new T.Vector3()).multiplyScalar(0.5);
  // The crown, temples and back have a common broad direction. An
  // expression leaves these bounds unchanged.
  radial.y = Math.min(limits.max.y, Math.sqrt(radial.x * radial.z));
  dome.y = limits.max.y - radial.y;
  return { dome, radial };
}

export function toon(group, profile, settings = {}) {
  group.updateMatrixWorld(true);
  const { scale, origin, marks } = profile;
  const pt = (a) =>
    new T.Vector3(...a).sub(new T.Vector3(...origin)).multiply(new T.Vector3(scale, -scale, scale));
  const eye = pt(marks.pupilL).lerp(pt(marks.pupilR), 0.5);
  const unit = pt(marks.pupilL).distanceTo(eye),
    chin = pt(marks.chin);
  const skull = group.getObjectByName('Head');
  const skin = group.getObjectByName('Skin') || group.getObjectByName('Face');
  const cap = group.getObjectByName('Cap') || skin;
  cap.geometry.computeBoundingBox();
  const base = skull.matrixWorld.clone().invert();
  const joint = new T.Matrix4();
  const parameters = {
    eye,
    unit,
    head: new T.Matrix3(),
    eyeWorld: eye.clone(),
    tip: (chin.z - eye.z) / unit,
    height: (eye.y - chin.y) / unit,
    crown: (cap.geometry.boundingBox.max.y - eye.y) / unit,
    center: new T.Vector2(
      -eye.x,
      (cap.geometry.boundingBox.max.z + cap.geometry.boundingBox.min.z) * 0.5 - eye.z,
    ).multiplyScalar(1 / unit),
    radiusHair: ((cap.geometry.boundingBox.max.x - cap.geometry.boundingBox.min.x) * 0.5) / unit,
    knots: profile.comb || 10,
    softGroom: profile.groomSurface === 'continuous' ? 1 : 0,
    ...vault(skin.geometry, eye, unit),
    cheek: distanceMap(settings.shadows),
    fringe: overhang(group, eye, unit),
    sun: new T.Vector3(-0.42, 0.83, 1.38).normalize(),
    withHair: 1,
    useFaceField: 1,
    noLight: 0,
    pigment: null,
    bounds: new T.Vector4(),
    opacity: 0,
    power: 0,
    radius: unit * 6,
    lamp: new T.Vector3(),
    lampColor: new T.Color('#ff9847'),
  };
  const uniforms = Object.fromEntries(Object.entries(parameters).map(([k, value]) => [k, { value }]));
  const layer = details(group, uniforms, settings.weights);
  const parts = new Map(),
    palettes = new Map();
  group.traverse((m) => {
    if (!m.isMesh) return;
    const mat = m.material;
    const bang = above.has(m.name);
    const role = settings.role?.(m) || groups[mat.name];
    const k = (settings.role ? mat.uuid : mat.name) + (bang ? '*' : '');
    if (role && !palettes.has(k))
      palettes.set(k, shader(mat, uniforms, role, bang));
    parts.set(m, [mat, palettes.get(k) || mat]);
  });
  function active(enabled = true) {
    for (const [m, [base, cel]] of parts) m.material = enabled ? cel : base;
  }
  active();
  return {
    uniforms,
    active,
    layer,
    update() {
      skull.updateWorldMatrix(true, false);
      joint.multiplyMatrices(skull.matrixWorld, base);
      parameters.head.setFromMatrix4(joint);
      parameters.eyeWorld.copy(eye).applyMatrix4(joint);
    },
    dispose() {
      active(false);
      layer.dispose();
      parameters.cheek.dispose();
      parameters.fringe.dispose();
      for (const m of palettes.values()) m.dispose();
    },
  };
}
