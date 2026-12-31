import {
  ShaderMaterial,
  Vector3,
  Color,
  Float32BufferAttribute,
  Mesh,
  PlaneGeometry,
  ReplaceStencilOp,
  EqualStencilFunc,
  MathUtils,
} from 'three';
import { BobSpring } from './bob-spring.js';

// Retain the faint strokes visible through the fringe in the drawing.
// First stamp only the marks that passed the face depth test. Hair sets
// bit 0 where it actually covers them, including during a blink or a turn.
function fringeInk(rig, bob) {
  for (const [name, id] of [
    ['Brows', 2],
    ['Kohl', 4],
    ['Lashes', 4],
  ]) {
    const mesh = rig.root.getObjectByName(name);
    mesh.renderOrder = 2;
    Object.assign(mesh.material, {
      stencilWrite: true,
      stencilRef: id,
      stencilZPass: ReplaceStencilOp,
    });
  }
  bob.renderOrder = 3;
  Object.assign(bob.material, {
    stencilWrite: true,
    stencilRef: 1,
    stencilWriteMask: 1,
    stencilZPass: ReplaceStencilOp,
  });
  const plane = new PlaneGeometry(2, 2);
  // The side drawing still shows the wing, but hides the far brow.
  for (const [id, colour, strength, fadeStart, fadeEnd] of [
    [2, '#987eca', 0.58, 0.3, 0.94],
    [4, '#924f9b', 0.7, -0.28, 0.1],
  ]) {
    const mat = new ShaderMaterial({
      uniforms: { pigment: { value: new Color(colour) }, amount: { value: 0 } },
      stencilWrite: true,
      stencilWriteMask: 0,
      stencilRef: id + 1,
      stencilFunc: EqualStencilFunc,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      vertexShader: 'void main(){gl_Position=vec4(position.xy,0.,1.);}',
      fragmentShader: `
        uniform vec3 pigment;
        uniform float amount;
        void main(){
          gl_FragColor=vec4(pigment,amount);
          #include <colorspace_fragment>
        }`,
    });
    const wash = new Mesh(plane, mat);
    wash.frustumCulled = false;
    wash.renderOrder = 4;
    wash.onBeforeRender = () => {
      mat.uniforms.amount.value = bob.material.uniforms.identify.value
        ? 0
        : strength * MathUtils.smoothstep(bob.modelViewMatrix.elements[10], fadeStart, fadeEnd);
    };
    bob.add(wash);
  }
}

export function dressBob(rig, bob, locks) {
  const head = rig.root.getObjectByName('Head');
  head.add(bob);
  const { scale, origin } = rig.profile;
  const centre = head.getWorldPosition(new Vector3());
  const sway = new BobSpring(locks, rig.profile, centre);
  const uniforms = { hairPivot: { value: sway.pivot }, bends: { value: sway.bends } };
  // The fill and outline use the same rotation field after cheek lift.
  const header = `
    uniform vec3 hairPivot, bends[${sway.bends.length}];
    attribute float bundle;
    vec3 swing(vec3 v,vec3 r){
      vec3 q=.5*r;
      return v+2.*cross(q,v+cross(q,v))/(1.+dot(q,q));
    }
  `;
  const rotation = `
    int first=int(bundle)*2;
    float u=smoothstep(.18,1.,uv.y);
    vec3 rotation=u*mix(bends[first],bends[first+1],u*u);
  `;
  const deform = `
    if(dot(rotation,rotation)>0.) transformed=hairPivot+swing(transformed-hairPivot,rotation);
  `;
  const ink = new Color(bob.userData.ink);
  const ids = new Float32Array(bob.geometry.attributes.position.count);
  if (ids.length !== locks.length * bob.userData.lockVertices)
    throw Error('髪のガイドと頂点数が一致しません');
  for (let i = 0; i < ids.length; i++) ids[i] = Math.floor(i / bob.userData.lockVertices);
  bob.geometry.setAttribute('bundle', new Float32BufferAttribute(ids, 1));
  bob.onBeforeRender = (_r, _s, _c, _g, mat) => {
    if (!mat.uniforms?.colour) return;
    mat.uniforms.colour.value.copy(ink);
    if (!mat.uniforms.bends) {
      Object.assign(mat.uniforms, uniforms);
      mat.vertexShader =
        header +
        mat.vertexShader.replace(
          '#include <morphtarget_vertex>',
          '#include <morphtarget_vertex>\n' +
            rotation +
            deform +
            'objectNormal=swing(objectNormal,rotation);',
        );
    }
  };
  bob.material = new ShaderMaterial({
    name: 'Locks',
    vertexColors: true,
    uniforms: {
      ...uniforms,
      identify: { value: false },
      scaleFactor: { value: scale },
      crown: { value: origin[1] - centre.y / scale },
    },
    vertexShader: `
      #include <morphtarget_pars_vertex>
      uniform float scaleFactor,crown;
      ${header}
      varying float id;
      varying vec3 N,dye;
      varying vec2 flow;
      varying float level;
      varying vec2 polar;
      void main(){
        ${rotation}
        N=normalMatrix*swing(normal,rotation);
        id=bundle;
        dye=color;
        flow=uv;
        level=crown-position.y/scaleFactor;
        polar=position.xz+vec2(0.,.003);
        #include <begin_vertex>
        #include <morphtarget_vertex>
        ${deform}
        gl_Position=projectionMatrix*modelViewMatrix*vec4(transformed,1.);
      }`,
    fragmentShader: `
      uniform bool identify;
      varying float id;
      varying vec3 N,dye;
      varying vec2 flow;
      varying float level;
      varying vec2 polar;
      float square(float v){return v*v;}
      void main(){
        float azimuth=atan(polar.x,polar.y);
        vec3 n=normalize(N);
        float facing=abs(n.z);
        float u=flow.x;
        float t=flow.y;
        float margin=smoothstep(.8,1.,abs(u));
        float phase=sin(azimuth*5.);
        float band=(level-105.+13.*sin(azimuth*3.)+5.*cos(5.*u+phase))/(9.+4.*phase);
        vec3 col=dye*(.76+.28*smoothstep(-.35,.66,n.y-.25*n.x));
        col-=vec3(.090,.084,.022)*smoothstep(.6,.92,abs(u));
        col+=vec3(.06,.043,.058)*pow(abs(cos(5.*u+t*.7+phase)),15.)*sin(3.14*t);
        float line=pow(abs(cos(3.8*u+.4+phase*.2)),120.);
        float end=smoothstep(.62,1.,t);
        col=mix(col,vec3(.96,.94,1.),clamp(margin*.52+line*(.16+.57*end)+.34*end,0.,.89));
        col=mix(col,vec3(.46,.36,.84),.82*(1.-smoothstep(.035,.30,facing)));
        float light=exp(-band*band)*smoothstep(.2,.90,facing);
        float flare=smoothstep(.18,.8,cos(u*6.+phase*2.2));
        col+=mix(vec3(.37,.09,.09),vec3(.05,.31,.29),smoothstep(-.65,.98,cos(6.*azimuth)))*light;
        col=mix(col,vec3(1.,.99,1.),smoothstep(.15,.39,light*flare));
        float spot=exp(-square((u-.44*cos(id*2.)) * 9.)-square((level-37.-16.*sin(id))/8.));
        float gloss=exp(-square((u+.59)*7.)-square((t-.81-.05*sin(id))*31.));
        col=mix(col,vec3(1.,.98,1.),smoothstep(.12,.86,max(spot,gloss)*facing));
        if(identify) col=(.47+.42*cos(2.4*id+vec3(0.,2.094,4.189)))*(.5+.5*facing);
        gl_FragColor=vec4(col,1.);
        #include <colorspace_fragment>
      }`,
  });
  fringeInk(rig, bob);
  return sway;
}
