/** Render the visible eye details into their own depth-tested buffer.
 * Hair remains opaque. Each intervening lock attenuates the pigment. */
import * as T from 'three';
export const above = new Set(['Fringe', 'Curtain', 'Temple']);

function visibility(source, weight, shadow) {
  const m = new T.MeshBasicMaterial({
    color: weight ? source.color : 0,
    vertexColors: (shadow || !!weight) && source.vertexColors,
    transparent: source.transparent,
    depthWrite: !source.transparent,
    opacity: source.opacity,
    map: weight ? source.map : null,
    side: source.side,
    toneMapped: false,
    fog: false,
  });
  // Multiply the existing pigment under the lid without changing its
  // coverage. A shadow over a cheek must leave the auxiliary buffer empty.
  if (shadow) {
    m.blending = T.CustomBlending;
    m.blendSrc = m.blendSrcAlpha = T.ZeroFactor;
    m.blendDst = T.OneMinusSrcAlphaFactor;
    m.blendDstAlpha = T.OneFactor;
  }
  m.onBeforeCompile = (s) => {
    s.uniforms.pigmentWeight = { value: shadow ? 1 : weight };
    s.fragmentShader =
      'uniform float pigmentWeight;\n' +
      s.fragmentShader.replace(
        '#include <opaque_fragment>',
        `vec3 pigment = sqrt(max(outgoingLight,vec3(0.)));
        #ifdef OPAQUE
          gl_FragColor = vec4(pigment * pigmentWeight, pigmentWeight);
        #else
          gl_FragColor = vec4(pigment, pigmentWeight * diffuseColor.a);
        #endif`,
      );
  };
  return m;
}

// Front surfaces between the face and viewer each reduce the existing
// signal. Depth testing skips roots behind the head or behind the eyes.
// This is a pass in the face buffer only; the hair stays opaque on screen.
function screen(amount) {
  return new T.MeshBasicMaterial({
    transparent: true,
    depthWrite: false,
    toneMapped: false,
    fog: false,
    side: T.FrontSide,
    opacity: amount,
    blending: T.CustomBlending,
    blendSrc: T.ZeroFactor,
    blendDst: T.OneMinusSrcAlphaFactor,
    blendSrcAlpha: T.ZeroFactor,
    blendDstAlpha: T.OneMinusSrcAlphaFactor,
  });
}

export function details(
  root,
  uniform,
  weights = { Brows: 0.72, Kohl: 0.34, Lashes: 0.45, Iris: 0.215, Sclera: 0.07 },
) {
  const stack = [];
  const filter = screen(0.19);
  const skull = root.getObjectByName('Head');
  root.traverse((item) => {
    if (!item.isMesh) return;
    const src = item.material,
      id = src.name;
    const hair = above.has(item.name);
    if (hair || id in weights || ['Skin', 'Overhang', 'Ears'].includes(id)) {
      stack.push({
        item,
        mask: hair ? filter : visibility(src, weights[id] ?? 0, id === 'Overhang'),
        hair,
      });
    } else stack.push({ item });
  });
  const front = new T.Vector3(),
    sight = new T.Vector3(),
    clear = new T.Color();
  let target;
  return {
    render(renderer, camera, strength = 1) {
      uniform.opacity.value = 0;
      if (!strength || !stack.some((p) => p.hair && p.item.visible)) return;
      skull.updateWorldMatrix(true, false);
      front.set(0, 0, 1).transformDirection(skull.matrixWorld);
      const q = -camera.getWorldDirection(sight).dot(front);
      const amount = strength * T.MathUtils.smoothstep(q, 0.33, 0.9);
      if (!amount) return;
      renderer.getCurrentViewport(uniform.bounds.value);
      const { z: w, w: h } = uniform.bounds.value;
      if (!w || !h) return;
      target ??= new T.WebGLRenderTarget(w, h, {
        samples: Math.min(4, renderer.capabilities.maxSamples),
      });
      target.setSize(w, h);
      const prev = renderer.getRenderTarget(),
        alpha = renderer.getClearAlpha(),
        auto = renderer.autoClear;
      renderer.getClearColor(clear);
      try {
        for (const p of stack) {
          p.mat = p.item.material;
          p.visible = p.item.visible;
          p.order = p.item.renderOrder;
          if (!p.mask) p.item.visible = false;
          else {
            p.item.material = p.mask;
            if (p.hair) p.item.renderOrder = 2;
          }
        }
        renderer.autoClear = true;
        renderer.setRenderTarget(target);
        renderer.setClearColor(0, 0);
        renderer.render(root, camera);
        uniform.pigment.value = target.texture;
        uniform.opacity.value = amount;
      } finally {
        renderer.setRenderTarget(prev);
        renderer.setClearColor(clear, alpha);
        renderer.autoClear = auto;
        for (const p of stack) {
          p.item.material = p.mat;
          p.item.visible = p.visible;
          p.item.renderOrder = p.order;
        }
      }
    },
    dispose() {
      for (const p of stack) if (!p.hair) p.mask?.dispose();
      filter.dispose();
      target?.dispose();
      uniform.pigment.value = null;
    },
  };
}
