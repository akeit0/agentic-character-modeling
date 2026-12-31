import * as T from 'three';
const el = id => document.getElementById(id);
const data = JSON.parse(el('geometry').textContent);
const unpack = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const canvas = document.querySelector('canvas');
const scene = new T.Scene();
const renderer = new T.WebGLRenderer({canvas, alpha: true, antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const camera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 10);
camera.position.z = 4;
const group = new T.Group();
scene.add(group);
const g = new T.BufferGeometry();
g.setAttribute('position',new T.BufferAttribute(new Float32Array(unpack(data.p)),3));
g.setIndex(new T.BufferAttribute(data.index16?new Uint16Array(unpack(data.f)):new Uint32Array(unpack(data.f)),1));
g.computeVertexNormals();
g.center();
g.computeBoundingBox();
g.scale(...Array(3).fill(2/g.boundingBox.max.y*.5));
// Offset only the outside. Lines behind a thin hem must stay hidden.
g.addGroup(0,data.outer,0);
g.addGroup(data.outer,g.index.count-data.outer,1);
function surface(material) {
  const outside = material.clone();
  outside.polygonOffset = true;
  outside.polygonOffsetFactor = 1;
  outside.polygonOffsetUnits = 2;
  return [outside,material];
}
const clay = surface(new T.MeshStandardMaterial({color:0xd5c7ed,roughness:.63}));
const normal = surface(new T.MeshNormalMaterial());
const mesh = new T.Mesh(g,clay);
group.add(mesh);
// Per-face IDs keep the edge between adjacent locks sharp without
// introducing new seams into the actual mesh or its vertex normals.
let colored, separate, expanded=false;
if(data.regions) {
  const flat=g.toNonIndexed();
  const color=new Float32Array(flat.attributes.position.count*3);
  const palette=data.colors.map(c=>new T.Color(c));
  const labels=new Uint8Array(unpack(data.regions));
  const lining=new T.Color(0x817596);
  for(let i=0;i<flat.attributes.position.count;i++) {
    (i<data.outer?palette[data.families?.[labels[Math.floor(i/3)]] ?? labels[Math.floor(i/3)]]:lining).toArray(color,i*3);
  }
  flat.setAttribute('color',new T.BufferAttribute(color,3));
  colored=new T.Mesh(flat,surface(new T.MeshStandardMaterial({vertexColors:true,roughness:.8})));
  group.add(colored);
  el('locks').hidden=false;
  if(data.families) {
    el('separate').hidden=false;
    el('locks').textContent='Main lock colors';
    document.querySelector('p').textContent='Drag to rotate and scroll to zoom. Use Spread locks to inspect major locks and branching tips.';
    const source=g.attributes.position.array.slice();
    const n=source.length/6;
    const owners=new Uint16Array(n);
    const offsets=palette.map(()=>new T.Vector3());
    for(let i=0;i<data.outer;i++) owners[g.index.array[i]]=data.families[labels[Math.floor(i/3)]];
    for(let i=0;i<n;i++){
      const v=offsets[owners[i]];
      v.x+=source[3*i]; v.z+=source[3*i+2];
    }
    offsets.forEach(v=>v.normalize().multiplyScalar(.48));
    el('separate').onclick=()=>{
      el('separate').ariaPressed=String(el('separate').ariaPressed!=='true');
      draw();
    };
    // Translate a complete connected component, including its lining and rim.
    separate=on=>{
      const dst=g.attributes.position;
      dst.array.set(source);
      if(on){
        for(let i=0;i<dst.count;i++){
          const v=offsets[owners[i%n]];
          dst.array[3*i]+=v.x;
          dst.array[3*i+2]+=v.z;
        }
      }
      dst.needsUpdate=true;
      const copy=flat.attributes.position;
      for(let i=0;i<copy.count;i++)copy.copyAt(i,dst,g.index.array[i]);
      copy.needsUpdate=true;
      g.computeBoundingSphere();
      flat.computeBoundingSphere();
    };
  }
}
const paths = new T.Group();
const pens = [0x594c96,0x226276,0x97416a,0x574573,0x97416a,0x226276];
data.paths.forEach((patch,i)=>{
  const pen = new T.LineBasicMaterial({color:pens[i]});
  for(const ids of patch){
    const line = new T.BufferGeometry();
    line.setAttribute('position',g.getAttribute('position'));
    line.setIndex(ids);
    paths.add(new T.Line(line,pen));
  }
});
group.add(paths);
scene.add(new T.HemisphereLight(0xfffaff,0xb497bc,1.05));
function light(x,y,z,color,power){
  const lamp=new T.DirectionalLight(color,power);
  lamp.position.set(x,y,z);
  scene.add(lamp);
  return lamp;
}
const key=light(-4,4,2,0xfff5e8,2.15);
if(data.families){
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  mesh.castShadow=mesh.receiveShadow=key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-1.55,right:1.55,bottom:-1.55,top:1.55,near:3,far:9});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias=-.00015;
  key.shadow.normalBias=.002;
  key.shadow.radius=3;
}
light(4,1,-2,0xd4e4ff,2.5);
light(1,-2,2,0xffd9ce,.42);
const home=data.families?[180,0]:[-38,10];
let [yaw,pitch]=home, zoom=1;
const angles=[['Front',0,0],['Left oblique',-38,10],['Right oblique',38,10],['Profile',90,0],['Rear oblique',137,12],['Rear',180,0],['Crown',0,80],['From below',-22,-55]];
function draw(){
  const aspect=canvas.clientWidth/canvas.clientHeight;
  const apart=el('separate').ariaPressed==='true';
  if(apart!==expanded){
    expanded=apart;
    separate(apart);
  }
  const h=(expanded?1.54:1.16)/zoom*Math.max(1,1/aspect);
  Object.assign(camera,{left:-h*aspect,right:h*aspect,top:h,bottom:-h});
  camera.updateProjectionMatrix();
  group.rotation.set(pitch*Math.PI/180,-yaw*Math.PI/180,0,'XYZ');
  mesh.visible=!colored || el('locks').ariaPressed!=='true';
  if(colored)colored.visible=!mesh.visible;
  paths.visible=el('lines').ariaPressed==='true';
  mesh.material=el('normal').ariaPressed==='true'?normal:clay;
  angles.forEach(([,a,b],i)=>el('angles').children[i].ariaPressed=String(a===yaw&&b===pitch));
  renderer.render(scene,camera);
}
for(const [title,a,b] of angles){
  const btn=document.createElement('button');
  btn.textContent=title;
  btn.onclick=()=>{yaw=a;pitch=b;draw()};
  el('angles').appendChild(btn);
}
for(const id of ['normal','lines','locks'])el(id).onclick=()=>{
  if(id!=='lines')el(id==='normal'?'locks':'normal').ariaPressed='false';
  el(id).ariaPressed=String(el(id).ariaPressed!=='true');
  draw();
};
el('reset').onclick=()=>{
  zoom=1; [yaw,pitch]=home;
  el('separate').ariaPressed='false';
  el('locks').ariaPressed=el('normal').ariaPressed=el('lines').ariaPressed='false';
  draw();
};
canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
canvas.onpointermove=e=>{
  if(!canvas.hasPointerCapture(e.pointerId))return;
  yaw-=.45*e.movementX;
  pitch=Math.max(-90,Math.min(90,pitch+.45*e.movementY));
  draw();
};
canvas.addEventListener('wheel',e=>{
  e.preventDefault();
  zoom=Math.max(.65,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));
  draw();
},{passive:false});
function resize(){
  renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);
  draw();
}
window.onresize=resize;
resize();
