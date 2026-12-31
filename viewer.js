import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { toon } from './studio/toon.js';
import lighting from './lighting.json';

const $ = id => document.getElementById(id);
const keys = ['baker','opal','shion','fujisuzu','botan','shizuku'];
const titles = keys.map(k => k[0].toUpperCase()+k.slice(1));
const stage = $('stage');
const scene = new T.Scene();
const camera = new T.OrthographicCamera(-1,1,1,-1,.01,10);
const renderer = new T.WebGLRenderer({canvas:stage.querySelector('canvas'),alpha:true,antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
const controls = new OrbitControls(camera,renderer.domElement);
controls.minZoom=.65;
controls.maxZoom=6;
const draw=()=>renderer.render(scene,camera);
controls.addEventListener('change',draw);
const keyLight=new T.DirectionalLight(0xfff5e9,1.55);
scene.add(new T.HemisphereLight(0xfffafa,0xffefe7,2.15),keyLight);
for(const [x,y,z,color,power] of [[3,1,4,0xe6f2ff,.72],[0,2,-4,0xfff6ff,1.8]]){
 const light=new T.DirectionalLight(color,power);
 light.position.set(x,y,z);
 scene.add(light);
}
const loader=new GLTFLoader();
let current,brush,revision=0,frame=.44,center=new T.Vector3();
function resize(){
 const w=stage.clientWidth,h=stage.clientHeight;
 const s=frame/2*Math.max(1,h/w);
 renderer.setSize(w,h,false);
 Object.assign(camera,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});
 camera.updateProjectionMatrix();draw();
}
new ResizeObserver(resize).observe(stage);
function turn(angle){
 controls.target.copy(center);
 const a=angle*Math.PI/180;
 camera.position.copy(center).add(new T.Vector3(Math.sin(a),0,Math.cos(a)));
 camera.zoom=1;controls.update();resize();
}
function refresh(){
 const angle=+$('light').value*Math.PI/180;
 $('degrees').textContent=$('light').value+'°';
 $('sdf').disabled=!$('toon').checked;
 keyLight.position.set(Math.sin(angle),.53,Math.cos(angle)).normalize();
 if(brush){
   brush.active($('toon').checked);
   brush.uniforms.sun.value.copy(keyLight.position);
   brush.uniforms.useFaceField.value=Number($('sdf').checked);
   brush.uniforms.withHair.value=Number($('hair').checked);
   brush.update();
 }
 current?.traverse(m=>{
   if(!m.isMesh)return;
   const key=m.userData.layer;
   m.visible=key==='base'||$(key)?.checked===true;
   m.material.wireframe=$('wire').checked;
   for(const [name,i] of Object.entries(m.morphTargetDictionary||{})){
     if(['BlinkL','BlinkR'].includes(name))m.morphTargetInfluences[i]=+$('blink').value;
     if(['aa','A'].includes(name))m.morphTargetInfluences[i]=+$('mouth').value;
   }
 });
 draw();
}
function dispose(root){
 const resources=new Set();
 root.traverse(m=>{
   if(!m.isMesh)return;
   resources.add(m.geometry);resources.add(m.material);
   if(m.skeleton)resources.add(m.skeleton);
   for(const entry of Object.values(m.material))if(entry?.isTexture)resources.add(entry);
 });
 for(const r of resources)r.dispose();
}
function reset(){
 $('toon').checked=$('sdf').checked=true;
 $('light').value=-22;
 $('hair').checked=$('accessories').checked=$('headphones').checked=true;
 $('wire').checked=false;
 $('mouth').value=$('blink').value=0;
 refresh();turn(0);
}
async function show(id){
 const seq=++revision;
 const name=titles[keys.indexOf(id)];
 const url=window.embedded?.[id] || './portraits/'+id+'/portrait.glb';
 $('status').textContent='Loading '+name+'…';
 document.body.dataset.ready='';
 const bytes=await fetch(url).then(r=>{if(!r.ok)throw Error(r.status);return r.arrayBuffer()});
 const {scene:root}=await loader.parseAsync(bytes,'');
 if(seq!==revision){dispose(root);return;}
 if(current){brush.dispose();scene.remove(current);dispose(current);}
 current=root;scene.add(root);
 let triangles=0;
 const bounds=new T.Box3();
 root.updateMatrixWorld(true);
 for(const id of ['headphones','accessories'])$(id).parentElement.style.display='none';
 root.traverse(m=>{
   if(!m.isMesh)return;
   m.name=m.name.replace(/^(Base|Hair|Accessories|Headphones)_/,'');
   triangles+=m.geometry.index.count/3;
   // Rigid locks use the head joint's local frame. Fit the assembled world bounds.
   bounds.union(new T.Box3().setFromBufferAttribute(m.geometry.attributes.position).applyMatrix4(m.matrixWorld));
   if(['headphones','accessories'].includes(m.userData.layer))$(m.userData.layer).parentElement.style.display='';
   m.frustumCulled=false;
 });
 // The studio code uses a down-positive measurement system. The packaged
 // landmark table is stored in Y-up millimetres, like the GLB at 1000x.
 const marks=Object.fromEntries(Object.entries(lighting[id]).map(([k,[x,y,z]])=>[k,[x,-y,z]]));
 brush=toon(root,{marks,scale:.001,origin:[0,0,0]},{
   role:m=>m.userData.layer==='hair'?'HAIR':m.name==='Face'?'SKIN':undefined
 });
 const dims=bounds.getSize(new T.Vector3());
 bounds.getCenter(center);frame=Math.max(dims.x,dims.y)*1.085;
 $('spring').hidden = id !== 'shizuku' || Boolean(window.embedded) || import.meta.env.DEV;
 $('title').textContent=name;
 $('info').textContent=triangles.toLocaleString('en-US')+' triangles  ·  '+(bytes.byteLength/1e6).toFixed(2)+' MB';
 $('download').href=url;$('download').download=id+'.glb';
 for(const b of $('tabs').children)b.setAttribute('aria-pressed',b.dataset.id===id);
 $('status').textContent='';
 reset();
 document.body.dataset.ready=id;
}
function load(){
 const id=location.hash.slice(1);
 show(keys.includes(id)?id:keys[0]).catch(e=>{$('status').textContent='Unable to load this portrait. Check your connection and reload the page.';console.error(e)});
}
keys.forEach((key,i)=>{
 const b=document.createElement('button');
 b.textContent=titles[i];b.dataset.id=key;b.onclick=()=>{location.hash=key};
 $('tabs').append(b);
});
for(const b of document.querySelectorAll('[data-angle]'))b.onclick=()=>turn(+b.dataset.angle);
for(const input of document.querySelectorAll('input'))input.oninput=refresh;
$('reset').onclick=reset;
window.addEventListener('hashchange',load);load();
