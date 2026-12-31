import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {Box3,Matrix4,Vector3,Quaternion} from 'three';
import profiles from '../tools/release/layers.json' with {type:'json'};
import validator from 'gltf-validator';

for(const key of Object.keys(profiles)){
 test('Portrait · '+key,async()=>{
   const folder='portraits/'+key+'/';
   const bytes=readFileSync(folder+'portrait.glb');
   const data=JSON.parse(readFileSync(folder+'report.json','utf8'));
   const {issues}=await validator.validateBytes(bytes);
   assert.equal(issues.numErrors+issues.numWarnings,0,JSON.stringify(issues.messages.slice(0,3)));
   const doc=JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)).toString());
   assert.equal(data.files.portrait.sha256,createHash('sha256').update(bytes).digest('hex'));
   const layers=new Map(), frames=new Map();
   function visit(i,parent){
      const n=doc.nodes[i];
      const transform=n.matrix ? new Matrix4().fromArray(n.matrix) : new Matrix4().compose(
        new Vector3(...(n.translation||[])),new Quaternion(...(n.rotation||[])),new Vector3(...(n.scale||[1,1,1])));
      transform.premultiply(parent);
      if(n.mesh!==undefined)frames.set(doc.meshes[n.mesh],transform);
      for(const child of n.children||[])visit(child,transform);
   }
   for(const root of doc.scenes[doc.scene].nodes)visit(root,new Matrix4());
   for(const m of doc.meshes){
      const q=m.primitives[0],p=doc.accessors[q.attributes.POSITION];
      const tri=doc.accessors[q.indices].count/3;
      assert.equal(data.meshes[m.name].triangles,tri);
      assert.equal(data.meshes[m.name].vertices,p.count);
      const bounds=new Box3(new Vector3(...p.min),new Vector3(...p.max)).applyMatrix4(frames.get(m));
      assert.ok(bounds.min.y>=-.044,'unexpected geometry below portrait cut');
      layers.set(m.extras.layer,(layers.get(m.extras.layer)||0)+tri);
   }
   for(const name of ['base','hair','accessories','headphones'].filter(k=>profiles[key][k])){
      assert.equal(layers.get(name),data.files[name].triangles);
   }
   assert.ok(doc.meshes[0].extras.targetNames.includes('BlinkL'));
   assert.equal([...layers.values()].reduce((a,b)=>a+b),data.files.portrait.triangles);
 });
}
