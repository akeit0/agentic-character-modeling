import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import validator from 'gltf-validator';

for(const key of ['shion','fujisuzu','botan','baker','opal']){
 test('Portrait · '+key,async()=>{
   const folder='portraits/'+key+'/';
   const bytes=readFileSync(folder+'portrait.glb');
   const data=JSON.parse(readFileSync(folder+'report.json','utf8'));
   const {issues}=await validator.validateBytes(bytes);
   assert.equal(issues.numErrors+issues.numWarnings,0,JSON.stringify(issues.messages.slice(0,3)));
   const doc=JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)).toString());
   assert.equal(data.files.portrait.sha256,createHash('sha256').update(bytes).digest('hex'));
   const layers=new Map();
   for(const m of doc.meshes){
      const q=m.primitives[0],p=doc.accessors[q.attributes.POSITION];
      const tri=doc.accessors[q.indices].count/3;
      assert.equal(data.meshes[m.name].triangles,tri);
      assert.equal(data.meshes[m.name].vertices,p.count);
      assert.ok(p.min[1]>=-.044,'unexpected geometry below portrait cut');
      layers.set(m.extras.layer,(layers.get(m.extras.layer)||0)+tri);
   }
   for(const name of ['base','hair','accessories',...(key==='opal'?['headphones']:[])]){
      assert.equal(layers.get(name),data.files[name].triangles);
   }
   assert.ok(doc.meshes[0].extras.targetNames.includes('BlinkL'));
   assert.equal([...layers.values()].reduce((a,b)=>a+b),data.files.portrait.triangles);
 });
}
