import {test} from 'node:test';
import assert from 'node:assert/strict';
import {DataUtils} from 'three';
import {bakeShadows,layout} from '../studio/shadows.js';

test('Face fields sweep across the head in order',()=>{
 const {samples,w,h,count}=bakeShadows(layout,48,32);
 assert.equal(count,9);
 for(let i=0;i<w*h;i++){
    const values=Array.from({length:count},(_,k)=>DataUtils.fromHalfFloat(samples[k*w*h+i]));
    assert.ok(values[0]>0 && values.at(-1)<0);
    assert.ok(values.every((d,k)=>Number.isFinite(d)&&(!k||d<=values[k-1])));
 }
 const bad=structuredClone(layout);
 bad.terminators[4][0]=20;
 assert.throws(()=>bakeShadows(bad),/monotonically/);
});
