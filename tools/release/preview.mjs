// Build a local-file viewer without telemetry, downloads or a runtime server.
import {build} from 'vite';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
const [root,dest]=process.argv.slice(2);
const bundle=await build({configFile:false,logLevel:'error',build:{write:false,lib:{formats:['iife'],name:'Portraits',entry:resolve(root,'viewer.js')},minify:true}});
const script=(Array.isArray(bundle)?bundle[0]:bundle).output.find(c=>c.type==='chunk').code;
const license=readFileSync(new URL('../LICENSE',import.meta.resolve('three')),'utf8');
const models=Object.fromEntries(Object.keys(JSON.parse(readFileSync(resolve(root,'lighting.json'),'utf8'))).map(id=>[id,'data:model/gltf-binary;base64,'+readFileSync(resolve(root,'portraits',id,'portrait.glb')).toString('base64')]));
const html=readFileSync(resolve(root,'index.html'),'utf8').replace('<script type="module" src="./viewer.js"></script>',()=>'<\x21-- Three.js\n'+license+'-->\n<script>window.embedded='+JSON.stringify(models)+';'+script.replace(/<\/script/gi,'<\\/script')+'</script>');
writeFileSync(dest,html);
