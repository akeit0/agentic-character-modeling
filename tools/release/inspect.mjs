import {chromium} from 'playwright';
import {pathToFileURL} from 'node:url';
import {mkdirSync,readFileSync} from 'node:fs';
const [file,dest]=process.argv.slice(2);
mkdirSync(dest,{recursive:true});
const browser=await chromium.launch({args:['--enable-unsafe-swiftshader']}).catch(()=>chromium.launch({channel:'msedge',args:['--enable-unsafe-swiftshader']}));
const errors=[];
try {
 const page=await browser.newPage({viewport:{width:1160,height:890},deviceScaleFactor:1});
 page.on('pageerror',e=>errors.push(e.message));
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,160))});
 await page.goto(/^https?:/.test(file) ? file : pathToFileURL(file).href);
 await page.waitForSelector('body[data-ready="baker"]');
 await page.screenshot({path:dest+'/viewer.png'});
 await page.addStyleTag({content:'#stage{width:560px;height:560px;min-height:0;border-radius:0}aside{position:absolute;right:0;top:150px}'});
 const ids=['shion','fujisuzu','baker','opal','botan','shizuku'];
 for(const id of ids){
   await page.locator('[data-id='+id+']').click();
   await page.waitForSelector('body[data-ready="'+id+'"]');
   for(const mode of ['front','quarter','side','back','other','blink','base','west','east','normals','standard']){
     await page.evaluate(mode=>{
       const click=id=>document.getElementById(id).click();
       click('reset');
       const angle={quarter:45,side:90,back:180,other:-45}[mode];
       if(angle){
        const b=document.querySelector('[data-angle="45"]');b.dataset.angle=angle;b.click();b.dataset.angle=45;
       }
       if(mode==='blink')for(const id of ['blink','mouth']){
         const el=document.getElementById(id);el.value=id==='blink'?1:.7;el.dispatchEvent(new Event('input'));
       }
       if(mode==='base'){click('hair');click('accessories');click('headphones')}
       if(['west','east','normals','standard'].includes(mode)){
         const light=document.getElementById('light');
         light.value=mode==='west'?-75:75;
         light.dispatchEvent(new Event('input'));
         if(mode==='normals')click('sdf');
         if(mode==='standard')click('toon');
       }
     },mode);
     await page.locator('#stage').screenshot({path:dest+'/'+id+'-'+mode+'.png'});
   }
   const variants=['west','east','normals','standard'].map(mode=>readFileSync(dest+'/'+id+'-'+mode+'.png').toString('base64'));
   if(new Set(variants).size!==4)throw Error('Lighting toggle failed for '+id);
   console.log(id,await page.locator('#info').innerText());
 }
 const board=await browser.newPage();
 const tile=(id,mode)=>'<img style="width:100%;display:block" src="data:image/png;base64,'+readFileSync(dest+'/'+id+'-'+mode+'.png').toString('base64')+'">';
 for(const [title,modes,width] of [['collection',['front'],1980],['checks',['front','quarter','side','back','other','blink','base'],1260],['lighting',['west','east','normals','standard'],880]]){
  const cols=modes.length===1?ids.length:modes.length;
  await board.setViewportSize({width,height:width/cols*(modes.length===1?1:ids.length)});
  await board.setContent('<body style="margin:0;display:grid;grid-template-columns:repeat('+cols+',1fr)">'+ids.map(id=>modes.map(mode=>tile(id,mode)).join('')).join('')+'</body>');
  await board.screenshot({path:dest+'/'+title+'.png'});
 }
 if(errors.length)throw Error(errors.slice(0,4).join('\n'));
}finally{await browser.close()}
