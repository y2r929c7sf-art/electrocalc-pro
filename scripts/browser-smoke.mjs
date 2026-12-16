import { chromium, webkit } from 'playwright';
import assert from 'node:assert/strict';
const engine=process.env.BROWSER==='webkit'?webkit:chromium;
const browser=await engine.launch({headless:true});
try {
 const context=await browser.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 const page=await context.newPage();page.setDefaultTimeout(15000);page.setDefaultNavigationTimeout(30000);
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://localhost:8080/',{waitUntil:'networkidle'});
 await page.evaluate(()=>navigator.serviceWorker.ready.then(()=>true));
 await page.reload({waitUntil:'networkidle'});
 await page.waitForFunction(()=>!!navigator.serviceWorker.controller);
 assert.ok((await page.locator('body').innerText()).length>100);
 assert.equal(await page.locator('#nav button').count(),50);
 for(let j=0;j<50;j++){await page.locator('#nav button').nth(j).click();assert.ok((await page.locator('#main h2').innerText()).length>0);const out=page.locator('#out');if(await out.count())assert.ok((await out.innerText()).trim().length>0,'Empty output for tool '+j)}
 await page.locator('#nav button').nth(2).click();
 assert.match(await page.locator('#out').innerText(),/4[.,]7 kΩ/);
 await page.locator('#languageToggle').click();
 assert.equal(await page.locator('#main h2').innerText(),'SMD to value');
 assert.equal(await page.locator('html').getAttribute('lang'),'en');
 await page.locator('#languageToggle').click();
 assert.equal(await page.locator('#main h2').innerText(),'SMD a valor');
 await page.locator('#toolSearch').fill('checksum');
 assert.ok(await page.locator('#nav button:visible').count()>0);
 await page.locator('#toolSearch').fill('');
 const prepared=await page.evaluate(async()=>{const ch=new MessageChannel();return await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(Error('OCR preparation timeout')),180000);ch.port1.onmessage=e=>{clearTimeout(timer);ch.port1.close();resolve(e.data)};navigator.serviceWorker.controller.postMessage({type:'PREPARE_OCR'},[ch.port2])})});
 assert.equal(prepared.ok,true,prepared.error);
 // Stop the actual origin server instead of relying on WebKit offline emulation.
 const {kill}=await import('node:process');
 if(!process.env.TEST_SERVER_PID)throw Error('TEST_SERVER_PID required');
 kill(Number(process.env.TEST_SERVER_PID),'SIGTERM');
 await new Promise(r=>setTimeout(r,500));
 await assert.rejects(fetch('http://localhost:8080/'));
 await page.goto('http://localhost:8080/',{waitUntil:'load'});
 await page.waitForFunction(()=>!!navigator.serviceWorker.controller);
 assert.ok((await page.locator('body').innerText()).length>100);
 const code=await page.evaluate(async()=>{await new Promise((resolve,reject)=>{const s=document.createElement('script');s.src='./vendor/ocr/tesseract.min.js';s.onload=resolve;s.onerror=reject;document.head.append(s)});const base=new URL('./vendor/ocr/',location.href);const worker=await Tesseract.createWorker('eng',1,{workerPath:new URL('worker.min.js',base).href,corePath:base.href,langPath:base.href});try{const c=document.createElement('canvas');c.width=400;c.height=160;const ctx=c.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,400,160);ctx.fillStyle='black';ctx.font='bold 100px Arial';ctx.fillText('472',80,115);await worker.setParameters({tessedit_char_whitelist:'0123456789',tessedit_pageseg_mode:'7'});return (await worker.recognize(c)).data.text.trim()}finally{await worker.terminate()}});
 assert.equal(code,'472');
 assert.deepEqual(errors,[]);
 console.log('Mobile viewport and offline reload passed');
} finally {await browser.close()}
