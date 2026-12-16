import { chromium } from 'playwright';
import assert from 'node:assert/strict';
const browser=await chromium.launch({headless:true});
try {
 const context=await browser.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 const page=await context.newPage();
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://localhost:8080/',{waitUntil:'networkidle'});
 await page.evaluate(()=>navigator.serviceWorker.ready.then(()=>true));
 await page.reload({waitUntil:'networkidle'});
 await page.waitForFunction(()=>!!navigator.serviceWorker.controller);
 assert.ok((await page.locator('body').innerText()).length>100);
 await context.setOffline(true);
 await page.reload({waitUntil:'load'});
 assert.ok((await page.locator('body').innerText()).length>100);
 assert.deepEqual(errors,[]);
 console.log('Mobile viewport and offline reload passed');
} finally {await browser.close()}
