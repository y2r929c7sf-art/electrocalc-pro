from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from PIL import Image,ImageDraw
import time
with TemporaryDirectory() as d:
 f=Path(d)/'board.png';im=Image.new('RGB',(1080,1440),(94,131,55))
 draw=ImageDraw.Draw(im)
 draw.rounded_rectangle((425,580,655,650),radius=20,fill=(220,192,155))
 for x,c in [(455,(90,45,30)),(495,(30,30,30)),(535,(185,50,35)),(610,(185,145,70))]:draw.rectangle((x,581,x+12,648),fill=c)
 im.save(f)
 with sync_playwright() as p:
  for launcher in [p.chromium,p.webkit]:
   browser=launcher.launch()
   page=browser.new_page(viewport={'width':390,'height':844},has_touch=True)
   errs=[];page.on('pageerror',lambda e:errs.append(str(e)))
   page.goto('http://127.0.0.1:8765/preview-v2/',wait_until='domcontentloaded')
   page.locator('[data-tool="10"]').first.click()
   page.locator('#scan-upload').set_input_files(str(f))
   page.wait_for_selector('#scan-image',state='visible')
   page.locator('#scan-image').evaluate('(c)=>{const r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+.5*r.width,clientY:r.top+.427*r.height,bubbles:true}))}')
   page.wait_for_selector('#scan-result',state='visible',timeout=120000)
   assert 'No se pudo cargar el motor' not in page.locator('#scan-status').inner_text()
   assert page.locator('#scan-result .scan-title').inner_text()
   assert not errs,errs
   page.get_by_role('button',name='Otra pieza').click()
   assert not page.locator('#scan-result').is_visible()
   browser.close()
   print(launcher.name,'OK')
