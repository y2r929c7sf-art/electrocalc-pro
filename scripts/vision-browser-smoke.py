from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from PIL import Image,ImageDraw,ImageFont
import time
with TemporaryDirectory() as d:
 f=Path(d)/'board.png';im=Image.new('RGB',(1080,1440),(94,131,55))
 draw=ImageDraw.Draw(im)
 draw.rounded_rectangle((425,580,655,650),radius=20,fill=(220,192,155))
 for x,c in [(455,(90,45,30)),(495,(30,30,30)),(535,(185,50,35)),(610,(185,145,70))]:draw.rectangle((x,581,x+12,648),fill=c)
 im.save(f)
 # Synthetic regression fixture. It is not the user's private photograph.
 sf=Path(d)/'smd.png';sm=Image.new('RGB',(552,261),(35,111,78));g=ImageDraw.Draw(sm)
 g.rectangle((48,42,504,220),fill=(150,150,145));g.rectangle((120,42,432,220),fill=(120,181,220))
 g.rectangle((103,42,120,220),fill=(220,217,206));g.rectangle((432,42,449,220),fill=(220,217,206))
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',67)
 g.text((276,131),'13R0',font=font,fill=(23,27,30),anchor='mm');sm.save(sf)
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
   page.locator('#scan-upload').set_input_files(str(sf))
   page.wait_for_selector('#scan-image',state='visible')
   page.locator('#scan-image').evaluate('(c)=>{const r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+.5*r.width,clientY:r.top+.5*r.height,bubbles:true}))}')
   page.wait_for_selector('#scan-result',state='visible',timeout=120000)
   result=page.locator('#scan-result').inner_text()
   assert 'Resistencia SMD' in result and '13R0' in result and '13 Ω' in result,result
   page.get_by_role('button',name='Confirmar o corregir código').click()
   assert page.locator('#scan-result input').input_value()=='13R0'
   page.get_by_role('button',name='Interpretar resistencia SMD').click()
   assert '13 Ω' in page.locator('#scan-result').inner_text()
   assert not errs,errs
   browser.close()
   print(launcher.name,'OK')
