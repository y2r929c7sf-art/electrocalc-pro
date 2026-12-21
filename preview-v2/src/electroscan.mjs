// Tap-guided PCB recognition, inference and OCR stay in the browser.
const labels=['Resistencia','Condensador','Diodo','LED','Circuito integrado','Conector','Interruptor','Conector de pines','Cristal','Punto de prueba'];
const localLabels=['No identificado','Resistencia','Diodo','Condensador','Circuito integrado'];
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const runtimeURL=new URL('../vendor/vision/ort.wasm.min.mjs',import.meta.url);
let ortPromise,globalPromise,localPromise;
async function getORT(){
  if(!ortPromise)ortPromise=import(runtimeURL.href).then(o=>{o.env.wasm.numThreads=1;o.env.wasm.wasmPaths=new URL('../vendor/vision/',import.meta.url).href;return o;}).catch(e=>{ortPromise=null;throw e});
  return ortPromise;
}
async function session(name){
  const o=await getORT();
  return o.InferenceSession.create(new URL('../vendor/vision/'+name,import.meta.url).href,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
}
const globalModel=()=>globalPromise??=(session('pcb.onnx').catch(e=>{globalPromise=null;throw e}));
const localModel=()=>localPromise??=(session('axial.onnx').catch(e=>{localPromise=null;throw e}));
export function selectDetection(detections,x,y,threshold=.62){
  return detections.filter(d=>d.score>=threshold&&x>=d.x&&x<=d.x+d.w&&y>=d.y&&y<=d.y+d.h)
    .sort((a,b)=>{const cost=d=>Math.hypot((x-d.x-d.w/2)/Math.max(1,d.w),(y-d.y-d.h/2)/Math.max(1,d.h))+.5*(1-d.score);return cost(a)-cost(b)})[0]||null;
}
function iou(a,b){
 const w=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x)),h=Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));return w*h/(a.w*a.h+b.w*b.h-w*h||1);
}
export function decodeDetections(data,dims,transform){
 if(dims.length!==3||dims[0]!==1||dims[1]!==14)throw Error('Formato de modelo inesperado');
 const n=dims[2],{x,y,scale,px,py,width,height}=transform,dets=[];
 for(let i=0;i<n;i++){
  let score=0,cls=-1;
  for(let c=0;c<labels.length;c++){const p=data[(c+4)*n+i];if(p>score){score=p;cls=c}}
  if(score<.35)continue;
  const cx=data[i],cy=data[n+i],w=data[2*n+i],h=data[3*n+i];
  const l=clamp((cx-w/2-px)/scale+x,0,width),t=clamp((cy-h/2-py)/scale+y,0,height),r=clamp((cx+w/2-px)/scale+x,0,width),b=clamp((cy+h/2-py)/scale+y,0,height);
  if(r-l>=5&&b-t>=5)dets.push({x:l,y:t,w:r-l,h:b-t,score,kind:labels[cls],source:'Modelo de placa'});
 }
 const keep=[];for(const d of dets.sort((a,b)=>b.score-a.score)){if(!keep.some(k=>iou(k,d)>.45))keep.push(d);if(keep.length>=200)break}return keep;
}
function imageTensor(o,canvas,size,box,letterbox=false){
 const tmp=document.createElement('canvas');tmp.width=tmp.height=size;
 const ctx=tmp.getContext('2d',{willReadFrequently:true});ctx.fillStyle='rgb(114,114,114)';ctx.fillRect(0,0,size,size);
 const scale=letterbox?size/Math.max(box.w,box.h):size/box.w,w=box.w*scale,h=box.h*scale,px=(size-w)/2,py=(size-h)/2;
 ctx.drawImage(canvas,box.x,box.y,box.w,box.h,px,py,w,h);
 const raw=ctx.getImageData(0,0,size,size).data,N=size*size,values=new Float32Array(N*3);
 for(let i=0;i<N;i++){values[i]=raw[i*4]/255;values[i+N]=raw[i*4+1]/255;values[i+2*N]=raw[i*4+2]/255;}
 return {tensor:new o.Tensor('float32',values,[1,3,size,size]),transform:{...box,scale,px,py,width:canvas.width,height:canvas.height}};
}
async function detectFull(canvas,box={x:0,y:0,w:canvas.width,h:canvas.height}){
 const [o,s]=await Promise.all([getORT(),globalModel()]);
 const {tensor,transform}=imageTensor(o,canvas,640,box,true);
 try{const r=await s.run({[s.inputNames[0]]:tensor});return decodeDetections(r[s.outputNames[0]].data,r[s.outputNames[0]].dims,transform)}finally{tensor.dispose()}
}
async function detectNear(canvas,x,y){const side=Math.min(canvas.width,canvas.height)*.48,l=clamp(x-side/2,0,canvas.width-side),t=clamp(y-side/2,0,canvas.height-side);return selectDetection(await detectFull(canvas,{x:l,y:t,w:side,h:side}),x,y,.64)}
function softmax(logits){const m=Math.max(...logits),p=Array.from(logits,x=>Math.exp(x-m)),sum=p.reduce((a,b)=>a+b,0);return p.map(x=>x/sum)}
// Independent axial-resistor evidence: a warm ceramic body, contrasted against
// the surrounding board, and multiple narrow transverse color transitions.
const median=a=>{a.sort((x,y)=>x-y);return a[a.length>>1]};
function profileStripes(profile){
 const lum=profile.map(p=>(p[0]+p[1]+p[2])/3),warm=profile.map(p=>p[0]-p[1]),w=profile.length,rad=Math.max(4,Math.round(w*.12)),hits=[];
 for(let j=0;j<w;j++){if(j<rad||j>=w-rad){hits.push(false);continue}
  const a=lum.slice(j-rad,j+rad+1).sort((x,y)=>x-y),base=a[Math.floor(.8*(a.length-1))];
  hits.push(base-lum[j]>18||(warm[j]>28&&warm[j]-median(warm.slice(j-rad,j+rad+1))>12));
 }
 const runs=[];let start=-1;for(let j=0;j<=w;j++){if(hits[j]&&start<0)start=j;if(!hits[j]&&start>=0){if(j-start>=1&&j-start<=w*.18)runs.push({start,end:j,center:(start+j-1)/2,rgb:profile[Math.floor((start+j-1)/2)]});start=-1}}return runs;
}
function isLegacyBoard(canvas){
 const c=document.createElement('canvas');c.width=c.height=256;const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(canvas,0,0,256,256);const d=ctx.getImageData(0,0,256,256).data;
 let olive=0,contrast=0;for(let i=0;i<d.length;i+=4){const r=d[i],g=d[i+1],b=d[i+2];if(g>r*1.015&&g-b>20&&r>45&&g<240)olive++;if(i>=4&&Math.abs((r+g+b)-(d[i-4]+d[i-3]+d[i-2]))>60)contrast++}
 const fraction=olive/(d.length/4);return fraction>.15&&fraction<.88&&contrast/(d.length/4)>.035;
}
export function axialEvidence(canvas,x,y){
 const scale=Math.min(canvas.width,canvas.height)/1080,rad=Math.ceil(110*scale),left=Math.max(0,Math.floor(x-rad)),top=Math.max(0,Math.floor(y-rad)),right=Math.min(canvas.width,Math.ceil(x+rad)),bottom=Math.min(canvas.height,Math.ceil(y+rad));
 const ww=right-left,hh=bottom-top;if(ww<24||hh<24)return null;
 const data=canvas.getContext('2d',{willReadFrequently:true}).getImageData(left,top,ww,hh).data;let best=null;
 for(const vertical of [false,true]){
  const W=vertical?hh:ww,H=vertical?ww:hh,tx=(vertical?y-top:x-left),ty=(vertical?x-left:y-top),stride=W+1,integral=new Uint32Array((W+1)*(H+1));
  const rgb=(a,b)=>{const idx=(vertical?(a*ww+b):(b*ww+a))*4;return [data[idx],data[idx+1],data[idx+2]]};
  for(let b=0;b<H;b++){let sum=0;for(let a=0;a<W;a++){const [r,g,bl]=rgb(a,b);sum+=(r-g>3&&r-bl>11&&r>110&&r-g<80)?1:0;integral[(b+1)*stride+a+1]=integral[b*stride+a+1]+sum}}
  const avg=(l,t,r,b)=>(integral[b*stride+r]-integral[t*stride+r]-integral[b*stride+l]+integral[t*stride+l])/((r-l)*(b-t));
  for(const h0 of [13,18,23,28,34,42,49])for(const w0 of [40,53,68,84,100,120,140]){
   const h=Math.max(5,Math.round(h0*scale)),w=Math.max(10,Math.round(w0*scale));if(w/h<2.15||w/h>5)continue;
   for(const dy of [-Math.floor(h/5),0,Math.floor(h/5)]){
    const cy=Math.round(ty+dy),l=Math.round(tx-w/2),r=l+w,t=cy-Math.floor(h/2),b=t+h,ring=Math.max(1,Math.floor(h/2));if(l<0||r>W||t-ring<0||b+ring>H)continue;
    const warm=avg(l,t,r,b),outside=(avg(l,t-ring,r,t)+avg(l,b,r,b+ring))/2;
    if(warm<.80||warm-outside<.30)continue;
    const profile=[];const spread=Math.max(1,Math.floor(h/5));for(let a=l;a<r;a++){const samples=[[],[],[]];for(let z=cy-spread;z<cy+spread;z++){const p=rgb(a,z);for(let i=0;i<3;i++)samples[i].push(p[i])}profile.push(samples.map(median))}
    const stripes=profileStripes(profile);if(stripes.length<2)continue;
    const score=warm-outside+.35*warm+.025*Math.min(stripes.length,4);
    if(score<.72||best&&score<=best.evidenceScore)continue;
    best={x:left+(vertical?t:l),y:top+(vertical?l:t),w:vertical?h:w,h:vertical?w:h,kind:'Resistencia',source:'Bandas y cuerpo axial',score:.8,evidenceScore:score,stripes,vertical};
   }
  }
 }
 return best;
}
// Compact colored radial bodies and bright circular electrolytic tops with
// a dark surround provide evidence independent from the neural model.
export function capacitorEvidence(canvas,x,y){
 const scale=Math.min(canvas.width,canvas.height)/1080,rad=Math.ceil(85*scale),l=Math.max(0,Math.floor(x-rad)),t=Math.max(0,Math.floor(y-rad)),r=Math.min(canvas.width,Math.ceil(x+rad)),b=Math.min(canvas.height,Math.ceil(y+rad)),w=r-l,h=b-t;
 if(w<16||h<16)return null;
 const data=canvas.getContext('2d',{willReadFrequently:true}).getImageData(l,t,w,h).data;
 const get=(a,b)=>{a=Math.round(a);b=Math.round(b);if(a<0||a>=w||b<0||b>=h)return [0,0,0];const i=(b*w+a)*4;return [data[i],data[i+1],data[i+2]]};
 const tx=x-l,ty=y-t;let best=null;
 // Saturated oval body region; not a narrow stripe on a resistor.
 const mask=new Uint8Array(w*h);for(let i=0;i<w*h;i++){const a=i*4;mask[i]=data[a]-data[a+1]>20&&data[a]-data[a+2]>35&&data[a]>120?1:0}
 for(let i=0;i<mask.length;i++){if(!mask[i])continue;const q=[i];mask[i]=0;let minX=w,minY=h,maxX=0,maxY=0,rr=0,gg=0,bb=0;
  for(let j=0;j<q.length;j++){const a=q[j],px=a%w,py=Math.floor(a/w);minX=Math.min(minX,px);maxX=Math.max(maxX,px);minY=Math.min(minY,py);maxY=Math.max(maxY,py);rr+=data[a*4];gg+=data[a*4+1];bb+=data[a*4+2];for(const [nx,ny] of [[px-1,py],[px+1,py],[px,py-1],[px,py+1],[px-1,py-1],[px+1,py-1],[px-1,py+1],[px+1,py+1]]){if(nx>=0&&nx<w&&ny>=0&&ny<h&&mask[ny*w+nx]){mask[ny*w+nx]=0;q.push(ny*w+nx)}}}
  const bw=maxX-minX+1,bh=maxY-minY+1,ratio=Math.max(bw,bh)/Math.min(bw,bh),n=q.length;
  if(Math.min(bw,bh)<27*scale||ratio<1.25||ratio>2.6||n/(bw*bh)<.59||rr/n-gg/n<34||gg/n-bb/n<(rr/n-gg/n>55?8:15)||tx<minX-5*scale||tx>maxX+5*scale||ty<minY-5*scale||ty>maxY+5*scale)continue;
  if(!best||n>best.area)best={kind:'Condensador',source:'Cuerpo radial probable',x:l+minX,y:t+minY,w:bw,h:bh,score:.8,area:n};
 }
 let ringBest=null,ringScore=0;
 for(let dy=-22;dy<=22;dy+=4)for(let dx=-22;dx<=22;dx+=4)for(const radius0 of [12,15,18,22,26]){
  const radius=radius0*scale,cx=tx+dx*scale,cy=ty+dy*scale;
  if(Math.hypot(dx,dy)>radius0*1.4||cx-radius*1.6<0||cy-radius*1.6<0||cx+radius*1.6>=w||cy+radius*1.6>=h)continue;
  let bright=0,dark=0;for(let i=0;i<24;i++){const a=i*Math.PI/12,p=get(cx+radius*.65*Math.cos(a),cy+radius*.65*Math.sin(a)),q=get(cx+radius*1.28*Math.cos(a),cy+radius*1.28*Math.sin(a));if(Math.min(...p)>135&&Math.max(...p)-Math.min(...p)<50)bright++;if(Math.max(...q)<140&&Math.max(...q)-Math.min(...q)<55)dark++}
  if(bright>18&&dark>11&&bright+dark>ringScore){ringScore=bright+dark;ringBest={kind:'Condensador',source:'Tapa circular electrolítica probable',x:l+cx-radius*1.45,y:t+cy-radius*1.45,w:radius*2.9,h:radius*2.9,score:.83}}
 }
 return ringBest||best;
}
// Read continuous transverse colour bands on a light cylindrical body, at
// multiple scales and orientations. Require repeated bands and body/background
// contrast; never infer a resistance from a single coloured region.
const bandNames=['Negro','Marrón','Rojo','Naranja','Amarillo','Verde','Azul','Violeta','Gris','Blanco','Dorado','Plateado'];
function colourBand(rgb,body){
 const [r,g,b]=rgb,hi=Math.max(...rgb),lo=Math.min(...rgb),sat=hi-lo,mean=(r+g+b)/3;
 if(hi<85)return 0;
 if(sat<25){if(mean<110)return 0;if(mean<165)return 8;return null}
 if(b>r*1.28&&b>g*1.15&&b-r>45)return 6;
 if(g>r*1.24&&g>b*1.15&&g-r>35)return 5;
 if(b>g*1.18&&r>g*1.17&&sat>35)return 7;
 // Brown is a darker, less saturated orange; compare green/blue before red.
 if(r>g*1.06&&g>b*1.16&&r-b>43){
  if(g>145&&r>170&&g/r>.76&&g-b>32){if(g/r>.88&&b/g<.55)return 4;return 10}
  if(r<160&&g<125)return 1;
  if(g<165&&r<229&&g/b<1.65)return 1;
  if(r>200&&g>b*1.45&&g-b>45)return 3;
 }
 if(r>g*1.35&&r>b*1.27&&r-b>45)return 2;
 return null;
}
function validResistanceBands(a){
 if(![4,5,6].includes(a.length)||a[0]<1||a[0]>9)return false;
 const d=a.length>=5?3:2;
 return a.slice(0,d).every(n=>n>=0&&n<=9)&&a[d]>=0&&a[d]<=11&&[1,2,5,6,7,8,10,11].includes(a[d+1])&&(a.length!==6||a[5]<=8);
}
export function colourBandEvidence(canvas,x,y,manual){
 // Use a bounded working image, not an upscaled screenshot. A band must span
 // multiple sample columns and multiple rows of the resistor body.
 const scale=Math.min(1,1200/Math.max(canvas.width,canvas.height));
 const c=document.createElement('canvas');c.width=Math.round(canvas.width*scale);c.height=Math.round(canvas.height*scale);
 const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(canvas,0,0,c.width,c.height);
 const W=c.width,H=c.height,raw=ctx.getImageData(0,0,W,H).data;
 const at=(a,b)=>{a=Math.round(a);b=Math.round(b);if(a<0||a>=W||b<0||b>=H)return null;const j=(b*W+a)*4;return [raw[j],raw[j+1],raw[j+2]]};
 const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]),med=ps=>[0,1,2].map(k=>median(ps.map(p=>p[k])));
 const tx=x*scale,ty=y*scale,limit=manual?Math.min(Math.max(manual.w,manual.h)*scale*1.15,Math.hypot(W,H)):Math.min(Math.max(W,H)*.94,Math.min(W,H)*2.4);
 let best=null;const competing=new Map();
 for(const angle of [0,90,15,75,30,60,45,105,165,120,150,135]){
  const rad=angle*Math.PI/180,co=Math.cos(rad),si=Math.sin(rad);
  for(let w=25;w<=limit*1.04;w*=1.19){
   if(w<34)continue;
   const N=Math.min(100,Math.round(w)),dx=w/N;
   for(const ratio of [2.35,2.9,3.5,4.3]){
    const h=w/ratio;if(h<11)continue;
    for(const shift of [0,-.10,.10]){
     const cx=tx+w*shift*co,cy=ty+w*shift*si;
     const pixel=(u,v)=>at(cx+u*co-v*si,cy+u*si+v*co);
     // Reject boxes extending beyond the photograph and obviously non-body profiles.
     if(!pixel(-w*.48,0)||!pixel(w*.48,0)||!pixel(0,-h*.48)||!pixel(0,h*.48))continue;
     const rows=[];
     for(let i=0;i<N;i++){
      const u=(i+.5-N/2)*dx,p=[pixel(u,-h*.27),pixel(u,-h*.13),pixel(u,0),pixel(u,h*.13),pixel(u,h*.27)];
      if(p.some(v=>!v)){rows.length=0;break}
      rows.push(p);
     }
     if(rows.length!==N)continue;
     const profile=rows.map(med),body=med(profile),lum=body.reduce((a,b)=>a+b)/3;
     if(lum<135||Math.max(...body)-Math.min(...body)>85)continue;
     const close=p=>distance(p,body)<48;
     let bodyCount=0,edgeCount=0;
     const hits=profile.map((p,i)=>{
      if(close(p)){bodyCount++;if(i<N*.10||i>N*.90)edgeCount++;return false}
      return rows[i].filter(q=>!close(q)).length>=4;
     });
     if(bodyCount<N*.40||edgeCount<N*.12)continue;
     // First segment each physical band, then classify its core. A metallic
     // highlight or edge gradient must not be counted as another band.
     const runs=[];let bad=false;
     for(let i=0;i<N;){if(!hits[i]){i++;continue}let j=i+1;while(j<N&&(hits[j]||j+1<N&&hits[j+1]))j++;
      if(j-i>=Math.max(2,N*.018)&&j-i<N*.23){
       const trim=Math.floor((j-i)*.22),ps=profile.slice(i+trim,j-trim),p=med(ps),k=colourBand(p,body);
       if(k===null){bad=true;break}
       // Require the core to have a coherent hue across the cylinder.
       const good=rows.slice(i+trim,j-trim).flat().filter(q=>colourBand(q,body)===k||distance(p,q)<38).length;
       const coherence=good/(ps.length*5);
       if(coherence<.72){bad=true;break}
       runs.push({k,i,j,c:(i+j)/2,coherence});
      }else if(j-i>=N*.23){bad=true;break}
      i=j;
     }
     if(bad)continue;
     if(runs.length<4||runs.length>6||runs[0].i<N*.035||runs.at(-1).j>N*.965)continue;
     if(runs.some((r,i)=>i&&r.i-runs[i-1].j<N*.025))continue;
     const coverage=runs.reduce((n,r)=>n+r.j-r.i,0)/N;
     if(coverage<.11||coverage>.50)continue;
     const forward=runs.map(r=>r.k),reverse=[...forward].reverse(),f=validResistanceBands(forward),r=validResistanceBands(reverse);
     if(!f&&!r)continue;
     let bands,flipped=false;
     if(f&&!r)bands=forward;else if(r&&!f){bands=reverse;flipped=true}
     else {
      // If both directions are electrically valid, use visibly separated
      // tolerance band only; otherwise leave the value for confirmation.
      const a=runs[1].i-runs[0].j,b=runs.at(-1).i-runs.at(-2).j;
      if(Math.max(a,b)<1.5*Math.min(a,b))continue;
      flipped=a>b;bands=flipped?reverse:forward;
     }
     // Body must contrast with surroundings on both long sides. Sample from
     // light inter-band zones, not solder, bands or a silk screen.
     let inside=0,outside=0,total=0;
     for(let i=3;i<N-3;i+=2){if(!close(profile[i]))continue;const u=(i+.5-N/2)*dx;
      for(const sign of [-1,1]){const p=pixel(u,sign*h*.40),q=pixel(u,sign*h*.72);if(!p||!q)continue;total++;inside+=close(p);outside+=!close(q)}
     }
     if(total<12||inside/total<.68||outside/total<.65)continue;
     const score=inside/total+outside/total+bodyCount/N+.20*coverage+.45*runs.reduce((n,r)=>n+r.coherence,0)/runs.length;
     if(score<2.48)continue;
     const bw=1.10*Math.abs(w*co)+1.32*Math.abs(h*si),bh=1.10*Math.abs(w*si)+1.32*Math.abs(h*co);
     const candidate={kind:'Resistencia',source:'Cuerpo axial y bandas de color',score:.9,evidenceScore:score,bodyBrightness:lum,bands,flipped,angle,x:(cx-bw/2)/scale,y:(cy-bh/2)/scale,w:bw/scale,h:bh/scale};
     const key=bands.join(',');if(!competing.has(key)||competing.get(key).evidenceScore<score)competing.set(key,candidate);
     if(!best||score>best.evidenceScore)best=candidate;
    }
   }
  }
 }
 if(best){const alternatives=[...competing.values()].filter(a=>a.bands.join(',')!==best.bands.join(',')&&best.evidenceScore-a.evidenceScore<.07);
  if(alternatives.length||best.bodyBrightness<175){best={...best,bandCandidates:[best.bands,...alternatives.map(a=>a.bands)],bands:null,source:'Cuerpo axial; colores por confirmar'};}
 }
 return best;
}

function stripeColor(rgb){
 const [r,g,b]=rgb,max=Math.max(...rgb),min=Math.min(...rgb),sat=max-min;
 if(max<72)return 0;
 if(sat<18&&max<135)return 8;
 if(r>g*1.32&&r>b*1.28)return 2;
 if(r>g*1.15&&g>b*1.25&&max>190)return 3;
 if(g>r*1.15&&g>b*1.15)return 5;
 if(b>r*1.14&&b>g*1.13)return 6;
 if(r>b*.9&&b>g*1.2&&sat>30)return 7;
 if(r>g*1.08&&g>b*1.04&&max<165)return 1;
 return null; // Gold, silver, faded brown and background cannot be resolved reliably.
}
function validateLocal(canvas,d){
 if(!d)return null;
 const b={x:Math.max(0,Math.floor(d.x)),y:Math.max(0,Math.floor(d.y)),w:Math.max(1,Math.floor(d.w)),h:Math.max(1,Math.floor(d.h))},data=canvas.getContext('2d').getImageData(b.x,b.y,Math.min(b.w,canvas.width-b.x),Math.min(b.h,canvas.height-b.y)).data;
 let dark=0,red=0,n=data.length/4;
 for(let i=0;i<data.length;i+=4){const r=data[i],g=data[i+1],bl=data[i+2];if(Math.max(r,g,bl)<155&&Math.max(r,g,bl)-Math.min(r,g,bl)<45)dark++;if(r-g>40&&r-bl>55)red++}
 if(d.kind==='Diodo'&&(dark/n<.36||red/n>.22))return null;
 // The synthetic resistor classifier is only corroborative, never the sole evidence.
 if(d.kind==='Resistencia')return null;
 return d;
}
async function detectLocal(canvas,x,y){
 const [o,s]=await Promise.all([getORT(),localModel()]),size=Math.min(canvas.width,canvas.height),votes=[];
 for(const frac of [.14,.20,.28]){
  const w=Math.max(48,size*frac),l=clamp(x-w/2,0,canvas.width-w),t=clamp(y-w/2,0,canvas.height-w);
  const {tensor}=imageTensor(o,canvas,96,{x:l,y:t,w,h:w});
  try{
   const res=await s.run({pixels:tensor}),p=softmax(res.class_logits.data),k=p.indexOf(Math.max(...p)),[cx,cy,bw,bh]=res.box.data;
   const d={x:l+(cx-bw/2)*w,y:t+(cy-bh/2)*w,w:bw*w,h:bh*w,kind:localLabels[k],score:p[k],source:'Modelo de piezas convencionales'};
   if(k!==0&&p[k]>.70&&x>=d.x-4&&x<=d.x+d.w+4&&y>=d.y-4&&y<=d.y+d.h+4)votes.push(d);
  }finally{tensor.dispose()}
 }
 const sorted=votes.sort((a,b)=>b.score-a.score);
 // An isolated high softmax score on a synthetic-trained model is not sufficient.
 const match=sorted.find(a=>sorted.some(b=>a!==b&&a.kind===b.kind&&iou(a,b)>.20));
 return validateLocal(canvas,match);
}
function cropCanvas(cv,box,rotate=false,upscale=1){
 const pad=Math.max(2,Math.min(box.w,box.h)*.08),x=Math.max(0,box.x-pad),y=Math.max(0,box.y-pad),w=Math.min(cv.width-x,box.w+2*pad),h=Math.min(cv.height-y,box.h+2*pad);
 const out=document.createElement('canvas');out.width=Math.max(1,Math.round((rotate?h:w)*upscale));out.height=Math.max(1,Math.round((rotate?w:h)*upscale));const c=out.getContext('2d');
 c.save();if(rotate){c.translate(out.width,0);c.rotate(Math.PI/2);}c.drawImage(cv,x,y,w,h,0,0,w*upscale,h*upscale);c.restore();return out;
}
let ocrPromise;
async function getOCR(){
 if(!ocrPromise)ocrPromise=(async()=>{
  if(!window.Tesseract)await new Promise((resolve,reject)=>{const el=document.createElement('script');el.src=new URL('../vendor/ocr/tesseract.min.js',import.meta.url);el.onload=resolve;el.onerror=()=>reject(Error('OCR no disponible'));document.head.append(el)});
  const base=new URL('../vendor/ocr/',import.meta.url).href;
  return window.Tesseract.createWorker('eng',1,{workerPath:base+'worker.min.js',corePath:base,langPath:base});
 })().catch(e=>{ocrPromise=null;throw e});return ocrPromise;
}
// Candidate surface-mount package: a rectangular body between two symmetric
// metallic terminals. It is NOT enough to determine the electrical type.
export function smdPackageEvidence(canvas,x,y){
 const W=canvas.width,H=canvas.height,ctx=canvas.getContext('2d',{willReadFrequently:true});
 const radius=Math.min(450,Math.max(64,Math.max(W,H)*.55)),l=Math.max(0,Math.floor(x-radius)),t=Math.max(0,Math.floor(y-radius)),r=Math.min(W,Math.ceil(x+radius)),b=Math.min(H,Math.ceil(y+radius));
 const w=r-l,h=b-t;if(w<14||h<14)return null;
 const raw=ctx.getImageData(l,t,w,h).data,at=(a,b)=>{a=Math.round(a);b=Math.round(b);if(a<0||b<0||a>=w||b>=h)return null;const i=(b*w+a)*4;return [raw[i],raw[i+1],raw[i+2]]};
 const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
 const med=ps=>[0,1,2].map(k=>median(ps.map(p=>p[k])));
 const metal=p=>p&&Math.max(...p)-Math.min(...p)<68&&(p[0]+p[1]+p[2])/3>80;
 let best=null;
 for(const vertical of [false,true]){
  const tx=vertical?y-t:x-l,ty=vertical?x-l:y-t,aw=vertical?h:w,ah=vertical?w:h;
  const px=(a,b)=>vertical?at(b,a):at(a,b);
  for(let long=18;long<=Math.min(aw,radius*1.96);long*=1.16)for(const ratio of [1.7,2.1,2.6,3.2,4,5]){
   const short=long/ratio;if(short<8||short>ah*.96)continue;
   for(const dx of [-.10,0,.10])for(const dy of [-.12,0,.12]){
    const cx=tx+long*dx,cy=ty+short*dy;
    if(cx-long*.5<0||cy-short*.5<0||cx+long*.5>=aw||cy+short*.5>=ah)continue;
    const get=(u,v)=>px(cx+u*long,cy+v*short),body=[],end1=[],end2=[],outside=[];
    for(const v of [-.32,-.16,0,.16,.32]){
     for(const u of [-.24,-.16,-.08,0,.08,.16,.24])body.push(get(u,v));
     for(const u of [.33,.40,.46]){end1.push(get(-u,v));end2.push(get(u,v))}
    }
    const center=med(body),a=med(end1),d=med(end2),f1=end1.filter(metal).length/end1.length,f2=end2.filter(metal).length/end2.length;
    if(f1<.60||f2<.60||dist(a,center)<39||dist(d,center)<39||dist(a,d)>110)continue;
    const uniform=body.filter(p=>dist(p,center)<60).length/body.length;
    if(uniform<.53)continue;
    for(const u of [-.30,-.15,0,.15,.30])for(const v of [-.66,.66]){const p=get(u,v);if(p)outside.push(p)}
    if(outside.length<6)continue;
    const edge=outside.filter(p=>dist(p,center)>45).length/outside.length;
    if(edge<.65)continue;
    const inedge=[-.36,.36].flatMap(v=>[-.22,-.11,0,.11,.22].map(u=>get(u,v))).filter(p=>dist(p,center)<65).length/10;
    if(inedge<.65)continue;
    const score=uniform*.25+Math.min(f1,f2)*.25+inedge*.18+edge*.18+Math.min(1,(dist(a,center)+dist(d,center))/220)*.10+(1-Math.min(1,Math.hypot(dx,dy)))*.04;
    if(!best||score>best.score)best={x:l+(vertical?cy-short/2:cx-long/2),y:t+(vertical?cx-long/2:cy-short/2),w:vertical?short:long,h:vertical?long:short,vertical,score};
   }
  }
 }
 return best&&best.score>=.80?best:null;
}
// Explicit printed decimal marker, not a generic part number or a bare number.
export function explicitResistanceMark(value){
 const code=String(value||'').trim().toUpperCase();
 return /^(?:[0-9]{1,4}R[0-9]{0,3}|R[0-9]{1,4})$/.test(code)?code:null;
}
let recognitionTail=Promise.resolve();
function queuedRecognition(fn){
 const task=recognitionTail.then(fn,fn);
 recognitionTail=task.catch(()=>{});
 return task;
}
function rotate180(source){
 const c=document.createElement('canvas');c.width=source.width;c.height=source.height;const g=c.getContext('2d');g.translate(c.width,c.height);g.rotate(Math.PI);g.drawImage(source,0,0);return c;
}
function markingCanvas(cv,box,tight=false){
 let c=cropCanvas(cv,box,box.h>box.w,Math.max(1,Math.min(6,520/Math.max(box.w,box.h))));
 if(tight){
  const out=document.createElement('canvas');const w=c.width,h=c.height;
  const frac=tight===2?.48:.65,vert=tight===2?.56:.75;out.width=Math.max(20,Math.round(w*frac));out.height=Math.max(16,Math.round(h*vert));
  out.getContext('2d').drawImage(c,w*(1-frac)/2,h*(1-vert)/2,w*frac,h*vert,0,0,out.width,out.height);c=out;
 }
 return c;
}
function normalizeMark(source,binary=true){
 const scale=Math.max(1,Math.min(4,400/source.width)),w=Math.round(source.width*scale),h=Math.round(source.height*scale);
 const c=document.createElement('canvas');c.width=w+24;c.height=h+24;
 const ctx=c.getContext('2d',{willReadFrequently:true});ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);ctx.drawImage(source,12,12,w,h);
 const image=ctx.getImageData(12,12,w,h),d=image.data,hist=new Uint32Array(256);let total=0;
 for(let i=0;i<d.length;i+=4){const v=Math.round(.299*d[i]+.587*d[i+1]+.114*d[i+2]);hist[v]++;total+=v;d[i]=d[i+1]=d[i+2]=v}
 const n=w*h;let left=0,sum=0,max=-1,threshold=128,mid=128,acc=0;
 for(let i=0;i<256;i++){acc+=hist[i];if(acc>=n/2){mid=i;break}}
 for(let i=0;i<256;i++){left+=hist[i];sum+=i*hist[i];if(!left||left===n)continue;const mean1=sum/left,mean2=(total-sum)/(n-left),score=left*(n-left)*(mean1-mean2)**2;if(score>max){max=score;threshold=i}}
 // Make ink dark on a white background; the body's dominant tone determines polarity.
 const invert=mid<threshold;
 for(let i=0;i<d.length;i+=4){const v=d[i];let a=binary?(v>threshold?255:0):Math.max(0,Math.min(255,(v-threshold)*2.4+128));if(invert)a=255-a;d[i]=d[i+1]=d[i+2]=a}
 ctx.putImageData(image,12,12);return c;
}
export async function recognizeMark(cv,b,alive,preferSmd=false,strongPackage=false){
 // Snapshot the selected region first; a queued OCR request must never read
 // a different image after a user uploads another photograph.
 const regular=markingCanvas(cv,b),tight=preferSmd?markingCanvas(cv,b,true):null,narrow=preferSmd?markingCanvas(cv,b,2):null;
 return queuedRecognition(async()=>{
  if(!alive())return null;
  const w=await getOCR();
  if(!alive())return null;
  await w.setParameters({tessedit_pageseg_mode:preferSmd?'7':'6',tessedit_char_whitelist:'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz-./ '});
  let best=null;const votes=new Map();
  const candidates=preferSmd?[normalizeMark(narrow),normalizeMark(narrow,false),normalizeMark(tight),tight,regular,rotate180(normalizeMark(tight))]:[regular,rotate180(regular)];
  for(const c of candidates){
   if(!alive())return null;
   const {data}=await w.recognize(c);
   if(!alive())return null;
   const value=data.text.trim().replace(/\s+/g,' '),confidence=data.confidence;
   if(value&&(!best||confidence>best.confidence))best={value,confidence};
   const code=explicitResistanceMark(value);
   if(preferSmd&&code){const list=votes.get(code)||[];list.push(confidence);votes.set(code,list);if(confidence>=(strongPackage?65:72)||list.length>=2&&Math.max(...list)>=55&&list.filter(x=>x>=40).length>=2)return {value:code,confidence:Math.max(...list),explicit:true,accepted:true};}
  }
  if(strongPackage&&best&&best.confidence>=80&&/^[0-9]{1,4}R[0-9O]{1,3}$/.test(best.value.toUpperCase())&&best.value.toUpperCase().includes('O')){const code=best.value.toUpperCase().replace(/O/g,'0');return {value:code,raw:best.value,confidence:best.confidence,explicit:true,accepted:true};}
  return best&&best.confidence>=65?{...best,explicit:!!explicitResistanceMark(best.value)}:null;
 });
}
export function mountScanner(container,{decode,formatOhms,bandValue}){
 container.innerHTML=`<section class="scan"><h2>ElectroScan</h2><p class="scan-muted">Fotografía la placa y toca la pieza que quieras identificar.</p>
 <div class="scan-actions"><button id="scan-camera">📷 Cámara</button><button id="scan-gallery">Galería</button></div>
 <input type="file" accept="image/*" capture="environment" id="scan-file" hidden><input type="file" accept="image/*" id="scan-upload" hidden>
 <div id="scan-work" hidden><label class="scan-zoom">Zoom <input id="scan-zoom" type="range" min="1" max="5" step=".25" value="1"></label>
 <div class="scan-scroll"><div id="scan-stage"><canvas id="scan-image"></canvas><div id="scan-selection" hidden></div></div></div>
 <div class="scan-actions"><button id="scan-adjust" disabled>Ajustar área</button><button id="scan-clear" disabled>Otra pieza</button></div></div>
 <div id="scan-status" role="status" aria-live="polite"></div><article id="scan-result" hidden></article>
 <details class="scan-help"><summary>Cómo obtener mejores resultados</summary><p>Usa luz difusa, enfoca la pieza y acerca la cámara. La identificación por imagen es orientativa; el valor real puede requerir un multímetro o la referencia del fabricante.</p></details></section>`;
 const $=id=>container.querySelector('#'+id),cv=$('scan-image'),ctx=cv.getContext('2d',{willReadFrequently:true}),mark=$('scan-selection'),status=$('scan-status'),card=$('scan-result');
 let box=null,serial=0,full=null,photo=null,adjust=false,active=null,busy=false,lastTap=null,ocrBusy=false,legacyBoard=false;
 const alive=token=>serial===token&&container.contains(cv);
 function setStatus(s){status.textContent=s}
 function showBox(b){box=b;mark.hidden=!b;if(!b)return;Object.assign(mark.style,{left:b.x/cv.width*100+'%',top:b.y/cv.height*100+'%',width:b.w/cv.width*100+'%',height:b.h/cv.height*100+'%'})}
 function clampBox(b){const x=clamp(b.x,0,cv.width-6),y=clamp(b.y,0,cv.height-6);return {...b,x,y,w:clamp(b.w,6,cv.width-x),h:clamp(b.h,6,cv.height-y)}}
 function fallback(x,y){const w=Math.min(cv.width,cv.height)*.12;return clampBox({x:x-w/2,y:y-w/2,w,h:w})}
 function reset(){serial++;box=null;active=null;lastTap=null;busy=false;adjust=false;ocrBusy=false;card.hidden=true;mark.hidden=true;mark.classList.remove('adjusting');$('scan-adjust').textContent='Ajustar área';$('scan-adjust').disabled=true;$('scan-clear').disabled=true;setStatus('Toca el centro de la pieza que deseas analizar.')}
 async function loadFile(file){
  if(!file)return;reset();full=null;photo=null;$('scan-work').hidden=true;setStatus('Abriendo fotografía…');const token=serial;
  const url=URL.createObjectURL(file);
  try{const img=new Image();img.src=url;await img.decode();if(!alive(token))return;
   const scale=Math.min(1,2048/Math.max(img.naturalWidth,img.naturalHeight));cv.width=Math.max(1,Math.round(img.naturalWidth*scale));cv.height=Math.max(1,Math.round(img.naturalHeight*scale));ctx.drawImage(img,0,0,cv.width,cv.height);
   photo=cv;legacyBoard=isLegacyBoard(cv);$('scan-work').hidden=false;$('scan-zoom').value=1;$('scan-stage').style.width='100%';setStatus('Toca el centro de una pieza.');
  }catch(e){if(alive(token))setStatus('No se pudo abrir esa imagen. Prueba una fotografía JPG o PNG.')}finally{URL.revokeObjectURL(url)}
 }
 $('scan-camera').onclick=()=>$('scan-file').click();$('scan-gallery').onclick=()=>$('scan-upload').click();
 for(const id of ['scan-file','scan-upload'])$(id).onchange=e=>{loadFile(e.target.files[0]);e.target.value=''};
 $('scan-zoom').oninput=e=>$('scan-stage').style.width=(100*+e.target.value)+'%';
 $('scan-clear').onclick=()=>{reset();cv.scrollIntoView({block:'nearest',behavior:'smooth'})};
 function add(tag,txt,klass){const e=document.createElement(tag);e.textContent=txt;if(klass)e.className=klass;card.append(e);return e}
 function button(txt,fn){const b=add('button',txt);b.onclick=fn;return b}
 function renderResult(result,token){
  card.hidden=false;card.replaceChildren();active=result;
  add('div',result?.smd?'Resistencia SMD':result?result.kind:'No identificado','scan-title');
  add('div',result?'Identificación orientativa · '+result.source:'No hay evidencia visual suficiente para reconocer esta pieza.','scan-muted');
  const preview=cropCanvas(cv,box);preview.className='scan-crop';card.append(preview);
  if(result?.smd&&result.marking){const val=decode(result.marking);add('p',formatOhms(val),'scan-title');add('p','Código detectado: '+result.marking);if(result.rawMarking)add('p','El OCR leyó '+result.rawMarking+'. La O puede ser 0; confirma el código antes de utilizar el valor.','scan-muted');add('p','Valor nominal interpretado del marcado. Confirma el texto y el tipo antes de usar el valor.','scan-muted');button('Confirmar o corregir código',()=>readCode(token,result.marking));}
  else if(result?.bands){const val=bandValue(result.bands);add('p',formatOhms(val.ohms)+' · ±'+val.tolerance+' %','scan-title');add('p','Bandas detectadas: '+result.bands.map(b=>bandNames[b]).join(' · '));add('p','Valor nominal estimado por color. Confirma las bandas (especialmente dorado y amarillo) antes de usarlo.','scan-muted');button('Confirmar o corregir bandas',()=>bandControls(token));}
  else if(result&&result.kind==='Resistencia'){add('p',result.bandCandidates?'Se detectaron bandas, pero la lectura de los colores no es suficientemente segura. Confirma los colores para calcular el valor.':'Si tiene bandas, confirma sus colores. Si tiene números, usa la lectura de código.');button('Leer bandas',()=>bandControls(token));}
  else if(result&&result.kind==='Diodo')add('p','Busca la referencia y la banda de polaridad. La imagen no distingue con certeza un rectificador, Zener o TVS.');
  else if(result&&result.kind==='Condensador')add('p','Una pieza radial de color también puede ser un LED u otro componente. La capacidad y el voltaje requieren un marcado legible o medición.');
  else if(result&&result.kind==='Circuito integrado')add('p','Lee la referencia impresa para buscar su ficha técnica.');
  if(!result?.smd)button('Leer código o referencia',()=>readCode(token));
  if(!result){button('Introducir código SMD',()=>readCode(token,'',true));button('Es una resistencia: leer bandas',()=>bandControls(token));add('p','No todos los componentes se identifican por la forma. Puedes confirmar el marcado incluso si el detector no reconoce la pieza.','scan-muted')}
  add('p','Confirma el resultado antes de reparar o sustituir un componente.','scan-muted');
 }
 async function identify(x,y,manualBox){
  const token=++serial;lastTap={x,y};busy=true;adjust=false;mark.classList.remove('adjusting');$('scan-adjust').textContent='Ajustar área';card.hidden=true;showBox(manualBox||fallback(x,y));$('scan-adjust').disabled=false;$('scan-clear').disabled=false;setStatus('Analizando la pieza… La primera carga puede tardar.');
  try{
   let local=null,global=null,errors=0,ocrAttempted=false;
   const coloured=colourBandEvidence(cv,x,y,manualBox);
   if(coloured){const selected=clampBox(manualBox||coloured);showBox(selected);setStatus('Bandas de resistencia detectadas.');renderResult(coloured,token);card.scrollIntoView({block:'nearest',behavior:'smooth'});return}
   const pack=smdPackageEvidence(cv,x,y);
   const readSmd=async(candidate,hasPackage)=>{
    if(!alive(token))return null;
    setStatus('Leyendo el marcado de la pieza…');
    try{
     const found=await recognizeMark(cv,candidate,()=>alive(token),true,hasPackage);
     if(!alive(token)||!found||!found.explicit||!(found.accepted||found.confidence>=72))return null;
     const marking=explicitResistanceMark(found.value);if(!marking)return null;
     const ohms=decode(marking);if(!Number.isFinite(ohms))return null;
     return {...candidate,kind:'Resistencia',smd:true,marking,rawMarking:found.raw,source:hasPackage?'Encapsulado de dos terminales y código impreso':'Código impreso compatible con resistencia; comprobar encapsulado'};
    }catch(e){return null}
   };
   if(pack||manualBox){
    ocrAttempted=true;const candidate=clampBox(manualBox||pack),read=await readSmd(candidate,!!pack);
    if(!alive(token))return;
    if(read){showBox(candidate);setStatus('Marcado de resistencia detectado.');renderResult(read,token);card.scrollIntoView({block:'nearest',behavior:'smooth'});return}
    setStatus('Analizando la forma de la pieza…');
   }
   const axial=legacyBoard?axialEvidence(cv,x,y):null,cap=legacyBoard?capacitorEvidence(cv,x,y):null;
   if(legacyBoard)try{local=await detectLocal(cv,x,y)}catch(e){errors++}
   if(!alive(token))return;
   // Restrict local synthetic-trained classifier to axial components; rely on independent full-board model for ICs.
   if(!full)full=detectFull(cv).catch(e=>{full=null;throw e});
   try{global=selectDetection(await full,x,y,.65)}catch(e){errors++}
   if(!alive(token))return;
   if(!global&&!axial&&!cap&&!local){
    try{global=await detectNear(cv,x,y)}catch(e){}
    if(!alive(token))return;
   }
   let result=global;
   const reliableGlobal=global&&!['Resistencia','Condensador','Diodo'].includes(global.kind);
   if(!reliableGlobal){
    if(local&&['Resistencia','Diodo','Condensador'].includes(local.kind)&&(!global||global.kind===local.kind))result=local;
    if(local&&global&&local.kind!==global.kind)result=null;
    if(axial&&(!global||global.kind==='Resistencia'))result=axial;
    if(cap&&(!global||global.kind==='Condensador')&&(!axial||axial.stripes.length<3))result=cap;
   }
   const selected=clampBox(manualBox||result||pack||fallback(x,y));
   if(!ocrAttempted&&(!result||result.kind==='Resistencia'&&!axial)){
    const read=await readSmd(selected,false);
    if(!alive(token))return;
    if(read)result=read;
   }
   showBox(selected);
   setStatus((errors===2||errors===1&&!legacyBoard)?'No se pudo cargar el motor. Comprueba la conexión y vuelve a intentar.':result?'Pieza seleccionada.':'No se pudo identificar con suficiente evidencia.');
   renderResult(result,token);if(cv.isConnected&&document.activeElement!==$('scan-zoom'))card.scrollIntoView({block:'nearest',behavior:'smooth'});
  }catch(e){if(alive(token)){setStatus('No se pudo completar el análisis.');renderResult(null,token)}}finally{if(alive(token))busy=false}
 }
 cv.addEventListener('click',e=>{
  if(!photo||adjust)return;
  const r=cv.getBoundingClientRect();identify(clamp((e.clientX-r.left)/r.width*cv.width,0,cv.width-1),clamp((e.clientY-r.top)/r.height*cv.height,0,cv.height-1));
 });
 $('scan-adjust').onclick=()=>{
  if(!box)return;adjust=!adjust;mark.classList.toggle('adjusting',adjust);$('scan-adjust').textContent=adjust?'Aplicar área':'Ajustar área';
  if(adjust){serial++;setStatus('Arrastra el recuadro para centrarlo. Cambia su tamaño con los controles de abajo.');card.hidden=false;card.replaceChildren();
   for(const [title,axis] of [['Ancho','w'],['Alto','h']]){const l=add('label',title),r=document.createElement('input');r.type='range';r.min='8';r.max=String(axis==='w'?cv.width:cv.height);r.value=String(Math.round(box[axis]));r.oninput=()=>{const v=+r.value,c=axis==='w'?'x':'y';showBox(clampBox({...box,[c]:box[c]+(box[axis]-v)/2,[axis]:v}))};l.append(r)}
  }else{mark.classList.remove('adjusting');identify(box.x+box.w/2,box.y+box.h/2,{...box});}
 };
 let drag=null;mark.onpointerdown=e=>{if(!adjust)return;e.preventDefault();mark.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,b:{...box}}};mark.onpointermove=e=>{if(!drag)return;const r=cv.getBoundingClientRect();showBox(clampBox({...drag.b,x:drag.b.x+(e.clientX-drag.x)/r.width*cv.width,y:drag.b.y+(e.clientY-drag.y)/r.height*cv.height}))};mark.onpointerup=mark.onpointercancel=()=>drag=null;
 function bandControls(token){
  if(!alive(token))return;card.replaceChildren();add('div','Bandas de resistencia','scan-title');const preview=cropCanvas(cv,box);preview.className='scan-crop';card.append(preview);add('p','Confirma las bandas en el orden de lectura, empezando por la primera cifra. Si están al revés, pulsa Invertir orden.');
  const proposed=active?.bands||active?.bandCandidates?.[0]||(active?.source==='Bandas y cuerpo axial'?active.stripes?.map(s=>stripeColor(s.rgb)):null);
  const names=['Negro','Marrón','Rojo','Naranja','Amarillo','Verde','Azul','Violeta','Gris','Blanco','Dorado','Plateado'],color=['#222','#80431f','#e22','#ff8800','#e6d22c','#168a31','#2465df','#8c44bc','#999','#fff','#c6a24a','#bfc5ce'];
  const count=document.createElement('select');for(let n of [3,4,5,6])count.add(new Option(n+' bandas',n));count.value=proposed&&[3,4,5,6].includes(proposed.length)?String(proposed.length):'4';card.append(count);if(proposed&&[3,4,5,6].includes(proposed.length))add('p','Sugerencias de color detectadas. Corrige y completa las bandas antes de calcular.','scan-muted');
  const group=add('div','');const out=add('p','');const render=()=>{group.replaceChildren();out.textContent='';for(let i=0;i<+count.value;i++){const l=document.createElement('label');l.textContent='Banda '+(i+1);const s=document.createElement('select');s.add(new Option('Seleccionar color',''));for(let j=0;j<names.length;j++)s.add(new Option(names[j],j));if(proposed?.length===+count.value&&proposed[i]!==null)s.value=String(proposed[i]);s.onchange=()=>{s.style.borderColor=s.value===''?'':color[+s.value];out.textContent=''};l.append(s);group.append(l)}};count.onchange=render;render();button('Invertir orden',()=>{const selects=[...group.querySelectorAll('select')],v=selects.map(s=>s.value).reverse();selects.forEach((s,i)=>s.value=v[i]);out.textContent=''});
  button('Calcular valor',()=>{try{const values=[...group.querySelectorAll('select')].map(x=>x.value);if(values.some(x=>x===''))throw Error('Confirma todas las bandas.');const r=bandValue(values.map(Number));out.textContent=formatOhms(r.ohms)+' · '+r.tolerance+'%'}catch(e){out.textContent=e.message}});button('Volver',()=>renderResult(active,token))
 }
 async function readCode(token,initial='',manual=false){
  if(!alive(token)||ocrBusy)return;ocrBusy=true;card.replaceChildren();add('div','Código o referencia','scan-title');const preview=markingCanvas(cv,box);preview.className='scan-crop';card.append(preview);const note=add('p',initial?'Confirma el código detectado.':manual?'Introduce el marcado impreso.':'Preparando OCR local…','scan-muted');const input=document.createElement('input');input.placeholder='Ejemplo: 13R0';input.autocomplete='off';input.autocapitalize='characters';input.value=initial;card.append(input);const out=add('p','');
  button('Interpretar resistencia SMD',()=>{try{out.textContent=formatOhms(decode(input.value))+' (si el marcado pertenece a una resistencia).'}catch(e){out.textContent=e.message}});
  button('Buscar ficha técnica',()=>{const q=input.value.trim();if(!q){out.textContent='Escribe o confirma primero la referencia.';return}window.open('https://www.google.com/search?q='+encodeURIComponent(q+' datasheet'),'_blank','noopener,noreferrer')});
  button('Volver',()=>{ocrBusy=false;renderResult(active,token)});
  if(initial||manual){ocrBusy=false;return;}
  try{
   const best=await recognizeMark(cv,box,()=>alive(token)&&card.contains(input),false);
   if(!alive(token)||!card.contains(input))return;
   if(best){input.value=best.value;note.textContent='Revisa y confirma el texto leído; puede contener errores.'}
   else note.textContent='No se pudo leer el marcado con suficiente confianza. Puedes escribirlo aquí.';
  }catch(e){if(alive(token)&&card.contains(input))note.textContent='OCR no disponible. Puedes introducir la referencia.'}finally{if(alive(token))ocrBusy=false}

 }
}
