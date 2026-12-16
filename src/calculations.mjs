export const E96=Object.freeze([100,102,105,107,110,113,115,118,121,124,127,130,133,137,140,143,147,150,154,158,162,165,169,174,178,182,187,191,196,200,205,210,215,221,226,232,237,243,249,255,261,267,274,280,287,294,301,309,316,324,332,340,348,357,365,374,383,392,402,412,422,432,442,453,464,475,487,499,511,523,536,549,562,576,590,604,619,634,649,665,681,698,715,732,750,768,787,806,825,845,866,887,909,931,953,976]);
export function positive(v){if(typeof v!=='number'||!Number.isFinite(v)||v<=0)throw new RangeError('Valor positivo requerido');return v}
export function smd(raw){const a=String(raw).trim().toUpperCase();if(/^0{1,4}$/.test(a))return 0;if(/^\d{3,4}$/.test(a))return +a.slice(0,-1)*10**+a.slice(-1);if(/^(?:\d+R\d*|R\d+)$/.test(a))return Number(a.replace('R','.'));const m={Z:.001,Y:.01,R:.01,X:.1,S:.1,A:1,B:10,H:10,C:100,D:1000,E:10000,F:100000};if(/^\d{2}[A-Z]$/.test(a)&&E96[+a.slice(0,2)-1]&&Object.hasOwn(m,a[2]))return E96[+a.slice(0,2)-1]*m[a[2]];throw new RangeError('Código no reconocido')}
export function series(a){if(!Array.isArray(a)||!a.length)throw new RangeError('Lista vacía');return a.reduce((s,x)=>s+positive(x),0)}
export function parallel(a){if(!Array.isArray(a)||!a.length)throw new RangeError('Lista vacía');return 1/a.reduce((s,x)=>s+1/positive(x),0)}
export function divider(v,a,b){if(!Number.isFinite(v))throw new RangeError('Voltaje inválido');return v*positive(b)/(positive(a)+b)}
export function led(v,f,ma){positive(v);positive(ma);if(!Number.isFinite(f)||f<0||f>=v)throw new RangeError('Voltaje directo inválido');const i=ma/1000;return {ohms:(v-f)/i,watts:(v-f)*i}}
export function capacitor(code){if(!/^\d{3}$/.test(code))throw new RangeError('Código inválido');return +code.slice(0,2)*10**+code[2]}
export function bands(digits,exponent,tolerance=20){if(!Array.isArray(digits)||![2,3].includes(digits.length)||digits[0]===0||digits.some(x=>!Number.isInteger(x)||x<0||x>9)||!Number.isInteger(exponent)||exponent< -2||exponent>9||![.05,.1,.25,.5,1,2,5,10,20].includes(tolerance))throw new RangeError('Bandas inválidas');const ohms=Number(digits.join(''))*10**exponent;return {ohms,min:ohms*(1-tolerance/100),max:ohms*(1+tolerance/100)}}

export function rc(r,c){positive(r);positive(c);return {seconds:r*c,hz:1/(2*Math.PI*r*c)}}
export function timer555(r1,r2,c){positive(r1);positive(r2);positive(c);const high=Math.LN2*(r1+r2)*c,low=Math.LN2*r2*c;return {high,low,hz:1/(high+low),duty:100*high/(high+low)}}
export function power(v,i){positive(v);positive(i);return {watts:v*i,ohms:v/i}}
export function frequency(hz){positive(hz);return {seconds:1/hz,milliseconds:1000/hz}}

export function reactance(hz,l,c){positive(hz);positive(l);positive(c);return {xl:2*Math.PI*hz*l,xc:1/(2*Math.PI*hz*c)}}
export function resonance(l,c){positive(l);positive(c);return 1/(2*Math.PI*Math.sqrt(l*c))}
export function shunt(mv,amps){positive(mv);positive(amps);return {ohms:mv/1000/amps,watts:mv/1000*amps}}
export function cableDrop(length,area,amps){positive(length);positive(area);positive(amps);const ohms=.01724*2*length/area;return {ohms,volts:ohms*amps,watts:ohms*amps**2}}
export function batteryUse(ah,amps){positive(ah);positive(amps);return ah/amps}

export function inductorCode(code){const s=String(code).trim().toUpperCase();if(/^\d{3}$/.test(s))return Number(s.slice(0,2))*10**Number(s[2]);if(/^(?:\d+R\d*|R\d+)$/.test(s))return Number(s.replace('R','.'));throw new RangeError('Código no reconocido')}
export function convertUnits(value,from,to){if(!Number.isFinite(value))throw new RangeError('Valor inválido');const scales={p:1e-12,n:1e-9,u:1e-6,m:1e-3,base:1,k:1e3,M:1e6,G:1e9};if(!Object.hasOwn(scales,from)||!Object.hasOwn(scales,to))throw new RangeError('Unidad inválida');return value*scales[from]/scales[to]}

export function pwm(hz,duty){positive(hz);if(!Number.isFinite(duty)||duty<0||duty>100)throw new RangeError('Ciclo inválido');return {period:1/hz,on:duty/100/hz,off:(1-duty/100)/hz}}
export function ntc(r25,beta,celsius){positive(r25);positive(beta);if(!Number.isFinite(celsius)||celsius<=-273.15)throw new RangeError('Temperatura inválida');return r25*Math.exp(beta*(1/(celsius+273.15)-1/298.15))}
export function loadedDivider(v,r1,r2,load){return divider(v,r1,parallel([r2,load]))}

export function parasitic(ma,hours){if(!Number.isFinite(ma)||ma<0)throw new RangeError('Corriente inválida');positive(hours);return ma*hours/1000}
export function ptcLinear(r0,alpha,t0,t){positive(r0);positive(alpha);if(!Number.isFinite(t0)||!Number.isFinite(t))throw new RangeError('Temperatura inválida');return positive(r0*(1+alpha*(t-t0)))}
export function radix32(raw,base){const s=String(raw).trim();const patterns={2:/^[01]+$/,10:/^[0-9]+$/,16:/^[0-9a-f]+$/i};if(!Object.hasOwn(patterns,base)||!patterns[base].test(s)||s.length>32)throw new RangeError('Número inválido');const n=parseInt(s,base);if(!Number.isSafeInteger(n)||n>0xffffffff)throw new RangeError('Fuera de 32 bits');return n}
export function bitOps(a,b){a=radix32(a,16);b=radix32(b,16);return {and:(a&b)>>>0,or:(a|b)>>>0,xor:(a^b)>>>0,not:(~a)>>>0}}

export function hexBytes(raw){const s=String(raw).replace(/\s/g,'');if(!/^(?:[0-9a-f]{2})+$/i.test(s)||s.length>2000000)throw new RangeError('Hexadecimal inválido');return Uint8Array.from(s.match(/../g),x=>parseInt(x,16))}
export function byteSwap(raw,width){const a=hexBytes(raw);if(![2,4].includes(width)||a.length%width)throw new RangeError('Longitud incompatible');for(let i=0;i<a.length;i+=width)a.subarray(i,i+width).reverse();return Array.from(a,x=>x.toString(16).padStart(2,'0')).join(' ').toUpperCase()}
export function checksum8(a){return a.reduce((s,x)=>(s+x)&255,0)}
export function compareBytes(a,b){let count=0,first=[];for(let i=0;i<Math.max(a.length,b.length);i++)if(a[i]!==b[i]){count++;if(first.length<100)first.push(i)}return {count,first}}

export function crc(a,kind){let c=kind===8?0:kind===16?65535:0xffffffff;if(![8,16,32].includes(kind))throw new RangeError('CRC inválido');for(const b of a){if(kind===32){c^=b;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0)}else{c^=b<<(kind-8);for(let i=0;i<8;i++)c=((c<<1)^((c&(1<<(kind-1)))?(kind===8?7:0x1021):0))&((1<<kind)-1)}}return kind===32?(c^0xffffffff)>>>0:c}
export function dtc(raw){const a=hexBytes(raw);if(a.length!==2)throw new RangeError('Se requieren dos bytes');return 'PCBU'[a[0]>>>6]+((a[0]>>>4)&3)+ (a[0]&15).toString(16).toUpperCase()+a[1].toString(16).padStart(2,'0').toUpperCase()}
export function opamp(rf,ri,inverting){positive(rf);positive(ri);return inverting?-rf/ri:1+rf/ri}
export function thermal(ambient,watts,theta){if(!Number.isFinite(ambient))throw new RangeError('Temperatura inválida');return ambient+positive(watts)*positive(theta)}
