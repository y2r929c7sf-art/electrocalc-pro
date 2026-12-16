import test from 'node:test';
import assert from 'node:assert/strict';
import {E96,smd,series,parallel,divider,led,capacitor,bands} from '../src/calculations.mjs';
test('SMD examples',()=>{for(const [a,b] of [['472',4700],['1001',1000],['4R7',4.7],['R005',.005],['01C',10000],['000',0]])assert.equal(smd(a),b);for(const a of ['','00C','97A','01Q'])assert.throws(()=>smd(a))});
test('E96 codes',()=>{assert.equal(E96.length,96);for(let i=0;i<96;i++)assert.equal(smd(String(i+1).padStart(2,'0')+'A'),E96[i])});
test('circuits',()=>{assert.equal(series([100,220]),320);assert.equal(parallel([100,100]),50);assert.equal(divider(12,1000,1000),6);assert.deepEqual(led(12,2,20),{ohms:500,watts:.2});assert.equal(capacitor('104'),100000);assert.deepEqual(bands([1,0],2,5),{ohms:1000,min:950,max:1050})});
test('invalid inputs',()=>{for(const f of [()=>series([]),()=>parallel([0]),()=>divider(12,-1,1),()=>led(2,3,20),()=>bands([0,1],2),()=>capacitor('ABC')])assert.throws(f)});

import {rc,timer555,power,frequency} from '../src/calculations.mjs';
test('advanced calculators',()=>{assert.equal(rc(1000,.001).seconds,1);assert.ok(Math.abs(rc(1000,.001).hz-.159154943)<1e-9);assert.equal(frequency(50).milliseconds,20);assert.deepEqual(power(12,2),{watts:24,ohms:6});const t=timer555(1000,1000,.000001);assert.ok(Math.abs(t.duty-66.6666667)<1e-6);assert.ok(Math.abs(t.hz-480.898347)<1e-5);assert.throws(()=>rc(0,1))});

import {reactance,resonance,shunt,cableDrop,batteryUse} from '../src/calculations.mjs';
test('workshop formulas',()=>{const a=reactance(1000,.001,.000001);assert.ok(Math.abs(a.xl-6.2831853)<1e-6);assert.ok(Math.abs(a.xc-159.154943)<1e-6);assert.ok(Math.abs(resonance(.001,.000001)-5032.92121)<.001);assert.deepEqual(shunt(50,10),{ohms:.005,watts:.5});assert.ok(Math.abs(cableDrop(5,2,10).volts-.862)<1e-9);assert.equal(batteryUse(60,2),30);assert.throws(()=>cableDrop(5,0,10))});

import {inductorCode,convertUnits} from '../src/calculations.mjs';
test('inductor and SI conversions',()=>{assert.equal(inductorCode('101'),100);assert.equal(inductorCode('4R7'),4.7);assert.equal(convertUnits(2,'k','base'),2000);assert.ok(Math.abs(convertUnits(100,'n','u')-.1)<1e-12);assert.throws(()=>inductorCode('ABC'));assert.throws(()=>convertUnits(1,'bad','base'))});

import {pwm,ntc,loadedDivider} from '../src/calculations.mjs';
test('automotive sensor and signal formulas',()=>{assert.deepEqual(pwm(100,25),{period:.01,on:.0025,off:.0075});assert.equal(ntc(10000,3950,25),10000);assert.ok(ntc(10000,3950,50)<10000);assert.equal(loadedDivider(12,1000,1000,1000),4);assert.throws(()=>pwm(100,101));assert.throws(()=>ntc(10000,3950,-274))});

import {parasitic,ptcLinear,radix32,bitOps} from '../src/calculations.mjs';
test('digital and workshop tools',()=>{assert.equal(parasitic(50,24),1.2);assert.equal(ptcLinear(100,.00385,0,100),138.5);assert.equal(radix32('FFFFFFFF',16),4294967295);assert.deepEqual(bitOps('FF','0F'),{and:15,or:255,xor:240,not:4294967040});assert.throws(()=>radix32('102',2));assert.throws(()=>radix32('100000000',16))});

import {hexBytes,byteSwap,checksum8,compareBytes} from '../src/calculations.mjs';
test('binary utilities',()=>{assert.equal(byteSwap('12 34 AB CD',2),'34 12 CD AB');assert.equal(byteSwap('12 34 AB CD',4),'CD AB 34 12');assert.equal(checksum8(hexBytes('01 02 FF')),2);assert.deepEqual(compareBytes(hexBytes('12 34'),hexBytes('12 35 FF')),{count:2,first:[1,2]});assert.throws(()=>hexBytes('ABC'));assert.throws(()=>byteSwap('12',2))});

import {crc,dtc,opamp,thermal} from '../src/calculations.mjs';
test('CRC standard check vectors and electronics',()=>{const a=new TextEncoder().encode('123456789');assert.equal(crc(a,8),0xF4);assert.equal(crc(a,16),0x29B1);assert.equal(crc(a,32),0xCBF43926);assert.equal(dtc('01 23'),'P0123');assert.equal(dtc('C1 00'),'U0100');assert.equal(opamp(10000,1000,true),-10);assert.equal(opamp(10000,1000,false),11);assert.equal(thermal(25,1,50),75)});
