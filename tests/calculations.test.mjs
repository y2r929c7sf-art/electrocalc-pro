import test from 'node:test';
import assert from 'node:assert/strict';
import {E96,smd,series,parallel,divider,led,capacitor,bands} from '../src/calculations.mjs';
test('SMD examples',()=>{for(const [a,b] of [['472',4700],['1001',1000],['4R7',4.7],['R005',.005],['01C',10000],['000',0]])assert.equal(smd(a),b);for(const a of ['','00C','97A','01Q'])assert.throws(()=>smd(a))});
test('E96 codes',()=>{assert.equal(E96.length,96);for(let i=0;i<96;i++)assert.equal(smd(String(i+1).padStart(2,'0')+'A'),E96[i])});
test('circuits',()=>{assert.equal(series([100,220]),320);assert.equal(parallel([100,100]),50);assert.equal(divider(12,1000,1000),6);assert.deepEqual(led(12,2,20),{ohms:500,watts:.2});assert.equal(capacitor('104'),100000);assert.deepEqual(bands([1,0],2,5),{ohms:1000,min:950,max:1050})});
test('invalid inputs',()=>{for(const f of [()=>series([]),()=>parallel([0]),()=>divider(12,-1,1),()=>led(2,3,20),()=>bands([0,1],2),()=>capacitor('ABC')])assert.throws(f)});
