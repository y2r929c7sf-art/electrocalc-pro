import test from 'node:test';import assert from 'node:assert/strict';import {median,sampleRGB,rankColor,validOrientation} from '../src/vision.mjs';
test('robust samples',()=>{assert.equal(median([1,200,2]),2);assert.deepEqual(sampleRGB(new Uint8Array([10,20,30,255]),1,1,0,0),[10,20,30]);assert.equal(rankColor([10,10,10],[[0,0,0],[255,255,255]]).guess,0)});
test('orientation rules',()=>{assert.equal(validOrientation([1,0,2,10]),true);assert.equal(validOrientation([10,2,0,1]),false);assert.equal(validOrientation([1,0,2,10,9]),false)});

import {lineProfile} from '../src/vision.mjs';
test('profile resists isolated bright pixels',()=>{const w=40,h=15,a=new Uint8Array(w*h*4);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(y*w+x)*4,v=x>=15&&x<25?20:180;a.set([v,v,v,255],i)}a.set([255,255,255,255],(7*w+20)*4);const p=lineProfile(a,w,h,{x:2,y:7},{x:37,y:7},[[20,20,20],[180,180,180]]);assert.equal(p[100].guess,0);assert.equal(p[0].guess,1)});

import {neutralGains,correctRGB} from '../src/vision.mjs';
test('neutral reference calibration',()=>{assert.deepEqual(correctRGB([120,100,80],neutralGains([120,100,80])),[100,100,100]);assert.deepEqual(correctRGB([250,100,0],[2,1,1]),[255,100,0]);assert.throws(()=>neutralGains([0,100,100]));assert.throws(()=>neutralGains([255,255,255]))});

test('metallic colors require review',()=>{const p=Array.from({length:12},(_,i)=>[i*20,i*20,i*20]);for(const i of [10,11]){const a=rankColor(p[i],p);assert.equal(a.guess,i);assert.ok(a.margin<.2)}});
