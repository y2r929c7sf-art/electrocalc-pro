import test from 'node:test';import assert from 'node:assert/strict';import {median,sampleRGB,rankColor,validOrientation} from '../src/vision.mjs';
test('robust samples',()=>{assert.equal(median([1,200,2]),2);assert.deepEqual(sampleRGB(new Uint8Array([10,20,30,255]),1,1,0,0),[10,20,30]);assert.equal(rankColor([10,10,10],[[0,0,0],[255,255,255]]).guess,0)});
test('orientation rules',()=>{assert.equal(validOrientation([1,0,2,10]),true);assert.equal(validOrientation([10,2,0,1]),false);assert.equal(validOrientation([1,0,2,10,9]),false)});
