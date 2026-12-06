import {test} from 'node:test';
import assert from 'node:assert/strict';
import {phaseColor} from '../visualization.js';
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-10,`${a} != ${b}`);
test('phase hue and density brightness have consistent cardinal colors',()=>{let b=255*(1-Math.exp(-2)),zero=phaseColor(1,0,2),opposite=phaseColor(-1,0,2);near(zero[0],b);near(zero[1],0);near(zero[2],0);near(opposite[0],0);near(opposite[1],b);near(opposite[2],b);});
test('relative phase is invariant under common phase rotation and masks either vacuum',()=>{let p=phaseColor(.5,.4,2,.7,-.3),t=.73,c=Math.cos(t),s=Math.sin(t),turn=(a,b)=>[a*c-b*s,a*s+b*c],a=turn(.5,.4),b=turn(.7,-.3),q=phaseColor(...a,2,...b);p.forEach((v,i)=>near(v,q[i]));assert.deepEqual(phaseColor(0,0,2),[0,0,0]);assert.deepEqual(phaseColor(1,0,2,0,0),[0,0,0]);});
