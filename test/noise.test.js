import {test} from 'node:test';
import assert from 'node:assert/strict';
import {periodicNoise} from '../noise.js';
import {Simulation,defaults,densityRoughness} from '../model.js';
import {ReactionSimulation} from '../reaction-model.js';
test('noise frequency controls remain periodic and deterministic',()=>{for(const freq of [1,2,5]){let noise=periodicNoise(7,freq),same=periodicNoise(7,freq);assert.equal(noise(.1,.3),same(.1,.3));assert.ok(Math.abs(noise(.1,.3)-noise(1.1,.3))<1e-12);assert.ok(Math.abs(noise(.1,.3)-noise(.1,1.3))<1e-12);}});
test('noise controls affect both models while phase frequency leaves densities unchanged',()=>{let c={...defaults,n:64,L:32,densityNoiseFrequency:1,phaseNoiseFrequency:1},base=new Simulation(c),finer=new Simulation({...c,densityNoiseFrequency:4}),phase=new Simulation({...c,phaseNoiseFrequency:4});assert.ok(densityRoughness(finer.state,64)[0]>densityRoughness(base.state,64)[0]);for(let p=0;p<base.state.length;p+=32)assert.ok(Math.abs(base.state[p]**2+base.state[p+1]**2-phase.state[p]**2-phase.state[p+1]**2)<1e-14);assert.notDeepEqual(base.state,phase.state);let a=new ReactionSimulation(c),b=new ReactionSimulation({...c,densityNoiseFrequency:4});assert.ok(densityRoughness(b.state,64,true)[0]>densityRoughness(a.state,64,true)[0]);assert.throws(()=>new Simulation({...c,densityNoiseFrequency:0}));});
