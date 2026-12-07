import test from 'node:test';
import assert from 'node:assert/strict';
import { c28Defaults,c36Defaults,c36Network,coefficients,decode,densities,modelShape } from '../spinor/model.js';
import { initialState,randomFromSeed } from '../spinor/initial.js';
import { referenceDiagnostics,referenceStep } from '../spinor/reference.js';
import { transportMidpoint,transportTerms } from '../spinor/transport.js';

const near=(a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<tol,`${a} vs ${b}`);
const difference=(a,b)=>Math.max(...a.map((value,i)=>Math.abs(value-b[i])));
const p={ ...c36Defaults,grid:4,length:5,noiseScale:1,noiseAmplitude:1 };

test('C36 extends the C28 genome and preserves its initialization densities',()=>{
  assert.deepEqual(modelShape(p),{ genes:36,components:39,stride:78,layers:20 });
  const c28=initialState({ ...p,architecture:'c28' }), c36=initialState(p);
  assert.deepEqual(initialState(p),c36);
  for(let i=0;i<16;i++) {
    const a=c28.subarray(62*i,62*(i+1)), b=c36.subarray(78*i,78*(i+1));
    densities(a).forEach((value,k)=>near(value,densities(b)[k],1e-12));
    decode(a).forEach((value,k)=>near(0.92*value,decode(b)[k],1e-12));
    near(densities(b)[1]*0.08,b.subarray(60,76).reduce((s,v)=>s+v*v,0),1e-12);
  }
});

test('C36 local and transport network adjoints match finite differences',()=>{
  const random=randomFromSeed(9), theta=Array.from({ length:36 },()=>random()*0.24-0.12), q=[0.13,0.42,0.83];
  for(const adjoint of [null,[0.37,-0.51]]) {
    const evaluate=(q,theta)=>c36Network(q,theta,p,0.24,adjoint);
    const c=evaluate(q,theta);
    for (const [values,slope,f] of [[q,c.dq,q=>evaluate(q,theta).F],[theta,c.dg,t=>evaluate(q,t).F]]) {
      for(let k=0;k<values.length;k++) {
        const probe=values.slice();
        probe[k]+=1e-6;
        const plus=f(probe);
        probe[k]-=2e-6;
        near((plus-f(probe))/2e-6,slope[k]);
      }
    }
    if (!adjoint) assert.ok(c.dg.slice(28).every(v=>v===0));
    else assert.ok(c.dg.slice(28).some(v=>Math.abs(v)>0.01));
  }
});

test('C36 discrete transport force differentiates the complete correction energy',()=>{
  const random=randomFromSeed(71), state=Float64Array.from({length:78*3**2},()=>0.5*(random()-0.5));
  const area=(p.length/3)**2;
  for(const config of [{...p,grid:3},{...p,grid:3,transportChiral:false,transport3Ratio:0.6},
      {...p,grid:3,fixed:Array(36).fill(0.1)}]) {
    const { force }=transportTerms(state,config);
    const stride=78;
    for(let i=0;i<state.length;i++) {
      if (config.fixed && i>=stride) break;
      const old=state[i];
      state[i]=old+1e-6;
      const plus=transportTerms(state,config).energy;
      state[i]=old-1e-6;
      const minus=transportTerms(state,config).energy;
      state[i]=old;
      near((plus-minus)/2e-6,2*area*force[i],2e-8);
    }
    const massRates=[0,0,0];
    for(let i=0;i<state.length;i+=stride) for(let j=0;j<stride;j+=2) {
      massRates[j===0 ? 0 : j===76 ? 2 : 1]+=state[i+j]*force[i+j+1]-state[i+j+1]*force[i+j];
    }
    massRates.forEach(v=>near(v,0,1e-11));
  }
});

test('C36 zero-transport embedding recovers C28 and transport midpoint is reversible',()=>{
  const old={ ...p,architecture:'c28' }, embedded={ ...p,extraFraction:0,transportStrength:0 };
  const a=initialState(old), b=initialState(embedded);
  const terms=transportTerms(b,embedded);
  assert.equal(terms.energy,0);
  assert.ok(terms.force.every(v=>v===0));
  near(referenceDiagnostics(a,old).energy,referenceDiagnostics(b,embedded).energy,1e-12);
  referenceStep(a,old);
  referenceStep(b,embedded);
  for(let i=0;i<16;i++) {
    assert.ok(difference(a.subarray(i*62,i*62+60),b.subarray(i*78,i*78+60))<1e-12);
    assert.ok(difference(a.subarray(i*62+60,i*62+62),b.subarray(i*78+76,i*78+78))<1e-12);
  }
  const start=initialState(p), state=start.slice(), before=referenceDiagnostics(state,p).masses;
  transportMidpoint(state,p,0.12);
  referenceDiagnostics(state,p).masses.forEach((v,i)=>near(v,before[i],1e-10));
  transportMidpoint(state,p,-0.12);
  assert.ok(difference(state,start)<1e-11);
  assert.throws(()=>transportMidpoint(state,{...p,transportStrength:100},100),/failed to converge/);
  assert.ok(difference(state,start)<1e-11);
  assert.equal(coefficients(b.subarray(0,78),embedded).b.length,36);
});
