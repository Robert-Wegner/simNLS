import assert from 'node:assert/strict';
import test from 'node:test';
import { c28Defaults, c28Frequencies, c28Rate, coefficients, decode, densities, interactionC28, midpointC28, modelShape } from '../spinor/model.js';
import { initialState, randomFromSeed } from '../spinor/initial.js';
import { referenceDiagnostics, referenceStep } from '../spinor/reference.js';

function close(value, expected, tolerance = 1e-8) {
  assert.ok(Math.abs(value-expected) < tolerance, `${value} vs ${expected}`);
}

test('C28 layout and initialization are periodic, seeded and resolution independent', () => {
  assert.deepEqual(modelShape(c28Defaults),{ genes:28,components:31,stride:62,layers:16 });
  const p={ ...c28Defaults,grid:16,noiseAmplitude:1 }, u=initialState(p);
  assert.deepEqual(initialState(p),u);
  const fine=initialState({ ...p,grid:32 });
  for (const [x,y] of [[0,0],[1,0],[5,11],[15,15]]) {
    const coarseIndex=62*(y*16+x), fineIndex=62*(2*y*32+2*x);
    const cell=u.subarray(coarseIndex,coarseIndex+62);
    assert.deepEqual(cell,fine.subarray(fineIndex,fineIndex+62));
    close((cell[2]**2+cell[3]**2)/densities(cell)[1],0.5);
    assert.ok(Math.hypot(...decode(cell)) <= 1+1e-12);
  }
});

test('C28 network derivatives include conversion and raw-gene scaling', () => {
  const random=randomFromSeed(44);
  for (const scale of [0.2,1.3]) {
    const p={ ...c28Defaults,weightGain:scale*3 }, q=[0.0001,0.42,0.9999];
    const theta=Array.from({ length:28 },()=>0.3*(random()-0.5)), S=-0.16, h=1e-6;
    const result=interactionC28(q,theta,p,2*S);
    for (const [input,slope,evaluate] of [
      [q,result.dq,v=>interactionC28(v,theta,p,2*S).F],
      [theta,result.dg,v=>interactionC28(q,v,p,2*S).F],
    ]) input.forEach((v,i)=>{
      const perturbed=input.slice();
      perturbed[i]=v+h;
      const plus=evaluate(perturbed);
      perturbed[i]=v-h;
      close((plus-evaluate(perturbed))/(2*h),slope[i],2e-8);
    });
    close((interactionC28(q,theta,p,2*(S+h)).F-interactionC28(q,theta,p,2*(S-h)).F)/(2*h),
      2*p.etaG*result.coupling[3]);
  }
});

test('C28 full Hamiltonian gradient and reciprocal mass sources', () => {
  const random=randomFromSeed(19), u=Float64Array.from({ length:62 },()=>0.65*(random()-0.5));
  for (const p of [c28Defaults,{ ...c28Defaults,fixed:Array(28).fill(0.1) }]) {
    const f=c28Rate(u,p), c=coefficients(u,p), h=1e-6;
    f.forEach((_,i)=>{
      const probe=u.slice();
      probe[i]+=h;
      const plus=coefficients(probe,p).energy;
      probe[i]-=2*h;
      const rhs=i%2 ? f[i-1] : -f[i+1];
      close((plus-coefficients(probe,p).energy)/(4*h),rhs);
    });
    const massRate=(start,end)=>2*u.slice(start,end).reduce((sum,value,i)=>sum+value*f[start+i],0);
    const [a,b,s]=c.sources;
    close(massRate(0,2),s-a);
    close(massRate(2,60),a+b);
    close(massRate(60,62),-s-b);
    close(massRate(0,62),0);
    const rotated=u.map((value,i)=>i%2 ? value*Math.cos(0.7)+u[i-1]*Math.sin(0.7) : value*Math.cos(0.7)-u[i+1]*Math.sin(0.7));
    close(coefficients(rotated,p).energy,c.energy);
    close(coefficients(rotated,p).alignment,c.alignment);
  }
  u.fill(0,2,60);
  assert.ok(c28Rate(u,c28Defaults).slice(2,60).every(v=>v===0));
  assert.ok(c28Rate(u.map((v,i)=>i>=2 && i<60 ? 1e-100 : v),c28Defaults).every(Number.isFinite));
});

test('C28 midpoint is reversible and converges with reciprocal pump depletion', () => {
  const u=initialState({ ...c28Defaults,grid:4 }).slice(62,124);
  const total=v=>densities(v).reduce((a,b)=>a+b,0);
  const next=midpointC28(u,c28Defaults,0.03), back=midpointC28(next,c28Defaults,-0.03);
  close(total(next),total(u),1e-12);
  assert.ok(Math.hypot(...back.map((v,i)=>v-u[i])) < 1e-12);
  assert.ok(Math.abs(densities(next)[1]-densities(u)[1]) > 1e-6);
  const p={ ...c28Defaults, grid:8, length:20 }, start=initialState(p);
  const runs=[0.04,0.02,0.01].map(dt=>{
    const state=start.slice(), config={...p,dt};
    for(let i=0;i<Math.round(0.2/dt);i++) referenceStep(state,config);
    close(referenceDiagnostics(state,config).masses.reduce((a,b)=>a+b),referenceDiagnostics(start,p).masses.reduce((a,b)=>a+b),1e-8);
    return state;
  });
  const distance=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
  const ratio=distance(runs[0],runs[1])/distance(runs[1],runs[2]);
  assert.ok(ratio > 3.5 && ratio < 4.5,`refinement ratio ${ratio}`);
});

test('isolated C28 dephasing matches the diagonal phase and reciprocal fluid-3 shift', () => {
  const p={ ...c28Defaults, a1:0,b1:0,a2:0,a3:0,epsilon2:0,epsilon3:0,lambda:0,eta0:0,etaG:0,zetaA:0,zetaB:0 };
  const u=new Float64Array(62);
  u[2]=0.5;
  u[4]=0.6;
  u[60]=0.8;
  const c=coefficients(u,p), f=c28Rate(u,p);
  close(f[5],-c.phaseShift*c28Frequencies[1]*u[4]);
  close(f[61],-p.mu*p.r3/(p.r3+u[60]**2)**2*c.DZ*u[60]);
  const out=midpointC28(u,p,1e-3);
  close(out[4],u[4]*Math.cos(1e-3*c.phaseShift*c28Frequencies[1]),1e-12);
  close(out[5],-u[4]*Math.sin(1e-3*c.phaseShift*c28Frequencies[1]),1e-12);
  densities(out).forEach((value,i)=>close(value,densities(u)[i],1e-12));
});

test('C28 midpoint agrees with a refined RK4 trajectory and flags a nonconvergent step', () => {
  const p=c28Defaults, u=initialState({ ...p,grid:4,noiseAmplitude:1 }).slice(62,124);
  let exact=u.slice();
  const h=0.005/32;
  for (let i=0;i<32;i++) {
    const add=(rate,dt)=>exact.map((v,j)=>v+dt*rate[j]);
    const a=c28Rate(exact,p), b=c28Rate(add(a,h/2),p), c=c28Rate(add(b,h/2),p), d=c28Rate(add(c,h),p);
    exact=exact.map((v,j)=>v+h*(a[j]+2*b[j]+2*c[j]+d[j])/6);
  }
  const out=midpointC28(u,p,0.005);
  assert.ok(Math.hypot(...out.map((v,i)=>v-exact[i])) < 3e-7);
  assert.throws(()=>midpointC28(u,p,100),/midpoint failed to converge/i);
});
