import assert from 'node:assert/strict';
import test from 'node:test';
import { coefficients, densities, frozenAdvance, h30Defaults, interactionH30, modelShape } from '../spinor/model.js';
import { initialState, randomFromSeed } from '../spinor/initial.js';
import { kinetic, referenceDiagnostics, referenceStep } from '../spinor/reference.js';

function close(a,b,tolerance = 1e-8) {
  assert.ok(Math.abs(a-b) < tolerance, `${a} vs ${b}`);
}

test('H30 internal noise resolves across grids without subtiles or point defects', () => {
  const p = { ...h30Defaults, grid: 32, relativePhases: false };
  assert.deepEqual(modelShape(p), { genes: 30, components: 33, stride: 66, layers: 17 });
  const field = initialState(p), fine = initialState({ ...p, grid: 64 });
  const cell = (state, n, x, y) => state.subarray(66*(y*n+x),66*(y*n+x+1));
  for (const [x,y] of [[0,0],[1,0],[7,13],[15,16],[31,31]]) {
    const u = cell(field,32,x,y), n = densities(u)[1];
    assert.deepEqual(u,cell(fine,64,2*x,2*y));
    close((u[2]**2+u[3]**2)/n,0.5);
    close((u[60]**2+u[61]**2+u[62]**2+u[63]**2)/n,0.05);
  }
  assert.notDeepEqual(cell(field,32,0,0),cell(field,32,16,16));
  const tail = referenceDiagnostics(initialState({ ...h30Defaults, grid: 64 }),{ ...h30Defaults, grid: 64 }).tail;
  assert.ok(tail < 1e-3, `Initial high-frequency kinetic fraction: ${tail}`);
});

test('H30 network and local Hamiltonian derivatives agree with finite differences', () => {
  const random = randomFromSeed(37);
  const u = Float64Array.from({ length: 66 }, () => random()-0.5);
  const q = [0.26,0.42,0.73], theta = Array.from({ length: 30 }, () => (random()-0.5)/4);
  const h = 1e-6;
  for (const conversion of ['neural','constant']) {
    const p = { ...h30Defaults, conversion };
    const { dq,dg } = interactionH30(q,theta,p,0.4);
    for (const [input, slope, evaluate] of [
      [q,dq,v => interactionH30(v,theta,p,0.4).F],
      [theta,dg,v => interactionH30(q,v,p,0.4).F],
    ]) {
      input.forEach((value,i) => {
        const probe = input.slice();
        probe[i] = value+h;
        const plus = evaluate(probe);
        probe[i] = value-h;
        close((plus-evaluate(probe))/(2*h),slope[i]);
      });
    }
    assert.deepEqual(dg.slice(28),[0,0]);
    for (const config of [p, { ...p, fixed: theta.slice(0,28) }]) {
      const { V1,V3,T,alpha,b } = coefficients(u,config);
      const action = u.map((value,i) => value * (i<2 ? V1 : i>=64 ? V3 : alpha));
      for (let j = 0; j < 2; j++) {
        action[j] += T*u[64+j];
        action[64+j] += T*u[j];
        for (let k = 0; k < 30; k++) {
          action[2+j] += b[k]*u[4+2*k+j];
          action[4+2*k+j] += b[k]*u[2+j];
        }
      }
      action.forEach((value,i) => {
        const probe = u.slice();
        probe[i] += h;
        const plus = coefficients(probe,config).energy;
        probe[i] -= 2*h;
        close((plus-coefficients(probe,config).energy)/(2*h),2*value);
      });
    }
  }
  assert.equal(coefficients(new Float64Array(66),h30Defaults).energy,0);
});

test('H30 frozen conversion and mixed Nyquist SOC have the analytic rotations', () => {
  const u = new Float64Array(66);
  u[0] = 1;
  const output = frozenAdvance(u,{ V1:0,V3:0,T:0.3,alpha:0,b:Array(30).fill(0) },0.7);
  close(output[0],Math.cos(0.21));
  close(output[65],-Math.sin(0.21));
  const p = { ...h30Defaults, grid: 8, length: 20 };
  for (const [mx,my] of [[0,0],[2,0],[0,-3],[-4,3]]) {
    const state = new Float64Array(8*8*66);
    for (let y=0;y<8;y++) for (let x=0;x<8;x++) {
      const angle = 2*Math.PI*(mx*x+my*y)/8, i=66*(y*8+x);
      state[i+2]=Math.cos(angle);
      state[i+3]=Math.sin(angle);
    }
    kinetic(state,p,0.2);
    const k=2*Math.PI/p.length, r=Math.hypot(mx,my);
    const phase=0.2*p.d2*k*k*r*r/2, phi=0.2*p.nu*k*r;
    close(state[2],Math.cos(phi)*Math.cos(phase));
    close(state[3],-Math.cos(phi)*Math.sin(phase));
    close(state[61],r ? -mx/r*Math.sin(phi)*Math.cos(phase) : 0);
    close(state[63],r ? -my/r*Math.sin(phi)*Math.cos(phase) : 0);
  }
});

test('H30 ablations conserve combined scalar and spinor masses', () => {
  const p = { ...h30Defaults, grid: 8 };
  const start = initialState(p);
  for (const overrides of [{eta:0,nu:0},{eta:0},{nu:0,conversion:'constant'},{nu:0},{}]) {
    const config={...p,...overrides}, state=start.slice();
    const first=referenceDiagnostics(state,config);
    for (let i=0;i<5;i++) referenceStep(state,config);
    const last=referenceDiagnostics(state,config);
    close(last.masses[1],first.masses[1]);
    close(last.masses[0]+last.masses[2],first.masses[0]+first.masses[2]);
    if (config.eta===0) close(last.masses[0],first.masses[0]);
  }
});

test('active H30 split step converges under timestep halving', () => {
  const p = { ...h30Defaults, grid: 16, length: 20 };
  const start = initialState(p);
  const initialEnergy = referenceDiagnostics(start,p).energy;
  const runs = [0.04,0.02,0.01].map(dt => {
    const config = { ...p,dt }, state = start.slice();
    for (let i=0;i<Math.round(0.24/dt);i++) referenceStep(state,config);
    return { state, drift: Math.abs(referenceDiagnostics(state,config).energy-initialEnergy) };
  });
  const difference = (a,b) => Math.hypot(...a.state.map((v,i) => v-b.state[i]));
  const ratio = difference(runs[0],runs[1])/difference(runs[1],runs[2]);
  assert.ok(ratio > 3.5 && ratio < 4.5, `Refinement ratio: ${ratio}`);
  assert.ok(runs[2].drift < runs[1].drift && runs[1].drift < runs[0].drift);
});
