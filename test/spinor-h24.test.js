import test from 'node:test';
import assert from 'node:assert/strict';
import { h24Defaults, interactionH24, coefficients, densities, decode, frozenAdvance, modelShape } from '../spinor/model.js';
import { initialState, randomFromSeed } from '../spinor/initial.js';
import { referenceStep, referenceDiagnostics } from '../spinor/reference.js';

const near = (a, b, tol = 1e-8) => assert.ok(Math.abs(a-b) < tol, `${a} vs ${b}`);
test('H24 shape, reproducible initialization and decoder', () => {
  const p = { ...h24Defaults, grid: 8 };
  assert.deepEqual(modelShape(p), { genes: 24, components: 27, stride: 54, layers: 14 });
  const field = initialState(p);
  assert.deepEqual(initialState(p), field);
  const u = field.subarray(0, 54);
  const rho = densities(u);
  near((u[2]**2+u[3]**2)/rho[1], 0.5);
  assert.ok(Math.hypot(...decode(u)) <= 1 + 1e-12);
  const old = initialState({ ...p, architecture: 'a6' });
  near(rho[0], densities(old.subarray(0,18))[0]);
  near(rho[2], densities(old.subarray(0,18))[2]);
});

test('H24 avoids point defects at shared Perlin lattice vertices', () => {
  function adjacentDistance(grid) {
    const state = initialState({ ...h24Defaults, grid });
    const origin = state.subarray(0, 54);
    const neighbor = state.subarray(54, 108);
    return Math.hypot(...origin.map((value, i) => value - neighbor[i]));
  }
  assert.ok(adjacentDistance(128) < adjacentDistance(64) * 0.7);
});

test('noise amplitude reaches a uniform state in both architectures', () => {
  for (const architecture of ['a6', 'h24']) {
    const p = { ...h24Defaults, architecture, grid: 8, noiseAmplitude: 0 };
    const { stride } = modelShape(p);
    const state = initialState(p);
    assert.ok(state.every((value, i) => value === state[i % stride]));
    assert.ok(decode(state.subarray(0, stride)).every(value => value === 0));
    assert.notDeepEqual(initialState({ ...p, noiseAmplitude: 0.5 }), state);
  }
});

test('H24 derivatives agree with central finite differences', () => {
  const rng = randomFromSeed(9), p = h24Defaults;
  for (let trial = 0; trial < 8; trial++) {
    const q = Array.from({length:3}, () => rng());
    const theta = Array.from({length:24}, () => 0.1 * (rng()-0.5));
    const result = interactionH24(q, theta, p);
    for (const [vector, derivative, evaluate] of [
      [q, result.dq, values => interactionH24(values, theta, p).F],
      [theta, result.dg, values => interactionH24(q, values, p).F],
    ]) {
      vector.forEach((v, i) => {
        const values = vector.slice();
        values[i] = v + 1e-6;
        const a = evaluate(values);
        values[i] = v - 1e-6;
        near((a-evaluate(values))/2e-6, derivative[i], 2e-9);
      });
    }
  }
});

test('H24 full local Hamiltonian derivative and unitary step', () => {
  const rng = randomFromSeed(3), u = Float64Array.from({length:54}, () => rng()-0.5);
  const c = coefficients(u, h24Defaults);
  const direction = Float64Array.from({length:54}, () => rng()-0.5);
  const action = u.map((value, j) => value * (j < 2 ? c.V1 : j >= 52 ? c.V3 : c.alpha));
  for (let k = 0; k < 24; k++) for (let z = 0; z < 2; z++) {
    action[2+z] += c.b[k]*u[4+2*k+z];
    action[4+2*k+z] += c.b[k]*u[2+z];
  }
  const energy = sign => coefficients(u.map((v,i) => v+sign*1e-6*direction[i]), h24Defaults).energy;
  near((energy(1)-energy(-1))/2e-6, 2*action.reduce((s,v,i) => s+v*direction[i],0), 2e-8);
  densities(frozenAdvance(u, c, 0.2)).forEach((value,i) => near(value,densities(u)[i],1e-12));
});

test('H24 small-grid reference preserves masses', () => {
  const p = { ...h24Defaults, grid: 8 };
  const u = initialState(p), first = referenceDiagnostics(u,p);
  for (let i=0;i<5;i++) referenceStep(u,p);
  referenceDiagnostics(u,p).masses.forEach((value,i) => near(value,first.masses[i],1e-9));
});
