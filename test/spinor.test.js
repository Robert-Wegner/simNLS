import assert from 'node:assert/strict';
import test from 'node:test';
import { coefficients, decode, defaults, densities, encode, frozenAdvance, interaction, nonlinearStep, stride } from '../spinor/model.js';
import { initialState, periodicPerlin, randomFromSeed } from '../spinor/initial.js';
import { fft2, kinetic, referenceDiagnostics, referenceStep } from '../spinor/reference.js';

const random = randomFromSeed(984);
const samples = () => Float64Array.from({ length: stride }, () => random() - 0.5);
const close = (actual, expected, tolerance = 1e-10) => assert.ok(
  Math.abs(actual - expected) <= tolerance, `${actual} ≠ ${expected} (tolerance ${tolerance})`,
);
const maxError = (a, b) => a.reduce((max, value, i) => Math.max(max, Math.abs(value - b[i])), 0);

test('seeded Perlin gradients wrap smoothly across the unit tile', () => {
  const noise = periodicPerlin(randomFromSeed(42));
  const same = periodicPerlin(randomFromSeed(42));
  for (const [x, y] of [[0.123, 0.456], [0.976, 0.873], [-0.1, 0.2]]) {
    close(noise(x, y), same(x, y));
    close(noise(x, y), noise(x + 1, y - 1));
    assert.ok(Math.abs(noise(x, y)) <= 1);
  }
  const h = 1e-6;
  close((noise(h, 0.4) - noise(0, 0.4)) / h, (noise(1, 0.4) - noise(1 - h, 0.4)) / h, 1e-7);
});

function hamiltonianAction(u, c) {
  const out = Float64Array.from(u, (value, j) => value * (j < 2 ? c.V1 : j >= 16 ? c.V3 : c.alpha));
  for (let k = 0; k < 6; k++) {
    const j = 4 + 2 * k;
    for (let part = 0; part < 2; part++) {
      out[2 + part] += c.b[k] * u[j + part];
      out[j + part] += c.b[k] * u[2 + part];
    }
  }
  return out;
}

function derivative(u, p) {
  const action = hamiltonianAction(u, coefficients(u, p));
  return action.map((_, j) => j % 2 ? -action[j - 1] : action[j + 1]);
}

function rk4(u, p, h, count) {
  const along = (base, direction, time) => base.map((value, j) => value + time * direction[j]);
  for (let i = 0; i < count; i++) {
    const a = derivative(u, p);
    const b = derivative(along(u, a, h / 2), p);
    const c = derivative(along(u, b, h / 2), p);
    const d = derivative(along(u, c, h), p);
    u = u.map((value, j) => value + h / 6 * (a[j] + 2 * b[j] + 2 * c[j] + d[j]));
  }
  return u;
}

test('normalized decoder, complex rescaling and unit-ball inverse', () => {
  for (let i = 0; i < 50; i++) {
    const u = samples();
    const theta = decode(u);
    const scaled = u.map((value, j) => j % 2 ? value * 0.2 + u[j - 1] * 1.7 : value * 0.2 - u[j + 1] * 1.7);
    close(maxError(theta, decode(scaled)), 0);
    assert.ok(Math.hypot(...theta) <= 1);
    const reconstructed = new Float64Array(stride);
    encode(theta).forEach((value, j) => { reconstructed[2 + 2 * j] = value; });
    close(maxError(theta, decode(reconstructed)), 0);
  }
});

test('A6 partials and full Hamiltonian derivative agree with finite differences', () => {
  for (const p of [defaults, { ...defaults, fixed: [0.2, 0.1, -0.3, -0.2, 0, 0.3] }]) {
    for (let i = 0; i < 20; i++) {
      const state = samples(), direction = samples();
      const c = coefficients(state, p);
      const action = hamiltonianAction(state, c);
      const analytic = 2 * action.reduce((sum, value, k) => sum + value * direction[k], 0);
      for (const h of [1e-4, 1e-5, 1e-6]) {
        const energy = sign => coefficients(state.map((value, k) => value + sign * h * direction[k]), p).energy;
        close((energy(1) - energy(-1)) / (2 * h), analytic, 2e-7);
      }
      const q = [random(), random(), random()], theta = c.theta;
      const { dq, dg } = interaction(q, theta, p);
      for (const [coordinates, expected, evaluate] of [
        [q, dq, values => interaction(values, theta, p).F],
        [theta, dg, values => interaction(q, values, p).F],
      ]) {
        coordinates.forEach((value, k) => {
          const other = coordinates.slice();
          other[k] = value + 1e-6;
          const plus = evaluate(other);
          other[k] = value - 1e-6;
          close((plus - evaluate(other)) / 2e-6, expected[k], 2e-9);
        });
      }
    }
  }
});

test('frozen star matches a complex Taylor matrix exponential and preserves family densities', () => {
  for (let i = 0; i < 30; i++) {
    const u = samples(), c = coefficients(u, i === 0 ? { ...defaults, lambda: 0 } : defaults);
    const h = 0.3, expected = u.slice();
    let term = u;
    for (let k = 1; k <= 32; k++) {
      const applied = hamiltonianAction(term, c);
      term = applied.map((_, j) => h / k * (j % 2 ? -applied[j - 1] : applied[j + 1]));
      term.forEach((value, j) => { expected[j] += value; });
    }
    const actual = frozenAdvance(u, c, h);
    close(maxError(actual, expected), 0);
    close(maxError(densities(actual), densities(u)), 0);
    const midpoint = frozenAdvance(u, c, h / 2);
    close(maxError(nonlinearStep(u, defaults, h), frozenAdvance(u,
      coefficients(frozenAdvance(u, coefficients(u, defaults), h / 2), defaults), h)), 0);
    assert.ok(maxError(u, midpoint) > 0);
  }
});

test('FFT impulse, constant, signed plane wave and normalization', () => {
  const grid = 8, zero = new Float64Array(2 * grid ** 2);
  const impulse = zero.slice();
  impulse[0] = 1;
  fft2(impulse, grid, false, 2).forEach((value, i) => close(value, i % 2 ? 0 : 1));
  const constant = zero.map((_, i) => i % 2 ? -2 : 1);
  const transformed = fft2(constant.slice(), grid, false, 2);
  transformed.forEach((value, i) => close(value, i < 2 ? grid ** 2 * constant[i] : 0));
  close(maxError(fft2(transformed, grid, true, 2), constant), 0);
  const p = { ...defaults, grid, length: 10 }, state = new Float64Array(stride * grid ** 2);
  for (let i = 0; i < grid ** 2; i++) {
    const angle = 2 * Math.PI * (-2 * (i % grid) + 3 * Math.floor(i / grid)) / grid;
    for (const offset of [0, 2, 16]) {
      state[stride * i + offset] = Math.cos(angle);
      state[stride * i + offset + 1] = Math.sin(angle);
    }
  }
  const expected = state.slice(), h = 0.14;
  kinetic(state, p, h);
  for (let i = 0; i < state.length; i += stride) {
    for (const [offset, d] of [[0, p.d1], [2, p.d2], [16, p.d3]]) {
      const phase = -h * d * 13 * (2 * Math.PI / p.length) ** 2 / 2;
      const re = expected[i + offset], im = expected[i + offset + 1];
      close(state[i + offset], re * Math.cos(phase) - im * Math.sin(phase));
      close(state[i + offset + 1], re * Math.sin(phase) + im * Math.cos(phase));
    }
  }
});

test('uniform decoupled model follows analytic phases and preserves spinor orientation', () => {
  const p = { ...defaults, grid: 8, lambda: 0 };
  const local = samples();
  const [a, n, z] = densities(local);
  const expected = frozenAdvance(local, { V1: -p.a1*a+p.b1*a*a, V3: -p.a3*z/(p.s3+z),
    alpha: p.a2*n, b: Array(6).fill(0) }, p.dt);
  const state = Float64Array.from({ length: stride * p.grid ** 2 }, (_, i) => local[i % stride]);
  referenceStep(state, p);
  state.forEach((value, i) => close(value, expected[i % stride]));
  close(maxError(decode(local), decode(state.subarray(0, stride))), 0);
});

test('uniform coupled solver approaches a high-accuracy integration of the local ODE', () => {
  const local = samples(), time = 0.6;
  const expected = rk4(local, defaults, time / 2048, 2048);
  const errors = [8, 16, 32].map(count => {
    const p = { ...defaults, grid: 4, dt: time / count };
    const state = Float64Array.from({ length: stride * p.grid ** 2 }, (_, i) => local[i % stride]);
    for (let i = 0; i < count; i++) referenceStep(state, p);
    return maxError(state.subarray(0, stride), expected);
  });
  close(errors[0] / errors[1], 4, 0.3);
  close(errors[1] / errors[2], 4, 0.2);
});

test('vacuum is invariant and near-vacuum has finite coefficients', () => {
  const local = samples();
  local.fill(0, 2, 16);
  const c = coefficients(local, defaults);
  close(c.W, 0);
  assert.deepEqual(c.genetic, [0, 0]);
  const p = { ...defaults, grid: 4 };
  const state = Float64Array.from({ length: stride * p.grid ** 2 }, (_, i) => local[i % stride]);
  referenceStep(state, p);
  assert.ok(state.every((value, i) => Number.isFinite(value) && (i % stride < 2 || i % stride >= 16 || value === 0)));
  const near = samples().map((value, i) => i < 2 || i >= 16 ? value : value * 1e-50);
  assert.ok(nonlinearStep(near, defaults, 0.03).every(Number.isFinite));
});

test('inhomogeneous temporal refinement is second order and conserves masses', () => {
  const p = { ...defaults, grid: 16, length: 24 };
  const initial = initialState(p);
  assert.deepEqual(initialState(p), initial);
  assert.notDeepEqual(initialState({ ...p, seed: 43 }), initial);
  const initialEnergy = referenceDiagnostics(initial, p);
  const runs = [0.04, 0.02, 0.01].map(dt => {
    const state = initial.slice();
    for (let i = 0; i < Math.round(0.32 / dt); i++) referenceStep(state, { ...p, dt });
    const final = referenceDiagnostics(state, p);
    close(maxError(final.masses, initialEnergy.masses), 0, 2e-10);
    assert.ok(Math.abs(final.energy - initialEnergy.energy) < 0.002);
    return state;
  });
  close(maxError(runs[0], runs[1]) / maxError(runs[1], runs[2]), 4, 0.25);
});
