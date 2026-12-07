export const defaults = Object.freeze({
  grid: 256, length: 64, dt: 0.01, seed: 42, noiseScale: 1, noiseAmplitude: 1, relativePhases: true,
  d1: 1, d2: 0.8, d3: 0.8, a1: 2, b1: 1.5, a2: 0.7, a3: 1, s3: 1,
  r1: 1, r2: 1, r3: 1, lambda: 2, gain: 2, center: 0.5, fixed: null,
});
export const geneNames = ['A12', 'B12', 'A13', 'B13', 'A23', 'B23'];
export const controlGenome = Object.freeze([0.3, -0.15, -0.25, 0.2, 0.35, -0.1]);
export const components = 9;
export const stride = 18;
export const family = [0, 1, 1, 1, 1, 1, 1, 1, 2];
export const h24Names = [
  ...Array.from({ length: 9 }, (_, i) => `W1[${Math.floor(i / 3)},${i % 3}]`),
  ...Array.from({ length: 3 }, (_, i) => `b1[${i}]`),
  ...Array.from({ length: 9 }, (_, i) => `W2[${Math.floor(i / 3)},${i % 3}]`),
  ...Array.from({ length: 3 }, (_, i) => `b2[${i}]`),
];
export const h24Defaults = Object.freeze({ ...defaults, architecture: 'h24', grid: 128, dt: 0.005, weightGain: 1, biasGain: 0.3 });
export function modelShape(p) {
  const genes = p.architecture === 'h24' ? 24 : 6;
  return { genes, components: genes + 3, stride: 2 * (genes + 3), layers: (genes + 4) / 2 };
}

const abs2 = (u, j) => u[j] ** 2 + u[j + 1] ** 2;

export function densities(u) {
  let n = 0;
  for (let j = 2; j < u.length - 2; j += 2) n += abs2(u, j);
  return [abs2(u, 0), n, abs2(u, u.length - 2)];
}

export function decode(u, n = densities(u)[1]) {
  const count = u.length / 2 - 3;
  if (n === 0) return Array(count).fill(0);
  return Array.from({ length: count }, (_, k) => {
    const j = 4 + 2 * k;
    return 2 * (u[2] * u[j] + u[3] * u[j + 1]) / n;
  });
}

export function encode(theta) {
  const reference = Math.sqrt((1 + Math.sqrt(1 - theta.reduce((s, t) => s + t * t, 0))) / 2);
  return [reference, ...theta.map(t => t / (2 * reference))];
}

export function interaction([q1, q2, q3], [a12, b12, a13, b13, a23, b23], p) {
  const x = q3 - p.center, y = q2 - p.center, z = q1 - p.center;
  const u = Math.tanh(p.gain * (a12 + b12 * x));
  const w = Math.tanh(p.gain * (a13 + b13 * y));
  const v = Math.tanh(p.gain * (a23 + b23 * z));
  const du = p.gain * (1 - u * u), dw = p.gain * (1 - w * w), dv = p.gain * (1 - v * v);
  return {
    coupling: [u, w, v],
    F: q1 * u + q3 * v + q1 * q3 * w,
    dq: [u + q3 * (dv * b23 + w), q1 * q3 * dw * b13, v + q1 * (du * b12 + w)],
    dg: [q1 * du, q1 * du * x, q1 * q3 * dw, q1 * q3 * dw * y, q3 * dv, q3 * dv * z],
  };
}

export function interactionH24(q, theta, p) {
  const sw = p.weightGain * Math.sqrt(8), sb = p.biasGain * Math.sqrt(24);
  const input = q.map(value => 2 * value - 1);
  const hidden = Array.from({ length: 3 }, (_, j) => Math.tanh(
    sb * theta[9 + j] + sw * input.reduce((sum, value, i) => sum + theta[3*j+i] * value, 0),
  ));
  const coupling = Array.from({ length: 3 }, (_, j) => Math.tanh(
    sb * theta[21+j] + sw * hidden.reduce((sum, value, i) => sum + theta[12+3*j+i] * value, 0),
  ));
  const weight = [q[0], q[0]*q[2], q[2]];
  const delta2 = coupling.map((value, i) => weight[i] * (1 - value * value));
  const delta1 = hidden.map((value, j) => (1 - value * value) *
    delta2.reduce((sum, delta, i) => sum + sw * theta[12+3*i+j] * delta, 0));
  const dq = [coupling[0]+q[2]*coupling[1], 0, coupling[2]+q[0]*coupling[1]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) dq[i] += 2 * sw * theta[3*j+i] * delta1[j];
  }
  const dg = [
    ...delta1.flatMap(delta => input.map(value => sw * delta * value)),
    ...delta1.map(delta => sb * delta),
    ...delta2.flatMap(delta => hidden.map(value => sw * delta * value)),
    ...delta2.map(delta => sb * delta),
  ];
  return { coupling, F: coupling.reduce((sum, value, i) => sum + weight[i] * value, 0), dq, dg };
}

export function coefficients(u, p) {
  const rho = densities(u);
  const [a, n, z] = rho;
  const r = [p.r1, p.r2, p.r3];
  const q = rho.map((value, i) => value / (r[i] + value));
  const slope = r.map((value, i) => value / (value + rho[i]) ** 2);
  const theta = decode(u, n);
  const { F, coupling, dq, dg } = (p.architecture === 'h24' ? interactionH24 : interaction)(q, p.fixed ?? theta, p);
  const genetic = [p.lambda * q[1] * slope[0] * dq[0], p.lambda * q[1] * slope[2] * dq[2]];
  const b = dg.map(value => p.fixed ? 0 : p.lambda * value / (p.r2 + n));
  const alpha = p.a2 * n + p.lambda * slope[1] * (F + q[1] * dq[1])
    - b.reduce((sum, value, k) => sum + value * theta[k], 0);
  const W = p.lambda * q[1] * F;
  return {
    rho, theta, coupling, genetic, W, b, alpha,
    V1: (-p.a1 + p.b1 * a) * a + genetic[0],
    V3: -p.a3 * qSaturable(z, p.s3) + genetic[1],
    energy: (-p.a1 / 2 + p.b1 * a / 3) * a * a + p.a2 * n * n / 2
      - p.a3 * (z - p.s3 * Math.log1p(z / p.s3)) + W,
  };
}

function qSaturable(rho, scale) {
  return rho / (scale + rho);
}

function rotate(out, j, re, im, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  out[j] = c * re + s * im;
  out[j + 1] = c * im - s * re;
}

function sinc(x) {
  const square = x * x;
  return Math.abs(x) < 1e-3 ? 1 - square / 6 + square * square / 120 : Math.sin(x) / x;
}

export function frozenAdvance(u, { V1, V3, alpha, b }, h, out = new Float64Array(u.length)) {
  let re = 0, im = 0, r2 = 0;
  for (let k = 0; k < b.length; k++) {
    re += b[k] * u[4 + 2 * k];
    im += b[k] * u[5 + 2 * k];
    r2 += b[k] * b[k];
  }
  const x = h * Math.sqrt(r2);
  const c = Math.cos(x), m = h * sinc(x), v = -0.5 * (h * sinc(x / 2)) ** 2;
  const re0 = u[2], im0 = u[3];
  rotate(out, 0, u[0], u[1], h * V1);
  const last = u.length - 2;
  rotate(out, last, u[last], u[last+1], h * V3);
  rotate(out, 2, c * re0 + m * im, c * im0 - m * re, h * alpha);
  for (let k = 0; k < b.length; k++) {
    const j = 4 + 2 * k;
    rotate(out, j, u[j] + b[k] * (v * re + m * im0), u[j + 1] + b[k] * (v * im - m * re0), h * alpha);
  }
  return out;
}

export function nonlinearStep(u, p, h, out, half = new Float64Array(u.length)) {
  frozenAdvance(u, coefficients(u, p), h / 2, half);
  return frozenAdvance(u, coefficients(half, p), h, out);
}
