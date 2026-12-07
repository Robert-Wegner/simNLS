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
export const h30Defaults = Object.freeze({ ...h24Defaults, architecture: 'h30', eta: 0.3, nu: 0.3, conversion: 'neural', motilityFraction: 0.1 });
export const h30Names = [...h24Names.slice(0, 21), 'W2[3,0]', 'W2[3,1]', 'W2[3,2]',
  ...Array.from({ length: 4 }, (_, i) => `b2[${i}]`), 'Motility x', 'Motility y'];
export const c28Names = h30Names.slice(0,28);
export const c28Defaults = Object.freeze({ ...h24Defaults, architecture: 'c28', d3: 3, a3: 0.35,
  epsilon2: -0.25, epsilon3: -0.9, lambda: 1.5, eta0: 0.06, etaG: 0.20, mu: 1.4,
  zetaA: 0.40, zetaB: 0.18, midpointIterations: 6 });
export const c28Frequencies = [0, ...Array.from({ length:14 }, (_, j) => {
  const frequency = 0.35 + 0.65*j/13;
  return [frequency,-frequency];
}).flat()];
export function modelShape(p) {
  const genes = p.architecture === 'c28' ? 28 : p.architecture === 'h30' ? 30 : p.architecture === 'h24' ? 24 : 6;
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
  return denseInteraction(q, theta, p, false, 0);
}

export function interactionH30(q, theta, p, coherence) {
  return denseInteraction(q, theta, p, true, coherence);
}

export function interactionC28(q, theta, p, coherence) {
  return denseInteraction(q, theta, p, true, coherence, true);
}

function denseInteraction(q, theta, p, h30, coherence, c28 = false) {
  const count = h30 ? 28 : 24, outputs = h30 ? 4 : 3;
  const strength = h30 ? p.lambda : 1;
  const constant = h30 && !c28 && p.conversion === 'constant';
  const sw = p.weightGain * Math.sqrt(count / 3), sb = p.biasGain * Math.sqrt(count);
  const input = q.map(value => 2 * value - 1);
  const hidden = Array.from({ length: 3 }, (_, j) => Math.tanh(
    sb * theta[9 + j] + sw * input.reduce((sum, value, i) => sum + theta[3*j+i] * value, 0),
  ));
  const coupling = Array.from({ length: outputs }, (_, j) => j === 3 && constant ? 1 : Math.tanh(
    sb * theta[12+3*outputs+j] + sw * hidden.reduce((sum, value, i) => sum + theta[12+3*j+i] * value, 0),
  ));
  const weight = [strength*q[0], strength*q[0]*q[2], strength*q[2]];
  if (h30) weight.push(constant ? 0 : (c28 ? p.etaG : p.eta) * coherence);
  const delta2 = coupling.map((value, i) => weight[i] * (1 - value * value));
  const delta1 = hidden.map((value, j) => (1 - value * value) *
    delta2.reduce((sum, delta, i) => sum + sw * theta[12+3*i+j] * delta, 0));
  const dq = [strength*(coupling[0]+q[2]*coupling[1]), 0, strength*(coupling[2]+q[0]*coupling[1])];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) dq[i] += 2 * sw * theta[3*j+i] * delta1[j];
  }
  const dg = [
    ...delta1.flatMap(delta => input.map(value => sw * delta * value)),
    ...delta1.map(delta => sb * delta),
    ...delta2.flatMap(delta => hidden.map(value => sw * delta * value)),
    ...delta2.map(delta => sb * delta),
  ];
  if (h30 && !c28) dg.push(0, 0);
  return { coupling, F: coupling.reduce((sum, value, i) => sum + weight[i] * value, constant ? p.eta * coherence : 0), dq, dg };
}

export function coefficients(u, p) {
  const rho = densities(u);
  const [a, n, z] = rho;
  const r = [p.r1, p.r2, p.r3];
  const q = rho.map((value, i) => value / (r[i] + value));
  const slope = r.map((value, i) => value / (value + rho[i]) ** 2);
  const theta = decode(u, n);
  const h30 = p.architecture === 'h30', c28 = p.architecture === 'c28', genes = p.fixed ?? theta;
  const last = u.length - 2;
  const C = h30 || c28 ? 2 * (u[0]*u[last] + u[1]*u[last+1]) : 0;
  const { F, coupling, dq, dg } = c28 ? interactionC28(q, genes, p, C) : h30 ? interactionH30(q, genes, p, C)
    : (p.architecture === 'h24' ? interactionH24 : interaction)(q, genes, p);
  const strength = h30 || c28 ? 1 : p.lambda;
  const T = h30 ? p.eta*q[1]*coupling[3] : 0;
  const genetic = [strength * q[1] * slope[0] * dq[0], strength * q[1] * slope[2] * dq[2]];
  const b = dg.map(value => p.fixed ? 0 : strength * value / (p.r2 + n));
  const alpha = p.a2 * n + strength * slope[1] * (F + q[1] * dq[1])
    - b.reduce((sum, value, k) => sum + value * theta[k], 0);
  const W = strength * q[1] * F;
  if (c28) {
    let br = 0, bi = 0, DZ = 0;
    for (let k=0;k<29;k++) {
      const re = u[2+2*k], im = u[3+2*k];
      br += re*re-im*im;
      bi += 2*re*im;
      DZ += c28Frequencies[k]*(re*re+im*im);
    }
    const [x,y,zr,zi] = [u[0],u[1],u[last],u[last+1]];
    const pr = p.zetaA*(x*x-y*y)+p.zetaB*(zr*zr-zi*zi);
    const pi = 2*(p.zetaA*x*y+p.zetaB*zr*zi);
    const mix = p.eta0+p.etaG*q[1]*coupling[3];
    const potential = W+p.eta0*C+p.mu*q[2]*DZ+pr*br+pi*bi;
    const tailDensity = n-u[2]**2-u[3]**2;
    return { rho, theta, coupling, genetic, b, C, B:[br,bi], P:[pr,pi], DZ, T:mix,
      phaseShift:p.mu*q[2], alpha:alpha+p.epsilon2, W:potential,
      V1:(-p.a1+p.b1*a)*a+genetic[0],
      V3:p.epsilon3+p.a3*z+genetic[1]+p.mu*slope[2]*DZ,
      alignment:n > 0 ? Math.hypot(br,bi)/n : null,
      tailAlignment:tailDensity > 0 ? Math.hypot(br-u[2]**2+u[3]**2,bi-2*u[2]*u[3])/tailDensity : null,
      sources:[2*p.zetaA*(2*x*y*br-(x*x-y*y)*bi),2*p.zetaB*(2*zr*zi*br-(zr*zr-zi*zi)*bi),2*mix*(x*zi-y*zr)],
      energy: potential+(-p.a1/2+p.b1*a/3)*a*a+p.epsilon2*n+p.a2*n*n/2+p.epsilon3*z+p.a3*z*z/2,
    };
  }
  return {
    rho, theta, coupling, genetic, W, b, alpha, C, T,
    exchange: 2*T*(u[0]*u[last+1]-u[1]*u[last]),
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

export function frozenAdvance(u, { V1, V3, alpha, b, T = 0 }, h, out = new Float64Array(u.length)) {
  let re = 0, im = 0, r2 = 0;
  for (let k = 0; k < b.length; k++) {
    re += b[k] * u[4 + 2 * k];
    im += b[k] * u[5 + 2 * k];
    r2 += b[k] * b[k];
  }
  const x = h * Math.sqrt(r2);
  const c = Math.cos(x), m = h * sinc(x), v = -0.5 * (h * sinc(x / 2)) ** 2;
  const re0 = u[2], im0 = u[3];
  const last = u.length - 2;
  if (T === 0) {
    rotate(out, 0, u[0], u[1], h * V1);
    rotate(out, last, u[last], u[last+1], h * V3);
  } else {
    const z = (V1-V3)/2, mean = h*(V1+V3)/2;
    const angle = h*Math.hypot(z,T), cos = Math.cos(angle), sin = h*sinc(angle);
    const [a, ai, w, wi] = [u[0],u[1],u[last],u[last+1]];
    rotate(out, 0, cos*a + sin*(z*ai+T*wi), cos*ai - sin*(z*a+T*w), mean);
    rotate(out, last, cos*w + sin*(T*ai-z*wi), cos*wi - sin*(T*a-z*w), mean);
  }
  rotate(out, 2, c * re0 + m * im, c * im0 - m * re, h * alpha);
  for (let k = 0; k < b.length; k++) {
    const j = 4 + 2 * k;
    rotate(out, j, u[j] + b[k] * (v * re + m * im0), u[j + 1] + b[k] * (v * im - m * re0), h * alpha);
  }
  return out;
}

export function nonlinearStep(u, p, h, out, half = new Float64Array(u.length)) {
  if (p.architecture === 'c28') return midpointC28(u,p,h,out);
  frozenAdvance(u, coefficients(u, p), h / 2, half);
  return frozenAdvance(u, coefficients(half, p), h, out);
}

export function c28Rate(u,p) {
  const c = coefficients(u,p), rate = new Float64Array(u.length);
  function write(j, diagonal, other, mix, lr, li) {
    const re = u[j], im = u[j+1];
    rate[j] = diagonal*im + mix*u[other+1] + li*re-lr*im;
    rate[j+1] = -diagonal*re - mix*u[other] - lr*re-li*im;
  }
  write(0,c.V1,60,c.T,p.zetaA*c.B[0],p.zetaA*c.B[1]);
  write(60,c.V3,0,c.T,p.zetaB*c.B[0],p.zetaB*c.B[1]);
  for (let k=0;k<29;k++) {
    write(2+2*k,c.alpha+c.phaseShift*c28Frequencies[k],2,k ? c.b[k-1] : 0,...c.P);
    if (k) {
      rate[2] += c.b[k-1]*u[3+2*k];
      rate[3] -= c.b[k-1]*u[2+2*k];
    }
  }
  return rate;
}

export function midpointC28(u,p,h,out = new Float64Array(u.length)) {
  const tolerance = 1e-12*Math.max(1,Math.hypot(...u));
  let mid = u;
  for (let iteration=0;iteration<=50;iteration++) {
    const rate = c28Rate(mid,p);
    const next = u.map((value,i) => value+h/2*rate[i]);
    if (Math.hypot(...next.map((value,i) => value-mid[i])) <= tolerance) {
      for (let i=0;i<u.length;i++) out[i] = u[i]+h*rate[i];
      return out;
    }
    mid = next;
  }
  throw new Error('C28 midpoint failed to converge. Reduce the timestep.');
}
