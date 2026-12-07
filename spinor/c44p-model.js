// C44P: scalar + vector substrates, 44 genomic coordinates.
// Interleaved real/imaginary layout: Y1[0..2], Z[3..47], Y3[48..50].
// No spatial nonlinear terms. All functions here are pure pointwise physics,
// except c44pKineticMode, which acts on a single Fourier mode.

export const c44pShape = Object.freeze({
  genes: 44, components: 51, stride: 102, layers: 26,
  ranges: [[0, 3], [3, 48], [48, 51]],
});
export const c44pOptions = Object.freeze({
  architecture: 'c44p', spinSpeed1: 0.5, spinSpeed3: 0.7,
  spinGap1: 0.4, spinGap3: 0.4,
  spinGapGain1: 0.8, spinGapGain3: 0.8,
  spinRotationGain1: 0.8, spinRotationGain3: 0.8,
});
export const c44pExtraNames = [
  ...Array.from({ length: 12 }, (_, i) => `W2[${4 + Math.floor(i / 3)},${i % 3}]`),
  ...Array.from({ length: 4 }, (_, i) => `b2[${4 + i}]`),
];
const freqPairs = count => Array.from({ length: count }, (_, j) => {
  const f = 0.35 + 0.65 * j / (count - 1);
  return [f, -f];
}).flat();
export const c44pFrequencies = [0, ...freqPairs(14), ...freqPairs(8)];
const Z0 = 6, Y3 = 96;
const abs2 = (u, j) => u[j] ** 2 + u[j + 1] ** 2;
const dot = (u, j, k) => u[j] * u[k] + u[j + 1] * u[k + 1];
const cross = (u, j, k) => u[j] * u[k + 1] - u[j + 1] * u[k];

export function c44pDensities(u) {
  const rho = [0, 0, 0];
  for (let j = 0; j < 6; j += 2) rho[0] += abs2(u, j);
  for (let j = Z0; j < Y3; j += 2) rho[1] += abs2(u, j);
  for (let j = Y3; j < 102; j += 2) rho[2] += abs2(u, j);
  return rho;
}

export function c44pDecode(u, n = c44pDensities(u)[1]) {
  if (!(n > 0)) return Array(44).fill(0);
  const root = Math.sqrt(n), re = u[Z0] / root, im = u[Z0 + 1] / root;
  return Array.from({ length: 44 }, (_, k) => {
    const j = Z0 + 2 * (k + 1);
    return 2 * (re * (u[j] / root) + im * (u[j + 1] / root));
  });
}

export function c44pPolarization(u, j) {
  return {
    N: abs2(u, j + 2) + abs2(u, j + 4),
    C: 2 * cross(u, j + 2, j + 4),
    s: [2 * dot(u, j, j + 2), 2 * dot(u, j, j + 4)],
  };
}

// U = lambda*F + 2*etaG*Gc*R13 + polarization interactions.
// The invariants C13=2*R13, N1,C1,N3,C3 are held fixed in NN derivatives.
export function c44pNetwork(q, theta, p, C13 = 0, N1 = 0, C1 = 0, N3 = 0, C3 = 0) {
  const sw = p.weightGain * Math.sqrt(28 / 3), sb = p.biasGain * Math.sqrt(28);
  const x = q.map(v => 2 * v - 1);
  const row = j => j < 4 ? 12 + 3 * j : 28 + 3 * (j - 4);
  const bias = j => j < 4 ? 24 + j : 40 + j - 4;
  const hidden = Array.from({ length: 3 }, (_, j) => Math.tanh(
    sb * theta[9 + j] + sw * x.reduce((s, v, i) => s + v * theta[3 * j + i], 0)
  ));
  const G = Array.from({ length: 8 }, (_, j) => Math.tanh(
    sb * theta[bias(j)] + sw * hidden.reduce((s, v, i) => s + v * theta[row(j) + i], 0)
  ));
  const weight = [p.lambda * q[0], p.lambda * q[0] * q[2], p.lambda * q[2], p.etaG * C13,
    p.spinGapGain1 * N1, p.spinRotationGain1 * C1, p.spinGapGain3 * N3, p.spinRotationGain3 * C3];
  const U = G.reduce((s, v, j) => s + v * weight[j], 0);
  const delta2 = G.map((v, j) => weight[j] * (1 - v * v));
  const delta1 = hidden.map((v, j) => (1 - v * v) * delta2.reduce(
    (s, d, i) => s + sw * theta[row(i) + j] * d, 0));
  const dq = [p.lambda * (G[0] + q[2] * G[1]), 0, p.lambda * (q[0] * G[1] + G[2])];
  const dg = Array(44).fill(0);
  for (let j = 0; j < 3; j++) {
    dg[9 + j] = sb * delta1[j];
    for (let i = 0; i < 3; i++) {
      dg[3 * j + i] = sw * delta1[j] * x[i];
      dq[i] += 2 * sw * theta[3 * j + i] * delta1[j];
    }
  }
  for (let j = 0; j < 8; j++) {
    dg[bias(j)] = sb * delta2[j];
    for (let i = 0; i < 3; i++) dg[row(j) + i] = sw * delta2[j] * hidden[i];
  }
  return { coupling: G, F: U, U, dq, dg };
}

function bilinear(u, start, end) {
  let re = 0, im = 0;
  for (let j = start; j < end; j += 2) {
    re += u[j] ** 2 - u[j + 1] ** 2;
    im += 2 * u[j] * u[j + 1];
  }
  return [re, im];
}

export function c44pCoefficients(u, p) {
  const rho = c44pDensities(u), [a, n, z] = rho, r = [p.r1, p.r2, p.r3];
  const q = rho.map((v, i) => v / (r[i] + v));
  const slope = r.map((v, i) => v / (v + rho[i]) ** 2);
  const theta = c44pDecode(u, n), pol1 = c44pPolarization(u, 0), pol3 = c44pPolarization(u, Y3);
  let C = 0, Rimag = 0, DZ = 0;
  for (let j = 0; j < 6; j += 2) {
    C += 2 * dot(u, j, Y3 + j);
    Rimag += cross(u, j, Y3 + j);
  }
  for (let k = 0; k < 45; k++) DZ += c44pFrequencies[k] * abs2(u, Z0 + 2 * k);
  const { U, coupling, dq, dg } = c44pNetwork(q, p.fixed ?? theta, p, C, pol1.N, pol1.C, pol3.N, pol3.C);
  const b = dg.map(v => p.fixed ? 0 : v / (p.r2 + n));
  const alpha = p.epsilon2 + p.a2 * n + slope[1] * (U + q[1] * dq[1])
    - b.reduce((s, v, k) => s + v * theta[k], 0);
  const genetic = [q[1] * slope[0] * dq[0], q[1] * slope[2] * dq[2]];
  const B = bilinear(u, Z0, Y3), A1 = bilinear(u, 0, 6), A3 = bilinear(u, Y3, 102);
  const P = A1.map((v, i) => p.zetaA * v + p.zetaB * A3[i]);
  const T = p.eta0 + p.etaG * q[1] * coupling[3];
  const gap1 = p.spinGap1 + q[1] * p.spinGapGain1 * coupling[4];
  const rot1 = q[1] * p.spinRotationGain1 * coupling[5];
  const gap3 = p.spinGap3 + q[1] * p.spinGapGain3 * coupling[6];
  const rot3 = q[1] * p.spinRotationGain3 * coupling[7];
  const phaseShift = p.mu * q[2];
  const W = q[1] * U + p.eta0 * C + phaseShift * DZ + P[0] * B[0] + P[1] * B[1]
    + p.spinGap1 * pol1.N + p.spinGap3 * pol3.N;
  const tail = n - abs2(u, Z0);
  const pairSource = (A, zeta) => 2 * zeta * (A[1] * B[0] - A[0] * B[1]);
  return {
    rho, q, theta, coupling, b, alpha, genetic, B, P, A1, A3, DZ, T, C, W, phaseShift,
    gap1, rot1, gap3, rot3, pol1, pol3,
    V1: (-p.a1 + p.b1 * a) * a + genetic[0],
    V3: p.epsilon3 + p.a3 * z + genetic[1] + p.mu * slope[2] * DZ,
    sources: [pairSource(A1, p.zetaA), pairSource(A3, p.zetaB), 2 * T * Rimag],
    alignment: n > 0 ? Math.hypot(...B) / n : null,
    tailAlignment: tail > 0 ? Math.hypot(B[0] - u[Z0] ** 2 + u[Z0 + 1] ** 2,
      B[1] - 2 * u[Z0] * u[Z0 + 1]) / tail : null,
    energy: W + (-p.a1 / 2 + p.b1 * a / 3) * a * a + p.epsilon2 * n
      + p.a2 * n * n / 2 + p.epsilon3 * z + p.a3 * z * z / 2,
  };
}

// Return dPsi/dt = -i times the Hamiltonian derivative.
export function c44pRate(u, p) {
  const c = c44pCoefficients(u, p), rate = new Float64Array(102);
  function write(j, diagonal, other, mix, lr, li) {
    const re = u[j], im = u[j + 1];
    rate[j] = diagonal * im + mix * u[other + 1] + li * re - lr * im;
    rate[j + 1] = -diagonal * re - mix * u[other] - lr * re - li * im;
  }
  for (let j = 0; j < 6; j += 2) {
    write(j, c.V1 + (j ? c.gap1 : 0), Y3 + j, c.T, p.zetaA * c.B[0], p.zetaA * c.B[1]);
    write(Y3 + j, c.V3 + (j ? c.gap3 : 0), j, c.T, p.zetaB * c.B[0], p.zetaB * c.B[1]);
  }
  // -i * L rotates (vx,vy) with rates (-vy,+vx).
  for (const [j, w] of [[0, c.rot1], [Y3, c.rot3]]) {
    for (let k = 0; k < 2; k++) {
      rate[j + 2 + k] -= w * u[j + 4 + k];
      rate[j + 4 + k] += w * u[j + 2 + k];
    }
  }
  for (let k = 0; k < 45; k++) {
    const j = Z0 + 2 * k, gamma = k ? c.b[k - 1] : 0;
    write(j, c.alpha + c.phaseShift * c44pFrequencies[k], Z0, gamma, ...c.P);
    if (k) {
      rate[Z0] += gamma * u[j + 1];
      rate[Z0 + 1] -= gamma * u[j];
    }
  }
  return rate;
}

export function midpointC44P(u, p, h, out = new Float64Array(102)) {
  const tolerance = 1e-12 * Math.max(1, Math.hypot(...u));
  let mid = u;
  for (let iteration = 0; iteration <= 50; iteration++) {
    const rate = c44pRate(mid, p);
    const next = u.map((v, i) => v + h / 2 * rate[i]);
    if (Math.hypot(...next.map((v, i) => v - mid[i])) <= tolerance) {
      for (let i = 0; i < 102; i++) out[i] = u[i] + h * rate[i];
      return out;
    }
    mid = next;
  }
  throw new Error('C44P midpoint failed to converge. Reduce the timestep.');
}

// Exact linear Fourier evolution of a single interleaved complex mode.
// kx, ky are physical wavenumbers (2*pi*integer/length).
// Safe when input and output are the same array.
export function c44pKineticMode(u, p, kx, ky, duration, out = new Float64Array(102)) {
  const r = Math.hypot(kx, ky), ex = r ? kx / r : 0, ey = r ? ky / r : 0;
  function phase(j, re, im, angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    out[j] = c * re + s * im;
    out[j + 1] = c * im - s * re;
  }
  function substrate(j, d, speed) {
    const [ur, ui, xr, xi, yr, yi] = u.slice(j, j + 6);
    const lr = ex * xr + ey * yr, li = ex * xi + ey * yi;
    const angle = speed * duration * r, c = Math.cos(angle), s = Math.sin(angle);
    const dlr = (c - 1) * lr + s * ui, dli = (c - 1) * li - s * ur;
    const kinetic = duration * d * r * r / 2;
    phase(j, c * ur + s * li, c * ui - s * lr, kinetic);
    phase(j + 2, xr + ex * dlr, xi + ex * dli, kinetic);
    phase(j + 4, yr + ey * dlr, yi + ey * dli, kinetic);
  }
  substrate(0, p.d1, p.spinSpeed1);
  for (let j = Z0; j < Y3; j += 2) phase(j, u[j], u[j + 1], duration * p.d2 * r * r / 2);
  substrate(Y3, p.d3, p.spinSpeed3);
  return out;
}
