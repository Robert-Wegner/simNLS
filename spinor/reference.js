import { coefficients, modelShape, nonlinearStep, stride } from './model.js';
import { c44pKineticMode, c44pPolarization } from './c44p-model.js';
import { transportMidpoint, transportTerms } from './transport.js';

export function signedMode(index, grid) {
  return index < grid / 2 ? index : index - grid;
}

export function fft2(state, grid, inverse = false, width = stride) {
  if (!Number.isInteger(Math.log2(grid))) throw new Error('FFT requires a power-of-two grid');
  const norm = inverse ? 1 / (grid * grid) : 1;
  for (const axis of [1, grid]) {
    const across = axis === 1 ? grid : 1;
    for (let i = 1, reversed = 0; i < grid; i++) {
      let bit = grid / 2;
      while (reversed & bit) {
        reversed ^= bit;
        bit >>= 1;
      }
      reversed ^= bit;
      if (i >= reversed) continue;
      for (let row = 0; row < grid; row++) {
        const a = width * (row * across + i * axis);
        const b = width * (row * across + reversed * axis);
        for (let j = 0; j < width; j++) {
          const value = state[a + j];
          state[a + j] = state[b + j];
          state[b + j] = value;
        }
      }
    }
    for (let block = 2; block <= grid; block *= 2) {
      const half = block / 2;
      for (let k = 0; k < half; k++) {
        const angle = (inverse ? 2 : -2) * Math.PI * k / block;
        const c = Math.cos(angle), s = Math.sin(angle);
        for (let row = 0; row < grid; row++) {
          const start = row * across + k * axis;
          for (let base = 0; base < grid; base += block) {
            const a = width * (start + base * axis), b = a + width * half * axis;
            for (let j = 0; j < width; j += 2) {
              const re = state[b + j] * c - state[b + j + 1] * s;
              const im = state[b + j + 1] * c + state[b + j] * s;
              state[b + j] = state[a + j] - re;
              state[b + j + 1] = state[a + j + 1] - im;
              state[a + j] += re;
              state[a + j + 1] += im;
            }
          }
        }
      }
    }
  }
  if (inverse) for (let j = 0; j < state.length; j++) state[j] *= norm;
  return state;
}

export function kinetic(state, p, duration) {
  const { grid, length, d1, d2, d3 } = p;
  const d = [d1, d2, d3];
  const shape = modelShape(p), width = shape.stride;
  fft2(state, grid, false, width);
  const scale = -0.5 * duration * (2 * Math.PI / length) ** 2;
  const waveNumber = 2 * Math.PI / length;
  for (let y = 0; y < grid; y++) {
    for (let x = 0; x < grid; x++) {
      const i = width * (y * grid + x);
      if (p.architecture === 'c44p') {
        const cell = state.subarray(i, i + width);
        c44pKineticMode(cell, p, waveNumber * signedMode(x, grid),
          waveNumber * signedMode(y, grid), duration, cell);
        continue;
      }
      if (p.architecture === 'h30' && p.nu !== 0) {
        const k = 2*Math.PI*p.nu*duration/length;
        const bx = k*signedMode(x, grid), by = k*signedMode(y, grid);
        const angle = Math.hypot(bx, by);
        if (angle > 0) {
          const dx = bx/angle, dy = by/angle;
          const cosine = Math.cos(angle), sine = Math.sin(angle);
          const pr = dx*state[i+60]+dy*state[i+62], pi = dx*state[i+61]+dy*state[i+63];
          const re = state[i+2], im = state[i+3];
          const shiftR = (cosine-1)*pr+sine*im, shiftI = (cosine-1)*pi-sine*re;
          state[i+2] = cosine*re+sine*pi;
          state[i+3] = cosine*im-sine*pr;
          state[i+60] += dx*shiftR;
          state[i+61] += dx*shiftI;
          state[i+62] += dy*shiftR;
          state[i+63] += dy*shiftI;
        }
      }
      const angle = scale * (signedMode(x, grid) ** 2 + signedMode(y, grid) ** 2);
      const c = d.map(value => Math.cos(value * angle)), s = d.map(value => Math.sin(value * angle));
      for (let j = 0; j < shape.components; j++) {
        const a = i + 2 * j, f = j === 0 ? 0 : j === shape.components - 1 ? 2 : 1;
        const re = state[a], im = state[a + 1];
        state[a] = c[f] * re - s[f] * im;
        state[a + 1] = c[f] * im + s[f] * re;
      }
    }
  }
  fft2(state, grid, true, width);
}

export function referenceStep(state, p) {
  if (p.architecture === 'c36' && p.transportStrength !== 0) {
    const updated=state.slice();
    kinetic(updated,p,p.dt/2);
    transportMidpoint(updated,p,p.dt/2);
    localReference(updated,p);
    transportMidpoint(updated,p,p.dt/2);
    kinetic(updated,p,p.dt/2);
    state.set(updated);
    return state;
  }
  kinetic(state, p, p.dt / 2);
  localReference(state,p);
  kinetic(state, p, p.dt / 2);
  return state;
}

function localReference(state,p) {
  const width = modelShape(p).stride;
  const half = new Float64Array(width);
  for (let i = 0; i < state.length; i += width) {
    const cell = state.subarray(i, i + width);
    nonlinearStep(cell, p, p.dt, cell, half);
  }
}

export function referenceDiagnostics(state, p) {
  const { grid, length } = p;
  const area = (length / grid) ** 2;
  const shape = modelShape(p), width = shape.stride;
  const masses = [0, 0, 0];
  const c44p = p.architecture === 'c44p';
  const c28 = p.architecture === 'c28' || p.architecture === 'c36' || c44p, sources = [0,0,0];
  let alignment = 0;
  let potential = 0;
  for (let i = 0; i < state.length; i += width) {
    const local = coefficients(state.subarray(i, i + width), p);
    local.rho.forEach((value, j) => { masses[j] += area * value; });
    potential += area * local.energy;
    if (c28) {
      local.sources.forEach((value,i) => { sources[i] += area*value; });
      alignment += area*Math.hypot(...local.B);
    }
  }
  const spectral = fft2(state.slice(), grid, false, width);
  const d = [p.d1, p.d2, p.d3];
  let kineticEnergy = 0, tail = 0, soc = 0;
  const scale = 0.5 * area / (grid * grid) * (2 * Math.PI / length) ** 2;
  const socScale = (2 * Math.PI / length) * area / (grid * grid);
  for (let y = 0; y < grid; y++) {
    for (let x = 0; x < grid; x++) {
      const mx = signedMode(x, grid), my = signedMode(y, grid);
      const i = width * (y * grid + x);
      let weight = 0;
      for (let j = 0; j < shape.components; j++) {
        const family = c44p ? (j < 3 ? 0 : j < 48 ? 1 : 2)
          : j === 0 ? 0 : j === shape.components - 1 ? 2 : 1;
        weight += d[family] * (spectral[i + 2 * j] ** 2 + spectral[i + 2 * j + 1] ** 2);
      }
      const energy = scale * (mx * mx + my * my) * weight;
      if (p.architecture === 'h30') {
        const overlap = j => spectral[i+2]*spectral[i+j] + spectral[i+3]*spectral[i+j+1];
        soc += 4*Math.PI*p.nu/length * area/(grid*grid) * (mx*overlap(60)+my*overlap(62));
      }
      if (c44p) {
        // Sx and Sy couple the scalar substrate amplitude to its vector amplitudes.
        // Match the GPU's separate quadratic and spin-orbit energy diagnostics.
        const cell = spectral.subarray(i, i + width);
        const s1 = c44pPolarization(cell, 0).s;
        const s3 = c44pPolarization(cell, 96).s;
        soc += socScale * (p.spinSpeed1 * (mx*s1[0] + my*s1[1])
          + p.spinSpeed3 * (mx*s3[0] + my*s3[1]));
      }
      kineticEnergy += energy;
      if (Math.max(Math.abs(mx), Math.abs(my)) >= 3 * grid / 8) tail += energy;
    }
  }
  const transport = p.architecture === 'c36' && p.transportStrength !== 0 ? transportTerms(state,p).energy : 0;
  return { masses, potential, kinetic: kineticEnergy, soc, transport, energy: potential + kineticEnergy + soc + transport, tail: kineticEnergy ? tail / kineticEnergy : 0,
    ...(c28 ? { sources, alignment: masses[1] > 0 ? alignment/masses[1] : 0 } : {}) };
}
