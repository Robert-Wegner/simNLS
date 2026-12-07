import { encode, stride } from './model.js';

export function randomFromSeed(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let bits = Math.imul(state ^ (state >>> 15), state | 1);
    bits ^= bits + Math.imul(bits ^ (bits >>> 7), bits | 61);
    return ((bits ^ (bits >>> 14)) >>> 0) / 4294967296;
  };
}

const fade = t => t * t * t * (t * (6 * t - 15) + 10);
const mix = (a, b, t) => a + t * (b - a);

export function periodicPerlin(random, scale = 1) {
  const octaves = [2, 4, 8].map((period, octave) => {
    const size = period * scale;
    const gradients = new Float64Array(2 * size * size);
    for (let i = 0; i < gradients.length; i += 2) {
      const angle = 2 * Math.PI * random();
      gradients[i] = Math.cos(angle);
      gradients[i + 1] = Math.sin(angle);
    }
    return { size, gradients, weight: 4 >> octave };
  });
  return (x, y) => {
    let sum = 0;
    for (const { size, gradients, weight } of octaves) {
      const xx = (x - Math.floor(x)) * size, yy = (y - Math.floor(y)) * size;
      const x0 = Math.floor(xx), y0 = Math.floor(yy);
      const x1 = (x0 + 1) % size, y1 = (y0 + 1) % size;
      const dx = xx - x0, dy = yy - y0;
      const a = 2 * (y0 * size + x0), b = 2 * (y0 * size + x1);
      const c = 2 * (y1 * size + x0), d = 2 * (y1 * size + x1);
      const lower = mix(gradients[a] * dx + gradients[a + 1] * dy,
        gradients[b] * (dx - 1) + gradients[b + 1] * dy, fade(dx));
      const upper = mix(gradients[c] * dx + gradients[c + 1] * (dy - 1),
        gradients[d] * (dx - 1) + gradients[d + 1] * (dy - 1), fade(dx));
      sum += weight * mix(lower, upper, fade(dy));
    }
    return sum / (7 * Math.SQRT2);
  };
}

export function initialState({ grid, seed, noiseScale = 1, noiseAmplitude = 1, relativePhases, architecture }) {
  if (architecture === 'h24') return initialH24({ grid, seed, noiseScale, noiseAmplitude, relativePhases });
  const random = randomFromSeed(seed);
  const textures = Array.from({ length: 18 }, () => periodicPerlin(random, noiseScale));
  const state = new Float64Array(grid * grid * stride);
  const texture = new Float64Array(18);
  const base = [0.45, 0.55, 0.45];
  function write(offset, amplitude, phase) {
    state[offset] = amplitude * Math.cos(phase);
    state[offset + 1] = amplitude * Math.sin(phase);
  }
  for (let y = 0; y < grid; y++) {
    for (let x = 0; x < grid; x++) {
      const xx = x / grid, yy = y / grid;
      for (let k = 0; k < textures.length; k++) texture[k] = noiseAmplitude * textures[k](xx, yy);
      const theta = texture.slice(6, 12);
      const scale = 0.8 / Math.sqrt(1 + theta.reduce((s, v) => s + v * v, 0));
      const z = encode(theta.map(value => value * scale));
      const [a1, a2, a3] = base.map((value, k) => Math.sqrt(value * (1 + 0.08 * texture[k])));
      const i = stride * (y * grid + x);
      write(i, a1, 0.3 * texture[3]);
      write(i + 16, a3, 0.3 * texture[5]);
      write(i + 2, a2 * z[0], 0.3 * texture[4]);
      for (let k = 0; k < 6; k++) {
        const relative = relativePhases ? 0.15 * texture[12 + k] : 0;
        write(i + 4 + 2 * k, a2 * z[k + 1], 0.3 * texture[4] + relative);
      }
    }
  }
  return state;
}

function initialH24({ grid, seed, noiseScale, noiseAmplitude, relativePhases }) {
  const baselineRandom = randomFromSeed(seed);
  const physical = Array.from({ length: 6 }, () => periodicPerlin(baselineRandom, noiseScale));
  const geneticRandom = randomFromSeed((seed ^ 0x9e3779b9) >>> 0);
  const internal = Array.from({ length: 48 }, () => periodicPerlin(geneticRandom, noiseScale));
  // Perlin noise is zero at lattice vertices. Stagger the internal textures so
  // normalization doesn't turn shared zeros into point defects.
  const shifted = internal.map(noise => {
    const dx = geneticRandom(), dy = geneticRandom();
    return (x, y) => noise(x + dx, y + dy);
  });
  const real = shifted.slice(0, 24), imaginary = shifted.slice(24);
  const state = new Float64Array(grid * grid * 54);
  for (let y = 0; y < grid; y++) {
    for (let x = 0; x < grid; x++) {
      const xx = x / grid, yy = y / grid, offset = 54 * (y * grid + x);
      const texture = physical.map(fn => noiseAmplitude * fn(xx, yy));
      const amplitudes = [0.45, 0.55, 0.45].map((value, i) => Math.sqrt(value * (1 + 0.08 * texture[i])));
      const phases = texture.slice(3).map(value => 0.3 * value);
      const a = real.map(fn => fn(xx, yy));
      const b = imaginary.map(fn => relativePhases ? 0.5 * fn(xx, yy) : 0);
      const norm = Math.hypot(...a, ...b);
      if (norm === 0) a[0] = 1;
      const normalization = norm || 1;
      function write(index, re, im, angle) {
        state[offset+index] = re * Math.cos(angle) - im * Math.sin(angle);
        state[offset+index+1] = re * Math.sin(angle) + im * Math.cos(angle);
      }
      write(0, amplitudes[0], 0, phases[0]);
      write(52, amplitudes[2], 0, phases[2]);
      const spinAmplitude = amplitudes[1] / Math.hypot(1, noiseAmplitude);
      write(2, spinAmplitude, 0, phases[1]);
      const internalAmplitude = spinAmplitude * noiseAmplitude / normalization;
      for (let k = 0; k < 24; k++) write(4+2*k, internalAmplitude*a[k], internalAmplitude*b[k], phases[1]);
    }
  }
  return state;
}
