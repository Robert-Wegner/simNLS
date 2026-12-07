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

export function initialState({ grid, seed, noiseScale = 1, noiseAmplitude = 1, relativePhases, architecture, motilityFraction = 0.1, extraFraction = 0.08 }) {
  if (architecture === 'c44p') return initialC28({ grid, seed, noiseScale, noiseAmplitude, relativePhases }, true);
  if (architecture === 'c36') return initialC36({ grid, seed, noiseScale, noiseAmplitude, relativePhases },extraFraction);
  if (architecture === 'c28') return initialC28({ grid, seed, noiseScale, noiseAmplitude, relativePhases });
  if (architecture === 'h30') return initialH30({ grid, seed, noiseScale, noiseAmplitude, relativePhases, motilityFraction });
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

function initialC36(p,fraction) {
  const old=initialC28(p), state=new Float64Array(p.grid*p.grid*78);
  const random=randomFromSeed((p.seed ^ 0xc36a29f1) >>> 0);
  const textures=Array.from({ length:p.relativePhases ? 16 : 8 },()=>periodicFourierNoise(random,p.noiseScale));
  const values=new Float64Array(textures.length);
  for(let y=0;y<p.grid;y++) for(let x=0;x<p.grid;x++) {
    const cell=y*p.grid+x, from=62*cell, to=78*cell;
    state.set(old.subarray(from,from+60),to);
    state.set(old.subarray(from+60,from+62),to+76);
    if (fraction===0) continue;
    let n=0;
    for(let i=2;i<60;i++) {
      n+=old[from+i]**2;
      state[to+i]*=Math.sqrt(1-fraction);
    }
    if (n===0) continue;
    textures.forEach((noise,i)=>{values[i]=noise(2*Math.PI*x/p.grid,2*Math.PI*y/p.grid)*(i>=8 ? 0.15 : 1);});
    const norm=Math.hypot(...values);
    if (norm===0) values[0]=1;
    const scale=Math.sqrt(fraction*n)/(norm || 1), phase=Math.atan2(old[from+3],old[from+2]);
    const c=Math.cos(phase), s=Math.sin(phase);
    for(let k=0;k<8;k++) {
      const re=values[k], im=values[k+8] ?? 0;
      state[to+60+2*k]=scale*(c*re-s*im);
      state[to+61+2*k]=scale*(s*re+c*im);
    }
  }
  return state;
}

// C28 and C44P share the same physical initialization. C44P adds 16 genes
// and two initially zero vector components to each substrate.
function initialC28({ grid, seed, noiseScale, noiseAmplitude, relativePhases }, polarized = false) {
  const genes = polarized ? 44 : 28;
  const width = polarized ? 102 : 62;
  const z0 = polarized ? 6 : 2;
  const third = polarized ? 96 : 60;
  const random = randomFromSeed(seed), genetic = randomFromSeed((seed ^ 0x85ebca6b) >>> 0);
  const physical = Array.from({ length:6 }, () => periodicPerlin(random,noiseScale));
  const phaseOrigin = Array.from({ length:3 }, () => 2*Math.PI*random());
  const internal = Array.from({ length:relativePhases ? 2*genes : genes }, () => periodicFourierNoise(genetic,noiseScale));
  const texture = new Float64Array(internal.length), state = new Float64Array(width*grid*grid);
  for (let y=0;y<grid;y++) for (let x=0;x<grid;x++) {
    const xx=x/grid, yy=y/grid, cell=width*(y*grid+x);
    const rho=[0.45,0.10,0.40].map((v,i) => v*(1+[0.15,0.12,0.25][i]*noiseAmplitude*physical[i](xx,yy)));
    const phase=phaseOrigin.map((v,i) => v+[0.5,0.35,0.7][i]*noiseAmplitude*physical[3+i](xx,yy));
    const write = (j,re,im,i) => {
      state[cell+j]=re*Math.cos(phase[i])-im*Math.sin(phase[i]);
      state[cell+j+1]=re*Math.sin(phase[i])+im*Math.cos(phase[i]);
    };
    write(0,Math.sqrt(Math.max(0,rho[0])),0,0);
    write(third,Math.sqrt(Math.max(0,rho[2])),0,2);
    const reference=Math.sqrt(Math.max(0,rho[1]))/Math.hypot(1,noiseAmplitude);
    write(z0,reference,0,1);
    if (noiseAmplitude === 0) continue;
    internal.forEach((noise,i) => { texture[i]=noise(2*Math.PI*xx,2*Math.PI*yy)*(i>=genes ? 0.15 : 1); });
    const norm=Math.hypot(...texture);
    if (norm === 0) texture[0]=1;
    const scale=reference*noiseAmplitude/(norm || 1);
    for (let k=0;k<genes;k++) write(z0+2+2*k,scale*texture[k],relativePhases ? scale*texture[k+genes] : 0,1);
  }
  return state;
}

// Optional exact C28 comparison: convert a packed C28 physical state to the
// C44P layout. No rescaling, no extra noise, no initial vector polarization.
// With spinSpeed1=spinSpeed3=0 this embeds the C28 invariant subspace.
export function embedC28InC44P(old) {
  if (old.length % 62 !== 0) throw new Error('Invalid C28 state length.');
  const cells = old.length / 62, state = new Float64Array(cells * 102);
  for (let cell=0;cell<cells;cell++) {
    const from = 62*cell, to = 102*cell;
    state.set(old.subarray(from,from+2),to);
    state.set(old.subarray(from+2,from+60),to+6);
    state.set(old.subarray(from+60,from+62),to+96);
  }
  return state;
}

// Draw a broad band of torus modes with independent phases. Using the full
// integer lattice avoids forcing the field to repeat on a smaller tile.
function periodicFourierNoise(random, frequency) {
  const radius = Math.ceil(3 * Math.sqrt(frequency));
  const candidates = [];
  for (let x = 0; x <= radius; x++) {
    for (let y = -radius; y <= radius; y++) {
      if (x === 0 && y <= 0) continue;
      const length = Math.hypot(x,y);
      if (length <= radius) candidates.push([x,y,length]);
    }
  }
  const modes = [];
  let total = 0;
  const count = Math.min(20,candidates.length);
  for (let i = 0; i < count; i++) {
    const index = Math.floor(random()*candidates.length);
    const [x,y,length] = candidates[index];
    candidates[index] = candidates.at(-1);
    candidates.pop();
    const weight = Math.exp(-1.6*(length/radius)**2);
    total += weight;
    modes.push([x,y,2*Math.PI*random(),weight]);
  }
  return (x,y) => {
    let value = 0;
    for (const [kx,ky,phase,weight] of modes) value += weight*Math.cos(kx*x+ky*y+phase);
    return value / total;
  };
}

function initialH30({ grid, seed, noiseScale, noiseAmplitude, relativePhases, motilityFraction }) {
  const physicalRandom = randomFromSeed(seed);
  const physical = Array.from({ length: 6 }, () => periodicPerlin(physicalRandom,noiseScale));
  const geneticRandom = randomFromSeed((seed ^ 0x9e3779b9) >>> 0);
  const neural = Array.from({ length: relativePhases ? 56 : 28 }, () => periodicFourierNoise(geneticRandom,noiseScale));
  const motilityRandom = randomFromSeed((seed ^ 0x85ebca6b) >>> 0);
  const direction = periodicFourierNoise(motilityRandom,noiseScale);
  const twist = periodicFourierNoise(motilityRandom,noiseScale);
  const heading = 2*Math.PI*motilityRandom();
  const state = new Float64Array(grid*grid*66);
  const texture = new Float64Array(neural.length);
  for (let y=0;y<grid;y++) for (let x=0;x<grid;x++) {
    const xx = x/grid, yy = y/grid, offset = 66*(y*grid+x);
    const fx = 2*Math.PI*xx, fy = 2*Math.PI*yy;
    const rho = [0.45,0.55,0.45].map((value,i) => value*(1+0.08*noiseAmplitude*physical[i](xx,yy)));
    const phases = physical.slice(3).map(noise => 0.3*noiseAmplitude*noise(xx,yy));
    const write = (j,re,im,phase) => {
      state[offset+j] = re*Math.cos(phase)-im*Math.sin(phase);
      state[offset+j+1] = re*Math.sin(phase)+im*Math.cos(phase);
    };
    write(0,Math.sqrt(rho[0]),0,phases[0]);
    write(64,Math.sqrt(rho[2]),0,phases[2]);
    const reference = Math.sqrt(rho[1])/Math.hypot(1,noiseAmplitude);
    write(2,reference,0,phases[1]);
    if (noiseAmplitude === 0) continue;
    neural.forEach((noise,i) => { texture[i] = noise(fx,fy)*(i >= 28 ? 0.5 : 1); });
    const norm = Math.hypot(...texture);
    if (norm === 0) texture[0] = 1;
    const internal = reference*noiseAmplitude;
    const neuralAmplitude = internal*Math.sqrt(1-motilityFraction)/(norm || 1);
    for (let k = 0; k < 28; k++) {
      write(4+2*k,neuralAmplitude*texture[k],relativePhases ? neuralAmplitude*texture[k+28] : 0,phases[1]);
    }
    // Sample a smooth angle directly, so the two-component block never divides
    // by a near-zero vector, even in the real-only initialization.
    const angle = heading+12*direction(fx,fy);
    const phaseOffset = relativePhases ? 0.8*twist(fx,fy) : 0;
    const motility = internal*Math.sqrt(motilityFraction);
    write(60,motility*Math.cos(angle),0,phases[1]+phaseOffset);
    write(62,motility*Math.sin(angle),0,phases[1]-phaseOffset);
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
