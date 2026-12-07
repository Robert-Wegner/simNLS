import { SpinorGPU } from './gpu.js';
import { initialState } from './initial.js';
import { controlGenome, defaults, encode, nonlinearStep, stride, h24Defaults, h30Defaults, c28Defaults, c36Defaults } from './model.js';
import { transportMidpoint, transportTerms } from './transport.js';
import { fft2, kinetic, referenceDiagnostics, referenceStep } from './reference.js';

const output = document.getElementById('result');
const results = [];

function compare(label, actual, expected, tolerance) {
  const error = actual.reduce((max, value, i) => Math.max(max, Math.abs(value - expected[i])), 0);
  if (!(error <= tolerance)) throw new Error(`${label}: ${error} exceeds ${tolerance}`);
  results.push(`${label}: ${error.toExponential(3)} max absolute error`);
}

function checkColorKey(gpu, p) {
  const width = p.architecture === 'h24' ? 54 : 18;
  const count = width / 2 - 3;
  const field = new Float64Array(p.grid * p.grid * width);
  const target = Array(count).fill(0);
  target[count - 1] = 0.6;
  for (const [cell, genes] of [[0, target], [1, target], [2, Array(count).fill(0)]]) {
    encode(genes).forEach((value, i) => { field[cell * width + 2 + 2*i] = value; });
  }
  gpu.upload(field);
  const gl = gpu.gl;
  gl.canvas.width = gl.canvas.height = p.grid;
  gpu.render({ mode: 18, exposure: 2.5, tone: 2, meanDensity: [1, 1, 1], colorSensitivity: 6 });
  const pixels = new Uint8Array(16);
  gl.readPixels(0, 0, 4, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  compare('color key identical genomes ' + count, pixels.subarray(0, 4), pixels.subarray(4, 8), 0);
  if (pixels.slice(0,3).every((v, i) => Math.abs(v - pixels[8+i]) < 5)) {
    throw new Error('Color key does not respond to the final gene for ' + count + ' genes.');
  }
  compare('color key masks vacuum ' + count, pixels.subarray(12, 16), [0, 0, 0, 255], 0);
  compare('color key leaves wave state unchanged ' + count, gpu.read(), field, 1e-7);
}

try {
  const p = { ...defaults, grid: 16, length: 20 };
  const original = Float64Array.from(Float32Array.from(initialState(p)));
  const gpu = new SpinorGPU(document.createElement('canvas'), p, original);
  try {
    const gl = gpu.gl;
    checkColorKey(gpu, p);
    const field = new Float64Array(original.length);
    const uniform = [0.2, 0.1, -0.3, 0, 0.1, 0];
    function writeSpinor(x, y, theta, density) {
      encode(theta).forEach((value, i) => {
        field[(y*p.grid + x)*stride + 2 + 2*i] = Math.sqrt(density) * value;
      });
    }
    for (let y = 0; y < p.grid; y++) {
      for (let x = 0; x < p.grid; x++) writeSpinor(x, y, uniform, 0.8);
    }
    gpu.upload(field);
    const same = gpu.readGeneVariation(0, 0);
    compare('uniform nonzero genome', [same.a, same.b, same.all, same.neighbors], [0, 0, 0, 4], 0);
    writeSpinor(p.grid - 1, 0, [0.5, 0.1, -0.3, 0, 0.1, 0.2], 0.8);
    writeSpinor(1, 0, [0, 0, 0, 0, 0, 0], 0.01);
    gpu.upload(field);
    const edge = gpu.readGeneVariation(0, 0);
    const spacing = p.length / p.grid;
    compare('variation wraps and excludes depleted neighbors', [edge.a, edge.b, edge.all, edge.neighbors],
      [0.3 / (3*spacing), 0.2 / (3*spacing), Math.hypot(0.3, 0.2) / (3*spacing*Math.SQRT2), 3], 2e-7);
    if (gpu.readGeneVariation(1, 0) !== null) throw new Error('Depleted cell has variation data.');
    gl.canvas.width = gl.canvas.height = p.grid;
    for (const mode of [10, 11, 12]) {
      gpu.render({ mode, exposure: 2.5, tone: 2, meanDensity: [1, 1, 1] });
      const pixels = new Uint8Array(8);
      gl.readPixels(0, 0, 2, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      compare('unavailable variation is gray, mode ' + mode, pixels.subarray(4), [71, 71, 71, 255], 1);
      if (pixels[0] <= 20) throw new Error('Nonzero variation did not brighten the display.');
    }

    const phaseField = new Float64Array(original.length);
    phaseField.set([1, 0, 0, 1, 1, 0], 0);
    phaseField[16] = -1;
    phaseField.set([-1, 0, 0, 1], stride + 2);
    phaseField.set([0, 0, 1, 0], 2 * stride + 2);
    phaseField.set([1, 0, 1e-5, 0], 3 * stride + 2);
    gpu.upload(phaseField);
    const bright = 255 * (1 - Math.exp(-2.5));
    for (const [label, mode, phaseComponent, color] of [
      ['family 1 phase at zero', 13, 1, [bright, 0, 0]],
      ['family 3 phase at π', 14, 1, [0, bright, bright]],
      ['absolute Z₀ phase at +π/2', 15, 0, [0.5 * bright, bright, 0]],
      ['relative phase at −π/2', 16, 1, [0.5 * bright, 0, bright]],
    ]) {
      gpu.render({ mode, phaseComponent, exposure: 2.5, tone: 2, meanDensity: [1, 1, 1] });
      const pixels = new Uint8Array(16);
      gl.readPixels(0, 0, 4, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      compare(label, pixels.subarray(0, 4), [...color, 255], 1);
      if (mode === 16) {
        compare('relative phase under a common rotation', pixels.subarray(4, 8), pixels.subarray(0, 4), 0);
        compare('relative phase masks weak component or reference', pixels.subarray(8), [0, 0, 0, 255, 0, 0, 0, 255], 0);
      }
    }

    for (const [label, state] of [
      ['seeded texture', original],
      ['impulse', Float64Array.from(original, (_, i) => i === stride * (3 * p.grid + 7) + 2 ? 1 : 0)],
      ['constant', Float64Array.from(original, (_, i) => i % 2 ? -0.5 : 1)],
      ['signed Fourier mode', Float64Array.from(original, (_, i) => {
        const cell = Math.floor(i / stride), x = cell % p.grid, y = Math.floor(cell / p.grid);
        const angle = 2 * Math.PI * (-6 * x + 3 * y) / p.grid;
        return Math.fround(i % 2 ? Math.sin(angle) : Math.cos(angle));
      })],
    ]) {
      gpu.upload(state);
      gpu.fft();
      compare(label + ' forward FFT', gpu.read(), fft2(state.slice(), p.grid), 8e-5);
      gpu.fft(true);
      compare(label + ' inverse FFT', gpu.read(), state, 5e-7);
      gpu.upload(state);
      gpu.kinetic(0.33);
      const expected = state.slice();
      kinetic(expected, p, 0.33);
      compare(label + ' kinetic phase', gpu.read(), expected, 7e-7);
    }

    for (const [label, config, start] of [
      ['dynamical', p, original],
      ['fixed', { ...p, fixed: controlGenome }, original],
      ['decoupled', { ...p, lambda: 0 }, original],
      ['vacuum', p, original.map((v, i) => i % stride >= 2 && i % stride < 16 ? 0 : v)],
      ['near vacuum', p, original.map((v, i) => i % stride >= 2 && i % stride < 16 ? v * 1e-14 : v)],
    ]) {
      gpu.params = config;
      gpu.upload(start);
      const expected = start.slice();
      const before = gpu.read();
      const initial = gpu.diagnostics();
      compare(label + ' diagnostic leaves state unchanged', gpu.read(), before, 0);
      for (const batch of [1, 7, 12]) gpu.step(batch);
      for (let i = 0; i < 20; i++) referenceStep(expected, config);
      const actual = gpu.read();
      compare(label + ' full step × 20', actual, expected, 9e-6);
      if (label === 'vacuum' && actual.some((v, i) => i % stride >= 2 && i % stride < 16 && v !== 0)) {
        throw new Error('Vacuum spinor changed.');
      }
      const reference = referenceDiagnostics(expected, config), end = gpu.diagnostics();
      compare(label + ' cached diagnostic leaves state unchanged', gpu.read(), actual, 0);
      compare(label + ' conserved masses', end.masses, initial.masses, 0.001);
      compare(label + ' spectral and local energy', [end.kinetic, end.potential, end.energy],
        [reference.kinetic, reference.potential, reference.energy], 0.001);
      compare(label + ' kinetic tail fraction', [end.tail], [reference.tail], 1e-5);
    }
    if (gl.getError() !== gl.NO_ERROR) throw new Error('WebGL reported a graphics error.');
  } finally {
    gpu.dispose();
  }
  const h24 = { ...h24Defaults, grid: 16, length: 20 };
  const h24Initial = Float64Array.from(Float32Array.from(initialState(h24)));
  const h24gpu = new SpinorGPU(document.createElement('canvas'), h24, h24Initial);
  try {
    checkColorKey(h24gpu, h24);
    h24gpu.upload(h24Initial);
    compare('H24 packed wave round trip', h24gpu.read(), h24Initial, 0);
    const expected = h24Initial.slice();
    for (let i = 0; i < 4; i++) referenceStep(expected, h24);
    h24gpu.step(4);
    compare('H24 full step × 4', h24gpu.read(), expected, 1e-5);
    const actualDiagnostic = h24gpu.diagnostics(), reference = referenceDiagnostics(expected, h24);
    compare('H24 energy and masses', [...actualDiagnostic.masses, actualDiagnostic.energy],
      [...reference.masses, reference.energy], 0.001);
    for (const [label, config] of [
      ['fixed', { ...h24, fixed: Array(24).fill(0) }],
      ['decoupled', { ...h24, lambda: 0 }],
      ['bias only', { ...h24, weightGain: 0 }],
    ]) {
      h24gpu.params = config;
      h24gpu.upload(h24Initial);
      const state = h24Initial.slice();
      referenceStep(state, config);
      h24gpu.step(1);
      compare('H24 ' + label, h24gpu.read(), state, 1e-5);
    }
  } finally {
    h24gpu.dispose();
  }
  const h30 = { ...h30Defaults, grid: 8, length: 20 };
  const h30Initial = Float32Array.from(initialState(h30));
  const h30gpu = new SpinorGPU(document.createElement('canvas'), h30, h30Initial);
  try {
    compare('H30 packed wave round trip', h30gpu.read(), h30Initial, 0);
    const gl = h30gpu.gl, last = h30gpu.layers-1;
    gl.bindFramebuffer(gl.FRAMEBUFFER,h30gpu.readTarget);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,h30gpu.current.tex,0,last);
    const packed = new Float32Array(4);
    gl.readPixels(0,0,1,1,gl.RGBA,gl.FLOAT,packed);
    compare('H30 final layer padding',packed,[...h30Initial.subarray(64,66),0,0],0);
    const local = Float64Array.from(h30Initial);
    for (let i=0;i<local.length;i+=66) {
      const cell=local.subarray(i,i+66);
      nonlinearStep(cell,h30,h30.dt,cell);
    }
    h30gpu.local(h30.dt);
    compare('H30 local conversion',h30gpu.read(),local,2e-6);
    const spectral = Float64Array.from(h30Initial);
    h30gpu.upload(h30Initial);
    kinetic(spectral,h30,0.12);
    h30gpu.kinetic(0.12);
    compare('H30 Fourier SOC',h30gpu.read(),spectral,2e-6);
    for (const [label, overrides] of [
      ['both',{}], ['no coupling',{eta:0,nu:0}], ['SOC only',{eta:0}], ['constant only',{nu:0,conversion:'constant'}],
      ['neural only',{nu:0}], ['fixed',{ fixed: Array(28).fill(0.08) }],
    ]) {
      const config = { ...h30,...overrides }, state = Float64Array.from(h30Initial);
      h30gpu.params = config;
      h30gpu.upload(h30Initial);
      for (let i=0;i<4;i++) referenceStep(state,config);
      h30gpu.step(4);
      compare('H30 '+label,h30gpu.read(),state,3e-6);
      const a=h30gpu.diagnostics(), b=referenceDiagnostics(state,config);
      compare('H30 diagnostics '+label,[...a.masses,a.energy,a.soc,a.tail],[...b.masses,b.energy,b.soc,b.tail],5e-4);
    }
    for (const mode of [12,17,18,19,20,21,22,23]) {
      h30gpu.render({mode,exposure:2,tone:2,meanDensity:[1,1,1],geneIndex:29});
    }
    if (gl.getError() !== gl.NO_ERROR) throw new Error('H30 reported a graphics error.');
  } finally {
    h30gpu.dispose();
  }
  const c28 = { ...c28Defaults,grid:8,length:20 };
  const c28Initial = Float32Array.from(initialState(c28));
  const c28gpu = new SpinorGPU(document.createElement('canvas'),c28,c28Initial);
  try {
    const gl = c28gpu.gl;
    compare('C28 packed wave round trip',c28gpu.read(),c28Initial,0);
    gl.bindFramebuffer(gl.FRAMEBUFFER,c28gpu.readTarget);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,c28gpu.current.tex,0,15);
    const padding = new Float32Array(4);
    gl.readPixels(0,0,1,1,gl.RGBA,gl.FLOAT,padding);
    compare('C28 final layer padding',padding,[...c28Initial.subarray(60,62),0,0],0);
    const expected = Float64Array.from(c28Initial);
    const local = expected.slice();
    for (let i=0;i<local.length;i+=62) {
      const cell=local.subarray(i,i+62);
      nonlinearStep(cell,c28,c28.dt,cell);
    }
    c28gpu.local(c28.dt);
    compare('C28 local midpoint',c28gpu.read(),local,1e-6);
    c28gpu.upload(c28Initial);
    for (let i=0;i<4;i++) referenceStep(expected,c28);
    c28gpu.step(4);
    compare('C28 complete split step',c28gpu.read(),expected,3e-6);
    const a=c28gpu.diagnostics(), b=referenceDiagnostics(expected,c28);
    compare('C28 diagnostic masses and energy',[...a.masses,a.energy],[...b.masses,b.energy],5e-4);
    compare('C28 integrated transfer and coherence',[...a.sources,a.alignment],[...b.sources,b.alignment],3e-5);
    if (!(a.residual < 5e-6)) throw new Error('C28 midpoint residual above tolerance.');
    results.push('C28 midpoint probe residual: '+a.residual.toExponential(3));
    for (const mode of [12,16,17,18,24,25,26,27,28,29]) c28gpu.render({mode,exposure:2,tone:2,meanDensity:[1,1,1],geneIndex:27,phaseComponent:28});
    if (gl.getError() !== gl.NO_ERROR) throw new Error('C28 reported a graphics error.');
  } finally {
    c28gpu.dispose();
  }
  const c36={...c36Defaults,grid:8,length:6,noiseScale:1,noiseAmplitude:1};
  const start36=Float32Array.from(initialState(c36));
  const gpu36=new SpinorGPU(document.createElement('canvas'),c36,start36);
  try {
    compare('C36 packed state',gpu36.read(),start36,0);
    const packed=new Float32Array(4),gl=gpu36.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER,gpu36.readTarget);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gpu36.current.tex,0,19);
    gl.readPixels(0,0,1,1,gl.RGBA,gl.FLOAT,packed);
    compare('C36 last layer padding',packed,[...start36.subarray(76,78),0,0],0);
    const expected=Float64Array.from(start36);
    const force=transportTerms(expected,c36).cache[0];
    compare('C36 raw vector magnitude',[gpu36.readTransport(0,0,30)[0]],[Math.hypot(...force.A)],1e-6);
    transportMidpoint(expected,c36,0.025);
    gpu36.transport(0.025);
    compare('C36 transport midpoint',gpu36.read(),expected,1e-6);
    gpu36.upload(start36);
    expected.set(start36);
    for(let i=0;i<2;i++) referenceStep(expected,c36);
    gpu36.step(2);
    compare('C36 complete split step',gpu36.read(),expected,4e-6);
    const actual=gpu36.diagnostics(), ref=referenceDiagnostics(expected,c36);
    compare('C36 energy, transport energy and masses',[actual.energy,actual.transport,...actual.masses],
      [ref.energy,ref.transport,...ref.masses],2e-5);
    if (!(actual.transportResidual<=1e-5)) throw new Error('C36 accepted a large residual.');
    results.push('C36 transport residual '+actual.transportResidual.toExponential(3));
    const before=gpu36.read();
    gpu36.params={...c36,dt:0.8,transportStrength:50,transportMidpointIterations:1};
    let failed=false;
    try { gpu36.step(2); } catch(error) { failed=/transport midpoint residual/.test(error.message); }
    if(!failed) throw new Error('C36 failed to reject the unresolved step.');
    compare('C36 restores entire failed batch',gpu36.read(),before,0);
    gpu36.params=c36;
    for(let mode=30;mode<=40;mode++) gpu36.render({mode,exposure:2,tone:2,meanDensity:[1,1,1]});
    if(gl.getError()!==gl.NO_ERROR) throw new Error('C36 reported a graphics error.');
  } finally { gpu36.dispose(); }
  output.dataset.status = 'pass';
  output.textContent = ['PASS', ...results].join('\n');
} catch (error) {
  output.dataset.status = 'fail';
  output.textContent = ['FAIL', ...results, error.stack].join('\n');
}
