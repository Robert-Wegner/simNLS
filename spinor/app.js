import { SpinorGPU } from './gpu.js';
import { initialState } from './initial.js';
import { coefficients, controlGenome, defaults, geneNames, h24Defaults, h24Names, h30Defaults, h30Names } from './model.js';
import { phaseDensityFloor } from './shaders.js';

const $ = id => document.getElementById(id);
const canvas = $('field');
const labels = ['M₁ · Condensing fluid', 'M₂ · Spinor', 'M₃ · Saturable fluid', 'Total energy'];
const variationLegend = 'Dark blue · uniform   Yellow · changing   Gray · no valid comparison';
const phaseLegend = 'Hue · phase   Brightness · amplitude';
const legends = [
  'Red: ρ₁ · Green: n · Blue: ρ₃', 'Condensing fluid · ρ₁', 'Spinor · n',
  'Saturable fluid · ρ₃', 'RGB: A₁₂, A₁₃, A₂₃ · gray at zero',
  'RGB: B₁₂, B₁₃, B₂₃ · gray at zero', 'RGB: G₁₂, G₁₃, G₂₃ · gray at zero',
  'Blue: negative · Orange: positive', 'Blue: negative · Orange: positive', 'Blue: negative · Orange: positive',
  variationLegend, variationLegend, variationLegend,
  phaseLegend, phaseLegend, phaseLegend, phaseLegend,
  'Blue · negative   Gray · zero   Orange · positive',
  'Similar colors can indicate similar genomes · colors repeat · low spinor density fades to black',
  'Blue · negative   Gray · zero   Orange · positive',
  'Blue · negative   Gray · zero   Orange · positive',
  'Blue · fluid 1 loses mass   Orange · fluid 1 gains mass',
  'Hue · motility angle   Brightness · polarization magnitude',
  variationLegend,
];
const basic = [
  ['length', 'Box length L', 0.001], ['dt', 'Time step Δt', 1e-12],
  ['seed', 'Noise seed', 0, '1', 4294967295], ['noiseScale', 'Noise frequency', 1, '1', 8],
  ['noiseAmplitude', 'Noise amplitude (×)', 0, 'any', 10],
  ['lambda', 'Coupling λ', 0],
];
const advanced = [
  ['d1', 'Dispersion d₁', 0.000001], ['d2', 'Dispersion d₂', 0.000001], ['d3', 'Dispersion d₃', 0.000001],
  ['a1', 'Cubic attraction a₁', 0.000001], ['b1', 'Quintic repulsion b₁', 0.000001],
  ['a2', 'Spinor repulsion a₂', 0.000001], ['a3', 'Saturable attraction a₃', 0.000001],
  ['s3', 'Saturation s₃', 0.000001], ['r1', 'Reference r₁', 0.000001],
  ['r2', 'Reference r₂', 0.000001], ['r3', 'Reference r₃', 0.000001],
  ['gain', 'Network gain κ', 0.000001], ['center', 'Input center c', 0, 'any', 1],
];

function numberField(parent, [id, label, min, step = 'any', max], initial) {
  const field = document.createElement('label');
  field.textContent = label;
  const input = document.createElement('input');
  Object.assign(input, { id, type: 'number', min, step, required: true, value: initial });
  if (max !== undefined) input.max = max;
  field.append(input);
  $(parent).append(field);
  return input;
}

for (const field of basic) numberField('basic', field, defaults[field[0]]);
for (const field of advanced) numberField('advanced', field, defaults[field[0]]);
const geneInputs = geneNames.map((name, i) => numberField('fixedGenes', ['gene' + i, name, -1, 'any', 1], controlGenome[i]));
const h24Inputs = h24Names.map((name, i) => numberField('fixedGenes', ['hgene' + i, name, -1, 'any', 1], 0));
const h30Inputs = h30Names.slice(0,28).map((name, i) => numberField('fixedGenes', ['h30gene' + i, name, -1, 'any', 1], 0));
const fixedInputs = { a6: geneInputs, h24: h24Inputs, h30: h30Inputs };
const architectureNames = { a6: geneNames, h24: h24Names, h30: h30Names };
for (const field of [['weightGain', 'Weight gain', 0], ['biasGain', 'Bias gain', 0]]) {
  numberField('h24Gains', field, h24Defaults[field[0]]);
}
for (const field of [['eta', 'Conversion η', 0], ['nu', 'Spin–orbit ν', 0], ['motilityFraction', 'Initial motility fraction', 0, 'any', 1]]) {
  numberField('h30Controls', field, h30Defaults[field[0]]);
}

let simulation, parameters, initial, history = [];
let running = false, fence = null, submitted = 0, completed = 0, lastSample = 0, sampleRequested = false;
let position, redraw = true, lost = false;
let inspectRequested = false;
let clipboardRequest = 0;
let performanceStart = 0, performanceFrames = 0, performanceSteps = 0;

function resetPerformance() {
  performanceStart = performance.now();
  performanceFrames = 0;
  performanceSteps = 0;
  $('performance').textContent = running ? 'Measuring…' : 'Paused · FPS — · steps/s —';
}

function presetControls() {
  const mode = $('preset').value;
  const architecture = $('architecture').value;
  const dense = architecture !== 'a6', h30 = architecture === 'h30';
  $('lambda').disabled = mode === 'decoupled';
  $('preset').querySelector('option[value="decoupled"]').textContent = h30
    ? 'No local coupling (λ = η = 0)' : 'Decoupled baseline (λ = 0)';
  $('fixedSettings').hidden = mode !== 'fixed';
  for (const [id, inputs] of Object.entries(fixedInputs)) {
    for (const input of inputs) {
      input.disabled = mode !== 'fixed' || architecture !== id;
      input.parentElement.hidden = architecture !== id;
    }
  }
  $('h24Gains').hidden = !dense;
  $('h30Controls').hidden = !h30;
  for (const id of ['eta', 'nu', 'motilityFraction', 'conversion']) $(id).disabled = !h30;
  $('eta').disabled = !h30 || mode === 'decoupled';
  $('conversion').disabled = !h30 || mode === 'decoupled';
  for (const id of ['weightGain', 'biasGain']) $(id).disabled = !dense;
  for (const id of ['gain', 'center']) { $(id).parentElement.hidden = dense; $(id).disabled = dense; }
}

function readParameters() {
  const mode = $('preset').value;
  const architecture = $('architecture').value;
  const values = Object.fromEntries([...basic, ...advanced].map(([id]) => [id, $(id).valueAsNumber]));
  const fixed = mode === 'fixed' ? fixedInputs[architecture].map(input => input.valueAsNumber) : null;
  if (fixed && Math.hypot(...fixed) > 1) throw new Error('The fixed genome must have Euclidean norm at most 1.');
  return { ...values, architecture, weightGain: $('weightGain').valueAsNumber, biasGain: $('biasGain').valueAsNumber,
    ...(architecture === 'h30' ? { eta: mode === 'decoupled' ? 0 : $('eta').valueAsNumber,
      nu: $('nu').valueAsNumber, motilityFraction: $('motilityFraction').valueAsNumber, conversion: $('conversion').value } : {}),
    grid: Number($('grid').value), relativePhases: $('relativePhases').checked,
    lambda: mode === 'decoupled' ? 0 : values.lambda, fixed, mode };
}

function updateTransport() {
  const available = Boolean(simulation) && !lost;
  $('status').textContent = lost ? 'Context lost' : !available ? 'WebGL2 unavailable' : running ? 'Running' : 'Paused';
  $('run').textContent = running ? 'Pause' : 'Run';
  $('run').disabled = !available;
  $('step').disabled = !available || running || Boolean(fence);
  $('reset').disabled = Boolean(fence) || lost;
  $('json').disabled = $('csv').disabled = history.length === 0;
}

function showError(error, stop = true) {
  $('error').textContent = error.message;
  $('error').hidden = false;
  if (stop) {
    running = false;
    resetPerformance();
  }
  updateTransport();
}

function reset() {
  if (fence || lost) return;
  let next;
  try {
    const config = readParameters();
    next = new SpinorGPU(canvas, config, initialState(config));
    const baseline = next.diagnostics();
    if (!finite(baseline)) throw new Error('Initial diagnostics contain nonfinite values.');
    simulation?.dispose();
    simulation = next;
    parameters = config;
    configureArchitectureViews(config.architecture);
    $('modelDescription').textContent = 'Hamiltonian wave simulation · Variant A / ' + config.architecture.toUpperCase();
    initial = baseline;
    running = false;
    resetPerformance();
    completed = submitted = 0;
    history = [];
    position = null;
    clearCopyStatus();
    $('marker').hidden = true;
    $('pending').hidden = true;
    $('error').hidden = true;
    $('runConfig').textContent = `Seed ${config.seed} · ${config.grid}² · Δt ${config.dt} · λ ${config.lambda}`;
    $('domain').textContent = `L = ${config.length} · Δx = ${config.length / config.grid}`;
    refresh();
    record(baseline);
    inspect();
  } catch (error) {
    if (next && simulation !== next) next.dispose();
    showError(error, false);
  }
  updateTransport();
}

function finite(values) {
  return [values.energy, values.kinetic, values.potential, values.tail, ...values.masses].every(Number.isFinite);
}

function record(values) {
  const { masses, energy, potential, kinetic, soc, tail } = values;
  const h30 = parameters.architecture === 'h30';
  const exchange = h30 && parameters.eta > 0;
  const scalarMass = masses[0]+masses[2], initialScalar = initial.masses[0]+initial.masses[2];
  const scalarMassDrift = (scalarMass-initialScalar)/Math.max(initialScalar,1e-30);
  const energyScale = Math.max(Math.abs(initial.energy), 1e-6 * (Math.abs(initial.potential) + initial.kinetic), 1e-12);
  const drift = masses.map((mass, i) => exchange && i !== 1 ? null : (mass - initial.masses[i]) / Math.max(initial.masses[i], 1e-30));
  const energyDrift = (energy - initial.energy) / energyScale;
  const snapshot = { step: completed, time: completed * parameters.dt, masses, energy, potential, kinetic, tail, drift, energyDrift,
    ...(h30 ? { soc, scalarMass, scalarMassDrift } : {}) };
  if (history.at(-1)?.step === completed) history[history.length - 1] = snapshot;
  else history.push(snapshot);
  lastSample = performance.now();
  $('metrics').replaceChildren(...labels.map((label, i) => {
    const row = document.createElement('tr');
    row.insertCell().textContent = label;
    row.insertCell().textContent = [...masses, energy][i].toPrecision(7);
    row.insertCell().textContent = [...drift, energyDrift][i]?.toExponential(2) ?? '—';
    return row;
  }));
  if (h30) {
    const row = $('metrics').insertRow(3);
    row.insertCell().textContent = 'M₁ + M₃ · Scalar mass';
    row.insertCell().textContent = scalarMass.toPrecision(7);
    row.insertCell().textContent = scalarMassDrift.toExponential(2);
  }
  $('spectral').replaceChildren(...entries([
    ['Kinetic energy', kinetic.toPrecision(6)], ['Local energy', potential.toPrecision(6)],
    ...(h30 ? [['Spin–orbit energy', soc.toPrecision(6)]] : []),
    ['Kinetic energy at ≥ ¾ Nyquist', (100 * tail).toPrecision(3) + '%'],
    ['Diagnostics at step', completed.toLocaleString()],
  ]));
  $('spectral').title = 'Modes with either coordinate at or above three quarters of its Nyquist wave number.';
}

function entries(pairs) {
  return pairs.flatMap(([label, value]) => {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = value;
    return [dt, dd];
  });
}

function inspect(step = completed) {
  if (!position || !simulation) {
    $('position').textContent = 'Select a cell on the field.';
    $('inspection').replaceChildren();
    return;
  }
  const [x, y] = position;
  const { grid, length } = parameters;
  const wave = simulation.read(x, y, 1, 1);
  const cell = coefficients(wave, parameters);
  const variation = simulation.readGeneVariation(x, y);
  const physicalX = x * length / grid, physicalY = y * length / grid;
  $('position').textContent = `x ${physicalX.toFixed(2)} · y ${physicalY.toFixed(2)} · step ${step}`;
  const show = value => value.toPrecision(5);
  const h30 = parameters.architecture === 'h30';
  const names = architectureNames[parameters.architecture];
  const values = [
    ...cell.rho.map((value, i) => [['ρ₁', 'n', 'ρ₃'][i], show(value)]),
    ...cell.theta.map((value, i) => [names[i], cell.rho[1] > 1e-8 ? show(value) : '—']),
    ...(parameters.architecture !== 'a6' ? [] : [
      ['A change per unit distance', variation ? show(variation.a) : '—'],
      ['B change per unit distance', variation ? show(variation.b) : '—'],
    ]),
    [h30 ? 'Neural gene change per unit distance' : 'All-gene change per unit distance',
      variation ? show(h30 ? variation.a : variation.all) : '—'],
    ...(h30 ? [['Motility change per unit distance', variation ? show(variation.b) : '—']] : []),
    ['Neighbors used for variation', variation ? `${variation.neighbors} / 4` : '—'],
    ...cell.coupling.map((value, i) => [['G₁₂', 'G₁₃', 'G₂₃', 'Gc'][i], show(value)]),
    ['Genetic V₁', show(cell.genetic[0])], ['Genetic V₃', show(cell.genetic[1])], ['Interaction energy', show(cell.W)],
  ];
  if (parameters.architecture !== 'a6') {
    values.push(['Genome norm', show(Math.hypot(...cell.theta))],
      ['Reference fraction', cell.rho[1] > 1e-8 ? show((wave[2]**2 + wave[3]**2)/cell.rho[1]) : '—'],
      ['Internal coupling norm', show(Math.hypot(...cell.b))]);
  }
  if (h30) values.push(['Coherence C',show(cell.C)], ['Conversion T',show(cell.T)], ['Scalar mass exchange',show(cell.exchange)], ['Spinor potential α',show(cell.alpha)]);
  const mode = Number($('view').value);
  if (mode >= 13 && mode <= 16) {
    const component = Number($('phaseComponent').value);
    const offset = mode === 13 ? 0 : mode === 14 ? wave.length - 2 : 2 + 2 * component;
    const re = wave[offset], im = wave[offset + 1];
    const density = re * re + im * im;
    const relative = mode === 16;
    const refRe = relative ? wave[2] : 1, refIm = relative ? wave[3] : 0;
    const referenceDensity = refRe * refRe + refIm * refIm;
    const angle = Math.atan2(im * refRe - re * refIm, re * refRe + im * refIm);
    const name = mode === 13 ? 'ψ₁' : mode === 14 ? 'ψ₃' : $('phaseComponent').selectedOptions[0].textContent;
    const label = relative ? `Phase of ${name} relative to Z₀ (rad)` : `Phase of ${name} (rad)`;
    values.push([label, Math.min(density, referenceDensity) > phaseDensityFloor ? show(angle) : '—']);
  }
  if (parameters.architecture !== 'a6') {
    const k = Number($('selectedGene').value);
    const genes = h30 ? 28 : 24, outputBias = h30 ? 24 : 21;
    const scale = k >= genes ? 1 : (k < 9 || (k >= 12 && k < outputBias))
      ? parameters.weightGain*Math.sqrt(genes/3) : parameters.biasGain*Math.sqrt(genes);
    values.push(['Selected gene', names[k]], ['Effective value', cell.rho[1] > 1e-8 ? show(cell.theta[k]*scale) : '—']);
  }
  $('inspection').replaceChildren(...entries(values));
  return [
    ['Grid cell', `${x}, ${y}`],
    ['x', physicalX], ['y', physicalY], ['Step', step], ['Time', step * parameters.dt],
    ...values,
  ];
}

function clearCopyStatus() {
  clipboardRequest++;
  $('copyStatus').textContent = '';
}

async function copyInspection(rows) {
  const request = ++clipboardRequest;
  const status = $('copyStatus');
  if (!navigator.clipboard?.writeText) {
    status.textContent = 'Clipboard unavailable in this browser context.';
    return;
  }
  status.textContent = 'Copying…';
  try {
    await navigator.clipboard.writeText(rows.map(([label, value]) => `${label}\t${value}`).join('\n'));
    if (request === clipboardRequest) status.textContent = 'Cell copied';
  } catch {
    if (request === clipboardRequest) status.textContent = 'Couldn’t copy. Check clipboard permissions.';
  }
}

function refresh() {
  if (!simulation || lost || fence) return;
  const mode = Number($('view').value);
  $('legend').textContent = legends[mode];
  $('legend').title = mode >= 10 && mode <= 12 ? 'Compares the decoded genes with adjacent cells. Both cells need spinor density of at least 0.08.' : '';
  $('phaseLegend').hidden = (mode < 13 || mode > 16) && mode !== 22;
  const meanDensity = initial.masses.map(mass => mass / parameters.length ** 2);
  simulation.render({ mode, exposure: Number($('exposure').value), tone: Number($('tone').value), meanDensity,
    phaseComponent: Number($('phaseComponent').value), geneIndex: Number($('selectedGene').value),
    colorSensitivity: Number($('colorSensitivity').value) });
  $('time').textContent = (completed * parameters.dt).toFixed(4);
  $('stepCount').textContent = completed.toLocaleString();
  redraw = false;
}

function submit(count) {
  const gl = simulation.gl;
  simulation.step(count);
  submitted = completed + count;
  fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  if (!fence) throw new Error('WebGL could not synchronize the simulation step.');
  gl.flush();
  updateTransport();
}

function frame() {
  try {
    if (simulation && !lost) {
      if (fence) {
        const gl = simulation.gl;
        const result = gl.clientWaitSync(fence, 0, 0);
        if (result !== gl.TIMEOUT_EXPIRED) {
          gl.deleteSync(fence);
          fence = null;
          if (result === gl.WAIT_FAILED) throw new Error('WebGL could not complete the simulation batch.');
          if (running) {
            performanceSteps += submitted - completed;
            performanceFrames++;
          }
          completed = submitted;
          redraw = true;
          updateTransport();
        }
      }
      if (!fence) {
        if (sampleRequested || (running && performance.now() - lastSample > 1250)) {
          sampleRequested = false;
          const values = simulation.diagnostics();
          if (!finite(values)) throw new Error('Nonfinite numerical diagnostics. Reset the simulation to continue.');
          record(values);
          inspectRequested = true;
        }
        if (inspectRequested) {
          inspectRequested = false;
          inspect();
        }
        if (redraw) refresh();
        if (running) submit(Math.max(1, Math.min(64, Math.trunc($('batch').valueAsNumber) || 1)));
      }
      const elapsed = performance.now() - performanceStart;
      if (running && elapsed >= 1000) {
        $('performance').textContent = `${(1000 * performanceFrames / elapsed).toFixed(1)} FPS · ${(1000 * performanceSteps / elapsed).toFixed(1)} steps/s`;
        performanceStart = performance.now();
        performanceFrames = performanceSteps = 0;
      }
    }
  } catch (error) {
    showError(error);
  }
  requestAnimationFrame(frame);
}

function selectCell(x, y, copy = false) {
  const { grid } = parameters;
  position = [(x + grid) % grid, (y + grid) % grid];
  $('marker').hidden = false;
  $('marker').style.left = `${100 * (position[0] + 0.5) / grid}%`;
  $('marker').style.top = `${100 * (1 - (position[1] + 0.5) / grid)}%`;
  if (copy) {
    // Readback waits for any submitted GPU work. Label the snapshot with the step it actually reads.
    copyInspection(inspect(fence ? submitted : completed));
  } else if (!fence) {
    inspect();
  }
}

function download(extension, mime, body) {
  const url = URL.createObjectURL(new Blob([body], { type: mime }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `spinor-nls-${parameters.seed}-${parameters.mode}.${extension}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('settings').addEventListener('submit', event => { event.preventDefault(); reset(); });
$('settings').addEventListener('change', event => {
  if (event.target.id === 'preset') presetControls();
  if (event.target.id === 'architecture') {
    const selected = { a6: defaults, h24: h24Defaults, h30: h30Defaults }[$('architecture').value];
    $('grid').value = selected.grid;
    $('dt').value = selected.dt;
    presetControls();
  }
  if (event.target.id !== 'batch') $('pending').hidden = false;
});

function configureArchitectureViews(architecture) {
    const names = architectureNames[architecture], dense = architecture !== 'a6', h30 = architecture === 'h30';
    $('selectedGene').replaceChildren(...names.map((name, i) => new Option(name,i)));
    $('phaseComponent').replaceChildren(...Array.from({ length: names.length + 1 }, (_, i) => {
      const option = document.createElement('option');
      option.value = i;
      option.textContent = `Z${i}`;
      option.selected = i === 1;
      return option;
    }));
    for (const value of ['4','5','10','11']) {
      $('view').querySelector(`option[value="${value}"]`).disabled = dense;
    }
    $('view').querySelector('option[value="17"]').disabled = !dense;
    $('view').querySelector('option[value="12"]').textContent = h30 ? 'Neural gene variation' : 'All gene variation';
    $('h30Views').hidden = !h30;
    $('h30Views').disabled = !h30;
    if ($('view').selectedOptions[0]?.disabled || (!h30 && Number($('view').value) >= 19)) $('view').value = '0';
    $('view').dispatchEvent(new Event('input'));
}
$('newSeed').addEventListener('click', () => {
  $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0];
  $('pending').hidden = false;
});
$('suggestDt').addEventListener('click', () => {
  const inputs = ['length', 'd1', 'd2', 'd3'].map(id => $(id));
  if (!inputs.every(input => input.reportValidity())) return;
  const spacing = $('length').valueAsNumber / Number($('grid').value);
  const dispersion = Math.max(...inputs.slice(1).map(input => input.valueAsNumber));
  const estimate = Math.min(0.01, 0.16 * spacing * spacing / dispersion);
  if (!Number.isFinite(estimate) || estimate < Number($('dt').min)) {
    $('dtSuggestion').textContent = 'The suggested timestep is outside the supported input range.';
    return;
  }
  $('dt').value = Number(estimate.toPrecision(5));
  $('dtSuggestion').textContent = `Suggested Δt ${$('dt').value}. Starting estimate only. Reset to apply.`;
  $('pending').hidden = false;
});
$('run').addEventListener('click', () => {
  running = !running;
  resetPerformance();
  if (!running) sampleRequested = true;
  updateTransport();
});
$('batch').addEventListener('input', resetPerformance);
$('step').addEventListener('click', () => {
  try {
    submit(1);
    sampleRequested = true;
  } catch (error) {
    showError(error);
  }
});
for (const id of ['tone', 'exposure']) $(id).addEventListener('input', () => { redraw = true; });
$('view').addEventListener('input', () => {
  const mode = Number($('view').value), component = $('phaseComponent');
  $('phaseControls').hidden = mode !== 15 && mode !== 16;
  $('geneControls').hidden = mode !== 17;
  $('colorKeyControls').hidden = mode !== 18;
  component.options[0].disabled = mode === 16;
  if (mode === 16 && component.value === '0') component.value = '1';
  redraw = inspectRequested = true;
});
$('phaseComponent').addEventListener('input', () => { redraw = inspectRequested = true; });
$('selectedGene').addEventListener('input', () => { redraw = inspectRequested = true; });
$('colorSensitivity').addEventListener('input', () => { redraw = true; });
$('copyOnClick').addEventListener('change', clearCopyStatus);
canvas.addEventListener('pointerdown', event => {
  if (!simulation || lost || event.button !== 0 || !event.isPrimary) return;
  const rect = canvas.getBoundingClientRect();
  const grid = parameters.grid;
  const x = Math.min(grid - 1, Math.floor(grid * (event.clientX - rect.left) / rect.width));
  const y = grid - 1 - Math.min(grid - 1, Math.floor(grid * (event.clientY - rect.top) / rect.height));
  selectCell(x, y, $('copyOnClick').checked);
});
canvas.addEventListener('keydown', event => {
  const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] }[event.key];
  if (!delta || !simulation || lost) return;
  event.preventDefault();
  const [x, y] = position ?? [parameters.grid / 2, parameters.grid / 2];
  selectCell(x + delta[0], y + delta[1]);
});
canvas.addEventListener('webglcontextlost', event => {
  event.preventDefault();
  lost = true;
  fence = null;
  showError(new Error('WebGL context lost. Reset is available when the device restores the context.'));
});
canvas.addEventListener('webglcontextrestored', () => { lost = false; simulation = null; reset(); });
$('json').addEventListener('click', () => download('json', 'application/json',
  JSON.stringify({ model: 'spinor-nls-a6', parameters, diagnostics: history }, null, 2)));
$('csv').addEventListener('click', () => {
  const h30 = parameters.architecture === 'h30';
  const header = 'step,time,mass1,mass2,mass3,energy,potential,kinetic,kinetic_tail_fraction,relative_mass1,relative_mass2,relative_mass3,relative_energy'
    + (h30 ? ',soc_energy,scalar_mass,relative_scalar_mass' : '');
  const rows = history.map(v => [v.step, v.time, ...v.masses, v.energy, v.potential, v.kinetic, v.tail, ...v.drift, v.energyDrift,
    ...(h30 ? [v.soc, v.scalarMass, v.scalarMassDrift] : [])].join(','));
  download('csv', 'text/csv', [header, ...rows].join('\n'));
});
new ResizeObserver(() => {
  const width = Math.max(1, Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2)));
  if (canvas.width !== width || canvas.height !== width) {
    canvas.width = canvas.height = width;
    redraw = true;
  }
}).observe(canvas);
presetControls();
reset();
requestAnimationFrame(frame);
