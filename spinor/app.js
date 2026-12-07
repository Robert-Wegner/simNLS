import { SpinorGPU } from './gpu.js';
import { initialState } from './initial.js';
import { coefficients, controlGenome, defaults, geneNames, h24Defaults, h24Names,
  h30Defaults, h30Names, c28Defaults, c28Names, c36Defaults, c36Names, c36Network,
  interactionC28, c44pDefaults, c44pNames, c44pNetwork } from './model.js';
import { phaseDensityFloor } from './shaders.js';

const $ = id => document.getElementById(id);
const canvas = $('field');
const labels = ['M₁ · Condensing fluid', 'M₂ · Spinor', 'M₃ · Saturable fluid', 'Total energy'];
const variationLegend = 'Dark blue · uniform   Yellow · changing   Gray · no valid comparison';
const phaseLegend = 'Hue · phase   Brightness · amplitude';
const signedLegend = 'Blue · negative   Gray · zero   Orange · positive';
const currentLegend = 'Hue · current direction   Brightness · current magnitude';
const legends = [
  'Red: ρ₁ · Green: n · Blue: ρ₃', 'Condensing fluid · ρ₁', 'Spinor · n',
  'Saturable fluid · ρ₃', 'RGB: A₁₂, A₁₃, A₂₃ · gray at zero',
  'RGB: B₁₂, B₁₃, B₂₃ · gray at zero', 'RGB: G₁₂, G₁₃, G₂₃ · gray at zero',
  signedLegend, signedLegend, signedLegend, variationLegend, variationLegend, variationLegend,
  phaseLegend, phaseLegend, phaseLegend, phaseLegend, signedLegend,
  'Similar colors can indicate similar genomes · colors repeat · low spinor density fades to black',
  signedLegend, signedLegend, 'Blue · fluid 1 loses mass   Orange · fluid 1 gains mass',
  'Hue · motility angle   Brightness · polarization magnitude', variationLegend,
  'Orange · transfer to spinor from fluid 1   Blue · reverse transfer',
  'Orange · transfer to spinor from fluid 3   Blue · reverse transfer',
  'Orange · transfer to fluid 1 from fluid 3   Blue · reverse transfer',
  'White · aligned spinor phases modulo π   Black · low alignment or depleted spinor',
  'White · aligned nonreference phases modulo π   Black · low alignment or depleted spinor',
  'White · similar neighboring spinors   Black · low fidelity   Gray · no valid comparison',
];
const basic = [
  ['length', 'Box length L', 0.001], ['dt', 'Time step Δt', 1e-12],
  ['seed', 'Noise seed', 0, '1', 4294967295], ['noiseScale', 'Noise frequency', 1, '1', 8],
  ['noiseAmplitude', 'Noise amplitude (×)', 0, 'any', 10], ['lambda', 'Coupling λ', 0],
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
const geneInputs = geneNames.map((name,i)=>numberField('fixedGenes',['gene'+i,name,-1,'any',1],controlGenome[i]));
const h24Inputs = h24Names.map((name,i)=>numberField('fixedGenes',['hgene'+i,name,-1,'any',1],0));
const h30Inputs = h30Names.slice(0,28).map((name,i)=>numberField('fixedGenes',['h30gene'+i,name,-1,'any',1],0));
const c28Inputs = c28Names.map((name,i)=>numberField('fixedGenes',['c28gene'+i,name,-1,'any',1],0));
const c36Inputs = c36Names.map((name,i)=>numberField('fixedGenes',['c36gene'+i,name,-1,'any',1],0));
const c44pInputs = c44pNames.map((name,i)=>numberField('fixedGenes',['c44pgene'+i,name,-1,'any',1],0));
const fixedInputs = {a6:geneInputs,h24:h24Inputs,h30:h30Inputs,c28:c28Inputs,c36:c36Inputs,c44p:c44pInputs};
const architectureNames = {a6:geneNames,h24:h24Names,h30:h30Names,c28:c28Names,c36:c36Names,c44p:c44pNames};
const architectureDefaults = {a6:defaults,h24:h24Defaults,h30:h30Defaults,c28:c28Defaults,c36:c36Defaults,c44p:c44pDefaults};
const isConversion = architecture => ['c28','c36','c44p'].includes(architecture);
const transportViews = [
  'Vector potential magnitude |A|','Fluid 1 mechanical current','Fluid 3 mechanical current','Mechanical current difference',
  'Fluid 1 transport current','Fluid 3 transport current','Vector potential curl','Parallel output','Perpendicular output',
  'Spinor transport force','Gradient adjoint divergence',
];
const polarizationViews = ['Fluid 1 polarization','Fluid 3 polarization','Fluid 1 physical current','Fluid 3 physical current',
  'Fluid 1 genetic gap output','Fluid 1 genetic rotation output','Fluid 3 genetic gap output','Fluid 3 genetic rotation output'];
function addViews(label, names, base) {
  const group = document.createElement('optgroup');
  group.label=label; group.hidden=true; group.disabled=true;
  names.forEach((name,i)=>group.append(new Option(name,base+i)));
  $('view').append(group);
  return group;
}
const transportOptions=addViews('C36 transport',transportViews,30);
const polarizationOptions=addViews('C44P polarization',polarizationViews,41);
legends.push('Brightness · |A|',...Array(5).fill(currentLegend),...Array(3).fill(signedLegend),
  'Brightness · spinor force magnitude',signedLegend,
  ...Array(2).fill('Hue · polarization direction   Brightness · polarization magnitude'),
  ...Array(2).fill(currentLegend),...Array(4).fill(signedLegend));
const c28Fields = [
  ['epsilon2','Spinor offset ε₂',-20], ['epsilon3','Fluid 3 offset ε₃',-20],
  ['eta0','Scalar mixing η₀',0], ['etaG','Genetic scalar mixing ηg',0], ['mu','Phase disruption μ',0],
  ['zetaA','Pair conversion ζA',0], ['zetaB','Pair conversion ζB',0], ['midpointIterations','Midpoint iterations',1,'1',24],
];
const neuralFields = [['weightGain','Weight gain',0],['biasGain','Bias gain',0]];
const h30Fields = [['eta','Conversion η',0],['nu','Spin–orbit ν',0],['motilityFraction','Initial motility fraction',0,'any',1]];
const c36Fields = [['transportStrength','Transport strength',0],['transportLength','Transport length',1e-12],
  ['transport3Ratio','Fluid 3 transport ratio',''],['transportMidpointIterations','Transport midpoint iterations',1,'1',24]];
const c44pFields = [
  ['spinSpeed1','Fluid 1 spin speed c₁',''], ['spinSpeed3','Fluid 3 spin speed c₃',''],
  ['spinGap1','Fluid 1 baseline gap m₁',''], ['spinGap3','Fluid 3 baseline gap m₃',''],
  ['spinGapGain1','Fluid 1 genetic gap gain g₁',0], ['spinGapGain3','Fluid 3 genetic gap gain g₃',0],
  ['spinRotationGain1','Fluid 1 genetic rotation gain w₁',0], ['spinRotationGain3','Fluid 3 genetic rotation gain w₃',0],
];
// Also works with the previous index.html. The next HTML revision may provide these nodes itself.
if (!$('architecture').querySelector('option[value="c44p"]')) $('architecture').append(new Option('C44P · spinorial substrate transport','c44p'));
if (!$('c44pControls')) {
  const div=document.createElement('div'); div.id='c44pControls'; div.className='settings-grid'; div.hidden=true;
  $('c36Controls').after(div);
}
for(const field of c44pFields) numberField('c44pControls',field,c44pDefaults[field[0]]);
for(const field of c36Fields) numberField('c36Controls',field,c36Defaults[field[0]]);
for(const field of c28Fields) numberField('c28Controls',field,c28Defaults[field[0]]);
for(const field of neuralFields) numberField('h24Gains',field,h24Defaults[field[0]]);
for(const field of h30Fields) numberField('h30Controls',field,h30Defaults[field[0]]);
let settingsArchitecture='a6', legacyPhysical;
const numericalSettingIds = [...basic,...advanced,...neuralFields,...h30Fields,...c28Fields,...c36Fields,...c44pFields].map(([id])=>id);
const settingsFormat='spinor-nls-settings-v1';
const neuralPolarizationIds=['spinGapGain1','spinGapGain3','spinRotationGain1','spinRotationGain3'];
let simulation, parameters, initial, history=[];
let running=false, fence=null, submitted=0, completed=0, lastSample=0, sampleRequested=false;
let position, redraw=true, lost=false, inspectRequested=false, clipboardRequest=0;
let performanceStart=0, performanceFrames=0, performanceSteps=0;
function resetPerformance() {
  performanceStart=performance.now(); performanceFrames=0; performanceSteps=0;
  $('performance').textContent=running?'Measuring…':'Paused · FPS — · steps/s —';
}
function presetControls() {
  const mode=$('preset').value, architecture=$('architecture').value;
  const dense=architecture!=='a6', h30=architecture==='h30', c28=isConversion(architecture), c36=architecture==='c36', c44p=architecture==='c44p';
  $('lambda').disabled=mode==='decoupled';
  $('preset').querySelector('option[value="decoupled"]').textContent=h30?'No local coupling (λ = η = 0)':c36?'No neural coupling or transport':c44p?'No neural coupling (linear polarization retained)':c28?'No neural coupling (λ = ηg = 0)':'Decoupled baseline (λ = 0)';
  $('fixedSettings').hidden=mode!=='fixed';
  for(const [id,inputs] of Object.entries(fixedInputs)) for(const input of inputs) {
    input.disabled=mode!=='fixed'||architecture!==id; input.parentElement.hidden=architecture!==id;
  }
  $('h24Gains').hidden=!dense; $('h30Controls').hidden=!h30; $('c28Controls').hidden=!c28;
  $('c36Controls').hidden=!c36; $('c44pControls').hidden=!c44p;
  for(const [id] of c36Fields) $(id).disabled=!c36;
  $('transportChiral').disabled=!c36;
  $('transportStrength').disabled=!c36||mode==='decoupled';
  for(const [id] of c44pFields) $(id).disabled=!c44p;
  for(const id of neuralPolarizationIds) $(id).disabled=!c44p||mode==='decoupled';
  for(const [id] of c28Fields) $(id).disabled=!c28;
  $('etaG').disabled=!c28||mode==='decoupled';
  $('s3').disabled=$('s3').parentElement.hidden=c28;
  $('a3').parentElement.firstChild.textContent=c28?'Fluid 3 repulsion a₃':'Saturable attraction a₃';
  for(const id of ['eta','nu','motilityFraction','conversion']) $(id).disabled=!h30;
  $('eta').disabled=!h30||mode==='decoupled'; $('conversion').disabled=!h30||mode==='decoupled';
  for(const id of ['weightGain','biasGain']) $(id).disabled=!dense;
  for(const id of ['gain','center']) {$(id).parentElement.hidden=dense; $(id).disabled=dense;}
}
function readParameters() {
  const mode=$('preset').value, architecture=$('architecture').value;
  const values=Object.fromEntries([...basic,...advanced].map(([id])=>[id,$(id).valueAsNumber]));
  const c28=isConversion(architecture)?Object.fromEntries(c28Fields.map(([id])=>[id,$(id).valueAsNumber])):{};
  if(isConversion(architecture)&&!(c28.zetaB**2<values.a2*values.a3)) throw new Error('Pair conversion requires ζB² < a₂a₃. Reduce ζB or increase a₂ or a₃.');
  if(mode==='decoupled'&&isConversion(architecture)) c28.etaG=0;
  const c36=architecture==='c36'?Object.fromEntries(c36Fields.map(([id])=>[id,$(id).valueAsNumber])):{};
  if(architecture==='c36') {c36.transportChiral=$('transportChiral').checked; if(mode==='decoupled') c36.transportStrength=0;}
  const c44p=architecture==='c44p'?Object.fromEntries(c44pFields.map(([id])=>[id,$(id).valueAsNumber])):{};
  if(architecture==='c44p'&&mode==='decoupled') for(const id of neuralPolarizationIds) c44p[id]=0;
  const fixed=mode==='fixed'?fixedInputs[architecture].map(input=>input.valueAsNumber):null;
  if(fixed&&(!fixed.every(Number.isFinite)||Math.hypot(...fixed)>1)) throw new Error('The fixed genome must have finite coordinates and Euclidean norm at most 1.');
  return {...values,...c28,...c36,...c44p,architecture,weightGain:$('weightGain').valueAsNumber,biasGain:$('biasGain').valueAsNumber,
    ...(architecture==='h30'?{eta:mode==='decoupled'?0:$('eta').valueAsNumber,nu:$('nu').valueAsNumber,motilityFraction:$('motilityFraction').valueAsNumber,conversion:$('conversion').value}:{}),
    grid:Number($('grid').value),relativePhases:$('relativePhases').checked,lambda:mode==='decoupled'?0:values.lambda,fixed,mode};
}
function clipboardStatus(message) {const status=$('settingsClipboardStatus');status.hidden=false;status.textContent=message;}
function settingsJson() {
  for(const field of [...numericalSettingIds.map($),$('batch'),...fixedInputs[$('architecture').value]])
    if(!field.checkValidity()) throw new Error(`${field.parentElement.textContent.trim()} must be a valid number before copying.`);
  const config=readParameters();
  const {architecture,mode,grid,length,dt,seed,noiseScale,noiseAmplitude,relativePhases,fixed}=config;
  const physical=['d1','d2','d3','a1','b1','a2','a3','r1','r2','r3','lambda'];
  if(!isConversion(architecture)) physical.push('s3');
  if(architecture==='a6') physical.push('gain','center'); else physical.push('weightGain','biasGain');
  if(architecture==='h30') physical.push(...h30Fields.map(([id])=>id),'conversion');
  if(isConversion(architecture)) physical.push(...c28Fields.map(([id])=>id));
  if(architecture==='c36') physical.push(...c36Fields.map(([id])=>id),'transportChiral');
  if(architecture==='c44p') physical.push(...c44pFields.map(([id])=>id));
  return JSON.stringify({format:settingsFormat,architecture,mode,grid,length,dt,seed,noiseScale,noiseAmplitude,relativePhases,batch:Number($('batch').value),
    ...Object.fromEntries(physical.map(id=>[id,config[id]])),...(fixed?{fixed}:{})},null,2);
}
function applySettingsText(text) {
  const fenced=/^\s*```(?:json)?\s*\r?\n([\s\S]*?)\r?\n```\s*$/i.exec(text);
  let parsed; try {parsed=JSON.parse(fenced?fenced[1]:text);} catch {throw new Error('Paste a valid JSON object with settings.');}
  const isObject=value=>value!==null&&typeof value==='object'&&!Array.isArray(value);
  if(!isObject(parsed)) throw new Error('Settings must be a JSON object.');
  const patch=Object.hasOwn(parsed,'parameters')?parsed.parameters:parsed;
  if(!isObject(patch)) throw new Error('The parameters field must be a JSON object.');
  const known=new Set([...numericalSettingIds,'format','architecture','mode','grid','batch','relativePhases','transportChiral','conversion','fixed']);
  const unknown=Object.keys(patch).find(id=>!known.has(id)); if(unknown) throw new Error(`Unknown setting "${unknown}".`);
  if(Object.hasOwn(patch,'format')&&patch.format!==settingsFormat) throw new Error('Unsupported settings format.');
  const architecture=Object.hasOwn(patch,'architecture')?patch.architecture:$('architecture').value;
  if(typeof architecture!=='string'||!Object.hasOwn(architectureDefaults,architecture)) throw new Error('Architecture must be a6, h24, h30, c28, c36, or c44p.');
  const mode=Object.hasOwn(patch,'mode')?patch.mode:Array.isArray(patch.fixed)?'fixed':architecture!==settingsArchitecture&&isConversion(architecture)?architectureDefaults[architecture].mode:$('preset').value;
  if(!['dynamic','fixed','decoupled'].includes(mode)) throw new Error('Mode must be dynamic, fixed, or decoupled.');
  if(Object.hasOwn(patch,'grid')&&![...$('grid').options].some(option=>Number(option.value)===patch.grid)) throw new Error('Grid must be one of the sizes listed in Run settings.');
  for(const key of ['relativePhases','transportChiral']) if(Object.hasOwn(patch,key)&&typeof patch[key]!=='boolean') throw new Error(`${key} must be true or false.`);
  if(Object.hasOwn(patch,'conversion')&&!['neural','constant'].includes(patch.conversion)) throw new Error('Conversion must be neural or constant.');
  for(const id of [...numericalSettingIds,'batch']) {
    if(!Object.hasOwn(patch,id)) continue;
    const field=$(id),value=patch[id];
    if(!Number.isFinite(value)||(field.min!==''&&value<Number(field.min))||(field.max!==''&&value>Number(field.max))||(field.step==='1'&&!Number.isInteger(value))) throw new Error(`Invalid value for ${id}. Check the range in Run settings.`);
  }
  const inputs=fixedInputs[architecture];
  if(Object.hasOwn(patch,'fixed')&&patch.fixed!==null&&(!Array.isArray(patch.fixed)||patch.fixed.length!==inputs.length||!patch.fixed.every(Number.isFinite)||Math.hypot(...patch.fixed)>1)) throw new Error(`The fixed genome must have ${inputs.length} numeric coordinates and norm at most 1.`);
  if(mode==='fixed'&&!Array.isArray(patch.fixed)) {
    const vector=inputs.map(input=>input.valueAsNumber);
    if(!vector.every(Number.isFinite)||Math.hypot(...vector)>1) throw new Error('The current fixed genome must have finite coordinates and norm at most 1.');
  }
  if(isConversion(architecture)) {
    const effective=key=>patch[key]??(architecture!==settingsArchitecture?architectureDefaults[architecture][key]:$(key).valueAsNumber);
    if(!(effective('zetaB')**2<effective('a2')*effective('a3'))) throw new Error('Pair conversion requires ζB² < a₂a₃.');
  }
  if(architecture!==settingsArchitecture) {$('architecture').value=architecture;$('architecture').dispatchEvent(new Event('change',{bubbles:true}));}
  $('preset').value=mode;
  for(const id of [...numericalSettingIds,'batch','grid','conversion']) if(Object.hasOwn(patch,id)) $(id).value=patch[id];
  if(Object.hasOwn(patch,'relativePhases')) $('relativePhases').checked=patch.relativePhases;
  if(Object.hasOwn(patch,'transportChiral')) $('transportChiral').checked=patch.transportChiral;
  if(Array.isArray(patch.fixed)) inputs.forEach((input,i)=>{input.value=patch.fixed[i];});
  presetControls();$('pending').hidden=false;
  if(Object.hasOwn(patch,'batch')) resetPerformance();
}
$('copySettings').addEventListener('click',async()=>{
  let text;try{text=settingsJson();}catch(error){clipboardStatus(error.message);return;}
  try{await navigator.clipboard.writeText(text);clipboardStatus('Settings JSON copied.');}
  catch{$('settingsTextPanel').open=true;$('settingsText').value=text;$('settingsText').focus();$('settingsText').select();clipboardStatus('Clipboard access is unavailable. Copy the selected JSON manually.');}
});
function applyPastedSettings(text) {
  try{applySettingsText(text);clipboardStatus('Settings updated. Reset to apply the physics and initial conditions.');}
  catch(error){$('settingsTextPanel').open=true;$('settingsText').value=text;clipboardStatus(error.message);}
}
$('pasteSettings').addEventListener('click',async()=>{
  try{applyPastedSettings(await navigator.clipboard.readText());}
  catch{$('settingsTextPanel').open=true;$('settingsText').focus();clipboardStatus('Paste JSON into the field below and select Apply pasted settings.');}
});
$('applySettingsText').addEventListener('click',()=>applyPastedSettings($('settingsText').value));
function updateTransport() {
  const available=Boolean(simulation)&&!lost;
  $('status').textContent=lost?'Context lost':!available?'WebGL2 unavailable':running?'Running':'Paused';
  $('run').textContent=running?'Pause':'Run';$('run').disabled=!available;
  $('step').disabled=!available||running||Boolean(fence);$('reset').disabled=Boolean(fence)||lost;
  $('json').disabled=$('csv').disabled=history.length===0;
}
function showError(error,stop=true) {
  $('error').textContent=error.message;$('error').hidden=false;
  if(stop){running=false;resetPerformance();}updateTransport();
}
function reset() {
  if(fence||lost)return;
  let next;
  try {
    const config=readParameters();next=new SpinorGPU(canvas,config,initialState(config));
    const baseline=next.diagnostics();if(!finite(baseline))throw new Error('Initial diagnostics contain nonfinite values.');
    simulation?.dispose();simulation=next;parameters=config;configureArchitectureViews(config.architecture);
    $('modelDescription').textContent='Hamiltonian wave simulation · Variant A / '+config.architecture.toUpperCase();
    initial=baseline;running=false;resetPerformance();completed=submitted=0;history=[];position=null;clearCopyStatus();
    $('marker').hidden=true;$('pending').hidden=true;$('error').hidden=true;
    $('runConfig').textContent=`Seed ${config.seed} · ${config.grid}² · Δt ${config.dt} · λ ${config.lambda}`;
    $('domain').textContent=`L = ${config.length} · Δx = ${config.length/config.grid}`;
    refresh();record(baseline);inspect();
  }catch(error){if(next&&simulation!==next)next.dispose();showError(error,false);}
  updateTransport();
}
function finite(values) {
  return [values.energy,values.kinetic,values.potential,values.tail,...values.masses,values.soc??0,
    ...(values.sources??[]),...(values.densityChange??[]),values.currentMagnitude??0,values.residual??0,values.transportResidual??0,
    ...(values.canonicalMomentum??[]),...(values.meanMechanicalCurrent??[])].every(Number.isFinite);
}
function record(values) {
  const {masses,energy,potential,kinetic,soc,tail}=values;
  const h30=parameters.architecture==='h30',c28=isConversion(parameters.architecture),c36=parameters.architecture==='c36',c44p=parameters.architecture==='c44p';
  const exchange=h30&&parameters.eta>0;
  const scalarMass=masses[0]+masses[2],initialScalar=initial.masses[0]+initial.masses[2];
  const scalarMassDrift=(scalarMass-initialScalar)/Math.max(initialScalar,1e-30);
  const totalMass=scalarMass+masses[1],initialMass=initialScalar+initial.masses[1];
  const totalMassDrift=(totalMass-initialMass)/Math.max(initialMass,1e-30);
  const energyScale=Math.max(Math.abs(initial.energy),1e-6*(Math.abs(initial.potential)+initial.kinetic),1e-12);
  const drift=masses.map((mass,i)=>exchange&&i!==1?null:(mass-initial.masses[i])/Math.max(initial.masses[i],1e-30));
  const energyDrift=(energy-initial.energy)/energyScale;
  const snapshot={step:completed,time:completed*parameters.dt,masses,energy,potential,kinetic,tail,drift,energyDrift,
    ...(h30?{soc,scalarMass,scalarMassDrift}:{}),...(c44p?{soc}:{}),
    ...(c28?{totalMass,totalMassDrift,sources:values.sources,alignment:values.alignment,hiddenSpinorMass:values.hiddenSpinorMass,residual:values.residual,densityChange:values.densityChange,currentMagnitude:values.currentMagnitude}:{}),
    ...(c36?{transport:values.transport,transportResidual:values.transportResidual,canonicalMomentum:values.canonicalMomentum,meanMechanicalCurrent:values.meanMechanicalCurrent}:{})};
  if(history.at(-1)?.step===completed)history[history.length-1]=snapshot;else history.push(snapshot);
  lastSample=performance.now();
  $('metrics').replaceChildren(...labels.map((label,i)=>{
    const row=document.createElement('tr');row.insertCell().textContent=c28&&i===2?'M₃ · Dispersive fluid':label;
    row.insertCell().textContent=[...masses,energy][i].toPrecision(7);row.insertCell().textContent=[...drift,energyDrift][i]?.toExponential(2)??'—';return row;
  }));
  $('massChangeHeading').textContent=c28?'Relative change':'Relative drift';
  if(c28||h30) {
    const row=$('metrics').insertRow(3);row.insertCell().textContent=c28?'Total mass':'M₁ + M₃ · Scalar mass';
    row.insertCell().textContent=(c28?totalMass:scalarMass).toPrecision(7);row.insertCell().textContent=(c28?totalMassDrift:scalarMassDrift).toExponential(2);
  }
  $('spectral').replaceChildren(...entries([
    ['Kinetic energy',kinetic.toPrecision(6)],['Local energy',potential.toPrecision(6)],
    ...(h30||c44p?[[c44p?'Substrate spin–orbit energy':'Spin–orbit energy',soc.toPrecision(6)]]:[]),
    ...(c36?[
      ['Transport energy correction',values.transport.toExponential(3)],['Transport midpoint residual',values.transportResidual.toExponential(3)],
      ['Canonical momentum (x, y)',values.canonicalMomentum.map(x=>x.toExponential(2)).join(', ')],
      ['Mean mechanical current (x, y)',values.meanMechanicalCurrent.map(x=>x.toExponential(2)).join(', ')]]:[]),
    ...(c28?[
      ...values.sources.map((v,i)=>[['∫ Transfer A','∫ Transfer B','∫ Scalar transfer'][i],v.toExponential(3)]),
      ['Mass-weighted alignment',masses[1]>0?values.alignment.toFixed(5):'—'],
      ['Spinor mass below visibility cutoff',values.hiddenSpinorMass.toExponential(3)],
      ['∫ Current magnitude · all fluids',values.currentMagnitude.toExponential(3)],
      ['Density change since prior sample',values.densityChange.map(v=>v.toExponential(2)).join(' / ')],
      ['Midpoint probe residual',values.residual.toExponential(3)+(values.residual>5e-6?' · reduce Δt':'')]]:[]),
    ['Kinetic energy at ≥ ¾ Nyquist',(100*tail).toPrecision(3)+'%'],['Diagnostics at step',completed.toLocaleString()],
  ]));
  $('spectral').title='Modes with either coordinate at or above three quarters of its Nyquist wave number.';
}
function entries(pairs) {
  return pairs.flatMap(([label,value])=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=value;return[dt,dd];});
}
function inspect(step=completed) {
  if(!position||!simulation){$('position').textContent='Select a cell on the field.';$('inspection').replaceChildren();return;}
  const [x,y]=position,{grid,length}=parameters;
  const wave=simulation.read(x,y,1,1),cell=coefficients(wave,parameters),variation=simulation.readGeneVariation(x,y);
  const physicalX=x*length/grid,physicalY=y*length/grid;
  $('position').textContent=`x ${physicalX.toFixed(2)} · y ${physicalY.toFixed(2)} · step ${step}`;
  const show=value=>value.toPrecision(5);
  const h30=parameters.architecture==='h30',c28=isConversion(parameters.architecture),c36=parameters.architecture==='c36',c44p=parameters.architecture==='c44p';
  const names=architectureNames[parameters.architecture],z0=c44p?6:2;
  const couplingNames=['G₁₂','G₁₃','G₂₃','Gc',...(c44p?['Gap₁','Rot₁','Gap₃','Rot₃']:['G∥','G⊥'])];
  const values=[
    ...cell.rho.map((value,i)=>[['ρ₁','n','ρ₃'][i],show(value)]),
    ...cell.theta.map((value,i)=>[names[i],cell.rho[1]>1e-8?show(value):'—']),
    ...(parameters.architecture!=='a6'?[]:[['A change per unit distance',variation?show(variation.a):'—'],['B change per unit distance',variation?show(variation.b):'—']]),
    [h30?'Neural gene change per unit distance':'All-gene change per unit distance',variation?show(h30?variation.a:variation.all):'—'],
    ...(h30?[['Motility change per unit distance',variation?show(variation.b):'—']]:[]),
    ['Neighbors used for variation',variation?`${variation.neighbors} / 4`:'—'],
    ...cell.coupling.map((value,i)=>[couplingNames[i],show(value)]),
    ['Genetic V₁',show(cell.genetic[0])],['Genetic V₃',show(cell.genetic[1])],['Interaction energy',show(cell.W)],
  ];
  if(parameters.architecture!=='a6') values.push(['Genome norm',show(Math.hypot(...cell.theta))],
    ['Reference fraction',cell.rho[1]>1e-8?show((wave[z0]**2+wave[z0+1]**2)/cell.rho[1]):'—'],['Internal coupling norm',show(Math.hypot(...cell.b))]);
  if(h30) values.push(['Coherence C',show(cell.C)],['Conversion T',show(cell.T)],['Scalar mass exchange',show(cell.exchange)],['Spinor potential α',show(cell.alpha)]);
  if(c28) {
    values.push(['Scalar mixing T',show(cell.T)],['Spinor potential α',show(cell.alpha)],
      ['Spinor alignment',cell.alignment===null?'—':show(cell.alignment)],['Tail alignment',cell.tailAlignment===null?'—':show(cell.tailAlignment)],
      ['Frequency shift moment D/n',cell.rho[1]>0?show(cell.DZ/cell.rho[1]):'—'],
      ...cell.sources.map((value,i)=>[['Pair transfer A','Pair transfer B','Scalar transfer'][i],show(value)]));
    for(const q of [[0.2,0.1,0.3],[0.8,0.1,0.3],[0.8,0.5,0.1]]) {
      const prediction=cell.rho[1]>1e-8?(c44p?c44pNetwork:c36?c36Network:interactionC28)(q,cell.theta,parameters,0).coupling.map(show).join(', '):'—';
      values.push([`Couplings at q = (${q.join(', ')})`,prediction]);
    }
  }
  const mode=Number($('view').value);
  if(c36&&mode>=30&&mode<=40) {
    const [xValue,yValue,,vector]=simulation.readTransport(x,y,mode);
    values.push([transportViews[mode-30],vector?`${show(xValue)}, ${show(yValue)}`:show(xValue)]);
  }
  if(c44p) {
    for(const [i,pol,gap,rot] of [[1,cell.pol1,cell.gap1,cell.rot1],[3,cell.pol3,cell.gap3,cell.rot3]]) {
      values.push([`Fluid ${i} polarization (x, y)`,pol.s.map(show).join(', ')],
        [`Fluid ${i} vector density`,show(pol.N)],[`Fluid ${i} internal rotation moment`,show(pol.C)],
        [`Fluid ${i} effective gap`,show(gap)],[`Fluid ${i} effective rotation`,show(rot)]);
    }
    if(mode===43||mode===44) {
      // Match the displayed centered-difference current, including polarization.
      // Only read neighbors when a current mode is selected and a cell is inspected.
      const first=mode===43,start=first?0:96,pol=first?cell.pol1:cell.pol3;
      const speed=first?parameters.spinSpeed1:parameters.spinSpeed3,d=first?parameters.d1:parameters.d3;
      const get=(a,b)=>simulation.read((a+grid)%grid,(b+grid)%grid,1,1);
      const lo=[get(x-1,y),get(x,y-1)],hi=[get(x+1,y),get(x,y+1)];
      const j=[0,1].map(axis=>{
        let v=0;
        for(let k=start;k<start+6;k+=2) v+=wave[k]*(hi[axis][k+1]-lo[axis][k+1])-wave[k+1]*(hi[axis][k]-lo[axis][k]);
        return d*grid/(2*length)*v+speed*pol.s[axis];
      });
      values.push([polarizationViews[mode-41],j.map(show).join(', ')]);
    }
  }
  if(mode>=13&&mode<=16) {
    const component=Number($('phaseComponent').value);
    const offset=mode===13?0:mode===14?(c44p?96:wave.length-2):z0+2*component;
    const re=wave[offset],im=wave[offset+1],density=re*re+im*im,relative=mode===16;
    const refRe=relative?wave[z0]:1,refIm=relative?wave[z0+1]:0,referenceDensity=refRe*refRe+refIm*refIm;
    const angle=Math.atan2(im*refRe-re*refIm,re*refRe+im*refIm);
    const name=mode===13?(c44p?'Y₁[0]':'ψ₁'):mode===14?(c44p?'Y₃[0]':'ψ₃'):$('phaseComponent').selectedOptions[0].textContent;
    const label=relative?`Phase of ${name} relative to Z₀ (rad)`:`Phase of ${name} (rad)`;
    values.push([label,Math.min(density,referenceDensity)>phaseDensityFloor?show(angle):'—']);
  }
  if(parameters.architecture!=='a6') {
    const k=Number($('selectedGene').value),genes=h30||c28?28:24,outputBias=h30||c28?24:21;
    const extraWeights=c44p?k>=28&&k<40:c36?k>=28&&k<34:false;
    const scale=!c36&&!c44p&&k>=genes?1:(k<9||(k>=12&&k<outputBias)||extraWeights)?parameters.weightGain*Math.sqrt(genes/3):parameters.biasGain*Math.sqrt(genes);
    values.push(['Selected gene',names[k]],['Effective value',cell.rho[1]>1e-8?show(cell.theta[k]*scale):'—']);
  }
  $('inspection').replaceChildren(...entries(values));
  return [['Grid cell',`${x}, ${y}`],['x',physicalX],['y',physicalY],['Step',step],['Time',step*parameters.dt],...values];
}
function clearCopyStatus(){clipboardRequest++;$('copyStatus').textContent='';}
async function copyInspection(rows) {
  const request=++clipboardRequest,status=$('copyStatus');
  if(!navigator.clipboard?.writeText){status.textContent='Clipboard unavailable in this browser context.';return;}
  status.textContent='Copying…';
  try{await navigator.clipboard.writeText(rows.map(([label,value])=>`${label}\t${value}`).join('\n'));if(request===clipboardRequest)status.textContent='Cell copied';}
  catch{if(request===clipboardRequest)status.textContent='Couldn’t copy. Check clipboard permissions.';}
}
function refresh() {
  if(!simulation||lost||fence)return;
  const mode=Number($('view').value);
  $('legend').textContent=legends[mode];
  $('legend').title=mode>=10&&mode<=12?'Compares the decoded genes with adjacent cells. Both cells need spinor density of at least 0.08.':'';
  $('phaseLegend').hidden=(mode<13||mode>16)&&mode!==22&&!(mode>=41&&mode<=44);
  const meanDensity=initial.masses.map(mass=>mass/parameters.length**2);
  simulation.render({mode,exposure:Number($('exposure').value),tone:Number($('tone').value),meanDensity,
    phaseComponent:Number($('phaseComponent').value),geneIndex:Number($('selectedGene').value),colorSensitivity:Number($('colorSensitivity').value)});
  $('time').textContent=(completed*parameters.dt).toFixed(4);$('stepCount').textContent=completed.toLocaleString();redraw=false;
}
function submit(count) {
  const gl=simulation.gl;simulation.step(count);submitted=completed+count;
  fence=gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);if(!fence)throw new Error('WebGL could not synchronize the simulation step.');gl.flush();updateTransport();
}
function frame() {
  try {
    if(simulation&&!lost) {
      if(fence) {
        const gl=simulation.gl,result=gl.clientWaitSync(fence,0,0);
        if(result!==gl.TIMEOUT_EXPIRED) {
          gl.deleteSync(fence);fence=null;
          if(result===gl.WAIT_FAILED)throw new Error('WebGL could not complete the simulation batch.');
          if(running){performanceSteps+=submitted-completed;performanceFrames++;}
          completed=submitted;redraw=true;updateTransport();
        }
      }
      if(!fence) {
        if(sampleRequested||(running&&performance.now()-lastSample>1250)) {
          sampleRequested=false;const values=simulation.diagnostics();if(!finite(values))throw new Error('Nonfinite numerical diagnostics. Reset the simulation to continue.');record(values);inspectRequested=true;
        }
        if(inspectRequested){inspectRequested=false;inspect();}
        if(redraw)refresh();
        if(running)submit(Math.max(1,Math.min(64,Math.trunc($('batch').valueAsNumber)||1)));
      }
      const elapsed=performance.now()-performanceStart;
      if(running&&elapsed>=1000){$('performance').textContent=`${(1000*performanceFrames/elapsed).toFixed(1)} FPS · ${(1000*performanceSteps/elapsed).toFixed(1)} steps/s`;performanceStart=performance.now();performanceFrames=performanceSteps=0;}
    }
  }catch(error){showError(error);}
  requestAnimationFrame(frame);
}
function selectCell(x,y,copy=false) {
  const {grid}=parameters;position=[(x+grid)%grid,(y+grid)%grid];
  $('marker').hidden=false;$('marker').style.left=`${100*(position[0]+0.5)/grid}%`;$('marker').style.top=`${100*(1-(position[1]+0.5)/grid)}%`;
  if(copy)copyInspection(inspect(fence?submitted:completed));else if(!fence)inspect();
}
function download(extension,mime,body) {
  const url=URL.createObjectURL(new Blob([body],{type:mime})),link=document.createElement('a');link.href=url;link.download=`spinor-nls-${parameters.seed}-${parameters.mode}.${extension}`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('settings').addEventListener('submit',event=>{event.preventDefault();reset();});
$('settings').addEventListener('change',event=>{
  if(event.target.id==='preset')presetControls();
  if(event.target.id==='architecture') {
    const architecture=$('architecture').value,selected=architectureDefaults[architecture];
    if(isConversion(architecture)) {
      if(!isConversion(settingsArchitecture))legacyPhysical={values:numericalSettingIds.map(id=>$(id).value),batch:$('batch').value,phases:$('relativePhases').checked,preset:$('preset').value};
      loadArchitectureDefaults(architecture);
    }else if(isConversion(settingsArchitecture)&&legacyPhysical) {
      numericalSettingIds.forEach((id,i)=>{$(id).value=legacyPhysical.values[i];});$('batch').value=legacyPhysical.batch;$('relativePhases').checked=legacyPhysical.phases;$('preset').value=legacyPhysical.preset;presetControls();resetPerformance();
    }
    settingsArchitecture=architecture;$('grid').value=selected.grid;$('dt').value=selected.dt;presetControls();
  }
  if(event.target.id!=='batch')$('pending').hidden=false;
});
function loadArchitectureDefaults(architecture) {
  const p=architectureDefaults[architecture];
  for(const id of numericalSettingIds)if(Object.hasOwn(p,id))$(id).value=p[id];
  $('grid').value=p.grid;$('batch').value=p.batch??1;$('relativePhases').checked=p.relativePhases;$('transportChiral').checked=p.transportChiral??true;$('preset').value=p.mode??'dynamic';
  if(architecture==='h30')$('conversion').value=p.conversion;
  presetControls();resetPerformance();$('pending').hidden=false;
}
$('restoreArchitecture').addEventListener('click',()=>loadArchitectureDefaults($('architecture').value));
function configureArchitectureViews(architecture) {
  const names=architectureNames[architecture],dense=architecture!=='a6',h30=architecture==='h30';
  $('selectedGene').replaceChildren(...names.map((name,i)=>new Option(name,i)));
  $('phaseComponent').replaceChildren(...Array.from({length:names.length+1},(_,i)=>{const option=document.createElement('option');option.value=i;option.textContent=`Z${i}`;option.selected=i===1;return option;}));
  for(const value of ['4','5','10','11'])$('view').querySelector(`option[value="${value}"]`).disabled=dense;
  $('view').querySelector('option[value="17"]').disabled=!dense;
  $('view').querySelector('option[value="12"]').textContent=h30?'Neural gene variation':'All gene variation';
  $('h30Views').hidden=!h30;$('h30Views').disabled=!h30;
  const c28=isConversion(architecture),c36=architecture==='c36',c44p=architecture==='c44p',mode=Number($('view').value);
  $('c28Views').hidden=!c28;$('c28Views').disabled=!c28;
  transportOptions.hidden=transportOptions.disabled=!c36;polarizationOptions.hidden=polarizationOptions.disabled=!c44p;
  $('view').querySelector('option[value="13"]').textContent=c44p?'Fluid 1 scalar component phase (Y₁[0])':'Family 1 phase (ψ₁)';
  $('view').querySelector('option[value="14"]').textContent=c44p?'Fluid 3 scalar component phase (Y₃[0])':'Family 3 phase (ψ₃)';
  if($('view').selectedOptions[0]?.disabled||(!h30&&mode>=19&&mode<=23)||(!c28&&mode>=24&&mode<=29)||(!c36&&mode>=30&&mode<=40)||(!c44p&&mode>=41))$('view').value='0';
  $('view').dispatchEvent(new Event('input'));
}
$('newSeed').addEventListener('click',()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0];$('pending').hidden=false;});
$('suggestDt').addEventListener('click',()=>{
  const inputs=['length','d1','d2','d3'].map($);if(!inputs.every(input=>input.reportValidity()))return;
  const spacing=$('length').valueAsNumber/Number($('grid').value),dispersion=Math.max(...inputs.slice(1).map(input=>input.valueAsNumber));
  const estimate=Math.min(0.01,0.16*spacing*spacing/dispersion);
  if(!Number.isFinite(estimate)||estimate<Number($('dt').min)){$('dtSuggestion').textContent='The suggested timestep is outside the supported input range.';return;}
  $('dt').value=Number(estimate.toPrecision(5));$('dtSuggestion').textContent=`Suggested Δt ${$('dt').value}. Starting estimate only. Reset to apply.`;$('pending').hidden=false;
});
$('run').addEventListener('click',()=>{running=!running;resetPerformance();if(!running)sampleRequested=true;updateTransport();});
$('batch').addEventListener('input',resetPerformance);
$('step').addEventListener('click',()=>{try{submit(1);sampleRequested=true;}catch(error){showError(error);}});
for(const id of ['tone','exposure'])$(id).addEventListener('input',()=>{redraw=true;});
$('view').addEventListener('input',()=>{
  const mode=Number($('view').value),component=$('phaseComponent');$('phaseControls').hidden=mode!==15&&mode!==16;$('geneControls').hidden=mode!==17;$('colorKeyControls').hidden=mode!==18;
  component.options[0].disabled=mode===16;if(mode===16&&component.value==='0')component.value='1';redraw=inspectRequested=true;
});
$('phaseComponent').addEventListener('input',()=>{redraw=inspectRequested=true;});
$('selectedGene').addEventListener('input',()=>{redraw=inspectRequested=true;});
$('colorSensitivity').addEventListener('input',()=>{redraw=true;});
$('copyOnClick').addEventListener('change',clearCopyStatus);
canvas.addEventListener('pointerdown',event=>{
  if(!simulation||lost||event.button!==0||!event.isPrimary)return;
  const rect=canvas.getBoundingClientRect(),grid=parameters.grid;
  const x=Math.min(grid-1,Math.floor(grid*(event.clientX-rect.left)/rect.width)),y=grid-1-Math.min(grid-1,Math.floor(grid*(event.clientY-rect.top)/rect.height));selectCell(x,y,$('copyOnClick').checked);
});
canvas.addEventListener('keydown',event=>{
  const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,-1],ArrowUp:[0,1]}[event.key];if(!delta||!simulation||lost)return;event.preventDefault();const [x,y]=position??[parameters.grid/2,parameters.grid/2];selectCell(x+delta[0],y+delta[1]);
});
canvas.addEventListener('webglcontextlost',event=>{event.preventDefault();lost=true;fence=null;showError(new Error('WebGL context lost. Reset is available when the device restores the context.'));});
canvas.addEventListener('webglcontextrestored',()=>{lost=false;simulation=null;reset();});
$('json').addEventListener('click',()=>download('json','application/json',JSON.stringify({model:'spinor-nls-a6',parameters,diagnostics:history},null,2)));
$('csv').addEventListener('click',()=>{
  const h30=parameters.architecture==='h30',c28=isConversion(parameters.architecture),c36=parameters.architecture==='c36',c44p=parameters.architecture==='c44p';
  const header='step,time,mass1,mass2,mass3,energy,potential,kinetic,kinetic_tail_fraction,relative_mass1,relative_mass2,relative_mass3,relative_energy'
    +(h30?',soc_energy,scalar_mass,relative_scalar_mass':'')+(c44p?',soc_energy':'')
    +(c28?',total_mass,relative_total_mass,transfer_a,transfer_b,scalar_transfer,alignment,hidden_spinor_mass,midpoint_residual,current_magnitude,density_change1,density_change2,density_change3':'')
    +(c36?',transport_energy,transport_residual,canonical_px,canonical_py,mean_mechanical_jx,mean_mechanical_jy':'');
  const rows=history.map(v=>[v.step,v.time,...v.masses,v.energy,v.potential,v.kinetic,v.tail,...v.drift,v.energyDrift,
    ...(h30?[v.soc,v.scalarMass,v.scalarMassDrift]:[]),...(c44p?[v.soc]:[]),
    ...(c28?[v.totalMass,v.totalMassDrift,...v.sources,v.alignment,v.hiddenSpinorMass,v.residual,v.currentMagnitude,...v.densityChange]:[]),
    ...(c36?[v.transport,v.transportResidual,...v.canonicalMomentum,...v.meanMechanicalCurrent]:[])].join(','));
  download('csv','text/csv',[header,...rows].join('\n'));
});
new ResizeObserver(()=>{const width=Math.max(1,Math.round(canvas.clientWidth*Math.min(devicePixelRatio,2)));if(canvas.width!==width||canvas.height!==width){canvas.width=canvas.height=width;redraw=true;}}).observe(canvas);
presetControls();reset();requestAnimationFrame(frame);
