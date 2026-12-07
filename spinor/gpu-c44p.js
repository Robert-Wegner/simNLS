import { modelShape } from './model.js';
import { display, geneVariation, physicalDiagnostic, reduce, solverShaders, spectralDiagnostic, vertex } from './shaders.js';
import { h24Shader } from './h24-shaders.js';
import { h30Shader } from './h30-shaders.js';
import { c28Shader, c36LocalShape, c28TransferDiagnostic, c28ResidualDiagnostic, c28DensityDiagnostic, c28ActivityDiagnostic } from './c28-shaders.js';
import { transportCache, transportUpdate, transportResidual, transportDiagnostic, transportDisplay, transportInspector } from './c36-shaders.js';
import { c44pSolverShaders, c44pDisplay, c44pGeneVariation, c44pPhysicalDiagnostic,
  c44pSpectralDiagnostic, c44pTransferDiagnostic, c44pResidualDiagnostic,
  c44pDensityDiagnostic, c44pActivityDiagnostic } from './c44p-shaders.js';

export class SpinorGPU {
  constructor(canvas, params, state) {
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
    if (!gl || !gl.getExtension('EXT_color_buffer_float')) {
      throw new Error('This device needs WebGL2 and renderable float textures (EXT_color_buffer_float).');
    }
    this.gl = gl;
    this.params = params;
    this.shape = modelShape(params);
    const layers = this.shape.layers;
    this.isC36 = params.architecture === 'c36';
    this.isC44P = params.architecture === 'c44p';
    this.hasConversionDiagnostics = params.architecture === 'c28' || this.isC36 || this.isC44P;
    this.layers = layers;
    this.grid = params.grid;
    this.resources = [];
    this.programs = new Map();
    this.targets = [];
    const batchSize = Math.min(layers, gl.getParameter(gl.MAX_DRAW_BUFFERS), gl.getParameter(gl.MAX_COLOR_ATTACHMENTS));
    if (this.grid > gl.getParameter(gl.MAX_TEXTURE_SIZE) || gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS) < layers
        || gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) < (this.isC36 ? 3 : 2)) {
      throw new Error('The WebGL2 device does not support this simulation texture layout.');
    }
    try {
      for (let base = 0; base < layers; base += batchSize) {
        this.targets.push({ base, count: Math.min(batchSize, layers - base) });
      }
      for (const count of new Set(this.targets.map(batch => batch.count))) {
        const shaders = solverShaders(count);
        if (this.isC44P) Object.assign(shaders, c44pSolverShaders(count));
        for (const [name, source] of Object.entries(shaders)) this.compile(name + count, source);
        if (this.isC36) this.compile('transportUpdate'+count,transportUpdate(count));
      }
      this.compile('display', this.isC44P ? c44pDisplay : display);
      this.compile('geneVariation', this.isC44P ? c44pGeneVariation : geneVariation);
      this.compile('physical', this.isC44P ? c44pPhysicalDiagnostic : physicalDiagnostic);
      this.compile('spectral', this.isC44P ? c44pSpectralDiagnostic : spectralDiagnostic);
      this.compile('reduce', reduce);
      if (this.hasConversionDiagnostics) {
        this.compile('c28Transfer', this.isC44P ? c44pTransferDiagnostic : c28TransferDiagnostic);
        this.compile('c28Residual', this.isC44P ? c44pResidualDiagnostic : c28ResidualDiagnostic);
        this.compile('c28Density', this.isC44P ? c44pDensityDiagnostic : c28DensityDiagnostic);
        this.compile('c28Activity', this.isC44P ? c44pActivityDiagnostic : c28ActivityDiagnostic);
        this.compile('reduceResidual', reduce.replace(
          '  result = texelFetch(previous, at, 0) + texelFetch(previous, at+ivec2(1,0), 0)',
          `  float maximum = max(max(texelFetch(previous,at,0).x,texelFetch(previous,at+ivec2(1,0),0).x),
    max(texelFetch(previous,at+ivec2(0,1),0).x,texelFetch(previous,at+ivec2(1,1),0).x));
  result = texelFetch(previous, at, 0) + texelFetch(previous, at+ivec2(1,0), 0)`)
          .replace('at+ivec2(1,1), 0);','at+ivec2(1,1), 0);\n  result.x = maximum;'));
      }
      if (this.isC36) {
        for (const [name,fragment] of Object.entries({ transportCache,transportResidual,transportDiagnostic,transportDisplay,transportInspector })) {
          this.compile(name,fragment);
        }
      }
      this.twiddles = this.texture(gl.TEXTURE_2D);
      const weights = new Float32Array(this.grid * 2);
      for (let k = 0; k < this.grid; k++) {
        const angle = 2 * Math.PI * k / this.grid;
        weights[2 * k] = Math.cos(angle);
        weights[2 * k + 1] = Math.sin(angle);
      }
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RG32F, this.grid, 1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.grid, 1, gl.RG, gl.FLOAT, weights);
      this.kineticPhases = Array.from({ length: 2 }, () => {
        const tex = this.texture(gl.TEXTURE_2D_ARRAY);
        gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA32F, this.grid, this.grid, this.isC44P ? 3 : 2);
        return { tex, key: null };
      });
      this.current = this.bank();
      this.spare = this.bank();
      this.spectrum = this.bank();
      this.hasSpectrum = false;
      this.reduction = [];
      for (let size = this.grid; size >= 1; size /= 2) {
        const tex = this.texture(gl.TEXTURE_2D);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, size, size);
        this.reduction.push({ tex, size, fbo: this.framebuffer(1, () => {
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        }) });
      }
      this.readTarget = this.keep('Framebuffer', gl.createFramebuffer());
      if (this.hasConversionDiagnostics) {
        this.previousDensity = this.gridTexture();
        this.hasPreviousDensity = false;
      }
      if (this.isC36) this.transportFields = this.gridTexture();
      gl.disable(gl.BLEND);
      this.upload(state);
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  keep(kind, resource) {
    if (!resource) throw new Error('WebGL could not allocate a ' + kind.toLowerCase());
    this.resources.push([kind, resource]);
    return resource;
  }

  dispose() {
    for (const [kind, resource] of this.resources.reverse()) this.gl['delete' + kind](resource);
    this.resources.length = 0;
  }

  compile(name, fragment) {
    const gl = this.gl;
    if (this.params.architecture === 'h24') fragment = h24Shader(fragment);
    if (this.params.architecture === 'h30') fragment = h30Shader(fragment);
    if (this.params.architecture === 'c28' && !name.startsWith('c28')) fragment = c28Shader(fragment);
    if (this.isC36 && !name.startsWith('transport')) {
      fragment = c36LocalShape(name.startsWith('c28') ? fragment : c28Shader(fragment));
      if (name === 'spectral') fragment = fragment.replace('uniform float scale;','uniform float scale, momentumScale;')
        .replace('  result = vec4(energy,',`  float massPower=dot(u.first,u.first)+dot(u.third,u.third)+spinorDensity(u);
  vec2 momentum=momentumScale*k*massPower;
  result = vec4(energy,`).replace('? energy : 0.0, 0, 0);','? energy : 0.0, momentum);');
    }
    const build = (type, source) => {
      const shader = this.keep('Shader', gl.createShader(type));
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(name + ' shader\n' + gl.getShaderInfoLog(shader));
      return shader;
    };
    const program = this.keep('Program', gl.createProgram());
    gl.attachShader(program, build(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, build(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(name + ' program\n' + gl.getProgramInfoLog(program));
    this.programs.set(name, { program, uniforms: new Map() });
  }

  texture(target) {
    const gl = this.gl;
    const tex = this.keep('Texture', gl.createTexture());
    gl.bindTexture(target, tex);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return tex;
  }

  framebuffer(count, attach) {
    const gl = this.gl;
    const fbo = this.keep('Framebuffer', gl.createFramebuffer());
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const outputs = Array.from({ length: count }, (_, i) => gl.COLOR_ATTACHMENT0 + i);
    outputs.forEach(attach);
    gl.drawBuffers(outputs);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error('WebGL could not create a complete RGBA32F framebuffer.');
    }
    return fbo;
  }

  bank() {
    const gl = this.gl;
    const layers = this.layers;
    const tex = this.texture(gl.TEXTURE_2D_ARRAY);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA32F, this.grid, this.grid, layers);
    const fbos = this.targets.map(({ base, count }) => this.framebuffer(count, (attachment, i) => {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, attachment, tex, 0, base + i);
    }));
    return { tex, fbos };
  }

  gridTexture() {
    const gl=this.gl, tex=this.texture(gl.TEXTURE_2D);
    gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32F,this.grid,this.grid);
    const fbo=this.framebuffer(1,()=>gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0));
    return { tex,fbo };
  }

  upload(state) {
    const gl = this.gl;
    const { stride, layers } = this.shape;
    const size = this.grid ** 2;
    if (state.length !== size * stride) throw new Error('Wave data does not match the grid.');
    const packed = new Float32Array(size * 4 * layers);
    for (let layer = 0; layer < layers; layer++) {
      const channels = layer === layers - 1 ? 2 : 4;
      for (let cell = 0; cell < size; cell++) {
        for (let j = 0; j < channels; j++) packed[(layer * size + cell) * 4 + j] = state[cell * stride + layer * 4 + j];
      }
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.current.tex);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, this.grid, this.grid, layers, gl.RGBA, gl.FLOAT, packed);
    this.hasSpectrum = false;
    this.hasPreviousDensity = false;
    this.lastTransportResidual = 0;
  }

  use(name) {
    this.active = this.programs.get(name);
    this.gl.useProgram(this.active.program);
  }

  set(name, type, value) {
    const { program, uniforms } = this.active;
    const gl = this.gl;
    if (!uniforms.has(name)) uniforms.set(name, gl.getUniformLocation(program, name));
    const location = uniforms.get(name);
    if (location !== null) gl['uniform' + type](location, value);
  }

  bind(name, unit, tex, target = this.gl.TEXTURE_2D_ARRAY) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(target, tex);
    this.set(name, '1i', unit);
  }

  physicsUniforms() {
    const p = this.params;
    this.set('referenceDensity', '3fv', [p.r1, p.r2, p.r3]);
    this.set('baseline', '4fv', [p.a1, p.b1, p.a2, p.a3]);
    this.set('saturation', '1f', p.s3);
    this.set('strength', '1f', p.lambda);
    this.set('gain', '1f', p.gain);
    this.set('center', '1f', p.center);
    this.set('weightGain', '1f', p.weightGain);
    this.set('biasGain', '1f', p.biasGain);
    this.set('eta', '1f', p.eta);
    this.set('constantConversion', '1i', Number(p.conversion === 'constant'));
    if (this.hasConversionDiagnostics) {
      for (const name of ['eta0','etaG','mu','zetaA','zetaB','epsilon2','epsilon3']) this.set(name,'1f',p[name]);
      this.set('midpointIterations','1i',p.midpointIterations);
    }
    if (this.isC44P) {
      for (const name of ['spinGap1','spinGap3','spinGapGain1','spinGapGain3','spinRotationGain1','spinRotationGain3']) this.set(name,'1f',p[name]);
    }
    this.set('fixedGenome', '1i', Number(Boolean(p.fixed)));
    if (p.fixed) this.set('fixedGenes[0]', '1fv', p.fixed);
  }

  // C44P physical current includes the spinorial contribution as well as dispersion.
  currentUniforms() {
    const {d1,d2,d3,length,spinSpeed1,spinSpeed3} = this.params;
    this.set('grid','1i',this.grid);
    this.set('currentScale','3fv',[d1,d2,d3].map(d=>d*this.grid/(2*length)));
    if (this.isC44P) {
      this.set('spinSpeed1','1f',spinSpeed1);
      this.set('spinSpeed3','1f',spinSpeed3);
    }
  }

  dispersionUniforms(scale) {
    const p = this.params;
    this.set('grid', '1i', this.grid);
    this.set('dispersion', '3fv', [p.d1, p.d2, p.d3]);
    this.set('scale', '1f', scale * (2 * Math.PI / p.length) ** 2);
  }

  draw(fbo, width, height = width) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, width, height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  packed(name, input, output, setup) {
    this.targets.forEach(({ base, count }, i) => {
      this.use(name + count);
      this.bind('source', 0, input.tex);
      this.set('baseLayer', '1i', base);
      setup();
      this.draw(output.fbos[i], this.grid);
    });
  }

  exchange(name, setup) {
    this.packed(name, this.current, this.spare, setup);
    [this.current, this.spare] = [this.spare, this.current];
  }

  fft(inverse = false) {
    this.hasSpectrum = false;
    this.exchange('reverse', () => this.set('bits', '1i', Math.log2(this.grid)));
    this.butterflies(inverse);
  }

  butterflies(inverse) {
    for (let axis = 0; axis < 2; axis++) {
      for (let half = 1; half < this.grid; half *= 2) {
        this.exchange('butterfly', () => {
          this.bind('twiddles', 1, this.twiddles, this.gl.TEXTURE_2D);
          this.set('axis', '1i', axis);
          this.set('halfBlock', '1i', half);
          this.set('twiddleStride', '1i', this.grid / (half * 2));
          this.set('direction', '1f', inverse ? 1 : -1);
          this.set('normalization', '1f', inverse && axis === 1 && half * 2 === this.grid ? this.grid ** -2 : 1);
        });
      }
    }
  }

  kinetic(duration, reuse = false, retain = false) {
    const tex = this.phaseTexture(duration);
    if (!reuse || !this.hasSpectrum) this.fft();
    const source = reuse && this.hasSpectrum ? this.spectrum : this.current;
    this.packed('kinetic', source, this.spare, () => {
      this.bind('phases', 1, tex);
      this.set('socGrid', '1i', this.grid);
    });
    [this.current, this.spare] = [this.spare, this.current];
    this.hasSpectrum = false;
    if (retain) {
      // Preserve the transformed state for the next kinetic step and diagnostics.
      this.packed('reverse', this.current, this.spare, () => this.set('bits', '1i', Math.log2(this.grid)));
      [this.spectrum, this.current, this.spare] = [this.current, this.spare, this.spectrum];
      this.butterflies(true);
      this.hasSpectrum = true;
    } else {
      this.fft(true);
    }
  }

  phaseTexture(duration) {
    const gl = this.gl;
    const { d1, d2, d3, length, nu = 0, spinSpeed1 = 0, spinSpeed3 = 0 } = this.params;
    const key = [duration, d1, d2, d3, length, nu, ...(this.isC44P ? [spinSpeed1,spinSpeed3] : [])].join(',');
    const hit = this.kineticPhases.findIndex(slot => slot.key === key);
    if (hit >= 0) {
      const [slot] = this.kineticPhases.splice(hit, 1);
      this.kineticPhases.push(slot);
      return slot.tex;
    }
    const slot = this.kineticPhases.shift();
    const n = this.grid, planeSize = 4 * n * n;
    const phaseLayers = this.isC44P ? 3 : 2;
    const values = new Float32Array(phaseLayers * planeSize);
    const scale = -duration / 2 * (2 * Math.PI / length) ** 2;
    for (let y = 0; y < n; y++) {
      const ky = y < n / 2 ? y : y - n;
      for (let x = 0; x < n; x++) {
        const kx = x < n / 2 ? x : x - n;
        const angle = scale * (kx * kx + ky * ky);
        const i = 4 * (y * n + x);
        values[i] = Math.cos(d1 * angle);
        values[i + 1] = Math.sin(d1 * angle);
        values[i + 2] = Math.cos(d2 * angle);
        values[i + 3] = Math.sin(d2 * angle);
        values[planeSize + i] = Math.cos(d3 * angle);
        values[planeSize + i + 1] = Math.sin(d3 * angle);
        if (this.isC44P) {
          // Third plane: (cos(c1|k|t), sin(c1|k|t), cos(c3|k|t), sin(c3|k|t)).
          // The shader supplies -i in the analytic polarization propagator.
          const a = duration * 2 * Math.PI / length * Math.hypot(kx,ky);
          values[2*planeSize+i] = Math.cos(spinSpeed1*a);
          values[2*planeSize+i+1] = Math.sin(spinSpeed1*a);
          values[2*planeSize+i+2] = Math.cos(spinSpeed3*a);
          values[2*planeSize+i+3] = Math.sin(spinSpeed3*a);
        } else if (nu !== 0) {
          const socAngle = duration*nu*2*Math.PI/length * Math.hypot(kx,ky);
          values[planeSize+i+2] = -2*Math.sin(socAngle/2)**2;
          values[planeSize+i+3] = Math.sin(socAngle);
        }
      }
    }
    gl.activeTexture(gl.TEXTURE0 + 1);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, slot.tex);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, n, n, phaseLayers, gl.RGBA, gl.FLOAT, values);
    slot.key = key;
    this.kineticPhases.push(slot);
    return slot.tex;
  }

  local(duration) {
    this.hasSpectrum = false;
    this.exchange('local', () => {
      this.physicsUniforms();
      this.set('duration', '1f', duration);
    });
  }

  step(count = 1) {
    const h = this.params.dt;
    // Only C36 requires a spatial nonlinear transport substep.
    const active = this.isC36 && this.params.transportStrength !== 0;
    if (active) {
      this.allocateTransport();
      this.packed('reverse',this.current,this.transportBackup,()=>this.set('bits','1i',0));
    }
    this.lastTransportResidual = 0;
    try {
      this.kinetic(h / 2, true);
      for (let i = 0; i < count; i++) {
        if (active) this.transport(h/2);
        this.local(h);
        if (active) this.transport(h/2);
        const last = i === count - 1;
        this.kinetic(last ? h / 2 : h, false, last);
      }
    } catch (error) {
      if (active) {
        [this.current,this.transportBackup]=[this.transportBackup,this.current];
        this.hasSpectrum=false;
      }
      throw error;
    }
  }

  allocateTransport() {
    if (this.transportStages) return;
    this.transportBackup=this.bank();
    this.transportStages=[this.bank(),this.bank()];
  }

  transportUniforms() {
    const p=this.params;
    this.physicsUniforms();
    this.set('grid','1i',this.grid);
    this.set('inverse2h','1f',this.grid/(2*p.length));
    this.set('dispersion','3fv',[p.d1,p.d2,p.d3]);
    for (const name of ['transportStrength','transportLength','transport3Ratio']) this.set(name,'1f',p[name]);
    this.set('transportChiral','1i',Number(p.transportChiral));
  }

  buildTransportCache(bank) {
    this.use('transportCache');
    this.bind('source',0,bank.tex);
    this.transportUniforms();
    this.draw(this.transportFields.fbo,this.grid);
  }

  bindTransportCache() {
    this.bind('transportCache',1,this.transportFields.tex,this.gl.TEXTURE_2D);
    this.transportUniforms();
  }

  transport(duration) {
    if (this.params.transportStrength === 0) return;
    this.allocateTransport();
    const original=this.current;
    let mid=original;
    const setup=time=>{
      this.bindTransportCache();
      this.bind('original',2,original.tex);
      this.set('duration','1f',time);
    };
    for (let iteration=0;iteration<this.params.transportMidpointIterations;iteration++) {
      const next=this.transportStages[iteration%2];
      this.buildTransportCache(mid);
      this.packed('transportUpdate',mid,next,()=>setup(duration/2));
      mid=next;
    }
    this.buildTransportCache(mid);
    const [residual]=this.reduceDiagnostic('transportResidual',mid,()=>setup(duration/2),'reduceResidual');
    this.lastTransportResidual=Math.max(this.lastTransportResidual,residual);
    if (!(residual<=1e-5)) throw new Error(`C36 transport midpoint residual ${residual.toExponential(3)} exceeds 1e-5. Reduce Δt or increase transport midpoint iterations.`);
    this.packed('transportUpdate',mid,this.spare,()=>setup(duration));
    [this.current,this.spare]=[this.spare,this.current];
    this.hasSpectrum=false;
  }

  render({ mode, exposure, tone, meanDensity, phaseComponent = 1, geneIndex = 0, colorSensitivity = 6 }) {
    const gl = this.gl;
    const width = gl.drawingBufferWidth, height = gl.drawingBufferHeight;
    if (this.isC36 && mode >= 30) {
      this.buildTransportCache(this.current);
      this.use('transportDisplay');
      this.bind('source',0,this.current.tex);
      this.bindTransportCache();
      this.set('viewport','2fv',[width,height]);
      this.set('mode','1i',mode);
      this.set('exposure','1f',exposure);
      this.draw(null,width,height);
      return;
    }
    const surface = this.reduction[0];
    if ((mode >= 10 && mode <= 12) || mode === 23) this.drawGeneVariation(surface, [0, 0]);
    this.use('display');
    this.bind('source', 0, this.current.tex);
    this.bind('variation', 1, surface.tex, gl.TEXTURE_2D);
    this.physicsUniforms();
    this.set('grid', '1i', this.grid);
    if (this.isC44P) this.currentUniforms();
    this.set('viewport', '2fv', [width, height]);
    this.set('mode', '1i', mode);
    this.set('tone', '1i', tone);
    this.set('phaseComponent', '1i', phaseComponent);
    this.set('geneIndex', '1i', geneIndex);
    this.set('exposure', '1f', exposure);
    this.set('colorSensitivity', '1f', colorSensitivity);
    this.set('meanDensity', '3fv', meanDensity);
    this.draw(null, width, height);
  }

  drawGeneVariation(target, origin) {
    this.use('geneVariation');
    this.bind('source', 0, this.current.tex);
    this.set('grid', '1i', this.grid);
    this.set('origin', '2iv', origin);
    this.set('inverseSpacing', '1f', this.grid / this.params.length);
    this.draw(target.fbo, target.size);
  }

  readGeneVariation(x, y) {
    const gl = this.gl;
    this.drawGeneVariation(this.reduction.at(-1), [x, y]);
    const cell = new Float32Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, cell);
    const [a, b, neighbors] = cell;
    return neighbors > 0 ? { a, b, all: Math.hypot(a, b) / Math.SQRT2, neighbors } : null;
  }

  reduceDiagnostic(name, bank, setup, reducer = 'reduce') {
    const gl = this.gl;
    this.use(name);
    this.bind('source', 0, bank.tex);
    setup();
    this.draw(this.reduction[0].fbo, this.grid);
    this.use(reducer);
    for (let i = 1; i < this.reduction.length; i++) {
      const { fbo, size } = this.reduction[i];
      this.bind('previous', 0, this.reduction[i - 1].tex, gl.TEXTURE_2D);
      this.draw(fbo, size);
    }
    const sums = new Float32Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, sums);
    return sums;
  }

  diagnostics() {
    const area = (this.params.length / this.grid) ** 2;
    const [m1, m2, m3, local] = this.reduceDiagnostic('physical', this.current, () => this.physicsUniforms());
    // Keep evolution buffers untouched by the diagnostic FFT and its rounding.
    if (!this.hasSpectrum) {
      const physical = this.current;
      this.packed('reverse', physical, this.spectrum, () => this.set('bits', '1i', Math.log2(this.grid)));
      this.current = this.spectrum;
      this.butterflies(false);
      this.spectrum = this.current;
      this.current = physical;
      this.hasSpectrum = true;
    }
    const [kinetic, tail, spectralZ, spectralW] = this.reduceDiagnostic('spectral', this.spectrum, () => {
      this.dispersionUniforms(0.5 * area / this.grid ** 2);
      const kScale = 2*Math.PI/this.params.length*area/this.grid**2;
      // C44P's spectral shader multiplies by each spin speed itself.
      this.set('socEnergyScale', '1f', (this.isC44P ? 1 : (this.params.nu ?? 0))*kScale);
      this.set('momentumScale','1f',kScale);
      if (this.isC44P) {
        this.set('spinSpeed1','1f',this.params.spinSpeed1);
        this.set('spinSpeed3','1f',this.params.spinSpeed3);
      }
    });
    const potential = area * local;
    let extra = {};
    if (this.hasConversionDiagnostics) {
      const [sA,sB,sc,alignment] = this.reduceDiagnostic('c28Transfer',this.current,() => this.physicsUniforms());
      const [residual,hiddenMass] = this.reduceDiagnostic('c28Residual',this.current,() => {
        this.physicsUniforms();
        this.set('duration','1f',this.params.dt);
      },'reduceResidual');
      extra = { sources:[area*sA,area*sB,area*sc], alignment:m2 > 0 ? alignment/m2 : 0,
        hiddenSpinorMass:area*hiddenMass, residual };
      if (!this.hasPreviousDensity) this.saveC28Density();
      const activity = this.reduceDiagnostic('c28Activity',this.current,() => {
        this.bind('previousDensity',1,this.previousDensity.tex,this.gl.TEXTURE_2D);
        this.currentUniforms();
      });
      const totalDensity = m1+m2+m3;
      extra.densityChange = Array.from(activity.subarray(0,3),v=>totalDensity > 0 ? v/(2*totalDensity) : 0);
      extra.currentMagnitude = area*activity[3];
      this.saveC28Density();
    }
    let transport=0;
    if (this.isC36) {
      this.buildTransportCache(this.current);
      const [correction,jx,jy]=this.reduceDiagnostic('transportDiagnostic',this.current,()=>this.bindTransportCache());
      transport=area*correction;
      extra={...extra,transport,transportResidual:this.lastTransportResidual,canonicalMomentum:[spectralZ,spectralW],
        meanMechanicalCurrent:[jx/this.grid**2,jy/this.grid**2]};
    }
    const soc=this.isC36 ? 0 : spectralZ;
    return { ...extra, masses: [area * m1, area * m2, area * m3], potential, kinetic,
      soc, energy: potential + kinetic + soc + transport, tail: kinetic ? tail / kinetic : 0 };
  }

  readTransport(x,y,mode) {
    this.buildTransportCache(this.current);
    this.use('transportInspector');
    this.bind('source',0,this.current.tex);
    this.bindTransportCache();
    this.set('origin','2iv',[x,y]);
    this.set('mode','1i',mode);
    this.draw(this.reduction.at(-1).fbo,1);
    const gl=this.gl, values=new Float32Array(4);
    gl.readPixels(0,0,1,1,gl.RGBA,gl.FLOAT,values);
    return values;
  }

  saveC28Density() {
    this.use('c28Density');
    this.bind('source',0,this.current.tex);
    this.draw(this.previousDensity.fbo,this.grid);
    this.hasPreviousDensity = true;
  }

  read(x = 0, y = 0, width = this.grid, height = this.grid) {
    const gl = this.gl;
    const { stride, layers } = this.shape;
    const data = new Float32Array(stride * width * height), packed = new Float32Array(4 * width * height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.readTarget);
    for (let layer = 0; layer < layers; layer++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.current.tex, 0, layer);
      gl.readPixels(x, y, width, height, gl.RGBA, gl.FLOAT, packed);
      const count = layer === layers - 1 ? 2 : 4;
      for (let cell = 0; cell < width * height; cell++) {
        for (let j = 0; j < count; j++) data[cell * stride + 4 * layer + j] = packed[4 * cell + j];
      }
    }
    return data;
  }
}
