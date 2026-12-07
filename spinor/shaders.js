export const preamble = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
precision highp sampler2D;
`;

export const phaseDensityFloor = 1e-8;

export const vertex = preamble + `
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0, 1);
}`;

export const wave = `
const float geneVisibilityDensity = 0.08;
struct Wave { vec2 first; vec2 z[7]; vec2 third; };
Wave loadWave(sampler2DArray source, ivec2 at) {
  Wave u;
  vec4 a = texelFetch(source, ivec3(at, 0), 0);
  u.first = a.xy;
  u.z[0] = a.zw;
  for (int i = 0; i < 3; i++) {
    a = texelFetch(source, ivec3(at, i + 1), 0);
    u.z[2*i+1] = a.xy;
    u.z[2*i+2] = a.zw;
  }
  u.third = texelFetch(source, ivec3(at, 4), 0).xy;
  return u;
}
vec4 packWave(Wave u, int layer) {
  if (layer == 0) return vec4(u.first, u.z[0]);
  if (layer == 4) return vec4(u.third, 0, 0);
  return vec4(u.z[2*layer-1], u.z[2*layer]);
}
vec2 multiply(vec2 a, vec2 b) {
  return vec2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
float spinorDensity(Wave u) {
  float n = 0.0;
  for (int i = 0; i < 7; i++) n += dot(u.z[i], u.z[i]);
  return n;
}
void decodeGenes(Wave u, float n, out float theta[6]) {
  // Normalize before taking products. Floating-point underflow at zero uses the vacuum convention.
  float amplitude = sqrt(n);
  vec2 ref = amplitude > 0.0 ? u.z[0] / amplitude : vec2(0);
  for (int k = 0; k < 6; k++) {
    theta[k] = amplitude > 0.0 ? 2.0 * dot(ref, u.z[k+1] / amplitude) : 0.0;
  }
}
`;

const complex = `
vec4 transformPair(vec4 values, vec2 a, vec2 b) {
  return vec4(multiply(values.xy, a), multiply(values.zw, b));
}
`;

export const physics = wave + `
uniform vec3 referenceDensity;
uniform vec4 baseline;
uniform float saturation, strength, gain, center;
uniform bool fixedGenome;
uniform float fixedGenes[6];
struct Local {
  vec3 rho;
  float theta[6];
  vec3 coupling;
  vec2 genetic;
  float W;
  float b[6];
  float alpha;
  vec2 scalarPotential;
};
Local coefficients(Wave u) {
  Local c;
  float n = spinorDensity(u);
  c.rho = vec3(dot(u.first, u.first), n, dot(u.third, u.third));
  decodeGenes(u, n, c.theta);
  float genes[6];
  for (int k = 0; k < 6; k++) genes[k] = fixedGenome ? fixedGenes[k] : c.theta[k];
  vec3 denom = referenceDensity + c.rho;
  vec3 q = c.rho / denom;
  vec3 slope = referenceDensity / (denom * denom);
  vec3 offset = q.zyx - center;
  vec3 bias = vec3(genes[0], genes[2], genes[4]);
  vec3 conditional = vec3(genes[1], genes[3], genes[5]);
  c.coupling = tanh(gain * (bias + conditional * offset));
  vec3 derivative = gain * (1.0 - c.coupling * c.coupling);
  vec3 weight = vec3(q.x, q.x*q.z, q.z);
  float F = dot(weight, c.coupling);
  vec3 dq = vec3(
    c.coupling.x + q.z*(derivative.z*conditional.z + c.coupling.y),
    weight.y*derivative.y*conditional.y,
    c.coupling.z + q.x*(derivative.x*conditional.x + c.coupling.y)
  );
  vec3 derivativeGenes = fixedGenome ? vec3(0) : strength * weight * derivative / denom.y;
  c.alpha = baseline.z * n + strength * slope.y * (F + q.y * dq.y);
  for (int k = 0; k < 3; k++) {
    c.b[2*k] = derivativeGenes[k];
    c.b[2*k+1] = derivativeGenes[k] * offset[k];
    c.alpha -= c.b[2*k]*c.theta[2*k] + c.b[2*k+1]*c.theta[2*k+1];
  }
  c.genetic = strength * q.y * slope.xz * dq.xz;
  c.scalarPotential = vec2(
    (-baseline.x + baseline.y*c.rho.x)*c.rho.x,
    -baseline.w*c.rho.z/(saturation + c.rho.z)
  ) + c.genetic;
  c.W = strength * q.y * F;
  return c;
}
`;

const advance = `
vec2 phase(float angle) {
  // Reduce to [-pi/4, pi/4] so short rotations remain unitary to float32 precision.
  float quadrant = roundEven(angle * 0.6366197723675814);
  float x = (angle - quadrant * 1.5707962512969971) - quadrant * 7.549789415861596e-8;
  float z = x*x;
  float re = 1.0 + z*(-0.5 + z*(1.0/24.0 + z*(-1.0/720.0 + z/40320.0)));
  float im = x * (1.0 + z*(-1.0/6.0 + z*(1.0/120.0 + z*(-1.0/5040.0 + z/362880.0))));
  int turn = int(mod(quadrant, 4.0));
  if (turn == 0) return vec2(re, im);
  if (turn == 1) return vec2(-im, re);
  if (turn == 2) return -vec2(re, im);
  return vec2(im, -re);
}
float sinc(float x) {
  float x2 = x*x;
  return abs(x) < 0.001 ? 1.0 - x2/6.0 + x2*x2/120.0 : phase(x).y/x;
}
vec2 minusI(vec2 z) { return vec2(z.y, -z.x); }
Wave frozenAdvance(Wave u, Local c, float h) {
  Wave result;
  vec2 dotBY = vec2(0);
  float r2 = 0.0;
  for (int k = 0; k < 6; k++) {
    dotBY += c.b[k] * u.z[k+1];
    r2 += c.b[k] * c.b[k];
  }
  float x = sqrt(r2) * h;
  float sincHalf = sinc(x/2.0);
  float m = h * sinc(x), v = h * sincHalf;
  float sineHalf = 0.5*x*sincHalf;
  vec2 spinPhase = phase(-h*c.alpha);
  result.first = multiply(u.first, phase(-h*c.scalarPotential.x));
  result.third = multiply(u.third, phase(-h*c.scalarPotential.y));
  result.z[0] = multiply((1.0-2.0*sineHalf*sineHalf)*u.z[0] + m*minusI(dotBY), spinPhase);
  vec2 shift = -0.5*v*v*dotBY + m*minusI(u.z[0]);
  for (int k = 0; k < 6; k++) result.z[k+1] = multiply(u.z[k+1] + c.b[k]*shift, spinPhase);
  return result;
}
`;

export function packedPass(count, body) {
  const outputs = Array.from({ length: count }, (_, i) => `layout(location=${i}) out vec4 target${i};`);
  const write = Array.from({ length: count }, (_, i) => `target${i} = valueAt(baseLayer + ${i});`);
  return preamble + `
uniform int baseLayer;
uniform sampler2DArray source;
${outputs.join('\n')}
${body}
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  prepare(at);
  ${write.join('\n  ')}
}`;
}

export function solverShaders(count) {
  return {
    reverse: packedPass(count, `
uniform int bits;
ivec2 location;
int reversed(int i) {
  int result = 0;
  for (int j = 0; j < bits; j++) result = (result << 1) | ((i >> j) & 1);
  return result;
}
void prepare(ivec2 at) { location = ivec2(reversed(at.x), reversed(at.y)); }
vec4 valueAt(int layer) { return texelFetch(source, ivec3(location, layer), 0); }
`),
    butterfly: packedPass(count, wave + complex + `
uniform sampler2D twiddles;
uniform int axis, halfBlock, twiddleStride;
uniform float direction, normalization;
ivec2 lower, upper;
vec2 factor;
void prepare(ivec2 at) {
  int i = axis == 0 ? at.x : at.y;
  int position = i % (halfBlock * 2);
  int k = position % halfBlock;
  ivec2 unit = axis == 0 ? ivec2(1,0) : ivec2(0,1);
  lower = at - unit*(position-k);
  upper = lower + unit*halfBlock;
  factor = texelFetch(twiddles, ivec2(k * twiddleStride, 0), 0).rg * vec2(1.0, direction);
  if (position >= halfBlock) factor = -factor;
}
vec4 valueAt(int layer) {
  vec4 a = texelFetch(source, ivec3(lower, layer), 0);
  vec4 b = texelFetch(source, ivec3(upper, layer), 0);
  return (a + transformPair(b, factor, factor)) * normalization;
}
`),
    kinetic: packedPass(count, wave + complex + `
uniform sampler2DArray phases;
ivec2 location;
vec4 firstAndSpinor;
vec2 third;
void prepare(ivec2 at) {
  location = at;
  firstAndSpinor = texelFetch(phases, ivec3(at, 0), 0);
  third = texelFetch(phases, ivec3(at, 1), 0).rg;
}
vec4 valueAt(int layer) {
  return transformPair(texelFetch(source, ivec3(location, layer), 0),
    layer == 0 ? firstAndSpinor.rg : (layer == 4 ? third : firstAndSpinor.ba), firstAndSpinor.ba);
}
`),
    local: packedPass(count, physics + advance + `
uniform float duration;
Wave result;
void prepare(ivec2 at) {
  Wave u = loadWave(source, at);
  Wave midpoint = frozenAdvance(u, coefficients(u), duration * 0.5);
  result = frozenAdvance(u, coefficients(midpoint), duration);
}
vec4 valueAt(int layer) { return packWave(result, layer); }
`),
  };
}

export const physicalDiagnostic = preamble + physics + `
uniform sampler2DArray source;
out vec4 result;
void main() {
  Local c = coefficients(loadWave(source, ivec2(gl_FragCoord.xy)));
  vec3 rho = c.rho;
  float x = rho.z / saturation;
  float correction = x < 0.01 ? x*x*(0.5 - x/3.0 + x*x/4.0 - x*x*x/5.0) : x - log(1.0+x);
  float energy = (-0.5*baseline.x + baseline.y*rho.x/3.0)*rho.x*rho.x
    + 0.5*baseline.z*rho.y*rho.y - baseline.w*saturation*correction + c.W;
  result = vec4(rho, energy);
}
`;

export const spectralDiagnostic = preamble + wave + `
uniform sampler2DArray source;
uniform int grid;
uniform vec3 dispersion;
uniform float scale;
out vec4 result;
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  vec2 k = vec2(at.x < grid/2 ? at.x : at.x-grid, at.y < grid/2 ? at.y : at.y-grid);
  Wave u = loadWave(source, at);
  float power = dispersion.x*dot(u.first,u.first) + dispersion.z*dot(u.third,u.third);
  for (int i = 0; i < 7; i++) power += dispersion.y*dot(u.z[i], u.z[i]);
  float energy = scale * dot(k,k) * power;
  result = vec4(energy, max(abs(k.x),abs(k.y)) >= 0.375*float(grid) ? energy : 0.0, 0, 0);
}
`;

export const reduce = preamble + `
uniform sampler2D previous;
out vec4 result;
void main() {
  ivec2 at = 2*ivec2(gl_FragCoord.xy);
  result = texelFetch(previous, at, 0) + texelFetch(previous, at+ivec2(1,0), 0)
    + texelFetch(previous, at+ivec2(0,1), 0) + texelFetch(previous, at+ivec2(1,1), 0);
}
`;

export const geneVariation = preamble + wave + `
uniform sampler2DArray source;
uniform int grid;
uniform ivec2 origin;
uniform float inverseSpacing;
out vec4 result;
const ivec2 offsets[4] = ivec2[4](ivec2(-1,0), ivec2(1,0), ivec2(0,-1), ivec2(0,1));
void main() {
  ivec2 at = origin + ivec2(gl_FragCoord.xy);
  Wave center = loadWave(source, at);
  float density = spinorDensity(center);
  result = vec4(0);
  if (density < geneVisibilityDensity) return;

  float genes[6];
  decodeGenes(center, density, genes);
  vec2 sumSquared = vec2(0);
  float neighbors = 0.0;
  for (int j = 0; j < 4; j++) {
    ivec2 adjacent = (at + offsets[j] + grid) % grid;
    Wave other = loadWave(source, adjacent);
    float otherDensity = spinorDensity(other);
    if (otherDensity < geneVisibilityDensity) continue;

    float otherGenes[6];
    decodeGenes(other, otherDensity, otherGenes);
    for (int k = 0; k < 3; k++) {
      vec2 delta = vec2(otherGenes[2*k] - genes[2*k], otherGenes[2*k+1] - genes[2*k+1]);
      sumSquared += delta * delta;
    }
    neighbors += 1.0;
  }
  if (neighbors > 0.0) {
    vec2 change = inverseSpacing * sqrt(sumSquared / (3.0 * neighbors));
    result = vec4(change, neighbors, 0);
  }
}
`;

export const display = preamble + physics + `
uniform sampler2DArray source;
uniform sampler2D variation;
uniform vec2 viewport;
uniform int grid, mode, tone, phaseComponent, geneIndex;
uniform float exposure, colorSensitivity;
uniform vec3 meanDensity;
out vec4 result;
vec3 densityColor(vec3 rho, vec3 mean) {
  if (tone == 2) return clamp(0.5 + 6.0*exposure*(rho / max(mean, vec3(1e-8)) - 1.0), 0.0, 1.0);
  return tone == 0 ? 1.0 - exp(-exposure*rho) : clamp(exposure*rho, 0.0, 1.0);
}
vec3 signedColor(float value) {
  vec3 neutral = vec3(0.35);
  vec3 end = value < 0.0 ? vec3(0.18, 0.73, 1.0) : vec3(1.0, 0.47, 0.19);
  return mix(neutral, end, clamp(abs(value)*exposure, 0.0, 1.0));
}
vec3 phaseColor(Wave u) {
  vec2 z = mode == 13 ? u.first : (mode == 14 ? u.third : u.z[phaseComponent]);
  float density = dot(z, z);
  if (mode == 16) {
    vec2 reference = u.z[0];
    density = min(density, dot(reference, reference));
    z = multiply(z, vec2(reference.x, -reference.y));
  }
  if (density <= ${phaseDensityFloor}) return vec3(0);
  float angle = z.x == 0.0 ? sign(z.y) * 1.57079632679 : atan(z.y, z.x);
  float hue = fract(angle / 6.28318530718);
  vec3 hueColor = clamp(abs(6.0 * fract(hue + vec3(0.0, 2.0/3.0, 1.0/3.0)) - 3.0) - 1.0, 0.0, 1.0);
  return hueColor * (1.0 - exp(-exposure * sqrt(density)));
}
void main() {
  ivec2 at = min(ivec2(gl_FragCoord.xy / viewport * float(grid)), ivec2(grid-1));
  if (mode >= 13 && mode <= 16) {
    result = vec4(phaseColor(loadWave(source, at)), 1.0);
    return;
  }
  if (mode >= 10 && mode <= 12) {
    vec3 change = texelFetch(variation, at, 0).rgb;
    float value = mode == 10 ? change.x : mode == 11 ? change.y : sqrt(0.5 * dot(change.xy, change.xy));
    vec3 dark = vec3(0.03, 0.08, 0.16);
    vec3 bright = vec3(1.0, 0.78, 0.22);
    vec3 color = change.z > 0.0 ? mix(dark, bright, 1.0 - exp(-exposure * value)) : vec3(0.28);
    result = vec4(color, 1.0);
    return;
  }
  Local c = coefficients(loadWave(source, at));
  vec3 color;
  if (mode == 18) {
    vec3 projection = vec3(0);
    for (int k = 0; k < 6; k++) {
      float index = float(k + 1);
      vec3 weights = cos(index * vec3(1.37, 2.19, 2.93));
      projection += c.theta[k] * weights;
    }
    color = 0.5 + 0.5 * sin(colorSensitivity * projection + vec3(0.0, 2.0943951, 4.1887902));
    result = vec4(color * smoothstep(0.0, geneVisibilityDensity, c.rho.y), 1.0);
    return;
  }
  if (mode == 17) {
    float visibility = smoothstep(0.0, geneVisibilityDensity, c.rho.y);
    result = vec4(signedColor(c.theta[geneIndex]) * visibility, 1.0);
    return;
  }
  if (mode == 0) color = densityColor(c.rho, meanDensity);
  else if (mode <= 3) color = densityColor(vec3(c.rho[mode-1]), vec3(meanDensity[mode-1]));
  else if (mode <= 5) {
    int start = mode - 4;
    vec3 genes = vec3(c.theta[start], c.theta[start+2], c.theta[start+4]);
    color = (0.5 + 0.5 * clamp(exposure*genes, -1.0, 1.0)) * smoothstep(0.0, geneVisibilityDensity, c.rho.y);
  }
  else if (mode == 6) color = 0.5 + 0.5 * clamp(exposure*c.coupling, -1.0, 1.0);
  else if (mode <= 8) color = signedColor(c.genetic[mode-7]);
  else color = signedColor(c.W);
  result = vec4(color, 1.0);
}
`;
