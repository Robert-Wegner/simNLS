import { h24Shader } from './h24-shaders.js';

export const fourOutputInteraction = `
  float sw = weightGain * sqrt(28.0/3.0), sb = biasGain * sqrt(28.0);
  vec3 inputQ = 2.0*q - 1.0, hidden;
  for (int j = 0; j < 3; j++) {
    float v = sb * genes[9+j];
    for (int i = 0; i < 3; i++) v += sw * genes[3*j+i] * inputQ[i];
    hidden[j] = tanh(v);
  }
  vec4 G;
  for (int j = 0; j < 4; j++) {
    float v = sb * genes[24+j];
    for (int i = 0; i < 3; i++) v += sw * genes[12+3*j+i] * hidden[i];
    G[j] = tanh(v);
  }
  if (constantConversion) G.w = 1.0;
  c.coupling = G.xyz;
  c.conversion = G.w;
  c.T = eta*q.y*G.w;
  vec4 weight = vec4(strength*vec3(q.x, q.x*q.z, q.z), 2.0*eta*dot(u.first,u.third));
  float F = dot(weight, G);
  vec4 delta2 = weight * (1.0-G*G);
  vec3 delta1;
  for (int j = 0; j < 3; j++) {
    float v = 0.0;
    for (int i = 0; i < 4; i++) v += sw * genes[12+3*i+j] * delta2[i];
    delta1[j] = v*(1.0-hidden[j]*hidden[j]);
  }
  vec3 dq = strength*vec3(G.x+q.z*G.y, 0, G.z+q.x*G.y);
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) dq[i] += 2.0*sw*genes[3*j+i]*delta1[j];
  float gradient[30];
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) gradient[3*j+i] = sw*delta1[j]*inputQ[i];
    gradient[9+j] = sb*delta1[j];
  }
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 3; i++) gradient[12+3*j+i] = sw*delta2[j]*hidden[i];
    gradient[24+j] = sb*delta2[j];
  }
  gradient[28] = gradient[29] = 0.0;
  c.alpha = baseline.z * n + slope.y*(F+q.y*dq.y);
  for (int k = 0; k < 30; k++) {
    c.b[k] = fixedGenome ? 0.0 : gradient[k]/denom.y;
    c.alpha -= c.b[k]*c.theta[k];
  }
`;

const scalarConversion = `
  if (c.T != 0.0) {
    float z = 0.5*(c.scalarPotential.x-c.scalarPotential.y);
    float angle = h*length(vec2(z,c.T));
    float amplitude = h*sinc(angle);
    vec2 meanPhase = phase(-0.5*h*(c.scalarPotential.x+c.scalarPotential.y));
    float cosine = phase(angle).x;
    result.first = multiply(cosine*u.first + amplitude*minusI(z*u.first+c.T*u.third), meanPhase);
    result.third = multiply(cosine*u.third + amplitude*minusI(c.T*u.first-z*u.third), meanPhase);
  }
`;

const kineticMix = `
  vec4 cached = texelFetch(phases, ivec3(at, 1), 0);
  third = cached.rg;
  vec2 k = vec2(at.x < socGrid/2 ? at.x : at.x-socGrid, at.y < socGrid/2 ? at.y : at.y-socGrid);
  vec2 axis = length(k) > 0.0 ? normalize(k) : vec2(0);
  vec2 ref = texelFetch(source, ivec3(at, 0), 0).zw;
  vec4 pair = texelFetch(source, ivec3(at, 15), 0);
  vec2 along = axis.x*pair.xy + axis.y*pair.zw;
  vec2 shift = cached.z*along + cached.w*vec2(ref.y,-ref.x);
  referenceSOC = (1.0+cached.z)*ref + cached.w*vec2(along.y,-along.x);
  motilitySOC = pair + vec4(axis.x*shift,axis.y*shift);
`;

export function h30Shader(source) {
  let shader = h24Shader(source)
    .replaceAll('z[25]', 'z[31]').replaceAll('i < 25', 'i < 31')
    .replaceAll('i < 12; i++) {\n    a = texelFetch', 'i < 15; i++) {\n    a = texelFetch')
    .replaceAll('ivec3(at, 13), 0).xy', 'ivec3(at, 16), 0).xy')
    .replaceAll('layer == 13', 'layer == 16')
    .replaceAll('[24]', '[30]').replaceAll('k < 24', 'k < 30');
  const start = shader.indexOf('  float sw = weightGain');
  if (start >= 0) shader = shader.slice(0,start) + fourOutputInteraction + shader.slice(shader.indexOf('  c.genetic =',start));
  return shader
    .replace('struct Local {', 'uniform float eta;\nuniform bool constantConversion;\nstruct Local {\n  float conversion, T;')
    .replace('c.genetic = strength *', 'c.genetic =')
    .replace('c.W = strength *', 'c.W =')
    .replace('  result.z[0] = multiply', scalarConversion + '  result.z[0] = multiply')
    .replace('uniform sampler2DArray phases;', 'uniform sampler2DArray phases;\nuniform int socGrid;\nvec2 referenceSOC;\nvec4 motilitySOC;')
    .replace('  third = texelFetch(phases, ivec3(at, 1), 0).rg;', kineticMix)
    .replace('  return transformPair(texelFetch(source, ivec3(location, layer), 0),',
      '  vec4 inputWave = texelFetch(source, ivec3(location, layer), 0);\n  if (layer == 0) inputWave.zw = referenceSOC;\n  if (layer == 15) inputWave = motilitySOC;\n  return transformPair(inputWave,')
    .replace('uniform float scale;', 'uniform float scale, socEnergyScale;')
    .replace('  result = vec4(energy,', '  float soc = socEnergyScale * 2.0*(k.x*dot(u.z[0],u.z[29])+k.y*dot(u.z[0],u.z[30]));\n  result = vec4(energy,')
    .replace('? energy : 0.0, 0, 0);', '? energy : 0.0, soc, 0);')
    .replace('      sumSquared += vec2(delta * delta);', '      sumSquared[k < 28 ? 0 : 1] += delta * delta;')
    .replace('sumSquared / (24.0 * neighbors)', 'sumSquared / (vec2(28.0, 2.0) * neighbors)')
    .replace('if (mode >= 10 && mode <= 12)', 'if ((mode >= 10 && mode <= 12) || mode == 23)')
    .replace('sqrt(0.5 * dot(change.xy, change.xy))', '(mode == 23 ? change.y : change.x)')
    .replace('  if (mode == 18) {', `  if (mode >= 19 && mode <= 22) {
    if (mode == 22) {
      vec2 polarization = vec2(c.theta[28],c.theta[29]);
      float mag = length(polarization);
      float angle = polarization.x == 0.0 ? sign(polarization.y)*1.57079632679 : atan(polarization.y,polarization.x);
      float hue = fract(angle/6.28318530718);
      vec3 rgb = clamp(abs(6.0*fract(hue+vec3(0,2.0/3.0,1.0/3.0))-3.0)-1.0,0.0,1.0);
      result = vec4(rgb * (1.0-exp(-exposure*mag)) * smoothstep(0.0,geneVisibilityDensity,c.rho.y), 1.0);
    } else {
      float value = mode == 19 ? c.conversion : c.T;
      if (mode == 21) {
        Wave u = loadWave(source, at);
        value = 2.0*c.T*(u.first.x*u.third.y-u.first.y*u.third.x);
      }
      result = vec4(signedColor(value),1.0);
    }
    return;
  }
  if (mode == 18) {`);
}
