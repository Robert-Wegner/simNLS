// Specialize the existing packed-wave shaders for the 25-component spinor.
export function h24Shader(source) {
  if (source.includes('vec2 sumSquared = vec2(0);')) {
    source = source.replace(`    for (int k = 0; k < 3; k++) {
      vec2 delta = vec2(otherGenes[2*k] - genes[2*k], otherGenes[2*k+1] - genes[2*k+1]);
      sumSquared += delta * delta;
    }`, `    for (int k = 0; k < 24; k++) {
      float delta = otherGenes[k] - genes[k];
      sumSquared += vec2(delta * delta);
    }`).replace('sumSquared / (3.0 * neighbors)', 'sumSquared / (24.0 * neighbors)');
  }
  const start = source.indexOf('  vec3 offset = q.zyx - center;');
  const end = source.indexOf('  c.genetic =', start);
  if (start >= 0 && end >= 0) {
    source = source.slice(0, start) + `
  float sw = weightGain * sqrt(8.0), sb = biasGain * sqrt(24.0);
  vec3 inputQ = 2.0*q - 1.0;
  float hidden[3];
  for (int j = 0; j < 3; j++) {
    float v = sb * genes[9+j];
    for (int i = 0; i < 3; i++) v += sw * genes[3*j+i] * inputQ[i];
    hidden[j] = tanh(v);
  }
  for (int j = 0; j < 3; j++) {
    float v = sb * genes[21+j];
    for (int i = 0; i < 3; i++) v += sw * genes[12+3*j+i] * hidden[i];
    c.coupling[j] = tanh(v);
  }
  vec3 weight = vec3(q.x, q.x*q.z, q.z);
  float F = dot(weight, c.coupling);
  vec3 delta2 = weight * (1.0 - c.coupling*c.coupling);
  float delta1[3];
  for (int j = 0; j < 3; j++) {
    float value = 0.0;
    for (int i = 0; i < 3; i++) value += sw*genes[12+3*i+j]*delta2[i];
    delta1[j] = value*(1.0-hidden[j]*hidden[j]);
  }
  vec3 dq = vec3(c.coupling.x + q.z*c.coupling.y, 0, c.coupling.z + q.x*c.coupling.y);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) dq[i] += 2.0*sw*genes[3*j+i]*delta1[j];
  }
  float gradient[24];
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      gradient[3*j+i] = sw*delta1[j]*inputQ[i];
      gradient[12+3*j+i] = sw*delta2[j]*hidden[i];
    }
    gradient[9+j] = sb*delta1[j];
    gradient[21+j] = sb*delta2[j];
  }
  c.alpha = baseline.z * n + strength * slope.y * (F + q.y * dq.y);
  for (int k = 0; k < 24; k++) {
    c.b[k] = fixedGenome ? 0.0 : strength * gradient[k] / denom.y;
    c.alpha -= c.b[k] * c.theta[k];
  }
` + source.slice(end);
    source = source.replace('uniform float saturation, strength, gain, center;', 'uniform float saturation, strength, gain, center, weightGain, biasGain;');
  }
  return source
    .replaceAll('z[7]', 'z[25]')
    .replaceAll('i < 7', 'i < 25')
    .replaceAll('i < 3; i++) {\n    a = texelFetch', 'i < 12; i++) {\n    a = texelFetch')
    .replaceAll('ivec3(at, 4), 0).xy', 'ivec3(at, 13), 0).xy')
    .replaceAll('layer == 4', 'layer == 13')
    .replaceAll('[6]', '[24]')
    .replaceAll('k < 6', 'k < 24');
}
