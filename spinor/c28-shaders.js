import { h24Shader } from './h24-shaders.js';
import { fourOutputInteraction } from './h30-shaders.js';
import { physicalDiagnostic } from './shaders.js';

const parameters = `
uniform float eta0, etaG, mu, zetaA, zetaB, epsilon2, epsilon3;
float frequencyShift(int k) {
  if (k == 0) return 0.0;
  float magnitude = 0.35+0.65*float((k-1)/2)/13.0;
  return k%2 == 1 ? magnitude : -magnitude;
}
vec2 conjugate(vec2 z) { return vec2(z.x,-z.y); }
`;

const pairTerms = `
  c.B = vec2(0);
  float DZ = 0.0;
  for (int k = 0; k < 29; k++) {
    c.B += multiply(u.z[k],u.z[k]);
    DZ += frequencyShift(k)*dot(u.z[k],u.z[k]);
  }
  c.P = zetaA*multiply(u.first,u.first)+zetaB*multiply(u.third,u.third);
  c.phaseShift = mu*q.z;
  c.alpha += epsilon2;
  c.T = eta0+etaG*q.y*G.w;
  c.genetic = q.y*slope.xz*dq.xz;
  c.scalarPotential = vec2((-baseline.x+baseline.y*c.rho.x)*c.rho.x,
    epsilon3+baseline.w*c.rho.z+mu*slope.z*DZ) + c.genetic;
  c.W = q.y*F+2.0*eta0*dot(u.first,u.third)+c.phaseShift*DZ+dot(c.P,c.B);
  c.sources = vec3(
    2.0*zetaA*multiply(multiply(u.first,u.first),conjugate(c.B)).y,
    2.0*zetaB*multiply(multiply(u.third,u.third),conjugate(c.B)).y,
    2.0*c.T*multiply(conjugate(u.first),u.third).y
  );
  return c;
}
`;

const midpoint = `
uniform int midpointIterations;
vec2 minusI(vec2 z) { return vec2(z.y,-z.x); }
Wave rate(Wave u) {
  Local c = coefficients(u);
  Wave f;
  f.first = minusI(c.scalarPotential.x*u.first+c.T*u.third+zetaA*multiply(conjugate(u.first),c.B));
  f.third = minusI(c.scalarPotential.y*u.third+c.T*u.first+zetaB*multiply(conjugate(u.third),c.B));
  vec2 reference = c.alpha*u.z[0]+multiply(c.P,conjugate(u.z[0]));
  for (int k=1; k<29; k++) {
    reference += c.b[k-1]*u.z[k];
    f.z[k] = minusI((c.alpha+c.phaseShift*frequencyShift(k))*u.z[k]+c.b[k-1]*u.z[0]+multiply(c.P,conjugate(u.z[k])));
  }
  f.z[0] = minusI(reference);
  return f;
}
Wave stage(Wave u, Wave f, float h) {
  Wave result;
  result.first=u.first+h*f.first;
  result.third=u.third+h*f.third;
  for (int k=0;k<29;k++) result.z[k]=u.z[k]+h*f.z[k];
  return result;
}
Wave midpointState(Wave u, float h) {
  Wave mid = stage(u,rate(u),0.5*h);
  for (int i=0;i<midpointIterations;i++) mid=stage(u,rate(mid),0.5*h);
  return mid;
}
`;

export function c28Shader(source) {
  let shader = h24Shader(source)
    .replaceAll('z[25]','z[29]').replaceAll('i < 25','i < 29')
    .replaceAll('i < 12; i++) {\n    a = texelFetch','i < 14; i++) {\n    a = texelFetch')
    .replaceAll('ivec3(at, 13), 0).xy','ivec3(at, 15), 0).xy')
    .replaceAll('layer == 13','layer == 15')
    .replaceAll('[24]','[28]').replaceAll('k < 24','k < 28')
    .replace('sumSquared / (24.0 * neighbors)','sumSquared / (28.0 * neighbors)');
  const start = shader.indexOf('  float sw = weightGain');
  if (start >= 0) {
    const network = fourOutputInteraction
      .replace('  if (constantConversion) G.w = 1.0;','')
      .replace('  c.T = eta*q.y*G.w;','')
      .replace('2.0*eta*dot','2.0*etaG*dot')
      .replaceAll('gradient[30]','gradient[28]')
      .replace('  gradient[28] = gradient[29] = 0.0;','')
      .replace('k < 30','k < 28');
    const end = shader.indexOf('  return c;\n}',start)+'  return c;\n}'.length;
    shader = shader.slice(0,start)+network+pairTerms+shader.slice(end);
    shader = shader.replace('struct Local {',parameters+'struct Local {\n  float conversion, T, phaseShift;\n  vec2 B, P;\n  vec3 sources;');
  }
  const advance = shader.indexOf('vec2 phase(float angle)');
  if (advance >= 0) {
    shader = shader.slice(0,advance)+midpoint+shader.slice(shader.indexOf('uniform float duration;',advance));
    shader = shader.replace('Wave midpoint = frozenAdvance(u, coefficients(u), duration * 0.5);\n  result = frozenAdvance(u, coefficients(midpoint), duration);',
      'result = stage(u,rate(midpointState(u,duration)),duration);');
  }
  return shader
    .replace('- baseline.w*saturation*correction + c.W','+ epsilon2*rho.y + epsilon3*rho.z + 0.5*baseline.w*rho.z*rho.z + c.W')
    .replace('  if (mode == 18) {', `  if (mode >= 24 && mode <= 29) {
    Wave u = loadWave(source,at);
    float visibility = smoothstep(0.0,geneVisibilityDensity,c.rho.y);
    if (mode <= 26) color = signedColor(c.sources[mode-24]);
    else if (mode == 27) color = vec3(length(c.B)/max(c.rho.y,1e-20)*visibility);
    else if (mode == 28) {
      vec2 tail = c.B-multiply(u.z[0],u.z[0]);
      color = vec3(length(tail)/max(c.rho.y-dot(u.z[0],u.z[0]),1e-20)*visibility);
    } else {
      float sum = 0.0, count = 0.0;
      for (int j=0;j<4;j++) {
        ivec2 offset = j==0 ? ivec2(1,0) : j==1 ? ivec2(-1,0) : j==2 ? ivec2(0,1) : ivec2(0,-1);
        Wave neighbor = loadWave(source,(at+offset+grid)%grid);
        float n = spinorDensity(neighbor);
        if (min(n,c.rho.y) < geneVisibilityDensity) continue;
        vec2 dotZ = vec2(0);
        for (int k=0;k<29;k++) dotZ += multiply(conjugate(u.z[k]),neighbor.z[k]);
        sum += dot(dotZ,dotZ)/(n*c.rho.y);
        count += 1.0;
      }
      color = count > 0.0 ? vec3(sum/count) : vec3(0.28);
    }
    result = vec4(color,1.0);
    return;
  }
  if (mode == 18) {`);
}

const physics = c28Shader(physicalDiagnostic).split('uniform sampler2DArray source;')[0];
export const c28TransferDiagnostic = physics + `
uniform sampler2DArray source;
out vec4 result;
void main() {
  Local c=coefficients(loadWave(source,ivec2(gl_FragCoord.xy)));
  result=vec4(c.sources,length(c.B));
}
`;
export const c28DensityDiagnostic = physics + `
uniform sampler2DArray source;
out vec4 result;
vec3 density(Wave u) { return vec3(dot(u.first,u.first),spinorDensity(u),dot(u.third,u.third)); }
void main() {
  result=vec4(density(loadWave(source,ivec2(gl_FragCoord.xy))),0);
}
`;
export const c28ActivityDiagnostic = physics + `
uniform sampler2DArray source;
uniform sampler2D previousDensity;
uniform int grid;
uniform vec3 currentScale;
out vec4 result;
vec3 density(Wave u) { return vec3(dot(u.first,u.first),spinorDensity(u),dot(u.third,u.third)); }
float currentPart(vec2 a,vec2 b) { return a.x*b.y-a.y*b.x; }
vec3 currentPart(Wave u,Wave lower,Wave upper) {
  float z=0.0;
  for (int k=0;k<29;k++) z+=currentPart(u.z[k],upper.z[k]-lower.z[k]);
  return vec3(currentPart(u.first,upper.first-lower.first),z,currentPart(u.third,upper.third-lower.third));
}
void main() {
  ivec2 at=ivec2(gl_FragCoord.xy);
  Wave u=loadWave(source,at);
  vec3 dx=currentPart(u,loadWave(source,(at+ivec2(-1,0)+grid)%grid),loadWave(source,(at+ivec2(1,0))%grid));
  vec3 dy=currentPart(u,loadWave(source,(at+ivec2(0,-1)+grid)%grid),loadWave(source,(at+ivec2(0,1))%grid));
  vec3 change=abs(density(u)-texelFetch(previousDensity,at,0).rgb);
  result=vec4(change,dot(currentScale,sqrt(dx*dx+dy*dy)));
}
`;
export const c28ResidualDiagnostic = physics + midpoint + `
uniform sampler2DArray source;
uniform float duration;
out vec4 result;
void main() {
  Wave u=loadWave(source,ivec2(gl_FragCoord.xy));
  Wave mid=midpointState(u,duration);
  Wave next=stage(u,rate(mid),0.5*duration);
  vec2 d1=mid.first-next.first, d3=mid.third-next.third;
  float error=dot(d1,d1)+dot(d3,d3);
  for (int k=0;k<29;k++) { vec2 d=mid.z[k]-next.z[k]; error+=dot(d,d); }
  float n=spinorDensity(u);
  result=vec4(sqrt(error/max(1.0,n+dot(u.first,u.first)+dot(u.third,u.third))),n < geneVisibilityDensity ? n : 0.0,0,0);
}
`;

export function c36LocalShape(source) {
  return source
    .replaceAll('z[29]','z[37]').replaceAll('i < 29','i < 37')
    .replaceAll('i < 14; i++) {\n    a = texelFetch','i < 18; i++) {\n    a = texelFetch')
    .replaceAll('ivec3(at, 15), 0).xy','ivec3(at, 19), 0).xy').replaceAll('layer == 15','layer == 19')
    .replaceAll('theta[28]','theta[36]').replaceAll('genes[28]','genes[36]')
    .replaceAll('fixedGenes[28]','fixedGenes[36]').replaceAll('otherGenes[28]','otherGenes[36]').replaceAll('b[28]','b[36]')
    .replaceAll('k<29','k<37').replaceAll('k < 29','k < 37')
    .replaceAll('k < 28','k < 36').replace('sumSquared / (28.0 * neighbors)','sumSquared / (36.0 * neighbors)')
    .replace('  if (k == 0) return 0.0;', `  if (k == 0) return 0.0;
  if (k >= 29) {
    float appended = 0.35+0.20*float((k-29)/2);
    return k%2 == 1 ? appended : -appended;
  }`)
    .replace('c.b[k] = fixedGenome ? 0.0 : gradient[k]/denom.y;', 'c.b[k] = fixedGenome || k >= 28 ? 0.0 : gradient[min(k,27)]/denom.y;');
}

export const c36Wave = c36LocalShape(physics).split('uniform vec3 referenceDensity;')[0];
