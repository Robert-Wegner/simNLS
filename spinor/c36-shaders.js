import { c36Wave } from './c28-shaders.js';
import { packedPass } from './shaders.js';

// c36Wave carries the preamble. Packed solver passes supply their own.
const wave = c36Wave.slice(c36Wave.indexOf('const float geneVisibilityDensity'));
const stencil = wave + `
uniform int grid;
uniform float inverse2h, transportStrength, transportLength, transport3Ratio, weightGain, biasGain;
uniform bool transportChiral, fixedGenome;
uniform float fixedGenes[36];
uniform vec3 referenceDensity, dispersion;
const ivec2 ex=ivec2(1,0), ey=ivec2(0,1);
ivec2 wrapped(ivec2 p) { return (p+grid)%grid; }
vec2 rotate(vec2 a) { return vec2(-a.y,a.x); }
vec2 minusI(vec2 a) { return vec2(a.y,-a.x); }
float currentPart(vec2 u,vec2 du) { return u.x*du.y-u.y*du.x; }
vec2 scalar(ivec2 at,int family) { return texelFetch(source,ivec3(wrapped(at),family==0 ? 0 : 19),0).xy; }
vec2 deltaScalar(ivec2 at,ivec2 offset,int family) {
  return inverse2h*(scalar(at+offset,family)-scalar(at-offset,family));
}
float q3At(ivec2 at) {
  vec2 u=scalar(at,1);
  float rho=dot(u,u);
  return rho/(referenceDensity.z+rho);
}
struct Transport {
  vec3 rho,q;
  float theta[36];
  vec3 hidden;
  vec2 outputG,A,tg,b,rb,j1,j3,p1,p3,J;
};
float gene(Transport t,int k) { return fixedGenome ? fixedGenes[k] : t.theta[k]; }
Transport fields(Wave u,ivec2 at,vec2 A,bool calculateA) {
  Transport t;
  float n=spinorDensity(u);
  t.rho=vec3(dot(u.first,u.first),n,dot(u.third,u.third));
  t.q=t.rho/(referenceDensity+t.rho);
  decodeGenes(u,n,t.theta);
  float sw=weightGain*sqrt(28.0/3.0), sb=biasGain*sqrt(28.0);
  vec3 inputQ=2.0*t.q-1.0;
  for(int j=0;j<3;j++) {
    float v=sb*gene(t,9+j);
    for(int k=0;k<3;k++) v+=sw*gene(t,3*j+k)*inputQ[k];
    t.hidden[j]=tanh(v);
  }
  for(int j=0;j<2;j++) {
    float v=sb*gene(t,34+j);
    for(int k=0;k<3;k++) v+=sw*gene(t,28+3*j+k)*t.hidden[k];
    t.outputG[j]=tanh(v);
  }
  vec2 scaled=transportLength*inverse2h*vec2(q3At(at+ex)-q3At(at-ex),q3At(at+ey)-q3At(at-ey));
  float norm=sqrt(1.0+dot(scaled,scaled));
  t.b=scaled/norm;
  t.rb=rotate(t.b);
  float a=t.outputG.x, c=transportChiral ? t.outputG.y : 0.0;
  t.A=calculateA ? transportStrength*t.q.y*(a*t.b+c*t.rb) : A;
  t.p1=vec2(currentPart(u.first,deltaScalar(at,ex,0)),currentPart(u.first,deltaScalar(at,ey,0)));
  t.p3=vec2(currentPart(u.third,deltaScalar(at,ex,1)),currentPart(u.third,deltaScalar(at,ey,1)));
  t.j1=dispersion.x*(t.p1-t.rho.x*t.A);
  t.j3=dispersion.z*(t.p3-t.rho.z*transport3Ratio*t.A);
  t.J=t.j1+transport3Ratio*t.j3;
  vec2 v=a*t.J-c*rotate(t.J);
  t.tg=-transportStrength*t.q.y*transportLength*(v-t.b*dot(t.b,v))/norm;
  return t;
}
`;

const force = `
uniform sampler2D transportCache;
vec4 cacheAt(ivec2 at) { return texelFetch(transportCache,wrapped(at),0); }
float divergence(ivec2 at) {
  return inverse2h*(cacheAt(at+ex).z-cacheAt(at-ex).z+cacheAt(at+ey).w-cacheAt(at-ey).w);
}
vec2 correction(ivec2 at,vec2 u,vec2 A,float ratio,int family) {
  vec2 derivative=vec2(0);
  for(int j=0;j<2;j++) {
    ivec2 offset=j==0 ? ex : ey;
    derivative+=inverse2h*(cacheAt(at+offset)[j]*scalar(at+offset,family)-cacheAt(at-offset)[j]*scalar(at-offset,family))
      +A[j]*deltaScalar(at,offset,family);
  }
  return -ratio*minusI(derivative)+ratio*ratio*dot(A,A)*u;
}
Wave transportRate(Wave u,ivec2 at) {
  Transport t=fields(u,at,cacheAt(at).xy,false);
  float sw=weightGain*sqrt(28.0/3.0), sb=biasGain*sqrt(28.0);
  vec2 adjoint=-transportStrength*vec2(dot(t.J,t.b),transportChiral ? dot(t.J,t.rb) : 0.0);
  vec2 delta2=adjoint*(1.0-t.outputG*t.outputG);
  vec3 delta1, dq=vec3(0);
  for(int j=0;j<3;j++) delta1[j]=sw*(gene(t,28+j)*delta2.x+gene(t,31+j)*delta2.y)*(1.0-t.hidden[j]*t.hidden[j]);
  for(int i=0;i<3;i++) for(int j=0;j<3;j++) dq[i]+=2.0*sw*gene(t,3*j+i)*delta1[j];
  dq*=t.q.y;
  dq.y-=transportStrength*dot(t.J,t.outputG.x*t.b+(transportChiral ? t.outputG.y : 0.0)*t.rb);
  vec3 den=referenceDensity+t.rho, slope=referenceDensity/(den*den), inputQ=2.0*t.q-1.0;
  float gamma[36];
  for(int k=0;k<36;k++) gamma[k]=0.0;
  if(!fixedGenome) {
    for(int j=0;j<3;j++) {
      for(int i=0;i<3;i++) gamma[3*j+i]=sw*delta1[j]*inputQ[i]/den.y;
      gamma[9+j]=sb*delta1[j]/den.y;
    }
    for(int j=0;j<2;j++) {
      for(int i=0;i<3;i++) gamma[28+3*j+i]=sw*delta2[j]*t.hidden[i]/den.y;
      gamma[34+j]=sb*delta2[j]/den.y;
    }
  }
  float alpha=slope.y*dq.y;
  vec2 reference=vec2(0);
  for(int k=0;k<36;k++) {
    alpha-=gamma[k]*t.theta[k];
    reference+=gamma[k]*u.z[k+1];
  }
  Wave rate;
  rate.first=minusI(0.5*dispersion.x*correction(at,u.first,t.A,1.0,0)+slope.x*dq.x*u.first);
  rate.third=minusI(0.5*dispersion.z*correction(at,u.third,t.A,transport3Ratio,1)+slope.z*(dq.z-divergence(at))*u.third);
  rate.z[0]=minusI(alpha*u.z[0]+reference);
  for(int k=0;k<36;k++) rate.z[k+1]=minusI(alpha*u.z[k+1]+gamma[k]*u.z[0]);
  return rate;
}
`;

const header = c36Wave.slice(0,c36Wave.indexOf('const float geneVisibilityDensity')) + 'uniform sampler2DArray source;\n';
export const transportCache = header + stencil + `
out vec4 result;
void main() {
  ivec2 at=ivec2(gl_FragCoord.xy);
  Transport t=fields(loadWave(source,at),at,vec2(0),true);
  result=vec4(t.A,t.tg);
}
`;
export function transportUpdate(count) {
  return packedPass(count,stencil+force+`
uniform sampler2DArray original;
uniform float duration;
ivec2 location;
Wave rate;
void prepare(ivec2 at) { location=at; rate=transportRate(loadWave(source,at),at); }
vec4 valueAt(int layer) {
  return texelFetch(original,ivec3(location,layer),0)+duration*packWave(rate,layer);
}
`);
}

export const transportResidual = header+stencil+force+`
uniform sampler2DArray original;
uniform float duration;
out vec4 result;
float squared(vec2 v) { return dot(v,v); }
void main() {
  ivec2 at=ivec2(gl_FragCoord.xy);
  Wave u=loadWave(original,at), mid=loadWave(source,at), f=transportRate(mid,at);
  float error=squared(mid.first-u.first-duration*f.first)+squared(mid.third-u.third-duration*f.third);
  for(int k=0;k<37;k++) error+=squared(mid.z[k]-u.z[k]-duration*f.z[k]);
  float value=sqrt(error/max(1.0,squared(u.first)+squared(u.third)+spinorDensity(u)));
  result=vec4(isnan(value)||isinf(value) ? 1e30 : value,0,0,0);
}
`;

export const transportDiagnostic = header+stencil+force+`
out vec4 result;
void main() {
  ivec2 at=ivec2(gl_FragCoord.xy);
  Wave u=loadWave(source,at);
  Transport t=fields(u,at,cacheAt(at).xy,false);
  float s=transport3Ratio, A2=dot(t.A,t.A);
  float energy=dispersion.x*(-dot(t.A,t.p1)+0.5*t.rho.x*A2)
    +dispersion.z*(-s*dot(t.A,t.p3)+0.5*t.rho.z*s*s*A2);
  vec2 momentumZ=vec2(0);
  for(int j=0;j<2;j++) {
    ivec2 offset=j==0 ? ex : ey;
    Wave lo=loadWave(source,wrapped(at-offset)), hi=loadWave(source,wrapped(at+offset));
    for(int k=0;k<37;k++) momentumZ[j]+=inverse2h*currentPart(u.z[k],hi.z[k]-lo.z[k]);
  }
  result=vec4(energy,t.j1+t.j3+dispersion.y*momentumZ,0);
}
`;

const visualization = `
vec4 transportView(int mode,ivec2 at) {
  Wave u=loadWave(source,at);
  Transport t=fields(u,at,cacheAt(at).xy,false);
  if(mode==30) return vec4(length(t.A),0,0,0);
  if(mode==31) return vec4(t.j1,0,1);
  if(mode==32) return vec4(t.j3,0,1);
  if(mode==33) return vec4(t.j1-t.j3,0,1);
  if(mode==34) return vec4(-dispersion.x*t.rho.x*t.A,0,1);
  if(mode==35) return vec4(-dispersion.z*t.rho.z*transport3Ratio*t.A,0,1);
  if(mode==36) return vec4(inverse2h*(cacheAt(at+ex).y-cacheAt(at-ex).y-cacheAt(at+ey).x+cacheAt(at-ey).x),0,1,0);
  if(mode==37 || mode==38) return vec4(t.outputG[mode-37],0,1,0);
  if(mode==39) {
    Wave rate=transportRate(u,at);
    float power=0.0;
    for(int k=0;k<37;k++) power+=dot(rate.z[k],rate.z[k]);
    return vec4(sqrt(power),0,0,0);
  }
  return vec4(divergence(at),0,1,0);
}
`;
export const transportDisplay = header+stencil+force+visualization+`
uniform int mode;
uniform vec2 viewport;
uniform float exposure;
out vec4 result;
void main() {
  ivec2 at=min(ivec2(gl_FragCoord.xy/viewport*float(grid)),ivec2(grid-1));
  vec4 v=transportView(mode,at);
  if(v.w>0.0) {
    float angle=length(v.xy)>0.0 ? atan(v.y,v.x+1e-30) : 0.0;
    vec3 wheel=0.5+0.5*cos(angle+vec3(0,2.0943951,4.1887902));
    result=vec4(wheel*(1.0-exp(-exposure*length(v.xy))),1);
  } else if(v.z>0.0) {
    result=vec4(mix(vec3(0.35),v.x<0.0 ? vec3(0.18,0.73,1) : vec3(1,0.47,0.19),1.0-exp(-exposure*abs(v.x))),1);
  } else result=vec4(vec3(1.0-exp(-exposure*v.x)),1);
}
`;

export const transportInspector = header+stencil+force+visualization+`
uniform int mode;
uniform ivec2 origin;
out vec4 result;
void main() { result=transportView(mode,origin); }
`;
