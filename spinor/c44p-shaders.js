// C44P WebGL2 kernels. Layout: Y1=(0..2), Z=(3..47), Y3=(48..50).
// Each RGBA layer holds two complex values; layer 25.zw is padding.
import { preamble, packedPass } from './shaders.js';

export const c44pWave = `
const float geneVisibilityDensity = 0.08;
struct Wave { vec2 y1[3]; vec2 z[45]; vec2 y3[3]; };
vec2 multiply(vec2 a, vec2 b) { return vec2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x); }
vec2 conjugate(vec2 a) { return vec2(a.x,-a.y); }
vec2 minusI(vec2 a) { return vec2(a.y,-a.x); }
float abs2(vec2 a) { return dot(a,a); }
float crossPart(vec2 a,vec2 b) { return a.x*b.y-a.y*b.x; }
vec2 componentAt(sampler2DArray src,ivec2 at,int k) {
  vec4 v=texelFetch(src,ivec3(at,k/2),0);
  return k%2==0 ? v.xy : v.zw;
}
Wave loadWave(sampler2DArray src,ivec2 at) {
  Wave u;
  vec4 a=texelFetch(src,ivec3(at,0),0), b=texelFetch(src,ivec3(at,1),0);
  u.y1[0]=a.xy; u.y1[1]=a.zw; u.y1[2]=b.xy; u.z[0]=b.zw;
  for(int j=2;j<24;j++) {
    vec4 v=texelFetch(src,ivec3(at,j),0);
    u.z[2*j-3]=v.xy; u.z[2*j-2]=v.zw;
  }
  a=texelFetch(src,ivec3(at,24),0); b=texelFetch(src,ivec3(at,25),0);
  u.y3[0]=a.xy; u.y3[1]=a.zw; u.y3[2]=b.xy;
  return u;
}
vec4 packWave(Wave u,int layer) {
  if(layer==0) return vec4(u.y1[0],u.y1[1]);
  if(layer==1) return vec4(u.y1[2],u.z[0]);
  if(layer==24) return vec4(u.y3[0],u.y3[1]);
  if(layer==25) return vec4(u.y3[2],0,0);
  return vec4(u.z[2*layer-3],u.z[2*layer-2]);
}
float spinorDensity(Wave u) {
  float n=0.0; for(int k=0;k<45;k++) n+=abs2(u.z[k]); return n;
}
vec3 densities(Wave u) {
  vec3 r=vec3(0,spinorDensity(u),0);
  for(int k=0;k<3;k++) { r.x+=abs2(u.y1[k]); r.z+=abs2(u.y3[k]); }
  return r;
}
void decodeGenes(Wave u,float n,out float theta[44]) {
  float a=sqrt(n);
  vec2 ref=a>0.0 ? u.z[0]/a : vec2(0);
  for(int k=0;k<44;k++) theta[k]=a>0.0 ? 2.0*dot(ref,u.z[k+1]/a) : 0.0;
}
float genomicFrequency(int k) {
  if(k==0) return 0.0;
  float f=k<29 ? 0.35+0.65*float((k-1)/2)/13.0 : 0.35+0.65*float((k-29)/2)/7.0;
  return k%2==1 ? f : -f;
}
vec2 polarization(vec2 s,vec2 x,vec2 y) { return 2.0*vec2(dot(s,x),dot(s,y)); }
`;

export const c44pPhysics = c44pWave + `
uniform vec3 referenceDensity;
uniform vec4 baseline;
uniform float strength,weightGain,biasGain;
uniform float eta0,etaG,mu,zetaA,zetaB,epsilon2,epsilon3;
uniform float spinGap1,spinGap3,spinGapGain1,spinGapGain3,spinRotationGain1,spinRotationGain3;
uniform bool fixedGenome;
uniform float fixedGenes[44];
struct Local {
  vec3 rho; float theta[44]; float G[8]; float b[44];
  vec2 genetic,scalarPotential,B,P,gap,rot;
  float alpha,T,W,phaseShift; vec3 sources;
};
int rowIndex(int j) { return j<4 ? 12+3*j : 28+3*(j-4); }
int biasIndex(int j) { return j<4 ? 24+j : 40+j-4; }
Local coefficients(Wave u) {
  Local c;
  c.rho=densities(u);
  float n=c.rho.y;
  decodeGenes(u,n,c.theta);
  float genes[44];
  for(int k=0;k<44;k++) genes[k]=fixedGenome ? fixedGenes[k] : c.theta[k];
  vec3 den=referenceDensity+c.rho, q=c.rho/den, slope=referenceDensity/(den*den), x=2.0*q-1.0;
  float sw=weightGain*sqrt(28.0/3.0), sb=biasGain*sqrt(28.0);
  vec3 hidden;
  for(int j=0;j<3;j++) {
    float a=sb*genes[9+j];
    for(int k=0;k<3;k++) a+=sw*genes[3*j+k]*x[k];
    hidden[j]=tanh(a);
  }
  for(int j=0;j<8;j++) {
    float a=sb*genes[biasIndex(j)];
    for(int k=0;k<3;k++) a+=sw*genes[rowIndex(j)+k]*hidden[k];
    c.G[j]=tanh(a);
  }
  float C13=0.0, imag13=0.0, DZ=0.0;
  vec2 A1=vec2(0), A3=vec2(0); c.B=vec2(0);
  for(int k=0;k<3;k++) {
    C13+=2.0*dot(u.y1[k],u.y3[k]); imag13+=crossPart(u.y1[k],u.y3[k]);
    A1+=multiply(u.y1[k],u.y1[k]); A3+=multiply(u.y3[k],u.y3[k]);
  }
  for(int k=0;k<45;k++) { c.B+=multiply(u.z[k],u.z[k]); DZ+=genomicFrequency(k)*abs2(u.z[k]); }
  c.P=zetaA*A1+zetaB*A3;
  float N1=abs2(u.y1[1])+abs2(u.y1[2]), N3=abs2(u.y3[1])+abs2(u.y3[2]);
  float C1=2.0*crossPart(u.y1[1],u.y1[2]), C3=2.0*crossPart(u.y3[1],u.y3[2]);
  float weight[8]=float[8](strength*q.x,strength*q.x*q.z,strength*q.z,etaG*C13,
      spinGapGain1*N1,spinRotationGain1*C1,spinGapGain3*N3,spinRotationGain3*C3);
  float U=0.0; float delta2[8];
  for(int j=0;j<8;j++) { U+=weight[j]*c.G[j]; delta2[j]=weight[j]*(1.0-c.G[j]*c.G[j]); }
  vec3 delta1=vec3(0);
  for(int j=0;j<3;j++) {
    for(int k=0;k<8;k++) delta1[j]+=sw*genes[rowIndex(k)+j]*delta2[k];
    delta1[j]*=1.0-hidden[j]*hidden[j];
  }
  vec3 dq=strength*vec3(c.G[0]+q.z*c.G[1],0,q.x*c.G[1]+c.G[2]);
  for(int j=0;j<3;j++) for(int k=0;k<3;k++) dq[k]+=2.0*sw*genes[3*j+k]*delta1[j];
  for(int k=0;k<44;k++) c.b[k]=0.0;
  if(!fixedGenome) {
    for(int j=0;j<3;j++) {
      c.b[9+j]=sb*delta1[j]/den.y;
      for(int k=0;k<3;k++) c.b[3*j+k]=sw*delta1[j]*x[k]/den.y;
    }
    for(int j=0;j<8;j++) {
      c.b[biasIndex(j)]=sb*delta2[j]/den.y;
      for(int k=0;k<3;k++) c.b[rowIndex(j)+k]=sw*delta2[j]*hidden[k]/den.y;
    }
  }
  c.alpha=epsilon2+baseline.z*n+slope.y*(U+q.y*dq.y);
  for(int k=0;k<44;k++) c.alpha-=c.b[k]*c.theta[k];
  c.genetic=q.y*slope.xz*dq.xz;
  c.scalarPotential=vec2((-baseline.x+baseline.y*c.rho.x)*c.rho.x,
       epsilon3+baseline.w*c.rho.z+mu*slope.z*DZ)+c.genetic;
  c.T=eta0+etaG*q.y*c.G[3];
  c.gap=vec2(spinGap1,spinGap3)+q.y*vec2(spinGapGain1*c.G[4],spinGapGain3*c.G[6]);
  c.rot=q.y*vec2(spinRotationGain1*c.G[5],spinRotationGain3*c.G[7]);
  c.phaseShift=mu*q.z;
  c.W=q.y*U+eta0*C13+c.phaseShift*DZ+dot(c.P,c.B)+spinGap1*N1+spinGap3*N3;
  c.sources=vec3(2.0*zetaA*crossPart(c.B,A1),2.0*zetaB*crossPart(c.B,A3),2.0*c.T*imag13);
  return c;
}
float localEnergy(Local c) {
  vec3 r=c.rho;
  return c.W+(-0.5*baseline.x+baseline.y*r.x/3.0)*r.x*r.x+epsilon2*r.y
    +0.5*baseline.z*r.y*r.y+epsilon3*r.z+0.5*baseline.w*r.z*r.z;
}
`;

export const c44pMidpoint = `
uniform int midpointIterations;
Wave rate(Wave u) {
  Local c=coefficients(u); Wave f;
  for(int k=0;k<3;k++) {
    f.y1[k]=minusI((c.scalarPotential.x+(k==0 ? 0.0 : c.gap.x))*u.y1[k]+c.T*u.y3[k]+zetaA*multiply(c.B,conjugate(u.y1[k])));
    f.y3[k]=minusI((c.scalarPotential.y+(k==0 ? 0.0 : c.gap.y))*u.y3[k]+c.T*u.y1[k]+zetaB*multiply(c.B,conjugate(u.y3[k])));
  }
  f.y1[1]-=c.rot.x*u.y1[2]; f.y1[2]+=c.rot.x*u.y1[1];
  f.y3[1]-=c.rot.y*u.y3[2]; f.y3[2]+=c.rot.y*u.y3[1];
  vec2 ref=c.alpha*u.z[0]+multiply(c.P,conjugate(u.z[0]));
  for(int k=1;k<45;k++) {
    ref+=c.b[k-1]*u.z[k];
    f.z[k]=minusI((c.alpha+c.phaseShift*genomicFrequency(k))*u.z[k]+c.b[k-1]*u.z[0]+multiply(c.P,conjugate(u.z[k])));
  }
  f.z[0]=minusI(ref); return f;
}
Wave stage(Wave u,Wave f,float h) {
  Wave v;
  for(int k=0;k<3;k++) { v.y1[k]=u.y1[k]+h*f.y1[k]; v.y3[k]=u.y3[k]+h*f.y3[k]; }
  for(int k=0;k<45;k++) v.z[k]=u.z[k]+h*f.z[k];
  return v;
}
Wave midpointState(Wave u,float h) {
  Wave mid=stage(u,rate(u),0.5*h);
  for(int j=0;j<midpointIterations;j++) mid=stage(u,rate(mid),0.5*h);
  return mid;
}
`;

// phase texture uses the existing first two layers, plus layer 2:
// [cos(a1),sin(a1),cos(a3),sin(a3)], a_i=duration*spinSpeed_i*|physical k|.
export function c44pSolverShaders(count) {
  return {
    local: packedPass(count,c44pPhysics+c44pMidpoint+`
uniform float duration;
Wave evolved;
void prepare(ivec2 at) { Wave u=loadWave(source,at); evolved=stage(u,rate(midpointState(u,duration)),duration); }
vec4 valueAt(int layer) { return packWave(evolved,layer); }
`),
    kinetic: packedPass(count,c44pWave+`
uniform sampler2DArray phases;
uniform int socGrid;
ivec2 location;
vec4 phase12, spinPhase;
vec2 phase3, directionK;
void prepare(ivec2 at) {
  location=at;
  phase12=texelFetch(phases,ivec3(at,0),0);
  phase3=texelFetch(phases,ivec3(at,1),0).xy;
  spinPhase=texelFetch(phases,ivec3(at,2),0);
  vec2 k=vec2(at.x<socGrid/2 ? at.x : at.x-socGrid,at.y<socGrid/2 ? at.y : at.y-socGrid);
  float r=length(k); directionK=r>0.0 ? k/r : vec2(0);
}
vec2 substrate(int start,int component,vec2 cs,vec2 phase) {
  vec2 u=componentAt(source,location,start), vx=componentAt(source,location,start+1), vy=componentAt(source,location,start+2);
  vec2 longitudinal=directionK.x*vx+directionK.y*vy;
  vec2 du=(cs.x-1.0)*longitudinal+cs.y*minusI(u);
  vec2 v=component==0 ? cs.x*u+cs.y*minusI(longitudinal)
      : component==1 ? vx+directionK.x*du : vy+directionK.y*du;
  return multiply(v,phase);
}
vec4 valueAt(int layer) {
  if(layer==0) return vec4(substrate(0,0,spinPhase.xy,phase12.xy),substrate(0,1,spinPhase.xy,phase12.xy));
  if(layer==1) return vec4(substrate(0,2,spinPhase.xy,phase12.xy),multiply(componentAt(source,location,3),phase12.zw));
  if(layer==24) return vec4(substrate(48,0,spinPhase.zw,phase3),substrate(48,1,spinPhase.zw,phase3));
  if(layer==25) return vec4(substrate(48,2,spinPhase.zw,phase3),0,0);
  vec4 v=texelFetch(source,ivec3(location,layer),0);
  return vec4(multiply(v.xy,phase12.zw),multiply(v.zw,phase12.zw));
}
`),
  };
}

const sourceUniform='uniform sampler2DArray source;\nout vec4 result;\n';
export const c44pPhysicalDiagnostic=preamble+c44pPhysics+sourceUniform+`
void main() { Local c=coefficients(loadWave(source,ivec2(gl_FragCoord.xy))); result=vec4(c.rho,localEnergy(c)); }
`;
export const c44pSpectralDiagnostic=preamble+c44pWave+sourceUniform+`
uniform int grid; uniform vec3 dispersion;
uniform float scale,socEnergyScale,spinSpeed1,spinSpeed3;
void main() {
  ivec2 at=ivec2(gl_FragCoord.xy);
  vec2 k=vec2(at.x<grid/2 ? at.x : at.x-grid,at.y<grid/2 ? at.y : at.y-grid);
  Wave u=loadWave(source,at); vec3 rho=densities(u);
  float energy=scale*dot(k,k)*dot(dispersion,rho);
  float spin=socEnergyScale*dot(k,spinSpeed1*polarization(u.y1[0],u.y1[1],u.y1[2])+spinSpeed3*polarization(u.y3[0],u.y3[1],u.y3[2]));
  result=vec4(energy,max(abs(k.x),abs(k.y))>=0.375*float(grid) ? energy : 0.0,spin,0);
}
`;
export const c44pTransferDiagnostic=preamble+c44pPhysics+sourceUniform+`
void main() { Local c=coefficients(loadWave(source,ivec2(gl_FragCoord.xy))); result=vec4(c.sources,length(c.B)); }
`;
export const c44pDensityDiagnostic=preamble+c44pWave+sourceUniform+`
void main() { result=vec4(densities(loadWave(source,ivec2(gl_FragCoord.xy))),0); }
`;
export const c44pResidualDiagnostic=preamble+c44pPhysics+c44pMidpoint+sourceUniform+`
uniform float duration;
void main() {
  Wave u=loadWave(source,ivec2(gl_FragCoord.xy)); Wave mid=midpointState(u,duration), next=stage(u,rate(mid),0.5*duration);
  float error=0.0; for(int k=0;k<3;k++) error+=abs2(mid.y1[k]-next.y1[k])+abs2(mid.y3[k]-next.y3[k]);
  for(int k=0;k<45;k++) error+=abs2(mid.z[k]-next.z[k]);
  vec3 rho=densities(u);
  result=vec4(sqrt(error/max(1.0,rho.x+rho.y+rho.z)),rho.y<geneVisibilityDensity ? rho.y : 0.0,0,0);
}
`;
const currents=`
uniform int grid;
uniform vec3 currentScale; // d_i/(2*dx)
uniform float spinSpeed1,spinSpeed3;
void currents(Wave u,ivec2 at,out vec2 j1,out vec2 j2,out vec2 j3) {
  for(int axis=0;axis<2;axis++) {
    ivec2 e=axis==0 ? ivec2(1,0) : ivec2(0,1);
    Wave lo=loadWave(source,(at-e+grid)%grid), hi=loadWave(source,(at+e)%grid);
    vec3 v=vec3(0);
    for(int k=0;k<3;k++) { v.x+=crossPart(u.y1[k],hi.y1[k]-lo.y1[k]); v.z+=crossPart(u.y3[k],hi.y3[k]-lo.y3[k]); }
    for(int k=0;k<45;k++) v.y+=crossPart(u.z[k],hi.z[k]-lo.z[k]);
    j1[axis]=currentScale.x*v.x; j2[axis]=currentScale.y*v.y; j3[axis]=currentScale.z*v.z;
  }
  j1+=spinSpeed1*polarization(u.y1[0],u.y1[1],u.y1[2]);
  j3+=spinSpeed3*polarization(u.y3[0],u.y3[1],u.y3[2]);
}
`;
export const c44pActivityDiagnostic=preamble+c44pWave+sourceUniform+currents+`
uniform sampler2D previousDensity;
void main() {
  ivec2 at=ivec2(gl_FragCoord.xy); Wave u=loadWave(source,at); vec2 j1,j2,j3;
  currents(u,at,j1,j2,j3);
  result=vec4(abs(densities(u)-texelFetch(previousDensity,at,0).rgb),length(j1)+length(j2)+length(j3));
}
`;
export const c44pGeneVariation=preamble+c44pWave+sourceUniform+`
uniform int grid; uniform ivec2 origin; uniform float inverseSpacing;
void main() {
  ivec2 at=origin+ivec2(gl_FragCoord.xy); Wave u=loadWave(source,at);
  float n=spinorDensity(u); result=vec4(0); if(n<geneVisibilityDensity) return;
  float theta[44]; decodeGenes(u,n,theta); vec2 sum=vec2(0); float count=0.0;
  for(int j=0;j<4;j++) {
    ivec2 e=j==0 ? ivec2(1,0) : j==1 ? ivec2(-1,0) : j==2 ? ivec2(0,1) : ivec2(0,-1);
    Wave v=loadWave(source,(at+e+grid)%grid); float m=spinorDensity(v); if(m<geneVisibilityDensity) continue;
    float other[44]; decodeGenes(v,m,other);
    for(int k=0;k<44;k++) { float d=other[k]-theta[k]; sum[k%2]+=d*d; }
    count+=1.0;
  }
  if(count>0.0) result=vec4(inverseSpacing*sqrt(sum/(22.0*count)),count,0);
}
`;

// Existing view indices retain their meaning. C44P-specific views 41..48:
// polarization vectors Y1/Y3, physical currents Y1/Y3, four NN outputs.
export const c44pDisplay=preamble+c44pPhysics+sourceUniform+currents+`
uniform sampler2D variation;
uniform vec2 viewport;
uniform int mode,tone,phaseComponent,geneIndex;
uniform float exposure,colorSensitivity;
uniform vec3 meanDensity;
vec3 densityColor(vec3 rho,vec3 mean) {
  if(tone==2) return clamp(0.5+6.0*exposure*(rho/max(mean,vec3(1e-8))-1.0),0.0,1.0);
  return tone==0 ? 1.0-exp(-exposure*rho) : clamp(exposure*rho,0.0,1.0);
}
vec3 signedColor(float v) { return mix(vec3(0.35),v<0.0 ? vec3(0.18,0.73,1) : vec3(1,0.47,0.19),clamp(abs(v)*exposure,0.0,1.0)); }
vec3 vectorColor(vec2 v) {
  float a=length(v)>0.0 ? atan(v.y,v.x+1e-30) : 0.0;
  return (0.5+0.5*cos(a+vec3(0,2.0943951,4.1887902)))*(1.0-exp(-exposure*length(v)));
}
vec3 phaseColor(Wave u) {
  vec2 z=mode==13 ? u.y1[0] : mode==14 ? u.y3[0] : u.z[phaseComponent];
  float n=abs2(z);
  if(mode==16) { n=min(n,abs2(u.z[0])); z=multiply(z,conjugate(u.z[0])); }
  if(n<=1e-8) return vec3(0);
  float a=z.x==0.0 ? sign(z.y)*1.57079632679 : atan(z.y,z.x);
  vec3 hue=clamp(abs(6.0*fract(a/6.28318530718+vec3(0,2.0/3.0,1.0/3.0))-3.0)-1.0,0.0,1.0);
  return hue*(1.0-exp(-exposure*sqrt(n)));
}
void main() {
  ivec2 at=min(ivec2(gl_FragCoord.xy/viewport*float(grid)),ivec2(grid-1));
  if(mode>=10 && mode<=12) {
    vec3 ch=texelFetch(variation,at,0).rgb; float v=mode==10 ? ch.x : mode==11 ? ch.y : sqrt(0.5*dot(ch.xy,ch.xy));
    result=vec4(ch.z>0.0 ? mix(vec3(0.03,0.08,0.16),vec3(1,0.78,0.22),1.0-exp(-exposure*v)) : vec3(0.28),1); return;
  }
  Wave u=loadWave(source,at); vec3 rho=densities(u), color=vec3(0);
  if(mode>=0 && mode<=3) {
    color=mode==0 ? densityColor(rho,meanDensity) : densityColor(vec3(rho[mode-1]),vec3(meanDensity[mode-1]));
  } else if(mode>=13 && mode<=16) color=phaseColor(u);
  else if(mode==41 || mode==42) color=vectorColor(mode==41 ? polarization(u.y1[0],u.y1[1],u.y1[2]) : polarization(u.y3[0],u.y3[1],u.y3[2]));
  else if(mode==43 || mode==44) { vec2 j1,j2,j3; currents(u,at,j1,j2,j3); color=vectorColor(mode==43 ? j1 : j3); }
  else if(mode==17 || mode==18 || mode==4 || mode==5) {
    float theta[44]; decodeGenes(u,rho.y,theta); float visibility=smoothstep(0.0,geneVisibilityDensity,rho.y);
    if(mode==17) color=signedColor(theta[geneIndex])*visibility;
    else if(mode==18) {
      vec3 p=vec3(0); for(int k=0;k<44;k++) p+=theta[k]*cos(float(k+1)*vec3(1.37,2.19,2.93));
      color=(0.5+0.5*sin(colorSensitivity*p+vec3(0,2.0943951,4.1887902)))*visibility;
    } else { int k=mode-4; color=(0.5+0.5*clamp(exposure*vec3(theta[k],theta[k+2],theta[k+4]),-1.0,1.0))*visibility; }
  } else if(mode==29) {
    float sum=0.0,count=0.0;
    for(int j=0;j<4;j++) {
      ivec2 e=j==0 ? ivec2(1,0) : j==1 ? ivec2(-1,0) : j==2 ? ivec2(0,1) : ivec2(0,-1);
      Wave v=loadWave(source,(at+e+grid)%grid); float m=spinorDensity(v); if(min(m,rho.y)<geneVisibilityDensity) continue;
      vec2 z=vec2(0); for(int k=0;k<45;k++) z+=multiply(conjugate(u.z[k]),v.z[k]);
      sum+=abs2(z)/(m*rho.y); count+=1.0;
    }
    color=vec3(count>0.0 ? clamp(sum/count,0.0,1.0) : 0.28);
  } else {
    Local c=coefficients(u);
    if(mode==6) color=0.5+0.5*clamp(exposure*vec3(c.G[0],c.G[1],c.G[2]),-1.0,1.0);
    else if(mode==7 || mode==8) color=signedColor(c.genetic[mode-7]);
    else if(mode==9) color=signedColor(c.W);
    else if(mode==19) color=signedColor(c.G[3]);
    else if(mode==20) color=signedColor(c.T);
    else if(mode==21) color=signedColor(c.sources.z);
    else if(mode>=24 && mode<=26) color=signedColor(c.sources[mode-24]);
    else if(mode==27 || mode==28) {
      float n=rho.y; vec2 B=c.B;
      if(mode==28) { n-=abs2(u.z[0]); B-=multiply(u.z[0],u.z[0]); }
      color=vec3(clamp(length(B)/max(n,1e-20),0.0,1.0)*smoothstep(0.0,geneVisibilityDensity,rho.y));
    } else if(mode>=45 && mode<=48) color=signedColor(c.G[mode-41]);
  }
  result=vec4(color,1);
}
`;
