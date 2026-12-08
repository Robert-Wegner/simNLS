export const vertex = `#version 300 es
void main(){ vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2)); gl_Position=vec4(p*2.-1.,0.,1.); }`;
export const fieldShader = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DArray;
uniform sampler2DArray state;
uniform int N, mode, gene, component, tone, fixedMode;
uniform float exposure, sensitivity, visibility, dx;
uniform vec3 means, refs, dispersion;
uniform vec4 baseline; // a1,b1,a2,a3
uniform vec4 couplingParams; // lambda, eta0, etaG, mu
uniform vec4 pairParams; // zetaA,zetaB,epsilon2,epsilon3
uniform vec2 gains;
uniform float fixedGenes[28];
out vec4 color;
vec2 f(ivec2 p,int k){return texelFetch(state,ivec3((p+N)%N,k),0).rg;}
float abs2(vec2 z){return dot(z,z);} vec2 mul(vec2 a,vec2 b){return vec2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);} vec2 conj(vec2 z){return vec2(z.x,-z.y);}
float freq(int k){return k==0?0.:(k%2==1?1.:-1.)*(.35+.65*float((k-1)/2)/13.);}
vec3 signedColor(float x){return mix(vec3(.35),x<0.?vec3(.18,.73,1.):vec3(1.,.47,.19),clamp(abs(x)*exposure,0.,1.));}
vec3 densityColor(vec3 rho,vec3 mean){if(tone==2)return clamp(.5+6.*exposure*(rho/max(mean,vec3(1e-8))-1.),0.,1.);return tone==0?1.-exp(-exposure*rho):clamp(exposure*rho,0.,1.);}
vec3 hue(float angle){return clamp(abs(6.*fract(angle/6.28318530718+vec3(0.,2./3.,1./3.))-3.)-1.,0.,1.);}
vec3 phaseColor(vec2 z,float n){return n<=1e-12?vec3(0):hue(atan(z.y,z.x))*(1.-exp(-exposure*sqrt(n)));}
float spinDensity(ivec2 p){float n=0.;for(int k=1;k<30;k++)n+=abs2(f(p,k));return n;}
float thetaAt(ivec2 p,int k,float n){return n>0.?2.*dot(f(p,1)/sqrt(n),f(p,k+2)/sqrt(n)):0.;}
void main(){
 ivec2 p=ivec2(gl_FragCoord.xy); vec2 a=f(p,0),b=f(p,30),z0=f(p,1);
 if(mode>=13&&mode<=16){vec2 z=mode==13?a:mode==14?b:f(p,component+1);float n=abs2(z);if(mode==16){n=min(n,abs2(z0));z=mul(z,conj(z0));}color=vec4(phaseColor(z,n),1.);return;}
 if(mode==36||mode==37){float n=abs2(f(p,component+1));color=vec4(mode==36?densityColor(vec3(n),vec3(means.y/29.)):vec3(1.-exp(-exposure*sqrt(n))),1.);return;}
 float n=0.,DZ=0.; vec2 B=vec2(0); vec2 z[29];
 for(int k=0;k<29;k++){z[k]=f(p,k+1);float s=abs2(z[k]);n+=s;B+=mul(z[k],z[k]);DZ+=freq(k)*s;}
 vec3 rho=vec3(abs2(a),n,abs2(b));float vis=smoothstep(0.,max(visibility,1e-12),n);
 if(mode<=3){color=vec4(mode==0?densityColor(rho,means):densityColor(vec3(rho[mode-1]),vec3(means[mode-1])),1.);return;}
 if(mode==27||mode==28){float v=mode==27?length(B)/max(n,1e-20):length(B-mul(z0,z0))/max(n-abs2(z0),1e-20);color=vec4(vec3(clamp(v,0.,1.)*vis),1.);return;}
 if(mode>=30&&mode<=33){vec3 Jx=vec3(0),Jy=vec3(0);for(int k=0;k<31;k++){vec2 u=k==0?a:k==30?b:z[k-1];vec2 gx=f(p+ivec2(1,0),k)-f(p-ivec2(1,0),k),gy=f(p+ivec2(0,1),k)-f(p-ivec2(0,1),k);int family=k==0?0:k==30?2:1;Jx[family]+=mul(conj(u),gx).y;Jy[family]+=mul(conj(u),gy).y;}Jx*=dispersion/(2.*dx);Jy*=dispersion/(2.*dx);if(mode==30){color=vec4(1.-exp(-exposure*sqrt(Jx*Jx+Jy*Jy)),1.);}else{int k=mode-31;vec2 j=vec2(Jx[k],Jy[k]);float m=length(j);color=vec4(m>0.?hue(atan(j.y,j.x))*(1.-exp(-exposure*m)):vec3(0),1.);}return;}
 float theta[28];float genes[28];for(int k=0;k<28;k++){theta[k]=n>0.?2.*dot(z0/sqrt(n),z[k+1]/sqrt(n)):0.;genes[k]=fixedMode!=0?fixedGenes[k]:theta[k];}
 if(mode==17){color=vec4(signedColor(theta[gene])*vis,1.);return;}
 if(mode==18){vec3 pr=vec3(0);for(int k=0;k<28;k++)pr+=theta[k]*cos(float(k+1)*vec3(1.37,2.19,2.93));color=vec4((.5+.5*sin(sensitivity*pr+vec3(0.,2.0943951,4.1887902)))*vis,1.);return;}
 if(mode==4||mode==5){int k=mode==4?0:12;color=vec4((.5+.5*clamp(exposure*vec3(theta[k],theta[k+1],theta[k+2]),-1.,1.))*vis,1.);return;}
 if(mode==10||mode==29){float sum=0.,count=0.;if(n>=visibility&&n>0.){for(int j=0;j<4;j++){ivec2 off=j==0?ivec2(1,0):j==1?ivec2(-1,0):j==2?ivec2(0,1):ivec2(0,-1);ivec2 pn=p+off;float nn=spinDensity(pn);if(nn<visibility||nn<=0.)continue;count++;if(mode==29){vec2 v=vec2(0);for(int k=0;k<29;k++)v+=mul(conj(z[k]),f(pn,k+1));sum+=abs2(v)/(n*nn);}else{for(int k=0;k<28;k++){float d=thetaAt(pn,k,nn)-theta[k];sum+=d*d;}}}}float v=count>0.?sum/count:0.;color=vec4(count==0.?vec3(.28):mode==29?vec3(clamp(v,0.,1.)):mix(vec3(.03,.08,.16),vec3(1.,.78,.22),1.-exp(-exposure*sqrt(v/28.)/dx)),1.);return;}
 vec3 den=refs+rho,q=rho/den,slope=refs/(den*den),inputQ=2.*q-1.;
 float sw=gains.x*sqrt(28./3.),sb=gains.y*sqrt(28.);vec3 h;
 for(int j=0;j<3;j++){float v=sb*genes[9+j];for(int i=0;i<3;i++)v+=sw*genes[3*j+i]*inputQ[i];h[j]=tanh(v);}
 vec4 G;for(int j=0;j<4;j++){float v=sb*genes[24+j];for(int i=0;i<3;i++)v+=sw*genes[12+3*j+i]*h[i];G[j]=tanh(v);}
 float lam=couplingParams.x,eta0=couplingParams.y,etaG=couplingParams.z,mu=couplingParams.w,za=pairParams.x,zb=pairParams.y;
 float C=2.*dot(a,b),T=eta0+etaG*q.y*G.w;vec2 P=za*mul(a,a)+zb*mul(b,b);
 vec4 weight=vec4(lam*vec3(q.x,q.x*q.z,q.z),etaG*C);float F=dot(weight,G);vec4 d2=weight*(1.-G*G);vec3 d1;
 for(int j=0;j<3;j++){float v=0.;for(int i=0;i<4;i++)v+=sw*genes[12+3*i+j]*d2[i];d1[j]=v*(1.-h[j]*h[j]);}
 vec3 dq=lam*vec3(G.x+q.z*G.y,0.,G.z+q.x*G.y);for(int i=0;i<3;i++)for(int j=0;j<3;j++)dq[i]+=2.*sw*genes[3*j+i]*d1[j];
 vec2 genetic=q.y*slope.xz*dq.xz;float W=q.y*F+eta0*C+mu*q.z*DZ+dot(P,B);
 float V1=(-baseline.x+baseline.y*rho.x)*rho.x+genetic.x,V3=pairParams.w+baseline.w*rho.z+genetic.y+mu*slope.z*DZ;
 float sa=2.*za*mul(mul(a,a),conj(B)).y,sbtr=2.*zb*mul(mul(b,b),conj(B)).y,sc=2.*T*mul(conj(a),b).y;
 vec3 c=vec3(0);if(mode==6)c=.5+.5*clamp(exposure*G.xyz,-1.,1.);else if(mode==7)c=signedColor(genetic.x);else if(mode==8)c=signedColor(genetic.y);else if(mode==9)c=signedColor(W);else if(mode==19)c=signedColor(G.w);else if(mode==20)c=signedColor(T);else if(mode==24)c=signedColor(sa);else if(mode==25)c=signedColor(sbtr);else if(mode==26)c=signedColor(sc);else if(mode==34)c=signedColor(V1);else if(mode==35)c=signedColor(V3);else if(mode==38)c=signedColor(sa+sbtr);else if(mode==39)c=signedColor(sc-sa);else if(mode==40)c=signedColor(-sc-sbtr);else if(mode==41)c=signedColor(mu*q.z);else if(mode==42)c=signedColor(G.x);else if(mode==43)c=signedColor(G.y);else if(mode==44)c=signedColor(G.z);color=vec4(c,1.);
}`;
export const screenShader=`#version 300 es
precision highp float;
uniform sampler2D image;uniform vec2 viewport,center;uniform float zoom;uniform int N;uniform ivec2 selected;uniform bool showSelected;
out vec4 color;
void main(){vec2 uv=center+(gl_FragCoord.xy-.5*viewport)/(min(viewport.x,viewport.y)*zoom);if(any(lessThan(uv,vec2(0)))||any(greaterThanEqual(uv,vec2(1)))){color=vec4(.027,.035,.047,1);return;}color=texture(image,uv);if(showSelected){vec2 mark=(uv-(vec2(selected)+.5)/float(N))*min(viewport.x,viewport.y)*zoom;float d=length(mark);if((abs(mark.x)<.8&&abs(mark.y)<11.&&abs(mark.y)>3.)||(abs(mark.y)<.8&&abs(mark.x)<11.&&abs(mark.x)>3.))color=vec4(1.,1.,1.,1.);}}`;
