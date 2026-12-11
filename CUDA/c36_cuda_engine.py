# C36 CUDA: canonical genome-preserving conversion, not the legacy browser C36 transport model.
# C28 base source: https://github.com/Robert-Wegner/simNLS/tree/57bc4057483d840d21bde38bf715519e22e7cc61/spinor
# This file is also embedded verbatim in the notebook (no external source needed).
import json, math, os, time, uuid, zipfile
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from visualizations import VIS_FORMAT, recording_plan, layout, pack_gpu, decode_selective, check_selected_backend, c36_decode, c36_interaction
try:
    import cupy as cp
    from cupyx.scipy.fft import get_fft_plan
except ImportError:
    cp = None
try:
    from IPython.display import display, FileLink
except ImportError:
    display = FileLink = None

SOURCE_COMMIT = 'b5fc9f425ba0c75d20d410c7a6325b9c86df8047'
ENGINE_VERSION = 'c36-cuda-warp-v2-selective'
FIELDS = ['psi1'] + [f'Z{k}' for k in range(37)] + ['psi3']
DEFAULTS = dict(format='spinor-nls-settings-v1', architecture='c36', mode='dynamic',
    grid=256, length=128, dt=0.005, seed=420, noiseScale=16, noiseAmplitude=3,
    relativePhases=True, batch=10, d1=0.5, d2=0.5, d3=0.5,
    a1=1.515, b1=1.6, a2=1.3, a3=0.25, r1=1, r2=1, r3=0.4,
    **{'lambda':3}, weightGain=1, biasGain=0.3, epsilon2=-0.25, epsilon3=-0.55,
    kappa12=0.35, kappa13=0.48, kappa23=0.30, interactionRestriction=1.0, midpointIterations=8)
OUTPUT_DEFAULTS = dict(duration=1000.0, snapshotInterval=0.8, blockSeconds=100.0,
    maxBlockMiB=512, compressionLevel=0, byteShuffle=False, pollSteps=64,
    selfTest=True, cudaGraphSteps=31, recording='densityRGB', visualizations=None)


def parse_settings(settings):
    cfg = json.loads(settings) if isinstance(settings, str) else dict(settings)
    if not isinstance(cfg, dict):
        raise ValueError('Settings must be a JSON object.')
    if 'parameters' in cfg:
        extra = set(cfg)-{'parameters','output','format'}
        if extra: raise ValueError(f'Unknown wrapper keys: {sorted(extra)}')
        cfg = {**cfg.get('parameters', {}), **({'output':cfg['output']} if 'output' in cfg else {})}
    out = cfg.pop('output', {})
    if not isinstance(out, dict): raise ValueError('output must be an object.')
    unknown = set(cfg)-set(DEFAULTS)-{'fixed'}
    if unknown: raise ValueError(f'Unknown C36 settings: {sorted(unknown)}')
    unknown = set(out)-set(OUTPUT_DEFAULTS)
    if unknown: raise ValueError(f'Unknown output settings: {sorted(unknown)}')
    p = {**DEFAULTS, **cfg}; o = {**OUTPUT_DEFAULTS, **out}
    if p['architecture']!='c36' or p['format']!='spinor-nls-settings-v1':
        raise ValueError('This engine accepts C36 spinor-nls-settings-v1 only.')
    if p['mode'] not in ('dynamic','fixed','decoupled'):
        raise ValueError('mode must be dynamic, fixed, or decoupled.')
    for key in ('grid','seed','noiseScale','batch','midpointIterations'):
        v = p[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or int(v)!=v:
            raise ValueError(f'{key} must be an integer.')
        p[key] = int(v)
    N=p['grid']
    if N<8 or N&(N-1) or N*N>=2**31:
        raise ValueError('grid must be a power of two >= 8 with grid² < 2³¹.')
    if p['noiseScale']<1 or p['midpointIterations']<0 or p['batch']<1:
        raise ValueError('noiseScale and batch must be positive; midpointIterations >= 0.')
    for key in ('relativePhases',):
        if not isinstance(p[key],bool): raise ValueError(f'{key} must be boolean.')
    for key in DEFAULTS:
        if key in ('format','architecture','mode','relativePhases','grid','seed','noiseScale','batch','midpointIterations'): continue
        v=p[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>np.finfo(np.float32).max:
            raise ValueError(f'{key} must be a finite float32-compatible number.')
        p[key]=float(v)
    for key in ('length','dt','r1','r2','r3','a2','a3','b1'):
        if p[key]<=0 or np.float32(p[key])<=0: raise ValueError(f'{key} must be positive.')
    for key in ('d1','d2','d3','noiseAmplitude'):
        if p[key]<0: raise ValueError(f'{key} must be nonnegative.')
    if not 0<=p['interactionRestriction']<=1: raise ValueError('interactionRestriction must be in [0,1].')
    if min(p[k] for k in ('kappa12','kappa13','kappa23'))<0: raise ValueError('Conversion scales must be nonnegative.')
    if p['mode']=='fixed':
        fixed=np.asarray(p.get('fixed'),dtype=np.float64)
        if fixed.shape!=(36,) or not np.isfinite(fixed).all() or np.linalg.norm(fixed)>1+1e-7:
            raise ValueError('Fixed mode requires 36 finite genes with Euclidean norm <= 1.')
        p['fixed']=fixed.tolist()
    else:
        if p.get('fixed') is not None: raise ValueError('fixed genes are only valid in fixed mode.')
        p.pop('fixed',None)
    if p['mode']=='decoupled': p['lambda']=p['kappa12']=p['kappa13']=p['kappa23']=0.0
    for key in ('duration','snapshotInterval','blockSeconds','maxBlockMiB'):
        v=o[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:
            raise ValueError(f'output.{key} must be positive.')
    for key in ('compressionLevel','pollSteps','cudaGraphSteps'):
        v=o[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or int(v)!=v:
            raise ValueError(f'output.{key} must be an integer.')
        o[key]=int(v)
    if not 0<=o['compressionLevel']<=9 or o['pollSteps']<1 or not 0<=o['cudaGraphSteps']<=64:
        raise ValueError('compressionLevel 0..9, pollSteps >= 1, cudaGraphSteps 0..64.')
    for key in ('byteShuffle','selfTest'):
        if not isinstance(o[key],bool): raise ValueError(f'output.{key} must be boolean.')
    if o['visualizations'] is not None:
        keys=recording_plan(o['visualizations'],p)
        # Preserve the fast original formats for pure full-field or RGB recording.
        o['recording']='raw' if keys==['fields'] else 'densityRGB' if keys==['densityRGB'] else 'selective'
    elif o['recording'] not in ('raw','densityRGB'):
        raise ValueError('output.recording must be raw or densityRGB, or supply output.visualizations.')
    if o['recording']!='raw': o['byteShuffle']=False
    # All states are at exact integer timesteps. No fractional end step.
    for key in ('duration','snapshotInterval'):
        steps=round(o[key]/p['dt'])
        if steps<1 or not math.isclose(steps*p['dt'],o[key],rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError(f'output.{key} must be a positive integer multiple of dt.')
    return p,o


# --- Reproduce simNLS initial.js, including Mulberry32 and seeded torus noise. ---
class JSRandom:
    def __init__(self,seed): self.state=int(seed)&0xffffffff
    def __call__(self):
        mask=0xffffffff
        self.state=(self.state+0x6d2b79f5)&mask
        s=self.state
        b=((s^(s>>15))*(s|1))&mask
        b=(b^((b+((b^(b>>7))*(b|61)))&mask))&mask
        return ((b^(b>>14))&mask)/4294967296.0


def perlin(random,scale,N):
    out=np.zeros((N,N),np.float64)
    coord=np.arange(N,dtype=np.float64)/N
    for period,weight in ((2,4),(4,2),(8,1)):
        size=period*scale
        angles=np.fromiter((2*math.pi*random() for _ in range(size*size)),np.float64,count=size*size).reshape(size,size)
        gx,gy=np.cos(angles),np.sin(angles)
        u=coord*size; i=np.floor(u).astype(np.int64); j=(i+1)%size
        d=u-i; dx=d[None,:]; dy=d[:,None]
        f=d*d*d*(d*(d*6-15)+10); fx=f[None,:]; fy=f[:,None]
        a=gx[i[:,None],i[None,:]]*dx+gy[i[:,None],i[None,:]]*dy
        b=gx[i[:,None],j[None,:]]*(dx-1)+gy[i[:,None],j[None,:]]*dy
        c=gx[j[:,None],i[None,:]]*dx+gy[j[:,None],i[None,:]]*(dy-1)
        e=gx[j[:,None],j[None,:]]*(dx-1)+gy[j[:,None],j[None,:]]*(dy-1)
        lower=a+(b-a)*fx; upper=c+(e-c)*fx
        out+=weight*(lower+(upper-lower)*fy)
    return out/(7*math.sqrt(2))


def fourier_modes(random,frequency):
    radius=math.ceil(3*math.sqrt(frequency)); candidates=[]
    for x in range(radius+1):
        for y in range(-radius,radius+1):
            if x==0 and y<=0: continue
            length=math.hypot(x,y)
            if length<=radius: candidates.append((x,y,length))
    modes=[]
    for _ in range(min(20,len(candidates))):
        i=int(random()*len(candidates)); x,y,length=candidates[i]
        candidates[i]=candidates[-1]; candidates.pop()
        weight=math.exp(-1.6*(length/radius)**2)
        modes.append((x,y,2*math.pi*random(),weight))
    return modes


def fourier_texture(modes,N):
    # Exactly the same periodic cosine series as initial.js, evaluated by FFT.
    # Both +/- contributions are added even if a small grid aliases modes.
    spec=np.zeros((N,N),np.complex128)
    total=sum(w for _,_,_,w in modes)
    for x,y,phase,w in modes:
        z=(0.5*N*N*w/total)*complex(math.cos(phase),math.sin(phase))
        spec[y%N,x%N]+=z; spec[(-y)%N,(-x)%N]+=z.conjugate()
    return np.fft.ifft2(spec).real


def initial_state(p):
    N=p['grid']; amp=p['noiseAmplitude']; scale=p['noiseScale']
    rng=JSRandom(p['seed']); genetic=JSRandom(p['seed']^0x85ebca6b)
    physical=[perlin(rng,scale,N) for _ in range(6)]
    origins=[2*math.pi*rng() for _ in range(3)]
    rho=[np.maximum(0,v*(1+k*amp*physical[i])) for i,(v,k) in enumerate(zip((.45,.10,.40),(.15,.12,.25)))]
    phases=[origins[i]+k*amp*physical[3+i] for i,k in enumerate((.5,.35,.7))]
    u=np.zeros((39,N,N),dtype=np.complex64)
    u[0]=np.sqrt(rho[0])*np.exp(1j*phases[0]); u[38]=np.sqrt(rho[2])*np.exp(1j*phases[2])
    reference=np.sqrt(rho[1])/math.hypot(1,amp)
    u[1]=reference*np.exp(1j*phases[1])
    if amp==0: return u
    # Preserve the original C28 RNG sequence before appending six new textures.
    norm2=np.zeros((N,N),np.float64)
    for first,count in [(2,36)]:
        for k in range(count*(2 if p['relativePhases'] else 1)):
            texture=fourier_texture(fourier_modes(genetic,scale),N)
            if k>=count:
                texture*=.15; u[first+k-count].imag=texture
            else: u[first+k].real=texture
            norm2+=texture*texture
    zero=norm2==0
    u[2].real[zero]=1
    norm2[zero]=1
    factor=reference*amp/np.sqrt(norm2)*np.exp(1j*phases[1])
    for k in range(2,38): u[k]*=factor
    return u


# --- Independent vectorized CPU reference, used only for the tiny startup test. ---
def cpu_rate(u,p):
    """Independent vectorized reference, shape [39, ...], derivative du/dt."""
    u=np.asarray(u,dtype=np.complex128); a=u[0]; Z=u[1:-1]; c=u[-1]
    r=np.stack((abs(a)**2,np.sum(abs(Z)**2,axis=0),abs(c)**2)); n=r[1]
    theta,chi,rel,unit=c36_decode(Z,np)
    q,sl,h,G,w,dq,t=c36_interaction(r,theta,chi,a,c,p,np)
    fn=p['epsilon2']+p['a2']*n+sl[1]*np.sum(w*G,axis=0)+q[1]*sl[1]*dq[1]
    # Explicit derivative of sqrt(n) in chi, holding Phi fixed.
    safe=np.where(n>0,n,1); root=np.sqrt(safe)
    k12,k13,k23=[p[k] for k in ('kappa12','kappa13','kappa23')]
    coh=k12*G[3]*a+k23*G[5]*c
    fn+=q[1]*(chi.conj()*coh).real/safe
    J=2*q[1]*(chi.conj()*coh).imag
    X,Y=rel.real,rel.imag; L=np.sum(X*Y,axis=0)
    t=q[1]*t
    A=fn-(np.sum(t*theta,axis=0)/2+J*L)/safe
    Dphase=J+np.sum(t*Y,axis=0)+J*np.sum(Y*Y-X*X,axis=0)
    f=np.empty_like(u)
    f[0]=((-p['a1']+p['b1']*r[0])*r[0]+q[1]*sl[0]*dq[0])*a+q[1]*(k12*G[3]*chi+k13*G[4]*c)
    f[-1]=(p['epsilon3']+p['a3']*r[2]+q[1]*sl[2]*dq[2])*c+q[1]*(k23*G[5]*chi+k13*G[4]*a)
    f[1:-1]=A*Z
    f[2:-1]+=.5*unit*(t+J*(Y+1j*X))/root
    a0=abs(Z[0]);f[1]+=.5j*unit*Dphase/np.where(a0>0,a0,1)
    f[1:-1]=np.where(n>0,f[1:-1],0)
    return -1j*f


def cpu_energy(u,p):
    u=np.asarray(u,dtype=np.complex128);a,c=u[0],u[-1];Z=u[1:-1]
    r=np.stack((abs(a)**2,np.sum(abs(Z)**2,axis=0),abs(c)**2));theta,chi,_,_=c36_decode(Z,np)
    q,sl,h,G,w,dq,t=c36_interaction(r,theta,chi,a,c,p,np)
    return -p['a1']/2*r[0]**2+p['b1']/3*r[0]**3+p['epsilon2']*r[1]+p['a2']/2*r[1]**2+p['epsilon3']*r[2]+p['a3']/2*r[2]**2+q[1]*np.sum(w*G,axis=0)


def cpu_midpoint(u,p):
    u=np.asarray(u,np.complex128); h=p['dt']
    mid=u+.5*h*cpu_rate(u,p)
    for _ in range(p['midpointIterations']): mid=u+.5*h*cpu_rate(mid,p)
    return u+h*cpu_rate(mid,p)


CUDA_SOURCE = r'''
// C36: one warp per spatial site; primary lanes psi1,Z0,...,Z28,psi3,padding.
// Lanes 2..9 also hold Z29..Z36 in a second register pair.
// A shared-memory tile reconciles spatially contiguous cuFFT storage with
// warp-local component storage. No global intermediate midpoint states.
#define FULL 0xffffffffu
__device__ __forceinline__ float2 add2(float2 a,float2 b){return make_float2(a.x+b.x,a.y+b.y);}
__device__ __forceinline__ float2 scale2(float a,float2 b){return make_float2(a*b.x,a*b.y);}
__device__ __forceinline__ float2 mul2(float2 a,float2 b){return make_float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
__device__ __forceinline__ float2 conj2(float2 a){return make_float2(a.x,-a.y);}
__device__ __forceinline__ float dot2(float2 a,float2 b){return a.x*b.x+a.y*b.y;}
__device__ __forceinline__ float2 stage2(float2 a,float h,float2 b){return make_float2(fmaf(h,b.x,a.x),fmaf(h,b.y,a.y));}
__device__ __forceinline__ float sh(float x,int lane){return __shfl_sync(FULL,x,lane);}
__device__ __forceinline__ float2 sh2(float2 x,int lane){return make_float2(sh(x.x,lane),sh(x.y,lane));}
__device__ __forceinline__ float sumw(float x){
    #pragma unroll
    for(int s=16;s>0;s>>=1) x+=__shfl_xor_sync(FULL,x,s);
    return x;
}
__device__ __forceinline__ float2 sumw2(float2 x){return make_float2(sumw(x.x),sumw(x.y));}
__device__ __forceinline__ float gene_at(float g,int k){return sh(g,k+2);}
__device__ __forceinline__ int clampi(int x,int lo,int hi){return x<lo?lo:(x>hi?hi:x);}
__device__ __forceinline__ float gene36(float g,float ge,int k){const float a=sh(g,clampi(k+2,0,31)),b=sh(ge,clampi(k-26,0,31));return k<28?a:b;}
// All warp lanes execute all shuffles. The uniform vacuum branch is safe.
__device__ __forceinline__ void rate(float2 v,float2 e,int lane,const float* fixed,float2 &dv,float2 &de){
    const bool extra=lane>=2 && lane<=9, iz=lane>=1 && lane<=29, ig=lane>=2 && lane<=29;
    const float2 a=sh2(v,0), z0=sh2(v,1), c=sh2(v,30);
    const float n=sumw((iz?dot2(v,v):0.f)+(extra?dot2(e,e):0.f));
    const float a0=sqrtf(dot2(z0,z0));
    if(n==0.f){float r1=dot2(a,a),r3=dot2(c,c);float f=lane==0?(-A1+B1*r1)*r1:lane==30?EPS3+A3*r3:0.f;dv=make_float2(f*v.y,-f*v.x);de=make_float2(0,0);return;}
    if(!(n>0.f && a0>0.f)){float bad=nanf("");dv=make_float2(bad,bad);de=make_float2(bad,bad);return;}
    const float root=sqrtf(n), inv=1.f/root;
    const float2 unit=scale2(1.f/a0,z0);
    const float2 rel=ig?scale2(inv,mul2(conj2(unit),v)):make_float2(0,0);
    const float2 re=extra?scale2(inv,mul2(conj2(unit),e)):make_float2(0,0);
    const float L=sumw(rel.x*rel.y+re.x*re.y);
    float sn,cs;sincosf(L,&sn,&cs);
    const float2 chi=scale2(root,mul2(unit,make_float2(cs,sn)));
    const float r1=dot2(a,a),r3=dot2(c,c);
    const float i1=1.f/(R1+r1),i2=1.f/(R2+n),i3=1.f/(R3+r3);
    const float q1=r1*i1,q2=n*i2,q3=r3*i3;
    const float x0=2*q1-1,x1=2*q2-1,x2=2*q3-1;
    #if FIXED_GENOME
    const float g=ig?fixed[lane-2]:0.f,ge=extra?fixed[lane+26]:0.f;
    #else
    const float g=rel.x,ge=re.x;
    #endif
    const int j=lane%3,k=lane%6;
    const float h=tanhf(SB*gene36(g,ge,9+j)+SW*(gene36(g,ge,3*j)*x0+gene36(g,ge,3*j+1)*x1+gene36(g,ge,3*j+2)*x2));
    const float h0=sh(h,0),h1=sh(h,1),h2=sh(h,2);
    const float z=SB*gene36(g,ge,30+k)+SW*(gene36(g,ge,12+3*k)*h0+gene36(g,ge,13+3*k)*h1+gene36(g,ge,14+3*k)*h2);
    const float mx=fmaxf(fmaxf(fmaxf(sh(z,0),sh(z,1)),fmaxf(sh(z,2),sh(z,3))),fmaxf(sh(z,4),sh(z,5)));
    const float ex=expf(z-mx);
    const float p=ex/(sh(ex,0)+sh(ex,1)+sh(ex,2)+sh(ex,3)+sh(ex,4)+sh(ex,5));
    const float pd=(sh(p,0)+sh(p,1)+sh(p,2))/3.f;
    const float ind=k<3?tanhf(z):1.f/(1.f+expf(-z));
    const float G=(1.f-ALPHA)*ind+ALPHA*(k<3?1.5f*(pd-p):p);
    const float w0=LAMBDA*q1,w1=LAMBDA*q1*q3,w2=LAMBDA*q3;
    const float w3=2*K12*dot2(chi,a),w4=2*K13*dot2(a,c),w5=2*K23*dot2(chi,c);
    const float w=k==0?w0:k==1?w1:k==2?w2:k==3?w3:k==4?w4:w5;
    const float sp=k<3?1.5f*ALPHA*((w0+w1+w2)/3.f-w):ALPHA*w;
    const float spP=sp*p;
    const float dp=sh(spP,0)+sh(spP,1)+sh(spP,2)+sh(spP,3)+sh(spP,4)+sh(spP,5);
    const float d2=(1.f-ALPHA)*w*(k<3?1.f-ind*ind:ind*(1.f-ind))+p*(sp-dp);
    const float G0=sh(G,0),G1=sh(G,1),G2=sh(G,2),G3=sh(G,3),G4=sh(G,4),G5=sh(G,5);
    const float F=w0*G0+w1*G1+w2*G2+w3*G3+w4*G4+w5*G5;
    float d1=0.f;
    #pragma unroll
    for(int row=0;row<6;row++)d1+=gene36(g,ge,12+3*row+j)*sh(d2,row);
    d1*=SW*(1.f-h*h);
    const float d10=sh(d1,0),d11=sh(d1,1),d12=sh(d1,2);
    const float direct=j==0?LAMBDA*(G0+q3*G1):j==2?LAMBDA*(G2+q1*G1):0.f;
    const float dq=direct+2.f*SW*(gene36(g,ge,j)*d10+gene36(g,ge,3+j)*d11+gene36(g,ge,6+j)*d12);
    const float dq1=sh(dq,0),dq2=sh(dq,1),dq3=sh(dq,2);
    float t=0.f,te=0.f;
    #if !FIXED_GENOME
    const int gene=clampi(lane-2,0,27),col=gene%3;
    const int row1=clampi(gene<9?gene/3:gene-9,0,2),row2=clampi((gene-12)/3,0,5);
    const float gd1=sh(d1,row1),gd2=sh(d2,row2),hc=sh(h,col);
    const float xc=col==0?x0:col==1?x1:x2;
    t=ig?q2*(gene<9?SW*gd1*xc:gene<12?SB*gd1:SW*gd2*hc):0.f;
    const int eg=clampi(lane+26,28,35),erow=clampi(eg<30?(eg-12)/3:eg-30,0,5);
    const float ed2=sh(d2,erow),eh=sh(h,eg%3);
    te=extra?q2*(eg<30?SW*ed2*eh:SB*ed2):0.f;
    #endif
    const float2 coh=add2(scale2(K12*G3,a),scale2(K23*G5,c));
    const float2 cc=mul2(conj2(chi),coh);
    const float J=2.f*q2*cc.y;
    const float fn=EPS2+A2*n+R2*i2*i2*F+q2*R2*i2*i2*dq2+q2*cc.x/n;
    const float A=fn-(.5f*sumw(t*rel.x+te*re.x)+J*L)/n;
    const float DP=J+sumw(t*rel.y+te*re.y)+J*sumw(rel.y*rel.y-rel.x*rel.x+re.y*re.y-re.x*re.x);
    float2 force=make_float2(0,0);
    if(lane==0){const float V=(-A1+B1*r1)*r1+q2*R1*i1*i1*dq1;force=add2(scale2(V,a),scale2(q2,add2(scale2(K12*G3,chi),scale2(K13*G4,c))));}
    else if(lane==30){const float V=EPS3+A3*r3+q2*R3*i3*i3*dq3;force=add2(scale2(V,c),scale2(q2,add2(scale2(K23*G5,chi),scale2(K13*G4,a))));}
    else if(lane==1)force=add2(scale2(A,v),scale2(.5f*DP/a0,make_float2(-unit.y,unit.x)));
    else if(ig)force=add2(scale2(A,v),scale2(.5f*inv,mul2(unit,make_float2(t+J*rel.y,J*rel.x))));
    dv=make_float2(force.y,-force.x);
    float2 fe=extra?add2(scale2(A,e),scale2(.5f*inv,mul2(unit,make_float2(te+J*re.y,J*re.x)))):make_float2(0,0);
    de=make_float2(fe.y,-fe.x);
}

extern "C" __global__ void local_c36(float2* state,int M,const float* fixed){
    // 8 warps, 8 spatial sites. Extra eight components reuse lanes 2..9.
    __shared__ float2 tile[40][9];
    const int tid=threadIdx.x,field=tid>>3,slot=tid&7;
    const int point=blockIdx.x*8+slot;
    tile[field][slot]=point<M?state[(unsigned long long)field*M+point]:make_float2(0,0);
    if(field<7) tile[field+32][slot]=point<M?state[(unsigned long long)(field+32)*M+point]:make_float2(0,0);
    __syncthreads();
    const int lane=tid&31,warp=tid>>5;
    const bool extra=lane>=2 && lane<=9;
    const float2 u=lane==31?make_float2(0,0):tile[lane==30?38:lane][warp];
    const float2 e=extra?tile[lane+28][warp]:make_float2(0,0);
    float2 dv,de;
    rate(u,e,lane,fixed,dv,de);
    float2 mid=stage2(u,0.5f*DT,dv), me=stage2(e,0.5f*DT,de);
    #pragma unroll 1
    for(int k=0;k<MIDPOINT_ITERS;k++){
        rate(mid,me,lane,fixed,dv,de);
        mid=stage2(u,0.5f*DT,dv); me=stage2(e,0.5f*DT,de);
    }
    rate(mid,me,lane,fixed,dv,de);
    if(lane!=31) tile[lane==30?38:lane][warp]=stage2(u,DT,dv);
    if(extra) tile[lane+28][warp]=stage2(e,DT,de);
    __syncthreads();
    if(point<M){
        state[(unsigned long long)field*M+point]=tile[field][slot];
        if(field<7) state[(unsigned long long)(field+32)*M+point]=tile[field+32][slot];
    }
}

extern "C" __global__ void kinetic_phase(float2* state,const float2* phase,int M){
    const int i=blockIdx.x*blockDim.x+threadIdx.x, f=blockIdx.y;
    if(i>=M) return;
    const int family=f==0?0:f==38?2:1;
    const unsigned long long offset=(unsigned long long)f*M+i;
    state[offset]=mul2(state[offset],phase[(unsigned long long)family*M+i]);
}
'''

def cuda_source(p):
    constants={'A1':p['a1'],'B1':p['b1'],'A2':p['a2'],'A3':p['a3'],
        'R1':p['r1'],'R2':p['r2'],'R3':p['r3'],'LAMBDA':p['lambda'],
        'SW':p['weightGain']*math.sqrt(36/3),'SB':p['biasGain']*math.sqrt(36),
        'EPS2':p['epsilon2'],'EPS3':p['epsilon3'],'K12':p['kappa12'],'K13':p['kappa13'],'K23':p['kappa23'],
        'ALPHA':p['interactionRestriction'],'DT':p['dt']}
    # Scientific notation ensures that every literal is valid C/C++ float syntax.
    defines='\n'.join(f'#define {k} ({v:.17e}f)' for k,v in constants.items())
    defines+=f'\n#define FIXED_GENOME {int(p["mode"]=="fixed")}\n#define MIDPOINT_ITERS {p["midpointIterations"]}\n'
    return defines+CUDA_SOURCE


RGB_SOURCE = r"""
extern "C" __global__ void density_rgb(const float2* state, unsigned char* rgb,
                                      float* density, int M) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=M) return;
    float r[3]={0.f,0.f,0.f};
    #pragma unroll
    for(int k=0;k<39;k++) {
        float2 z=state[k*M+i];
        float a=z.x*z.x+z.y*z.y;
        int family=k==0?0:(k==38?2:1);
        r[family]+=a;
    }
    #pragma unroll
    for(int j=0;j<3;j++) {
        density[j*M+i]=r[j];
        float c=-expm1f(-3.f*r[j]);
        rgb[3*i+j]=(unsigned char)__float2uint_rn(255.f*fminf(1.f,fmaxf(0.f,c)));
    }
}
"""

class C36GPU:
    def __init__(self,p,o):
        if cp is None: raise RuntimeError('CuPy is not available. Run the installation cell first.')
        self.p=p; self.o=o; self.N=p['grid']; self.M=self.N**2
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.graph=None; self.graph_steps=0
        with self.stream:
            self.module=cp.RawModule(code=cuda_source(p),options=('--std=c++14',),backend='nvrtc')
            self.local_kernel=self.module.get_function('local_c36')
            self.phase_kernel=self.module.get_function('kinetic_phase')
            self.fixed=cp.asarray(p.get('fixed',[0.0]*36),dtype=cp.float32)
            if o['selfTest']: self.test_local()
            host=initial_state(p)
            self.state=cp.asarray(host)
            self.plan=get_fft_plan(self.state,axes=(-2,-1),value_type='C2C')
            k=2*np.pi*np.fft.fftfreq(self.N,d=p['length']/self.N)
            k2=k[None,:]**2+k[:,None]**2
            d=np.array([p['d1'],p['d2'],p['d3']])[:,None,None]
            # The direct cuFFT inverse is unnormalized. Fold 1/M into the
            # phase multiply so normalization costs no extra kernel or pass.
            self.phases={h:cp.asarray((np.exp(-.5j*h*d*k2)/self.M).astype(np.complex64))
                         for h in (p['dt']/2,p['dt'])}
            # Verify plan, layout and inverse normalization on the actual grid.
            # Restore the original state exactly afterwards.
            if o['selfTest']:
                self.kinetic(p['dt']/2)
                ds=np.array([p['d1']]+[p['d2']]*37+[p['d3']])[:,None,None]
                # Small spatial sample of fields, not just density or magnitude.
                selected=[0,1,7,29,30,37,38]
                gpu=cp.asnumpy(self.state[cp.asarray(selected)],stream=self.stream)
                expected=np.fft.ifft2(np.fft.fft2(host[selected],axes=(-2,-1))*
                    np.exp(-.25j*p['dt']*ds[selected]*k2),axes=(-2,-1))
                err=np.max(abs(gpu-expected))
                limit=3e-5*max(1.0,float(np.max(abs(expected))))
                if not np.isfinite(err) or err>limit:
                    raise RuntimeError(f'GPU kinetic self-test failed: max error {err:.3g} > {limit:.3g}')
                print(f'Kinetic self-test: max complex error {err:.3g}')
                self.state.set(host,stream=self.stream)
            self.stream.synchronize()
            if o['cudaGraphSteps']:
                self.capture_graph(host,o['cudaGraphSteps'])
        del host
        print(f'CUDA local kernel: {self.local_kernel.num_regs} registers/thread, '
              f'{self.local_kernel.local_size_bytes} bytes local memory/thread')

    def test_local(self):
        # Distinct states include empty Z, empty scalar fields, low density and
        # coherent spinors. Comparison uses the same fixed iteration count.
        rng=np.random.default_rng(1408)
        u=(rng.standard_normal((39,16))+1j*rng.standard_normal((39,16))).astype(np.complex64)
        u[0]*=.5; u[38]*=.5; u[1:38]*=.08
        u[1:38,0]=0; u[[0,38],1]=0; u[:,2]=0; u[1:38,3]*=1e-8
        u[1:38,4]=u[1:38,4].real*np.exp(0.7j)
        x=cp.asarray(u)
        self.local_kernel((2,),(256,),(x,np.int32(16),self.fixed))
        got=cp.asnumpy(x,stream=self.stream)
        expected=cpu_midpoint(u,self.p)
        err=float(np.max(abs(got-expected)))
        limit=3e-5*max(1.0,float(np.max(abs(expected))))
        if not np.isfinite(err) or err>limit:
            raise RuntimeError(f'GPU local self-test failed: max error {err:.3g} > {limit:.3g}')
        print(f'Local C36 self-test: max complex error {err:.3g}')

    def kinetic(self,h):
        self.plan.fft(self.state,self.state,cp.cuda.cufft.CUFFT_FORWARD)
        self.phase_kernel(((self.M+255)//256,39),(256,),
                          (self.state,self.phases[h],np.int32(self.M)))
        self.plan.fft(self.state,self.state,cp.cuda.cufft.CUFFT_INVERSE)

    def local(self):
        self.local_kernel(((self.M+7)//8,),(256,),
                          (self.state,np.int32(self.M),self.fixed))

    def capture_graph(self,host,count):
        # Optional advanced mode. Off by default until the ordinary path works.
        # Warm up both CUDA kernels and cuFFT outside capture; restore t=0.
        self.local(); self.kinetic(self.p['dt']); self.stream.synchronize()
        self.state.set(host,stream=self.stream); self.stream.synchronize()
        try:
            self.stream.begin_capture()
            try:
                for _ in range(count): self.local(); self.kinetic(self.p['dt'])
            finally:
                graph=self.stream.end_capture()
            self.graph=graph; self.graph_steps=count
            print(f'CUDA graph enabled: {count} interior steps per launch.')
        except Exception as exc:
            # Restore exact initial state if a driver/library rejects capture.
            self.graph=None; self.graph_steps=0
            try:
                self.stream.synchronize()
            except Exception:
                self.stream=cp.cuda.Stream(non_blocking=True)
            with self.stream:
                self.state.set(host,stream=self.stream); self.stream.synchronize()
            print(f'CUDA graph unavailable; ordinary launches will be used: {exc}')

    def advance(self,count,poll):
        # Exact Strang boundaries at every stored snapshot. Adjacent half
        # kinetic steps combine into full steps inside each interval.
        h=self.p['dt']; poll_steps=self.o['pollSteps']
        with self.stream:
            self.kinetic(h/2)
            left=count-1
            while left:
                if self.graph is not None and left>=self.graph_steps:
                    self.graph.launch(stream=self.stream); left-=self.graph_steps
                else:
                    chunk=min(left,poll_steps)
                    for _ in range(chunk): self.local(); self.kinetic(h)
                    left-=chunk
                # Bounded GPU queue; no CPU array transfers here.
                self.stream.synchronize(); poll()
            self.local(); self.kinetic(h/2)
            self.stream.synchronize()

    def snapshot(self):
        return cp.asnumpy(self.state,stream=self.stream)

    def recorded_frame(self):
        if self.o['recording']=='selective':
            with self.stream:
                if not hasattr(self,'recording_keys'):
                    self.recording_keys=recording_plan(self.o['visualizations'],self.p)
                    if self.o['selfTest']:check_selected_backend(self.state,self.p,self.recording_keys,cp)
                payload,density=pack_gpu(self.state,self.p,self.recording_keys,cp)
                mass=cp.asnumpy(density.sum(axis=(1,2),dtype=cp.float64),stream=self.stream)*(self.p['length']/self.N)**2
                if not np.isfinite(mass).all(): raise FloatingPointError('Nonfinite density: reference component may have vanished or midpoint failed. Reduce dt and inspect referenceFraction.')
                return cp.asnumpy(payload,stream=self.stream),mass.tolist()
        if self.o['recording']=='raw':
            frame=self.snapshot()
            if not np.isfinite(frame).all():
                raise FloatingPointError('Nonfinite state: reference component may have vanished or midpoint failed. Reduce dt and inspect referenceFraction.')
            return frame, None
        with self.stream:
            if not hasattr(self,'rgb_kernel'):
                self.rgb_kernel=cp.RawKernel(RGB_SOURCE,'density_rgb')
                self.rgb=cp.empty((self.N,self.N,3),dtype=cp.uint8)
                self.density=cp.empty((3,self.M),dtype=cp.float32)
            self.rgb_kernel(((self.M+255)//256,),(256,),
                            (self.state,self.rgb,self.density,np.int32(self.M)))
            sums=self.density.sum(axis=1,dtype=cp.float64)
            mass=cp.asnumpy(sums,stream=self.stream)*(self.p['length']/self.N)**2
            if not np.isfinite(mass).all():
                raise FloatingPointError('Nonfinite density: reference component may have vanished or midpoint failed. Reduce dt and inspect referenceFraction.')
            return cp.asnumpy(self.rgb,stream=self.stream), mass.tolist()


# --- Lossless, independently readable data blocks. ---
def masses(frame,length):
    N=frame.shape[1]; cell_area=(length/N)**2
    a=frame.view(np.float32).reshape(39,-1)
    per_field=np.einsum('ij,ij->i',a,a,dtype=np.float64)*cell_area
    return [float(per_field[0]),float(per_field[1:38].sum()),float(per_field[38])]


def write_block(directory,run_id,index,frames,p,o,initial_mass):
    """Only CPU work. Each ZIP member is a full complex64 state or a rendered RGB8 frame."""
    path=directory/f'block_{index:06d}.zip'; partial=path.with_suffix('.zip.part')
    level=o['compressionLevel']; compressed=level>0
    rgb=o['recording']=='densityRGB'; selective=o['recording']=='selective'
    manifest=dict(format='simnls-c36-raw-block-v1',engine=ENGINE_VERSION,
        source_commit=SOURCE_COMMIT,run_id=run_id,block_index=index,
        settings=p,output=o,fields=FIELDS,grid=p['grid'],length=p['length'],dt=p['dt'],
        dtype='<f4',shape=[39,p['grid'],p['grid'],2],axes=['field','y','x','real_imag'],
        complex_order=['real','imag'],order='C',boundary='periodic',
        spatial_coordinates='x=j*length/grid, y=i*length/grid',
        encoding='f32-byte-shuffle-4' if o['byteShuffle'] else 'raw-f32',
        compression='ZIP_DEFLATE' if compressed else 'ZIP_STORED',
        initial_total_mass=initial_mass,frames=[])
    if rgb:
        # Existing RGB wire format is architecture-independent; settings.architecture is c36.
        manifest.update(format='simnls-c28-density-rgb-block-v1',
            fields=['rho1_rgb','rho2_rgb','rho3_rgb'], dtype='|u1',
            shape=[p['grid'],p['grid'],3], axes=['y','x','rgb'],
            encoding='rgb8', rendering=dict(mode='densityRGB',tone='exponential',exposure=3))
        manifest.pop('complex_order')
    if selective:
        datasets=layout(recording_plan(o['visualizations'],p),p)
        manifest.update(format=VIS_FORMAT,encoding='datasets-v1',datasets=datasets,
                        fields=[d['id'] for d in datasets],dtype='|u1',
                        shape=[sum(d['bytes'] for d in datasets)],axes=['byte'])
        manifest.pop('complex_order',None)
    try:
        with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED,
                             compresslevel=level if compressed else None,allowZip64=True) as archive:
            for step,elapsed,frame,m in frames:
                name=f'frame_{step:012d}.bin'
                # Explicit little-endian. Shuffle groups equal-significance
                # bytes together before DEFLATE (strictly reversible).
                if rgb or selective:
                    payload=np.ascontiguousarray(frame,dtype=np.uint8)
                else:
                    raw=np.ascontiguousarray(frame,dtype='<c8').view(np.uint8).reshape(-1,4)
                    payload=np.ascontiguousarray(raw.T) if o['byteShuffle'] else raw
                with archive.open(name,'w',force_zip64=payload.nbytes>=2**31) as f:
                    f.write(memoryview(payload).cast('B'))
                if m is None: m=masses(frame,p['length'])
                total=sum(m)
                manifest['frames'].append(dict(file=name,step=step,time=step*p['dt'],
                    wall_seconds=elapsed,raw_bytes=frame.nbytes,mass=m,total_mass=total,
                    relative_mass_drift=(total-initial_mass)/initial_mass if initial_mass else None))
            archive.writestr('manifest.json',json.dumps(manifest,indent=2,allow_nan=False))
        os.replace(partial,path)  # Atomic publication: no half-written ZIP links.
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return path,manifest,path.stat().st_size,sum(f.nbytes for _,_,f,_ in frames)


class BlockWriter:
    def __init__(self,directory,run_id,p,o,initial_mass):
        self.directory=directory; self.run_id=run_id; self.p=p; self.o=o
        self.initial_mass=initial_mass; self.index=0
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='c36-zip')
        self.pending=[]
    def publish(self,result):
        path,m,compressed,raw=result
        last=m['frames'][-1]; drift=last['relative_mass_drift']
        drift_text='n/a' if drift is None else f'{drift:+.2e}'
        print(f'{path.name}: {len(m["frames"])} frames, t={m["frames"][0]["time"]:.3f}..{last["time"]:.3f}, '
              f'{compressed/2**20:.1f} MiB ({compressed/raw:.0%} of raw), mass drift {drift_text}',flush=True)
        if drift is not None and abs(drift)>1e-3:
            print('WARNING: total mass drift > 0.1%; inspect convergence/consider smaller dt.',flush=True)
        if display is not None: display(FileLink(str(path)))
    def poll(self,wait=False):
        while self.pending and (wait or self.pending[0].done()):
            future=self.pending.pop(0); self.publish(future.result())
            if wait: break
    def submit(self,frames):
        self.poll()
        # Bound host RAM and avoid unbounded disk backlog. One writer, at most
        # two submitted blocks. The simulation pauses if compression falls behind.
        while len(self.pending)>=2: self.poll(wait=True)
        future=self.pool.submit(write_block,self.directory,self.run_id,self.index,frames,self.p,self.o,self.initial_mass)
        self.index+=1; self.pending.append(future)
    def finish(self):
        try:
            while self.pending: self.poll(wait=True)
        finally:
            self.pool.shutdown(wait=True)


def read_frame(block,index=-1):
    """Small reference decoder for later viewers; no CuPy required."""
    with zipfile.ZipFile(block) as archive:
        m=json.loads(archive.read('manifest.json')); f=m['frames'][index]
        if m['format'] not in (VIS_FORMAT,'simnls-c36-raw-block-v1','simnls-c28-density-rgb-block-v1'): raise ValueError('Unknown block format.')
        raw=archive.read(f['file'])
        if len(raw)!=f['raw_bytes']: raise ValueError('Unexpected frame byte length.')
        if m['encoding']=='datasets-v1':
            data=decode_selective(raw,m['datasets'],m['settings'])
        elif m['encoding']=='rgb8':
            data=np.frombuffer(raw,dtype=np.uint8).reshape(m['shape']).copy()
        elif m['encoding']=='f32-byte-shuffle-4':
            raw=np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy()
            data=raw.reshape(-1).view('<c8').reshape(m['shape'][:-1])
        elif m['encoding']=='raw-f32':
            data=np.frombuffer(raw,dtype='<c8').reshape(m['shape'][:-1]).copy()
        else: raise ValueError('Unknown byte encoding.')
        return data,f,m


def run_c36(settings):
    p,o=parse_settings(settings)
    if cp is None: raise RuntimeError('CuPy is not installed. Run the setup cell and restart the kernel if necessary.')
    props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name=props['name']; name=name.decode() if isinstance(name,bytes) else name
    print(f'GPU: {name}; CuPy {cp.__version__}; grid {p["grid"]}²; 39 complex64 fields',flush=True)
    total_steps=round(o['duration']/p['dt']); frame_steps=round(o['snapshotInterval']/p['dt'])
    frame_bytes=(3 if o['recording']=='densityRGB' else 39*8)*p['grid']**2
    if o['recording']=='selective':
        descriptors=layout(recording_plan(o['visualizations'],p),p)
        frame_bytes=sum(d['bytes'] for d in descriptors)
        print('Stored datasets: '+', '.join(d['id'] for d in descriptors),flush=True)
    frames_total=1+math.ceil(total_steps/frame_steps)
    print(f'Recording: {o["recording"]}',flush=True)
    print(f'{total_steps:,} steps, {frames_total:,} frames, {frame_bytes/2**20:.2f} MiB/frame, '
          f'{frames_total*frame_bytes/2**30:.2f} GiB total before compression.',flush=True)
    print('Initializing seeded state, compiling CUDA, and creating batched cuFFT plan...',flush=True)
    sim=C36GPU(p,o)
    first,first_mass=sim.recorded_frame()
    initial_mass=sum(masses(first,p['length']) if first_mass is None else first_mass)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    directory=Path('c36_runs')/run_id; directory.mkdir(parents=True,exist_ok=False)
    (directory/'settings.json').write_text(json.dumps({**p,'output':o},indent=2),encoding='utf-8')
    writer=BlockWriter(directory,run_id,p,o,initial_mass)
    start=time.monotonic(); last_flush=start; step=0; last_valid_step=0
    frames=[(0,0.0,first,first_mass)]; del first
    limit=int(o['maxBlockMiB']*2**20)
    max_frames=max(1,limit//frame_bytes)
    def flush():
        nonlocal frames,last_flush
        if frames:
            writer.submit(frames); frames=[]; last_flush=time.monotonic()
    def poll():
        writer.poll()
        if frames and time.monotonic()-last_flush>=o['blockSeconds']: flush()
    print(f'Writing {directory}/ (each block closes after ~{o["blockSeconds"]} wall s '
          f'or {max_frames} complete frames, whichever comes first).',flush=True)
    try:
        if len(frames)>=max_frames: flush()
        while step<total_steps:
            n=min(frame_steps,total_steps-step)
            sim.advance(n,poll)
            step+=n
            frame,frame_mass=sim.recorded_frame()
            frames.append((step,time.monotonic()-start,frame,frame_mass)); last_valid_step=step; del frame
            if len(frames)>=max_frames: flush()
            else: poll()
    except KeyboardInterrupt:
        print('Interrupted: saving completed snapshots only.',flush=True)
    finally:
        try:
            flush()
        finally:
            writer.finish()
    elapsed=time.monotonic()-start
    print(f'Run ended at last saved step {last_valid_step:,}, t={last_valid_step*p["dt"]:.6g}; '
          f'{elapsed:.2f} wall s including I/O, {step/max(elapsed,1e-9):.1f} steps/s.',flush=True)
    print(f'Files: {directory}/',flush=True)
    return directory
