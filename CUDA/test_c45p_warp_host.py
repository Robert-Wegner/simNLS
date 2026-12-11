import sys, pathlib, tempfile, subprocess
import numpy as np
import c45p_cuda_engine as c
prefix=r'''
#include <cmath>
#include <thread>
#include <barrier>
#include <iostream>
#include <iomanip>
using namespace std;
#define __device__
#define __forceinline__ inline
struct float2 {float x,y;};
inline float2 make_float2(float x,float y){return {x,y};}
inline float rsqrtf(float x){return 1/sqrtf(x);}
std::barrier syncwarp(32);
thread_local int mylane;
float lanes[32];
float __shfl_sync(unsigned mask,float x,int l){lanes[mylane]=x;syncwarp.arrive_and_wait();float y=lanes[l];syncwarp.arrive_and_wait();return y;}
float __shfl_xor_sync(unsigned mask,float x,int l){return __shfl_sync(mask,x,mylane^l);}
'''
suffix=r'''
int main(){float2 u[48],out[48];while(cin>>u[0].x>>u[0].y){for(int i=1;i<48;i++)cin>>u[i].x>>u[i].y;std::thread t[32];float fixed[45];for(int i=0;i<45;i++)fixed[i]=0.05f;for(int l=0;l<32;l++)t[l]=std::thread([&,l]{mylane=l;float2 v=l==31?make_float2(0,0):u[l==30?47:l], e=l>=2&&l<=18?u[l+28]:make_float2(0,0),dv,de;rate(v,e,l,fixed,dv,de);if(l!=31)out[l==30?47:l]=dv;if(l>=2&&l<=18)out[l+28]=de;});for(auto &a:t)a.join();for(auto z:out)cout<<setprecision(9)<<z.x<<" "<<z.y<<" ";cout<<"\n";} }
'''
rng=np.random.default_rng(42);u=((rng.normal(size=(48,8))+1j*rng.normal(size=(48,8)))*.12).astype(np.complex64);u[0]*=3;u[-1]*=3;u[1:-1,1]=0;u[1,2]=0;u[46,3]=0;u[1:-1,4]*=1e-8;u[1:-1,5]=abs(u[1:-1,5])*np.exp(.3j);u[1:-1:2,6]=0;u[:,7]=0
with tempfile.TemporaryDirectory() as td:
 for mode,alpha in [('dynamic',0),('dynamic',.4),('dynamic',1),('fixed',.6),('decoupled',1)]:
  p,_=c.parse_settings({'grid':8,'densityRestriction':alpha,'conversionRestriction':1-alpha,'mode':mode,**({'fixed':[.05]*45} if mode=='fixed' else {})});code=c.cuda_source(p).split('extern "C" __global__')[0];src=pathlib.Path(td)/'rate.cpp';src.write_text(prefix+code+suffix);exe=pathlib.Path(td)/'rate';subprocess.run(['g++','-std=c++20','-O2','-pthread',str(src),'-o',str(exe)],check=True);inp='\n'.join(' '.join(f'{z.real} {z.imag}' for z in col) for col in u.T)+'\n';r=subprocess.run([str(exe)],input=inp,text=True,capture_output=True,check=True,timeout=20);a=np.fromstring(r.stdout,sep=' ').reshape(-1,48,2);got=(a[:,:,0]+1j*a[:,:,1]).T;expected=c.cpu_rate(u,p);print(mode,alpha,'warp emulation max error',np.max(abs(got-expected)),flush=True);np.testing.assert_allclose(got,expected,rtol=5e-5,atol=2e-7)
