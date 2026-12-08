"""CPU-only checks. Run with python test_c34_cpu.py (NumPy required)."""
import tempfile
from pathlib import Path
import numpy as np
import c34_cuda_engine as c


def energy(u,p):
    # Scalar local Hamiltonian, independently evaluated without backprop.
    a,z,b=u[0],u[1:36],u[36]
    r1,n,r3=abs(a)**2,np.vdot(z,z).real,abs(b)**2
    q1,q2,q3=r1/(p['r1']+r1),n/(p['r2']+n),r3/(p['r3']+r3)
    t=2*(z[0].conjugate()*z[1:]).real/n if n else np.zeros(34)
    if p['mode']=='fixed': t=np.asarray(p['fixed'])
    w=p['weightGain']*np.sqrt(28/3); v=p['biasGain']*np.sqrt(28)
    C=a.conjugate()*b
    y=2*p['phaseInputScale']*np.array([C.real,C.imag])/(p['phaseReferenceDensity']+r1+r3)
    h=np.tanh(w*(t[:9].reshape(3,3)@np.array([2*q1-1,2*q2-1,2*q3-1])+t[28:].reshape(3,2)@y)+v*t[9:12])
    G=np.tanh(w*t[12:24].reshape(4,3)@h+v*t[24:28])
    return (-p['a1']*r1*r1/2+p['b1']*r1**3/3+p['epsilon2']*n+p['a2']*n*n/2
            +p['epsilon3']*r3+p['a3']*r3*r3/2
            +p['lambda']*q2*(q1*G[0]+q1*q3*G[1]+q3*G[2])
            +2*(p['eta0']+p['etaG']*q2*G[3])*C.real
            +p['mu']*q3*np.dot(c.frequencies(),abs(z)**2)
            +((p['zetaA']*a*a+p['zetaB']*b*b)*np.dot(z,z).conjugate()).real)


def main():
    p,o=c.parse_settings({'grid':16,'noiseScale':2})
    rng=np.random.default_rng(77)
    worst=0.; mass_worst=0.
    for mode in ('dynamic','fixed','decoupled'):
        for scale in (0.,.25,1.,2.):
            cfg={**p,'mode':mode,'phaseInputScale':scale}
            if mode=='fixed':
                g=rng.normal(size=34); cfg['fixed']=(.9*g/np.linalg.norm(g)).tolist()
            pp,_=c.parse_settings(cfg)
            u=(rng.normal(size=37)+1j*rng.normal(size=37))*.13
            u[0]*=4; u[-1]*=4
            f=c.cpu_rate(u[:,None],pp)[:,0]
            grad=1j*f
            fd=np.zeros_like(u); eps=1e-6
            for k in range(37):
                for delta in (1,1j):
                    e=np.zeros_like(u); e[k]=eps*delta
                    fd[k]+=delta*(energy(u+e,pp)-energy(u-e,pp))/(4*eps)
            err=np.max(abs(fd-grad)); worst=max(worst,err)
            mass_worst=max(mass_worst,abs(2*np.vdot(u,f).real))
            assert err<1e-7,(mode,scale,err)
    assert mass_worst<1e-12,mass_worst
    print(f'Hamiltonian gradient: max finite-difference error {worst:.3g}; mass-rate error {mass_worst:.3g}')
    u=c.initial_state(p)
    assert u.shape==(37,16,16) and np.isfinite(u).all()
    m=c.masses(u,p['length']); rho=np.stack((abs(u[0])**2,np.sum(abs(u[1:36])**2,axis=0),abs(u[36])**2),axis=-1)
    rgb=np.round(255*-np.expm1(-3*rho)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        for mode,shuffle,compression in [('densityRGB',False,0),('raw',False,0),('raw',True,1)]:
            x=rgb if mode=='densityRGB' else u
            oo={**o,'recording':mode,'byteShuffle':shuffle,'compressionLevel':compression}
            path,_,_,_=c.write_block(Path(d),'test',0,[(0,0.,x,m if mode=='densityRGB' else None)],p,oo,sum(m))
            decoded,_,_=c.read_frame(path)
            assert np.array_equal(x,decoded)
        print('RGB, raw and byte-shuffled raw ZIP round trips: exact.')
    print('CPU checks passed. GPU startup tests run in the notebook.')

if __name__=='__main__': main()
