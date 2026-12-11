"""C36-P Hamiltonian, decoder and archive tests; no GPU required."""
import numpy as np
import tempfile, sys, json
from pathlib import Path
import c36p_cuda_engine as c
import visualizations as v
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'viewer'))
import server

def test_hamiltonian():
    rng=np.random.default_rng(42)
    u=(rng.normal(size=(39,5))+1j*rng.normal(size=(39,5)))*.12
    u[0]*=3;u[-1]*=3;u[1]+=.4
    for alpha in (0.,.4,1.):
        for mode in ('dynamic','fixed','decoupled'):
            cfg=dict(grid=8,interactionRestriction=alpha,mode=mode)
            if mode=='fixed':cfg['fixed']=[.07]*36
            p,_=c.parse_settings(cfg);f=c.cpu_rate(u,p)
            # Wirtinger derivative: dH/dRe=2 Re(i f), dH/dIm=2 Im(i f).
            eps=1e-6
            for k in range(39):
                for z in (1,1j):
                    up=u.copy();um=u.copy();up[k]+=eps*z;um[k]-=eps*z
                    numeric=(c.cpu_energy(up,p)-c.cpu_energy(um,p))/(2*eps)
                    analytic=2*(1j*f[k]*np.conj(z)).real
                    np.testing.assert_allclose(numeric,analytic,rtol=2e-6,atol=2e-8)
            np.testing.assert_allclose(2*np.sum((u.conj()*f).real,axis=0),0,atol=1e-12)
            theta,chi,frac=v.c36p_decode(u[1:-1],np)
            # Coherent component phases preserve populations instantaneously.
            aligned=u.copy();aligned[1:-1]=abs(aligned[1:-1])*np.exp(.37j)
            rate=c.cpu_rate(aligned,p);pop=abs(aligned[1:-1])**2;n=pop.sum(axis=0)
            dn=2*(aligned[1:-1].conj()*rate[1:-1]).real
            np.testing.assert_allclose(dn-pop/n*dn.sum(axis=0),0,atol=2e-12)
            np.testing.assert_allclose(c.cpu_rate(u*np.exp(.3j),p),f*np.exp(.3j),atol=2e-12)
            r=np.stack((abs(u[0])**2,np.sum(abs(u[1:-1])**2,axis=0),abs(u[-1])**2));q,sl,h,G,*_=v.c36_network(r,theta,p,np)
            if alpha==1:np.testing.assert_allclose(G[:3].sum(axis=0),0,atol=1e-14)
            J=2*q[1]*(chi.conj()*(p['kappa12']*G[3]*u[0]+p['kappa23']*G[5]*u[-1])).imag
            np.testing.assert_allclose(J,2*np.sum((u[1:-1].conj()*f[1:-1]).real,axis=0),atol=2e-12)
    p,_=c.parse_settings({'grid':8});vac=u.copy();vac[1:-1]=0
    assert np.isfinite(c.cpu_rate(vac,p)).all() and not np.any(c.cpu_rate(vac,p)[1:-1])
    bad=u.copy();bad[1]=0;bad[7,0]=0;bad[37,1]=0
    rate=c.cpu_rate(bad,p);assert np.isfinite(rate).all();assert not np.any(rate[1])
    for k,j in [(1,0),(7,0),(37,1)]:
        for z in (1,1j):
            up=bad.copy();um=bad.copy();up[k,j]+=1e-7*z;um[k,j]-=1e-7*z
            np.testing.assert_allclose((c.cpu_energy(up,p)-c.cpu_energy(um,p))/(2e-7),2*(1j*rate[k]*np.conj(z)).real*np.eye(5)[j],atol=2e-8)
    # Decoder invariant under arbitrary component phase rotations, orthonormal basis.
    L=np.column_stack((np.full(36,v.POP_A),np.eye(36)-v.POP_B))
    np.testing.assert_allclose(L@L.T,np.eye(36),atol=1e-14);np.testing.assert_allclose(L@np.ones(37),0,atol=1e-14)
    np.testing.assert_allclose(v.c36p_decode(u[1:-1],np)[0],v.c36p_decode(u[1:-1]*np.exp(1j*rng.normal(size=(37,5))),np)[0],atol=1e-14)
    print('C36-P finite-difference Hamiltonian gradient (all 39 fields), local mass, coherent instantaneous gene preservation, gauge symmetry, source, vacuum: PASS')

def test_recordings():
    p,_=c.parse_settings({'grid':8,'length':4});state=c.initial_state(p);ev=v.Evaluator(p,state=state)
    f=c.cpu_rate(state,p)
    for i,k in [(0,'source1'),(-1,'source3')]:np.testing.assert_allclose(ev.get(k)[0],2*(state[i].conj()*f[i]).real,atol=2e-6)
    np.testing.assert_allclose(ev.get('source2')[0],2*np.sum((state[1:-1].conj()*f[1:-1]).real,axis=0),atol=2e-6)
    for info in v.catalog({'fields'},p):
        name=info['id'];assert info['available'],name
        direct=v.render(ev,name);assert direct.shape==(3,8,8),name
        for req in [[name]]+([] if name in v.SELECTORS else [['rgb:'+name]]):
            keys=v.recording_plan(req,p);payload,_=v.pack_gpu(state,p,keys,np);ds=v.layout(keys,p)
            recovered=v.Evaluator(p,stored=v.decode_selective(payload.tobytes(),ds,p))
            np.testing.assert_allclose(v.render(recovered,name).astype(int),direct.astype(int),atol=2,err_msg=name)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for i,req in enumerate([['fullFields'],['densityRGB'],['densityRGB','genomeRGB','hiddenRGB','rgb:source2','rgb:phaseCoherence'],['couplings','densities','genome','phases','collectivePhase']]):
            p,o=c.parse_settings({'grid':8,'length':4,'output':{'visualizations':req}})
            mass=c.masses(state,p['length']);frame=state if o['recording']=='raw' else np.ascontiguousarray(v.render(ev,'densityRGB').transpose(1,2,0)) if o['recording']=='densityRGB' else v.pack_gpu(state,p,v.recording_plan(req,p),np)[0]
            path,m,*_=c.write_block(root,'test'+str(i),i,[(0,0.,frame,mass)],p,o,sum(mass));c.read_frame(path)
        data,lookup=server.scan(root);assert len(data['runs'])==4 and not data['warnings'],data['warnings']
        for run in data['runs']:
            rec=lookup[run['frames'][0]['id']];ee=server.evaluator(server.load_payload(rec,root),rec[3]);
            for m in run['modes']:
                if m['available']:
                    assert v.render(ee,m['id']).shape==(3,8,8)
                    json.dumps(server.inspect_point(ee,2,2,m['id'],0,0),allow_nan=False)
    print('C36-P all applicable visualizations, numerical/baked round trips, sources and four archive formats via viewer: PASS')

if __name__=='__main__':test_hamiltonian();test_recordings()
