"""CPU regression tests, no CUDA device needed. python test_visualizations.py"""
import sys, tempfile, json, zipfile
from pathlib import Path
import numpy as np
import visualizations as v
import c28_cuda_engine as c28
import c34_cuda_engine as c34
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'viewer'))
import server

def test_modes(engine):
    p,_=engine.parse_settings({'grid':8,'length':4});state=engine.initial_state(p)
    ev=v.Evaluator(p,state=state)
    # Compare scalar Hamiltonian RHS reconstructed from the diagnostic fields with the engine.
    rate=engine.cpu_rate(state.reshape(state.shape[0],-1),p).reshape(state.shape)
    a,b=state[0],state[-1];B=ev.get('pairAmplitude');B=B[0]+1j*B[1];T=ev.get('Treal')[0]+1j*ev.get('Timag')[0]
    np.testing.assert_allclose(-1j*(ev.get('V1')[0]*a+T*b+p['zetaA']*B*a.conj()),rate[0],atol=2e-6,rtol=2e-5)
    np.testing.assert_allclose(-1j*(ev.get('V3')[0]*b+T.conj()*a+p['zetaB']*B*b.conj()),rate[-1],atol=2e-6,rtol=2e-5)
    for i,k in [(0,'source1'),(-1,'source3')]:np.testing.assert_allclose(ev.get(k)[0],2*(state[i].conj()*rate[i]).real,atol=2e-6,rtol=2e-5)
    np.testing.assert_allclose(ev.get('source2')[0],2*np.sum((state[1:-1].conj()*rate[1:-1]).real,axis=0),atol=2e-6,rtol=2e-5)
    for name,*_ in v.VIEWS:
        if name in v.C36_ONLY | v.P_ONLY:continue
        direct=v.render(ev,name);assert direct.shape==(3,8,8)
        for request in [[name]]+([] if name in v.SELECTORS else [['rgb:'+name]]):
            keys=v.recording_plan(request,p);payload,_=v.pack_gpu(state,p,keys,np)
            decoded=v.decode_selective(payload.tobytes(),v.layout(keys,p),p)
            recovered=v.Evaluator(p,stored=decoded);assert v.mode_available(name,set(keys),p)
            np.testing.assert_allclose(v.render(recovered,name).astype(int),direct.astype(int),atol=2,rtol=0)
    groups=[['densityRGB','genomeRGB'],['densities','genome','phases','genomeRGB'],['fullFields','densityRGB','currents'],['couplingRGB','Gc','rho2'],['spinorPhases','phase1','phase3'],['densityRGB','rgb:phase1','rgb:source2'],['source1','source2'],['currentRGB']]
    for request in groups:
        keys=v.recording_plan(request,p);payload,_=v.pack_gpu(state,p,keys,np);decoded=v.decode_selective(payload.tobytes(),v.layout(keys,p),p)
        for info in v.catalog(set(keys),p):
            if info['available']:np.testing.assert_allclose(v.render(v.Evaluator(p,stored=decoded),info['id']).astype(int),v.render(ev,info['id']).astype(int),atol=2,rtol=0)
    assert v.recording_plan(['fullFields','densityRGB','genome'],p)==['fields']
    assert v.recording_plan(['densities','densityRGB'],p)==['densities']
    assert not v.mode_available('rho1',{'densityRGB'},p)
    assert not v.mode_available('gene',{'genomeRGB'},p)
    assert v.mode_available('rho1',{'phase1'},p)
    assert v.mode_available('G12',{'couplingRGB'},p)
    assert not v.mode_available('current1',{'currentRGB'},p)
    print(p['architecture'],len(v.VIEWS),'modes, selective and baked round trips, scalar RHS and sources: PASS')

def test_hidden(engine):
    # Independent reference, using the CPU evolution equations' matrix layout.
    for scale in ([0.,1.,3.] if engine.DEFAULTS['architecture']=='c34' else [0.]):
        cfg={'grid':8,'length':4}
        if engine.DEFAULTS['architecture']=='c34':cfg['phaseInputScale']=scale
        for fixed in (False,True):
            c=dict(cfg)
            if fixed:c.update(mode='fixed',fixed=[.05]*int(engine.DEFAULTS['architecture'][1:]))
            p,_=engine.parse_settings(c);state=engine.initial_state(p);u=state.reshape(state.shape[0],-1).astype(np.complex128)
            a,z,b=u[0],u[1:-1],u[-1];rho=np.stack((abs(a)**2,np.sum(abs(z)**2,axis=0),abs(b)**2))
            q=rho/(rho+np.asarray([p['r1'],p['r2'],p['r3']])[:,None]);theta=np.divide(2*(z[0].conj()*z[1:]).real,rho[1],out=np.zeros_like(z[1:].real),where=rho[1]>0)
            g=np.broadcast_to(np.array(p['fixed'])[:,None],theta.shape) if fixed else theta
            sw=p['weightGain']*np.sqrt(28/3);sb=p['biasGain']*np.sqrt(28)
            pre=sw*np.einsum('jic,ic->jc',g[:9].reshape(3,3,-1),2*q-1)+sb*g[9:12]
            if scale:
                C=a.conj()*b;R=p['phaseReferenceDensity']+rho[0]+rho[2]
                pre+=sw*np.einsum('jic,ic->jc',g[28:34].reshape(3,2,-1),scale*np.stack((2*C.real/R,2*C.imag/R)))
            h=np.tanh(pre).reshape(3,8,8);ev=v.Evaluator(p,state=state)
            np.testing.assert_allclose(ev.get('hiddenActivations'),h,rtol=2e-6,atol=2e-7)
            np.testing.assert_array_equal(v.render(ev,'hiddenRGB'),np.rint(255*(.5+.5*h)).astype(np.uint8))
            assert v.recording_plan(['hiddenRGB','hiddenActivations'],p)==['hiddenActivations']
            assert v.recording_plan(['fullFields','hiddenRGB'],p)==['fields']
            assert v.recording_plan(['rgb:hiddenRGB'],p)==['hiddenRGB']
            assert not v.available('hiddenActivations',{'hiddenRGB'},p)
            assert not v.mode_available('hiddenRGB',{'couplings'},p)
            inputs=['densities']+([] if fixed else ['genome'])+(['phases'] if scale else [])
            keys=v.recording_plan(inputs+['hiddenRGB'],p);assert 'hiddenRGB' not in keys
            payload,_=v.pack_gpu(state,p,keys,np);decoded=v.decode_selective(payload.tobytes(),v.layout(keys,p),p)
            loc=v.Evaluator(p,stored=decoded);np.testing.assert_allclose(loc.get('hiddenActivations'),h,rtol=2e-6,atol=2e-7)
            assert v.catalog({'hiddenRGB'},p)[[a[0] for a in v.VIEWS].index('hiddenRGB')]['baked']
            assert not v.catalog({'hiddenActivations'},p)[[a[0] for a in v.VIEWS].index('hiddenRGB')]['baked']
            assert v.render(v.Evaluator(p,stored={'hiddenActivations':np.array([[[-1.]],[[0.]],[[1.]]],dtype=np.float32)}),'hiddenRGB').ravel().tolist()==[0,128,255]
    print(engine.DEFAULTS['architecture'],'hidden activation reference, fixed/dynamic, dependencies, RGB mapping: PASS')

def make_fixtures(root):
    for engine in (c28,c34):
        for title,request,shuffle in [('raw',['fullFields'],False),('shuffle',['fullFields'],True),('rgb',['densityRGB'],False),('baked',['densityRGB','genomeRGB','rgb:phase1','hiddenRGB'],False),('numeric',['densities','phases','genome','currents','transferA','transferB','transferC','hiddenActivations'],False)]:
            p,o=engine.parse_settings({'grid':8,'length':4,'output':{'visualizations':request,'compressionLevel':1,'byteShuffle':shuffle}})
            rid=p['architecture']+'-'+title;folder=root/rid;folder.mkdir(parents=True,exist_ok=True)
            state=engine.initial_state(p);mass=engine.masses(state,p['length']);ev=v.Evaluator(p,state=state)
            if o['recording']=='raw':frame=state
            elif o['recording']=='densityRGB':frame=np.ascontiguousarray(v.render(ev,'densityRGB').transpose(1,2,0))
            else:frame,_=v.pack_gpu(state,p,v.recording_plan(request,p),np)
            frames=[(0,0.,frame,mass),(1,.1,frame,mass),(2,.2,frame,mass)]
            path,m,*_=engine.write_block(folder,rid,0,frames,p,o,sum(mass));got,f,m=engine.read_frame(path)
            if o['recording']=='selective':
                assert isinstance(got,dict);assert list(got)==v.recording_plan(request,p)
            else:np.testing.assert_array_equal(got,frame)
            # Include extracted duplicate, should not add duplicate frame records.
            if title=='baked':
                sub=folder/'extracted';sub.mkdir(exist_ok=True)
                with zipfile.ZipFile(path) as z:z.extractall(sub)
    c,lookup=server.scan(root);assert len(c['runs'])==10;assert not c['warnings'],c['warnings'];assert len(lookup)==30
    for run in c['runs']:
        record=lookup[run['frames'][0]['id']];payload=server.load_payload(record,root);ev=server.evaluator(payload,record[3]);p=ev.p
        for m in run['modes']:
            if m['available']:
                rgb=v.render(ev,m['id']);assert rgb.shape==(3,8,8);point=server.inspect_point(ev,2,2,m['id'],0,0);json.dumps(point,allow_nan=False)
    print('Archive writer/reader, ZIP and extracted catalog, deduplication, inspector: PASS')

if __name__=='__main__':
    for e in (c28,c34):test_modes(e);test_hidden(e)
    with tempfile.TemporaryDirectory() as td:make_fixtures(Path(td))
