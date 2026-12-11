"""simNLS visualization contract v1. Shared NumPy/CuPy evaluator and renderer.
All numerical datasets are planar float32 [channel,y,x], except baked RGB8
[3,y,x]. Raw fields are interleaved Re,Im channels. No evolution code here.
"""
import math
import numpy as np

VIS_FORMAT = 'simnls-visualization-block-v1'
VIS_VERSION = 1
VIS_THRESHOLD = .08  # fixed neighbor validity threshold, not a render slider

def gene_count(p):
    if p['architecture'] not in ('c28','c34','c36','c36p'): raise ValueError('Unsupported architecture')
    return 36 if p['architecture']=='c36p' else int(p['architecture'][1:])

def field_names(p): return ['psi1']+[f'Z{i}' for i in range(gene_count(p)+1)]+['psi3']

def gene_names(p):
    if gene_count(p)==36: return [f'W1[{i},{j}]' for i in range(3) for j in range(3)]+[f'b1[{i}]' for i in range(3)]+[f'W2[{i},{j}]' for i in range(6) for j in range(3)]+[f'b2[{i}]' for i in range(6)]
    return ([f'W1[{i},{j}]' for i in range(3) for j in range(3)]+[f'b1[{i}]' for i in range(3)]+
            [f'W2[{i},{j}]' for i in range(4) for j in range(3)]+[f'b2[{i}]' for i in range(4)]+
            ([f'W1phase[{i},{j}]' for i in range(3) for j in range(2)] if gene_count(p)==34 else []))

# One authoritative public catalog: (id, label, category, renderer, datasets).
VIEWS = [
 ('densityRGB','Density RGB','Density','densityRGB',('densityRGB',)),
 ('rho1','Fluid 1 density','Density','density',('rho1',)),
 ('rho2','Genome density (fluid 2)','Density','density',('rho2',)),
 ('rho3','Fluid 3 density','Density','density',('rho3',)),
 ('totalDensity','Total density','Density','density',('totalDensity',)),
 ('densityFractions','Density fractions RGB','Density','rgbFloat',('densityFractions',)),
 ('spinorDensity','Selected spinor density','Density','density',('spinorDensities',)),
 ('spinorAmplitude','Selected spinor amplitude','Density','amplitude',('spinorDensities',)),
 ('genomeRGB','Genome projection RGB','Genome','genomeRGB',('genomeRGB',)),
 ('gene','Individual gene','Genome','signedMasked',('genes','rho2')),
 ('W1RGB','W1 first row RGB','Genome','geneRGB',('W1RGB',)),
 ('W2RGB','W2 first row RGB','Genome','geneRGB',('W2RGB',)),
 ('genomeVariation','Genome spatial variation','Genome','variation',('genomeVariation',)),
 ('alignment','Spinor alignment |B|/n','Genome','grayMasked',('alignment','rho2')),
 ('tailAlignment','Tail alignment','Genome','grayMasked',('tailAlignment','rho2')),
 ('neighborOverlap','Neighbor spinor overlap','Genome','gray',('neighborOverlap',)),
 ('phase1','Fluid 1 phase','Phase','phase',('phase1',)),
 ('phase3','Fluid 3 phase','Phase','phase',('phase3',)),
 ('relativePhase13','Relative phase 3 − 1','Phase','phase',('relativePhase13',)),
 ('spinorPhase','Selected spinor phase','Phase','phase',('spinorPhases','spinorDensities')),
 ('relativeSpinorPhase','Relative spinor phase to Z0','Phase','phase',('spinorPhases','spinorDensities')),
 ('hiddenRGB','Hidden neuron activations RGB','Interactions','hiddenRGB',('hiddenRGB',)),
 ('couplingRGB','Coupling RGB','Interactions','couplingRGB',('couplingRGB',)),
 ('G12','G12','Interactions','signed',('G12',)),
 ('G13','G13','Interactions','signed',('G13',)),
 ('G23','G23','Interactions','signed',('G23',)),
 ('Gc','Conversion NN output Gc','Interactions','signed',('Gc',)),
 ('geneticV1','Genetic potential V1','Interactions','signed',('geneticV1',)),
 ('geneticV3','Genetic potential V3','Interactions','signed',('geneticV3',)),
 ('V1','Full diagonal potential V1','Interactions','signed',('V1',)),
 ('V3','Full diagonal potential V3','Interactions','signed',('V3',)),
 ('W','Interaction energy W','Interactions','signed',('W',)),
 ('Treal','Effective scalar mixing Re T','Interactions','signed',('Treal',)),
 ('Timag','Effective scalar mixing Im T','Interactions','signed',('Timag',)),
 ('frequencyShift','Genomic frequency shift μq3','Interactions','signed',('frequencyShift',)),
 ('transferA','Pair transfer A (1 → 2)','Conversion','signed',('transferA',)),
 ('transferB','Pair transfer B (3 → 2)','Conversion','signed',('transferB',)),
 ('transferC','Scalar transfer (3 → 1)','Conversion','signed',('transferC',)),
 ('source1','Net fluid 1 source','Conversion','signed',('source1',)),
 ('source2','Net genomic source','Conversion','signed',('source2',)),
 ('source3','Net fluid 3 source','Conversion','signed',('source3',)),
 ('currentRGB','Current magnitude RGB','Currents','currentRGB',('currentRGB',)),
 ('current1','Fluid 1 current direction','Currents','current',('current1',)),
 ('current2','Genome current direction','Currents','current',('current2',)),
 ('current3','Fluid 3 current direction','Currents','current',('current3',)),
 ('current1Magnitude','Fluid 1 current magnitude','Currents','magnitude',('current1Magnitude',)),
 ('current2Magnitude','Genome current magnitude','Currents','magnitude',('current2Magnitude',)),
 ('current3Magnitude','Fluid 3 current magnitude','Currents','magnitude',('current3Magnitude',)),
]
VIEWS += [
 ('C12','Conversion coefficient C12','Conversion','signed',('C12',)),
 ('C13','Conversion coefficient C13','Conversion','signed',('C13',)),
 ('C23','Conversion coefficient C23','Conversion','signed',('C23',)),
 ('conversionRGB','Conversion coefficients RGB (12,13,23)','Conversion','rgbFloat',('conversionRGB',)),
 ('referenceFraction','Reference component fraction |Z0|²/n','Genome','grayMasked',('referenceFraction','rho2')),
 ('collectivePhase','Collective genomic phase Φ','Phase','phase',('collectivePhase',)),
 ('conjugateMagnitude','Normalized genetic conjugate magnitude','Genome','grayMasked',('conjugateMagnitude','rho2')),
]
VIEWS += [('phaseCoherence','Population-weighted phase coherence |Q|/sqrt(n)','Genome','grayMasked',('phaseCoherence','rho2')),('populationConcentration','Population concentration (normalized purity)','Genome','grayMasked',('populationConcentration','rho2'))]
VIEW_BY_ID={v[0]:v for v in VIEWS}
P_ONLY={'phaseCoherence','populationConcentration'}
P_EXCLUDED={'conjugateMagnitude','referenceFraction','tailAlignment','relativeSpinorPhase'}
C36_ONLY={'C12','C13','C23','conversionRGB','collectivePhase','conjugateMagnitude'}
LEGACY_ONLY={'Gc','frequencyShift','frequencyMoment'}
C36_OUT=('G12','G13','G23','C12','C13','C23')

GROUPS={
 'raw':('fields',),'fullFields':('fields',),'densities':('densities',),
 'genome':('genes','rho2'),'genomes':('genes','rho2'),
 'phases':('phase1','phase3'),'spinorPhases':('spinorPhases','spinorDensities'),
 'currents':('current1','current2','current3'),
 'hiddenActivations':('hiddenActivations',),
 'couplings':('couplings',),'transfers':('transferA','transferB','transferC'),
 'sources':('source1','source2','source3'),
 'potentials':('geneticV1','geneticV3','V1','V3','Treal','Timag','W','frequencyShift'),
 'alignment':('alignment','rho2'),'tailAlignment':('tailAlignment','rho2'),
}
# Physical datasets; some are intermediate channels useful for advanced recording.
CHANNELS={'densities':3,'densityRGB':3,'genomeRGB':3,'W1RGB':3,'W2RGB':3,
          'rho1':1,'rho2':1,'rho3':1,'totalDensity':1,'densityFractions':3,
          'phase1':2,'phase3':2,'relativePhase13':2,'pairAmplitude':2,'frequencyMoment':1,
          'hiddenActivations':3,'hiddenRGB':3,'couplings':4,'couplingRGB':3,'currentRGB':3,'current1':2,'current2':2,'current3':2}
for _k in ('genomeVariation','alignment','tailAlignment','neighborOverlap','G12','G13','G23','Gc','geneticV1','geneticV3','V1','V3','W','Treal','Timag','frequencyShift','transferA','transferB','transferC','source1','source2','source3','current1Magnitude','current2Magnitude','current3Magnitude'):
    CHANNELS[_k]=1
CHANNELS.update(phaseCoherence=1,populationConcentration=1)
CHANNELS.update(C12=1,C13=1,C23=1,conversionRGB=3,referenceFraction=1,collectivePhase=2,conjugateMagnitude=1)
BAKED={'densityRGB','genomeRGB','W1RGB','W2RGB','hiddenRGB'}
SELECTORS={'gene','spinorDensity','spinorAmplitude','spinorPhase','relativeSpinorPhase'}
def is_baked(key):return key in BAKED or key.startswith('rgb:')
def baked_key(mode):return mode if mode in BAKED else 'rgb:'+mode

def valid_baked(key):
    return key in BAKED or (key.startswith('rgb:') and key[4:] in VIEW_BY_ID and key[4:] not in SELECTORS|BAKED)


def channels(key,p):
    g=gene_count(p)
    if valid_baked(key):return 3
    if key=='fields': return 2*(g+3)
    if key=='genes': return g
    if key=='couplings' and g==36:return 6
    if key in ('spinorDensities','spinorPhases'): return g+1
    return CHANNELS[key]

def dtype(key): return '|u1' if is_baked(key) else '<f4'

def recipes(key,p):
    """Ordered alternative dependencies, also used to determine availability."""
    pop=p['architecture']=='c36p'
    if (key in P_ONLY and not pop) or (key in P_EXCLUDED and pop):return []
    if pop and key=='genes':return [('spinorDensities',)]
    if key=='phaseCoherence':return [('collectivePhase','rho2')]
    if key=='populationConcentration':return [('spinorDensities',)]
    if key in C36_ONLY and gene_count(p)!=36:return []
    if gene_count(p)==36 and key in LEGACY_ONLY:return []
    if key=='referenceFraction':return [('spinorDensities',)]
    if key in ('collectivePhase','conjugateMagnitude'):return [('fields',),('spinorDensities','spinorPhases')]
    if gene_count(p)==36:
        base=('densities',)+(() if p.get('mode')=='fixed' else ('genes',))
        if key=='couplings':return [C36_OUT,base]
        if key in C36_OUT:return [('couplings',)]
        if key=='conversionRGB':return [('C12','C13','C23')]
        if key=='nnDerivatives':return [base+('phase1','phase3','collectivePhase')]
        if key=='W':return [('densities',)+C36_OUT+('phase1','phase3','collectivePhase')]
        if key=='V3':return [('rho3','geneticV3')]
        if key in ('transferA','transferB'):return [('rho2','C12' if key=='transferA' else 'C23','collectivePhase','phase1' if key=='transferA' else 'phase3')]
        if key=='Treal':return [('C13','rho2')]
        if key=='Timag':return [('Treal',)]
    if key.startswith('rgb:'):
        return [VIEW_BY_ID[key[4:]][4]] if valid_baked(key) else []
    scalar={'rho1':('phase1',),'rho3':('phase3',),'rho2':('spinorDensities',)}
    if key in scalar: return [('densities',),('fields',),scalar[key]]
    if key=='densities': return [('fields',),('rho1','rho2','rho3')]
    if key in ('phase1','phase3','spinorDensities','spinorPhases','genes'): return [('fields',)] if key!='genes' else [('fields',),('spinorDensities','spinorPhases')]
    if key=='densityRGB' or key in ('totalDensity','densityFractions'): return [('densities',)]
    if key in ('genomeRGB','W1RGB','W2RGB','genomeVariation'): return [('genes','rho2')]
    if key=='relativePhase13': return [('phase1','phase3')]
    if key=='pairAmplitude': return [('fields',),('spinorDensities','spinorPhases')]
    if key=='frequencyMoment': return [('spinorDensities',)]
    if key=='alignment': return [('pairAmplitude','rho2')]
    if key=='tailAlignment': return [('pairAmplitude','spinorDensities','spinorPhases','rho2')]
    if key=='neighborOverlap': return [('fields','rho2'),('spinorDensities','spinorPhases','rho2')]
    if key in ('current1','current2','current3'):
        return [('fields',),('spinorDensities','spinorPhases') if key=='current2' else ('phase1' if key=='current1' else 'phase3',)]
    if key=='currentRGB': return [('current1Magnitude','current2Magnitude','current3Magnitude')]
    if key in ('current1Magnitude','current2Magnitude','current3Magnitude'): return [(key[:8],),('currentRGB',)]
    if key=='hiddenRGB': return [('hiddenActivations',)]
    if key in ('hiddenActivations','couplings'):
        base=('densities',)+(() if p.get('mode')=='fixed' else ('genes',))
        nn_inputs=base+(('phase1','phase3') if gene_count(p)==34 and p.get('phaseInputScale',1)!=0 else ())
        return [nn_inputs] if key=='hiddenActivations' else [('G12','G13','G23','Gc'),nn_inputs]
    if key in ('G12','G13','G23','Gc'): return [('couplings',)]+([('couplingRGB',)] if key!='Gc' else [])
    if key=='couplingRGB': return [('G12','G13','G23')]
    if key=='nnDerivatives':
        base=('densities',)+(() if p.get('mode')=='fixed' else ('genes',))
        return [base+('phase1','phase3')]
    if key in ('Timag','Treal') and (gene_count(p)==28 or p.get('phaseInputScale',1)==0):return [('Treal',)] if key=='Timag' else [('Gc','rho2')]
    if key in ('geneticV1','geneticV3','Treal','Timag'): return [('nnDerivatives',)]
    if key=='V1': return [('rho1','geneticV1')]
    if key=='V3': return [('rho3','geneticV3','frequencyMoment')]
    if key=='W': return [('densities','G12','G13','G23','Gc','phase1','phase3','pairAmplitude','frequencyMoment')]
    if key=='frequencyShift': return [('rho3',)]
    if key in ('transferA','transferB'): return [('pairAmplitude','phase1' if key=='transferA' else 'phase3')]
    if key=='transferC': return [('Treal','Timag','phase1','phase3')]
    if key=='source1': return [('transferC','transferA'),('source2','source3')]
    if key=='source2': return [('transferA','transferB'),('source1','source3')]
    if key=='source3': return [('transferC','transferB'),('source1','source2')]
    return []

def available(key,stored,p,trail=()):
    if key in stored: return True
    if key in trail: return False
    return any(all(available(k,stored,p,trail+(key,)) for k in deps) for deps in recipes(key,p))

def mode_available(key,stored,p):
    deps=VIEW_BY_ID[key][4]
    return all(available(k,stored,p) for k in deps) or baked_key(key) in stored

def catalog(stored,p):
    result=[]
    for key,label,category,kind,deps in VIEWS:
        if (key in P_ONLY and p['architecture']!='c36p') or (key in P_EXCLUDED and p['architecture']=='c36p'):continue
        if p['architecture']=='c36p' and key=='collectivePhase':label='Population-weighted collective phase arg(Q)'
        if gene_count(p)==36 and key in LEGACY_ONLY or gene_count(p)!=36 and key in C36_ONLY:continue
        if gene_count(p)==36:label={'transferA':'Conversion 1 → 2','transferB':'Conversion 3 → 2','transferC':'Conversion 3 → 1'}.get(key,label)
        ok=mode_available(key,stored,p);bk=baked_key(key)
        numeric_deps=recipes(key,p)[0] if key in BAKED else deps
        fixed=bk in stored and not all(available(k,stored,p) for k in numeric_deps)
        result.append(dict(id=key,label=label,category=category,renderer=kind,available=ok,baked=fixed,
                           selector='gene' if key=='gene' else 'component' if key in SELECTORS else None))
    return result

def recording_plan(requested,p):
    if not isinstance(requested,list) or not requested or any(not isinstance(k,str) for k in requested):
        raise ValueError('output.visualizations must be a nonempty list of names')
    keys=[]
    for key in requested:
        if key.startswith('rgb:'):
            k=baked_key(key[4:])
            if not valid_baked(k):raise ValueError(f'Cannot bake visualization {key}; select a numerical dataset for selectors.')
            add=(k,)
        elif key in GROUPS: add=tuple(k for k in GROUPS[key] if not (gene_count(p)==36 and k in LEGACY_ONLY))
        elif key in VIEW_BY_ID: add=VIEW_BY_ID[key][4]
        elif key in CHANNELS or key in ('fields','genes','spinorDensities','spinorPhases'): add=(key,)
        else: raise ValueError(f'Unknown visualization: {key}')
        for k in add:
            mode=k[4:] if k.startswith('rgb:') else k
            if (mode in P_ONLY and p['architecture']!='c36p') or (mode in P_EXCLUDED and p['architecture']=='c36p'):raise ValueError(f'{k} is not available for {p["architecture"]}')
            if (gene_count(p)==36 and mode in LEGACY_ONLY) or (gene_count(p)!=36 and mode in C36_ONLY):raise ValueError(f'{k} is not available for {p["architecture"]}')
            if k not in keys: keys.append(k)
    # Store only independent data; prefer full fields over any derivatives, and
    # retain numerical data over its baked image. Each deletion is checked against
    # the whole original requested set, avoiding circular dependency removal.
    if 'fields' in keys: return ['fields']
    if 'densities' in keys:
        keys=[k for k in keys if k!='densities']+['rho1','rho2','rho3']
        keys=list(dict.fromkeys(keys))
    original=tuple(keys)
    for k in sorted(keys,key=lambda k: (not is_baked(k),-channels(k,p))):
        reduced=set(keys)-{k}
        if reduced and all(available(a,reduced,p) for a in original): keys.remove(k)
    if all(k in keys for k in ('rho1','rho2','rho3')):
        keys=[k for k in keys if k not in ('rho1','rho2','rho3')]+['densities']
    return keys

def layout(keys,p):
    offset=0; result=[]; n=p['grid']
    for key in keys:
        c=channels(key,p); dt=dtype(key); size=c*n*n*np.dtype(dt).itemsize
        d=dict(id=key,dtype=dt,shape=[c,n,n],offset=offset,bytes=size)
        if key=='hiddenRGB':d['rendering']=dict(mode='hiddenRGB',mapping='half-plus-half-activation',channels=['h1','h2','h3'])
        elif is_baked(key):d['rendering']=dict(mode=key[4:] if key.startswith('rgb:') else key,exposure=3,tone='exponential',sensitivity=6,visibility=.08)
        result.append(d);offset+=size
    return result

def decode_selective(payload,descriptors,p):
    expected=layout([d['id'] for d in descriptors],p)
    if expected!=descriptors or not descriptors or len(set(d['id'] for d in descriptors))!=len(descriptors): raise ValueError('Invalid dataset layout')
    if len(payload)!=sum(d['bytes'] for d in descriptors): raise ValueError('Invalid frame size')
    return {d['id']:np.frombuffer(payload,dtype=d['dtype'],count=math.prod(d['shape']),offset=d['offset']).reshape(d['shape']) for d in descriptors}

def _frequency(p):
    return [0]+[v for j in range(14) for v in (.35+.65*j/13,-(.35+.65*j/13))]+([.35,-.35,.675,-.675,1.,-1.] if gene_count(p)==34 else [])

def c36_decode(Z,x):
    """Reference-relative normalized quadratures and corrected phase amplitude.
    Exact away from Z0=0. At full vacuum set all observables to zero; at
    nonvacuum reference zeros the result is NaN, never silently regularized.
    """
    n=x.sum(Z.real**2+Z.imag**2,axis=0);a=x.abs(Z[0]);root=x.sqrt(n)
    unit=Z[0]/x.where(a>0,a,1)
    unit=x.where((a==0)&(n>0),x.asarray(complex(float('nan'),float('nan')),dtype=Z.dtype),unit)
    rel=unit.conj()*Z[1:]/x.where(root>0,root,1)
    L=x.sum(rel.real*rel.imag,axis=0)
    chi=root*unit*(x.cos(L)+1j*x.sin(L))
    return rel.real,chi,rel,unit


# Fixed Householder orthonormal basis of the zero-sum subspace of R^37.
# L[k,0]=1/sqrt(37); L[k,j]=delta[k,j]-1/(37-sqrt(37)) for j>0.
POP_A=1/math.sqrt(37)
POP_B=1/(37-math.sqrt(37))

def population_genes(f,x):
    return f[1:]+POP_A*f[0]-POP_B*x.sum(f[1:],axis=0)

def c36p_decode(Z,x):
    r=Z.real**2+Z.imag**2;n=x.sum(r,axis=0)
    f=r/x.where(n>0,n,1)
    Q=x.sum(x.sqrt(f)*Z,axis=0)
    return population_genes(f,x),Q,f

def c36_network(r,g,p,x):
    shape=(3,)+(1,)*(r.ndim-1);ref=x.asarray([p['r1'],p['r2'],p['r3']],dtype=r.dtype).reshape(shape)
    q=r/(r+ref);sl=ref/(r+ref)**2
    if p.get('mode')=='fixed':g=x.broadcast_to(x.asarray(p['fixed'],dtype=r.dtype).reshape((36,)+(1,)*(r.ndim-1)),(36,)+r.shape[1:])
    sw=p['weightGain']*math.sqrt(36/3);sb=p['biasGain']*6
    w1=sw*g[:9].reshape((3,3)+g.shape[1:]);w2=sw*g[12:30].reshape((6,3)+g.shape[1:]);inputs=2*q-1
    h=x.tanh(x.sum(w1*inputs[None],axis=1)+sb*g[9:12]);z=x.sum(w2*h[None],axis=1)+sb*g[30:36]
    ex=x.exp(z-x.max(z,axis=0));prob=ex/x.sum(ex,axis=0)
    ind=x.concatenate((x.tanh(z[:3]),1/(1+x.exp(-z[3:]))),axis=0);alpha=p['interactionRestriction']
    G=(1-alpha)*ind+alpha*x.concatenate((1.5*(x.mean(prob[:3],axis=0)-prob[:3]),prob[3:]),axis=0)
    return q,sl,h,G,w1,w2,inputs,prob,ind


def c36_interaction(r,g,chi,a,c,p,x):
    q,sl,h,G,w1,w2,inputs,prob,ind=c36_network(r,g,p,x)
    lam=p['lambda'];alpha=p['interactionRestriction'];sw=p['weightGain']*math.sqrt(36/3);sb=p['biasGain']*6
    w=x.stack((lam*q[0],lam*q[0]*q[2],lam*q[2],2*p['kappa12']*(chi.conj()*a).real,2*p['kappa13']*(a.conj()*c).real,2*p['kappa23']*(chi.conj()*c).real))
    sp=alpha*x.concatenate((1.5*(x.mean(w[:3],axis=0)-w[:3]),w[3:]),axis=0)
    d2=(1-alpha)*w*x.concatenate((1-ind[:3]**2,ind[3:]*(1-ind[3:])),axis=0)+prob*(sp-x.sum(sp*prob,axis=0))
    d1=x.sum(w2*d2[:,None],axis=0)*(1-h*h)
    dq=2*x.sum(w1*d1[:,None],axis=0);dq[0]+=lam*(G[0]+q[2]*G[1]);dq[2]+=lam*(G[2]+q[0]*G[1])
    t=x.concatenate(((sw*d1[:,None]*inputs[None]).reshape((9,)+g.shape[1:]),sb*d1,(sw*d2[:,None]*h[None]).reshape((18,)+g.shape[1:]),sb*d2),axis=0)
    if p.get('mode')=='fixed':t=x.zeros_like(t)
    return q,sl,h,G,w,dq,t

class Evaluator:
    def __init__(self,p,stored=None,state=None,xp=np):
        self.p=p;self.xp=xp;self.cache=dict(stored or {});self.stored=set(self.cache);self.state=state
        self.n=p['grid'];self.g=gene_count(p);self.active=set()
        if state is not None: self.stored.add('fields')
    def has(self,key): return available(key,self.stored,self.p)
    def stack(self,*a): return self.xp.stack(a)
    def div(self,a,b):
        x=self.xp; return x.divide(a,x.where(b!=0,b,1))* (b!=0)
    def cfield(self,k):
        if self.state is None:
            a=self.cache['fields'];self.state=a[0::2]+1j*a[1::2]
        return self.state[k]
    def get(self,key):
        if key in self.cache:return self.cache[key]
        if key=='fields' and self.state is not None:
            a=self.xp.ascontiguousarray(self.state).view(self.xp.float32).reshape(self.g+3,self.n,self.n,2).transpose(0,3,1,2).reshape(2*(self.g+3),self.n,self.n)
            self.cache[key]=a;return a
        if key in self.active: raise KeyError(key)
        self.active.add(key)
        try:
            opts=recipes(key,self.p)
            for deps in opts:
                if all(available(k,self.stored,self.p,tuple(self.active)) for k in deps):
                    # Do not expand a full state to planar channels just to compute a diagnostic.
                    for d in deps:
                        if d!='fields': self.get(d)
                    a=self.compute(key,deps);self.cache[key]=a;return a
            raise KeyError(f'Unavailable dataset {key}')
        finally:self.active.remove(key)
    def abs2(self,a):return a.real*a.real+a.imag*a.imag
    def phase_complex(self,key):
        x=self.xp;a=self.get(key);return x.sqrt(x.maximum(a[1],0))*(x.cos(a[0])+1j*x.sin(a[0]))
    def scalar(self,k):
        return self.cfield(0 if k==1 else -1) if 'fields' in self.stored else self.phase_complex('phase1' if k==1 else 'phase3')
    def spinor(self):
        if 'fields' in self.stored:return self.cfield(slice(1,-1))
        x=self.xp;ph=self.get('spinorPhases');return x.sqrt(x.maximum(self.get('spinorDensities'),0))*(x.cos(ph)+1j*x.sin(ph))
    def nn(self,derivatives=False,hidden_only=False):
        if self.g==36:
            x=self.xp;p=self.p;r=self.get('densities');g=x.zeros((36,*r.shape[1:]),dtype=r.dtype) if p.get('mode')=='fixed' else self.get('genes')
            if not derivatives:
                q,sl,h,G,*_=c36_network(r,g,p,x);self.cache.setdefault('hiddenActivations',h);return h if hidden_only else G
            q,sl,h,G,w,dq,t=c36_interaction(r,g,self.phase_complex('collectivePhase'),self.scalar(1),self.scalar(3),p,x)
            self.cache.setdefault('couplings',G);self.cache.setdefault('hiddenActivations',h)
            T=q[1]*p['kappa13']*G[4]
            return self.stack(q[1]*sl[0]*dq[0],q[1]*sl[2]*dq[2],T,x.zeros_like(T))
        x=self.xp;p=self.p;r=self.get('densities');ref=x.asarray([p['r1'],p['r2'],p['r3']],dtype=x.float32)[:,None,None];q=r/(ref+r);slope=ref/(ref+r)**2
        g=x.asarray(p['fixed'],dtype=x.float32)[:,None,None] if p.get('mode')=='fixed' else self.get('genes');sw=p['weightGain']*math.sqrt(28/3);sb=p['biasGain']*math.sqrt(28)
        w1=sw*g[:9].reshape(3,3,*g.shape[1:]);inputs=2*q-1
        h=x.sum(w1*inputs[None],axis=1)+sb*g[9:12]; scale=p.get('phaseInputScale',0) if self.g==34 else 0
        if scale or derivatives:
            a=self.scalar(1);b=self.scalar(3);C=a.conj()*b;R=p.get('phaseReferenceDensity',1)+r[0]+r[2];phase=self.stack(2*C.real/R,2*C.imag/R)
        if self.g==34:
            wp=sw*g[28:34].reshape(3,2,*g.shape[1:]);
            if scale:h=h+x.sum(wp*(scale*phase)[None],axis=1)
        h=x.tanh(h)
        self.cache.setdefault('hiddenActivations',h)
        if hidden_only:return h
        w2=sw*g[12:24].reshape(4,3,*g.shape[1:]);G=x.tanh(x.sum(w2*h[None],axis=1)+sb*g[24:28]);
        if not derivatives:return G
        lam=p['lambda'];weight=self.stack(lam*q[0],lam*q[0]*q[2],lam*q[2],2*p['etaG']*C.real)
        delta2=weight*(1-G*G);delta1=x.sum(w2*delta2[:,None],axis=0)*(1-h*h)
        dq=2*x.sum(w1*delta1[:,None],axis=0);dq[0]+=lam*(G[0]+q[2]*G[1]);dq[2]+=lam*(G[2]+q[0]*G[1])
        dp=scale*x.sum(wp*delta1[:,None],axis=0) if self.g==34 else x.zeros_like(phase)
        vp=-q[1]/R*x.sum(phase*dp,axis=0);T=p['eta0']+p['etaG']*q[1]*G[3]+q[1]/R*(dp[0]-1j*dp[1])
        self.cache.setdefault('couplings',G)
        return self.stack(q[1]*slope[0]*dq[0]+vp,q[1]*slope[2]*dq[2]+vp,T.real,T.imag)
    def compute(self,k,deps):
        x=self.xp;p=self.p;get=self.get;raw='fields' in deps
        if k.startswith('rgb:'):return render(self,k[4:])
        if k=='densities':
            if raw:return self.stack(self.abs2(self.cfield(0)),x.sum(self.abs2(self.cfield(slice(1,-1))),axis=0),self.abs2(self.cfield(-1)))
            return x.concatenate([get('rho1'),get('rho2'),get('rho3')])
        if k in ('rho1','rho2','rho3'):
            i=int(k[-1])-1
            if raw:
                if i==1:return x.sum(self.abs2(self.cfield(slice(1,-1))),axis=0)[None]
                return (self.abs2(self.cfield(0 if i==0 else -1)))[None]
            if deps==('densities',):return get('densities')[i:i+1]
            return (x.sum(get('spinorDensities'),axis=0) if i==1 else get(deps[0])[1])[None]
        if k in ('phase1','phase3'):
            a=self.cfield(0 if k=='phase1' else -1);return self.stack(x.angle(a),self.abs2(a))
        if k=='spinorDensities':return self.abs2(self.cfield(slice(1,-1)))
        if k=='spinorPhases':return x.angle(self.cfield(slice(1,-1)))
        if k=='referenceFraction':
            r=get('spinorDensities');return self.div(r[0:1],x.sum(r,axis=0))
        if k=='phaseCoherence':return x.clip(self.div(x.sqrt(get('collectivePhase')[1:2]),x.sqrt(get('rho2'))),0,1)
        if k=='populationConcentration':
            r=get('spinorDensities');f=self.div(r,x.sum(r,axis=0));return x.clip((37*x.sum(f*f,axis=0,keepdims=True)-1)/36,0,1)
        if k=='collectivePhase' and p['architecture']=='c36p':
            _,Q,_=c36p_decode(self.spinor(),x);return self.stack(x.angle(Q),self.abs2(Q))
        if k in ('collectivePhase','conjugateMagnitude'):
            th,chi,rel,unit=c36_decode(self.spinor(),x)
            return self.stack(x.angle(chi),self.abs2(chi)) if k=='collectivePhase' else x.sqrt(x.sum(rel.imag**2,axis=0))[None]
        if k=='genes':
            if p['architecture']=='c36p':
                r=get('spinorDensities');return population_genes(self.div(r,x.sum(r,axis=0)),x)
            if self.g==36:return c36_decode(self.spinor(),x)[0]
            z=self.spinor();n=get('rho2')[0];return self.div(2*(z[0].conj()*z[1:]).real,n)
        if k=='densityRGB':return quantize(density_color(get('densities'),3,0,None,x),x)
        if k=='hiddenActivations':return self.nn(hidden_only=True)
        if k=='hiddenRGB':return hidden_color(get('hiddenActivations'),x)
        if k=='totalDensity':return x.sum(get('densities'),axis=0,keepdims=True)
        if k=='densityFractions':
            r=get('densities');return self.div(r,x.sum(r,axis=0))
        if k in ('genomeRGB','W1RGB','W2RGB'):
            g=get('genes');n=get('rho2');v=visibility(n,.08,x)
            if k=='genomeRGB':return quantize(genome_color(g,v,6,x),x)
            i=0 if k=='W1RGB' else 12;return quantize((.5+.5*x.clip(3*g[i:i+3],-1,1))*v,x)
        if k=='relativePhase13':
            a,b=get('phase1'),get('phase3');return self.stack(b[0]-a[0],x.minimum(a[1],b[1]))
        if k=='pairAmplitude':
            z=self.spinor();B=x.sum(z*z,axis=0);return self.stack(B.real,B.imag)
        if k=='frequencyMoment':return x.sum(x.asarray(_frequency(p),dtype=x.float32)[:,None,None]*get('spinorDensities'),axis=0,keepdims=True)
        if k=='alignment':return x.clip(self.div(x.sqrt(x.sum(get('pairAmplitude')**2,axis=0)),get('rho2')),0,1)
        if k=='tailAlignment':
            B=get('pairAmplitude');b=B[0]+1j*B[1];z0=self.spinor()[0];n=get('rho2');return x.clip(self.div(abs(b-z0*z0),x.maximum(n-abs(z0)**2,0)),0,1)
        if k in ('genomeVariation','neighborOverlap'):
            a=get('genes') if k=='genomeVariation' else self.spinor();n=get('rho2')[0];acc=x.zeros_like(n);count=x.zeros_like(n)
            for axis in (1,2):
                for shift in (-1,1):
                    b=x.roll(a,shift,axis=axis);nn=x.roll(n,shift,axis=axis-1);valid=(n>=VIS_THRESHOLD)&(nn>=VIS_THRESHOLD)
                    v=x.mean((a-b)**2,axis=0) if k=='genomeVariation' else self.div(abs(x.sum(a.conj()*b,axis=0))**2,n*nn)
                    acc+=x.where(valid,v,0);count+=valid
            v=self.div(acc,count);v=x.sqrt(v)/(p['length']/self.n) if k=='genomeVariation' else x.clip(v,0,1)
            return x.where(count>0,v,x.nan)[None]
        if k in ('current1','current2','current3'):
            i=int(k[-1]);a=self.spinor() if i==2 else self.scalar(i)[None];factor=p['d'+str(i)]*self.n/(2*p['length']);
            return self.stack(*[factor*x.sum((a.conj()*(x.roll(a,-1,axis=ax)-x.roll(a,1,axis=ax))).imag,axis=0) for ax in (2,1)])
        if k=='currentRGB':return x.concatenate([get('current'+str(i)+'Magnitude') for i in (1,2,3)])
        if k in ('current1Magnitude','current2Magnitude','current3Magnitude'):
            if deps==('currentRGB',):i=int(k[7])-1;return get('currentRGB')[i:i+1]
            return x.sqrt(x.sum(get(deps[0])**2,axis=0,keepdims=True))
        if self.g==36:
            if k=='couplings':return x.concatenate([get(j) for j in C36_OUT]) if deps==C36_OUT else self.nn()
            if k in C36_OUT:i=C36_OUT.index(k);return get('couplings')[i:i+1]
            if k=='conversionRGB':return x.concatenate([get(j) for j in C36_OUT[3:]])
            if k=='Treal':n=get('rho2');return p['kappa13']*n/(p['r2']+n)*get('C13')
            if k=='V3':r=get('rho3');return p['epsilon3']+p['a3']*r+get('geneticV3')
            if k=='W':
                r=get('densities');q=r/(r+x.asarray([p['r1'],p['r2'],p['r3']],dtype=x.float32)[:,None,None]);a,c=self.scalar(1),self.scalar(3);chi=self.phase_complex('collectivePhase')
                return q[1]*(p['lambda']*(q[0]*get('G12')+q[0]*q[2]*get('G13')+q[2]*get('G23'))+2*(p['kappa12']*get('C12')*(chi.conj()*a).real+p['kappa13']*get('C13')*(a.conj()*c).real+p['kappa23']*get('C23')*(chi.conj()*c).real))
            if k in ('transferA','transferB'):
                n=get('rho2');a=self.scalar(1 if k=='transferA' else 3);chi=self.phase_complex('collectivePhase');kk='12' if k=='transferA' else '23'
                return 2*n/(p['r2']+n)*p['kappa'+kk]*get('C'+kk)*(chi.conj()*a).imag
        if k=='couplings':return x.concatenate([get(j) for j in ('G12','G13','G23','Gc')]) if deps==('G12','G13','G23','Gc') else self.nn()
        if k in ('G12','G13','G23','Gc'):i=('G12','G13','G23','Gc').index(k);return get(deps[0])[i:i+1]
        if k=='couplingRGB':return x.concatenate([get(j) for j in ('G12','G13','G23')])
        if k=='nnDerivatives':return self.nn(True)
        if k=='Timag' and deps==('Treal',):return x.zeros((1,self.n,self.n),dtype=x.float32)
        if k=='Treal' and deps==('Gc','rho2'):
            n=get('rho2');return p['eta0']+p['etaG']*n/(p['r2']+n)*get('Gc')
        if k in ('geneticV1','geneticV3','Treal','Timag'):i=('geneticV1','geneticV3','Treal','Timag').index(k);return get('nnDerivatives')[i:i+1]
        if k=='V1':r=get('rho1');return (-p['a1']+p['b1']*r)*r+get('geneticV1')
        if k=='V3':r=get('rho3');return p['epsilon3']+p['a3']*r+get('geneticV3')+p['mu']*p['r3']/(p['r3']+r)**2*get('frequencyMoment')
        if k=='frequencyShift':r=get('rho3');return p['mu']*r/(p['r3']+r)
        if k=='W':
            r=get('densities');q=r/(r+x.asarray([p['r1'],p['r2'],p['r3']],dtype=x.float32)[:,None,None]);a,b=self.scalar(1),self.scalar(3);C=2*(a.conj()*b).real;B=get('pairAmplitude');B=B[0]+1j*B[1];P=p['zetaA']*a*a+p['zetaB']*b*b
            return q[1]*p['lambda']*(q[0]*get('G12')+q[0]*q[2]*get('G13')+q[2]*get('G23'))+(p['eta0']+p['etaG']*q[1]*get('Gc'))*C+p['mu']*q[2]*get('frequencyMoment')+(P*B.conj()).real
        if k in ('transferA','transferB'):
            a=self.scalar(1 if k=='transferA' else 3);B=get('pairAmplitude');return (2*p['zetaA' if k=='transferA' else 'zetaB']*(a*a*(B[0]-1j*B[1])).imag)[None]
        if k=='transferC':return 2*((get('Treal')+1j*get('Timag'))*self.scalar(1).conj()*self.scalar(3)).imag
        if k.startswith('source') and deps[0].startswith('source'):return -get(deps[0])-get(deps[1])
        if k=='source1':return get('transferC')-get('transferA')
        if k=='source2':return get('transferA')+get('transferB')
        if k=='source3':return -get('transferC')-get('transferB')
        raise KeyError(k)

def quantize(c,x):return x.rint(x.clip(x.where(x.isfinite(c),c,0),0,1)*255).astype(x.uint8)
def hidden_color(h,x):return quantize(.5+.5*h,x)
def visibility(n,v,x):
    t=x.clip(n/max(v,1e-12),0,1);return t*t*(3-2*t)
def density_color(a,exposure,tone,mean,x):
    if tone==2:return x.clip(.5+6*exposure*(a/x.maximum(mean,1e-8)-1),0,1)
    return 1-x.exp(-exposure*a) if tone==0 else x.clip(exposure*a,0,1)
def hue(a,x):
    off=x.asarray([0,2/3,1/3],dtype=x.float32)[:,None,None];return x.clip(abs(6*x.mod(a/(2*math.pi)+off,1)-3)-1,0,1)
def genome_color(g,vis,sensitivity,x):
    j=x.arange(1,g.shape[0]+1,dtype=x.float32);omega=x.asarray([1.37,2.19,2.93],dtype=x.float32);w=x.cos(omega[:,None]*j[None]);pr=x.tensordot(w,g,axes=1);return (.5+.5*x.sin(sensitivity*pr+x.asarray([0,2*math.pi/3,4*math.pi/3],dtype=x.float32)[:,None,None]))*vis

def render(ev,mode,exposure=3,tone=0,sensitivity=6,vis=.08,gene=0,component=0,mass=None):
    """Return RGB8 planar pixels, shared CPU/GPU rendering. Fixed baked data are not inverted."""
    x=ev.xp;get=ev.get;kind=VIEW_BY_ID[mode][3];p=ev.p
    if mode not in BAKED and not all(ev.has(k) for k in VIEW_BY_ID[mode][4]) and baked_key(mode) in ev.stored:return get(baked_key(mode))
    if mode in BAKED:
        deps=recipes(mode,p)[0]
        if not all(ev.has(k) for k in deps):return get(mode)
        if mode=='hiddenRGB':return hidden_color(get('hiddenActivations'),x)
        if mode=='densityRGB':
            a=get('densities');mean=x.asarray(mass,dtype=x.float32)[:,None,None]/p['length']**2 if mass is not None else x.mean(a,axis=(1,2),keepdims=True);return quantize(density_color(a,exposure,tone,mean,x),x)
        g=get('genes');v=visibility(get('rho2'),vis,x)
        if mode=='genomeRGB':return quantize(genome_color(g,v,sensitivity,x),x)
        i=0 if mode=='W1RGB' else 12;return quantize((.5+.5*x.clip(exposure*g[i:i+3],-1,1))*v,x)
    if mode=='gene':a=get('genes')[gene:gene+1]
    elif mode in ('spinorDensity','spinorAmplitude'):a=get('spinorDensities')[component:component+1]
    elif mode in ('spinorPhase','relativeSpinorPhase'):
        ph=get('spinorPhases');rho=get('spinorDensities');a=ev.stack(ph[component]-(ph[0] if mode=='relativeSpinorPhase' else 0),x.minimum(rho[component],rho[0]) if mode=='relativeSpinorPhase' else rho[component])
    else:a=get(mode)
    if kind=='density':
        if mass is not None and mode in ('rho1','rho2','rho3','totalDensity'):
            mean=(sum(mass) if mode=='totalDensity' else mass[int(mode[-1])-1])/p['length']**2
        elif mass is not None and mode=='spinorDensity':mean=mass[1]/(ev.g+1)/p['length']**2
        else:mean=x.mean(a)
        c=density_color(a,exposure,tone,mean,x)
    elif kind=='amplitude':c=1-x.exp(-exposure*x.sqrt(x.maximum(a,0)))
    elif kind=='rgbFloat':c=a
    elif kind in ('signed','signedMasked'):
        neg=x.asarray([.18,.73,1],dtype=x.float32)[:,None,None];pos=x.asarray([1,.47,.19],dtype=x.float32)[:,None,None];c=.35+(x.where(a<0,neg,pos)-.35)*x.clip(abs(a)*exposure,0,1)
        if kind=='signedMasked':c*=visibility(get('rho2'),vis,x)
    elif kind in ('gray','grayMasked'):
        c=x.where(x.isfinite(a),x.clip(a,0,1),.28)
        if kind=='grayMasked':c*=visibility(get('rho2'),vis,x)
    elif kind=='variation':
        t=1-x.exp(-exposure*a);lo=x.asarray([.03,.08,.16],dtype=x.float32)[:,None,None];hi=x.asarray([1,.78,.22],dtype=x.float32)[:,None,None];c=x.where(x.isfinite(a),lo+(hi-lo)*t,.28)
    elif kind=='phase':c=hue(a[0],x)*(1-x.exp(-exposure*x.sqrt(x.maximum(a[1],0))))
    elif kind=='current':c=hue(x.arctan2(a[1],a[0]),x)*(1-x.exp(-exposure*x.sqrt(x.sum(a*a,axis=0))))
    elif kind in ('currentRGB','magnitude'):c=1-x.exp(-exposure*a)
    elif kind=='couplingRGB':c=.5+.5*x.clip(exposure*a,-1,1)
    else:raise KeyError(kind)
    if c.shape[0]==1:c=x.broadcast_to(c,(3,*c.shape[1:]))
    return quantize(c,x)

def pack_gpu(state,p,keys,xp):
    """One host transfer for requested dataset bytes; mass is separate metadata."""
    ev=Evaluator(p,state=state,xp=xp);density=ev.get('densities');parts=[]
    for k in keys:
        a=xp.ascontiguousarray(ev.get(k),dtype=xp.uint8 if is_baked(k) else xp.float32)
        parts.append(a.view(xp.uint8).reshape(-1))
    return (xp.concatenate(parts) if len(parts)>1 else parts[0]),density

def check_selected_backend(state,p,keys,xp):
    """Small startup comparison for selected CUDA diagnostics (not a speed test)."""
    n=min(8,p['grid']);q={**p,'grid':n,'length':p['length']*n/p['grid']}
    sample=xp.ascontiguousarray(state[:,:n,:n]);host=xp.asnumpy(sample)
    expected,_=pack_gpu(host,q,keys,np);got,_=pack_gpu(sample,q,keys,xp)
    ds=layout(keys,q);a=decode_selective(expected.tobytes(),ds,q);b=decode_selective(xp.asnumpy(got).tobytes(),ds,q)
    for key in keys:
        if is_baked(key):np.testing.assert_allclose(a[key].astype(np.int16),b[key].astype(np.int16),rtol=0,atol=2,err_msg=key)
        else:np.testing.assert_allclose(a[key],b[key],rtol=2e-4,atol=2e-5,equal_nan=True,err_msg=key)
    print('Selected visualization CPU/GPU startup comparison passed.',flush=True)

# C45-P: independent three-channel softmaxes and three signed phase inputs.
C45_PA=1/math.sqrt(46)
C45_PB=1/(46-math.sqrt(46))
C45_VIEWS=[('densityRGB','Density RGB','Density','densityRGB'),('genomeRGB','Genome projection RGB (sensitivity 7)','Genome','genomeRGB'),('genomeVariation','Genome spatial variation','Genome','variation'),('hiddenRGB','Hidden neuron activations RGB','Interactions','hiddenRGB'),('couplingRGB','Density interactions RGB (contrast 4)','Interactions','couplingRGB'),('conversionRGB','Conversion allocation RGB (contrast 6)','Conversion','rgbFloat'),('phase1','Fluid 1 phase','Phase','phase'),('collectivePhase','Fluid 2 collective phase arg(Q)','Phase','phase'),('phase3','Fluid 3 phase','Phase','phase'),('relativePhase12','Relative phase 2 − 1','Phase','phase'),('relativePhase23','Relative phase 3 − 2','Phase','phase'),('relativePhase31','Relative phase 1 − 3','Phase','phase')]
C45_KEYS=[baked_key(k) for k,*_ in C45_VIEWS]
for k,label,cat,kind in C45_VIEWS:
    if k not in VIEW_BY_ID: VIEW_BY_ID[k]=(k,label,cat,kind,(k,))

def c45p_decode(Z,x):
    n=x.sum(Z.real**2+Z.imag**2,axis=0)
    f=(Z.real**2+Z.imag**2)/x.where(n>0,n,1)
    g=f[1:]+C45_PA*f[0]-C45_PB*x.sum(f[1:],axis=0)
    Q=x.sum(x.sqrt(f)*Z,axis=0)
    return g,Q,f

def c45_network(r,g,Q,a,c,p,x):
    refs=x.asarray([p['r1'],p['r2'],p['r3']],dtype=r.dtype).reshape((3,)+(1,)*(r.ndim-1))
    q=r/(r+refs); sl=refs/(r+refs)**2
    den=x.stack((r[0]+r[1],r[1]+r[2],r[2]+r[0]))+p['rPhi']
    ph=2*p['phaseInputScale']*x.stack(((a.conj()*Q).imag,(Q.conj()*c).imag,(c.conj()*a).imag))/den
    inputs=x.concatenate((2*q-1,ph),axis=0)
    if p['mode']=='fixed':g=x.broadcast_to(x.asarray(p['fixed'],dtype=r.dtype).reshape((45,)+(1,)*(r.ndim-1)),g.shape)
    sw=p['weightGain']*math.sqrt(45/3);sb=p['biasGain']*math.sqrt(45)
    w1=sw*g[:18].reshape((3,6)+g.shape[1:]);w2=sw*g[21:39].reshape((6,3)+g.shape[1:])
    h=x.tanh(x.sum(w1*inputs[None],axis=1)+sb*g[18:21]);z=x.sum(w2*h[None],axis=1)+sb*g[39:45]
    def soft(z):
        e=x.exp(z-x.max(z,axis=0));return e/x.sum(e,axis=0)
    prob=x.concatenate((soft(z[:3]),soft(z[3:])),axis=0)
    ind=x.concatenate((x.tanh(z[:3]),.5+.5*x.tanh(.5*z[3:])),axis=0)
    ad=p['densityRestriction'];ac=p['conversionRestriction']
    G=x.concatenate(((1-ad)*ind[:3]+ad*(.5-1.5*prob[:3]),(1-ac)*ind[3:]+ac*prob[3:]),axis=0)
    return q,sl,h,G,w1,w2,inputs,prob,ind,den

def c45_interaction(r,g,Q,a,c,p,x):
    q,sl,h,G,w1,w2,inputs,prob,ind,den=c45_network(r,g,Q,a,c,p,x)
    lam=p['lambda'];ad=p['densityRestriction'];ac=p['conversionRestriction'];sw=p['weightGain']*math.sqrt(45/3);sb=p['biasGain']*math.sqrt(45)
    k12,k13,k23=[p[k] for k in ('kappa12','kappa13','kappa23')];base=p['baselineFraction']*k23
    w=x.stack((lam*q[0],lam*q[0]*q[2],lam*q[2],2*k12*(Q.conj()*a).real,2*k13*(a.conj()*c).real,2*k23*(Q.conj()*c).real))
    sp=x.concatenate((-1.5*ad*w[:3],ac*w[3:]),axis=0)
    d2=x.concatenate(((1-ad)*w[:3]*(1-ind[:3]**2),(1-ac)*w[3:]*ind[3:]*(1-ind[3:])),axis=0)
    for i in (0,3):d2[i:i+3]+=prob[i:i+3]*(sp[i:i+3]-x.sum(prob[i:i+3]*sp[i:i+3],axis=0))
    d1=x.sum(w2*d2[:,None],axis=0)*(1-h*h)
    dx=x.sum(w1*d1[:,None],axis=0)
    dq=2*dx[:3].copy();dq[0]+=lam*(G[0]+q[2]*G[1]);dq[2]+=lam*(G[2]+q[0]*G[1])
    # F=interaction energy / q2. Differentiate phase denominators at fixed amplitudes.
    v=-dx[3:]*inputs[3:]/den
    dr=sl*dq+x.stack((v[0]+v[2],v[0]+v[1],v[1]+v[2]))
    j=p['phaseInputScale']*dx[3:]/den
    # Wirtinger derivatives at fixed density, genes and Q normalization.
    M=k12*G[3]*a+(k23*G[5]+base)*c+1j*(j[0]*a-j[1]*c)
    Fa=k12*G[3]*Q+k13*G[4]*c+1j*(-j[0]*Q+j[2]*c)
    Fc=(k23*G[5]+base)*Q+k13*G[4]*a+1j*(j[1]*Q-j[2]*a)
    F=x.sum(w*G,axis=0)+2*base*(Q.conj()*c).real
    t=x.concatenate(((sw*d1[:,None]*inputs[None]).reshape((18,)+g.shape[1:]),sb*d1,(sw*d2[:,None]*h[None]).reshape((18,)+g.shape[1:]),sb*d2),axis=0)
    if p['mode']=='fixed':t=x.zeros_like(t)
    return q,sl,F,dr,t,M,Fa,Fc

def c45_movie(state,p,keys,x):
    a,c=state[0],state[-1];Z=state[1:-1]
    r=x.stack((abs(a)**2,x.sum(abs(Z)**2,axis=0),abs(c)**2))
    g,Q,_=c45p_decode(Z,x)
    _,_,h,G,*_=c45_network(r,g,Q,a,c,p,x)
    n=r[1]; acc=x.zeros_like(n);count=x.zeros_like(n)
    for axis in (1,2):
        for shift in (-1,1):
            b=x.roll(g,shift,axis=axis);nn=x.roll(n,shift,axis=axis-1);valid=(n>=VIS_THRESHOLD)&(nn>=VIS_THRESHOLD)
            acc+=x.where(valid,x.mean((g-b)**2,axis=0),0);count+=valid
    v=x.sqrt(acc/x.where(count>0,count,1))/(p['length']/p['grid']);t=1-x.exp(-3*v)
    lo=x.asarray([.03,.08,.16],dtype=x.float32)[:,None,None];hi=x.asarray([1,.78,.22],dtype=x.float32)[:,None,None]
    variation=x.where(count[None]>0,lo+(hi-lo)*t,.28)
    def phase(z,brightness):return hue(x.angle(z),x)*(1-x.exp(-3*x.sqrt(x.maximum(brightness,0))))
    qabs=abs(Q)**2
    neutral=(1-p['conversionRestriction'])*.5+p['conversionRestriction']/3
    colors={'densityRGB':1-x.exp(-3*r),'genomeRGB':genome_color(g,visibility(n,.08,x),7,x),
        'rgb:genomeVariation':variation,'hiddenRGB':.5+.5*h,
        'rgb:couplingRGB':.5+.5*x.tanh(4*G[:3]),'rgb:conversionRGB':.5+.5*x.tanh(6*(G[3:]-neutral)),
        'rgb:phase1':phase(a,r[0]),'rgb:collectivePhase':phase(Q,qabs),'rgb:phase3':phase(c,r[2]),
        'rgb:relativePhase12':phase(a.conj()*Q,x.minimum(r[0],qabs)),
        'rgb:relativePhase23':phase(Q.conj()*c,x.minimum(qabs,r[2])),
        'rgb:relativePhase31':phase(c.conj()*a,x.minimum(r[2],r[0]))}
    return x.concatenate([x.ascontiguousarray(quantize(colors[k],x)).reshape(-1) for k in keys]),r

# Baked-only C45-P viewer contract; no false inference of numerical fields from RGB.
_old_gene_count=gene_count;_old_gene_names=gene_names;_old_recipes=recipes;_old_catalog=catalog;_old_recording_plan=recording_plan;_old_layout=layout;_old_render=render;_old_pack=pack_gpu

def gene_count(p):return 45 if p['architecture']=='c45p' else _old_gene_count(p)
def gene_names(p):
    if p['architecture']!='c45p':return _old_gene_names(p)
    return [f'W1[{i},{j}]' for i in range(3) for j in range(6)]+[f'b1[{i}]' for i in range(3)]+[f'W2[{i},{j}]' for i in range(6) for j in range(3)]+[f'b2[{i}]' for i in range(6)]
def recipes(key,p):return [] if p['architecture']=='c45p' else _old_recipes(key,p)
def catalog(stored,p):
    if p['architecture']!='c45p':return _old_catalog(stored,p)
    return [dict(id=k,label=label,category=cat,renderer=kind,available=baked_key(k) in stored,baked=True,selector=None) for k,label,cat,kind in C45_VIEWS]
def recording_plan(requested,p):
    if p['architecture']!='c45p':return _old_recording_plan(requested,p)
    if not isinstance(requested,list) or not requested or any(k not in C45_KEYS for k in requested):raise ValueError('C45-P records only the listed baked RGB modes.')
    return list(dict.fromkeys(requested))
def layout(keys,p):
    if p['architecture']!='c45p':return _old_layout(keys,p)
    if any(k not in C45_KEYS for k in keys):raise ValueError('Invalid C45-P movie dataset')
    result=_old_layout(keys,p)
    for d in result:
        m=d['rendering'];k=d['id']
        if k=='genomeRGB':m['sensitivity']=7
        if k=='rgb:couplingRGB':m.update(mapping='0.5+0.5*tanh(4*G)',exposure=4)
        if k=='rgb:conversionRGB':m.update(mapping='0.5+0.5*tanh(6*(C-neutral))',exposure=6,neutral=(1-p['conversionRestriction'])*.5+p['conversionRestriction']/3)
    return result
def render(ev,mode,*args,**kw):
    if ev.p['architecture']=='c45p':return ev.get(baked_key(mode))
    return _old_render(ev,mode,*args,**kw)
def pack_gpu(state,p,keys,xp):return c45_movie(state,p,keys,xp) if p['architecture']=='c45p' else _old_pack(state,p,keys,xp)
