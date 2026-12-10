#!/usr/bin/env python3
"""Local simNLS recording viewer. Shared numerical visualization definitions with CUDA."""
import argparse, hashlib, json, math, mimetypes, threading, zipfile, sys
from pathlib import Path, PurePosixPath
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from collections import defaultdict, OrderedDict

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'CUDA'))
try:
    import numpy as np
    from visualizations import (VIS_FORMAT, Evaluator, catalog as mode_catalog, layout, decode_selective,
        field_names, gene_names, gene_count, render, available, mode_available, baked_key, VIEW_BY_ID, BAKED)
except ImportError as e:
    raise SystemExit('Install NumPy (python -m pip install numpy) and keep the updated CUDA/visualizations.py beside the viewer folder.\n'+str(e))

FORMAT='simnls-c28-raw-block-v1'
RGB_FORMAT='simnls-c28-density-rgb-block-v1'
RAW_FORMATS={FORMAT,'simnls-c34-raw-block-v1','simnls-c36-raw-block-v1','simnls-c36p-raw-block-v1'}

def validate_manifest(m):
    n=m['grid']; p=m['settings']; fmt=m['format']; enc=m['encoding']
    if fmt not in RAW_FORMATS|{RGB_FORMAT,VIS_FORMAT}: raise ValueError('unsupported format')
    if type(n)!=int or n<1 or p['grid']!=n or m['order']!='C' or not math.isfinite(m['length']) or m['length']<=0:raise ValueError('invalid grid or length')
    if p['length']!=m['length']:raise ValueError('settings/manifest length mismatch')
    fields=field_names(p)
    if fmt==RGB_FORMAT:
        if m['shape']!=[n,n,3] or m['dtype']!='|u1' or enc!='rgb8' or m.get('rendering')!=dict(mode='densityRGB',tone='exponential',exposure=3):raise ValueError('unexpected RGB layout')
        return 3*n*n,{'densityRGB'}
    if fmt in RAW_FORMATS:
        if fmt!=f'simnls-{p["architecture"]}-raw-block-v1' or m['shape']!=[len(fields),n,n,2] or m['fields']!=fields or m['dtype']!='<f4' or enc not in ('raw-f32','f32-byte-shuffle-4'):raise ValueError('unexpected raw layout')
        return 8*len(fields)*n*n,{'fields'}
    ds=m['datasets']; keys=[d['id'] for d in ds]
    if not keys or len(set(keys))!=len(keys) or ds!=layout(keys,p) or enc!='datasets-v1' or m['dtype']!='|u1' or m['fields']!=keys:raise ValueError('invalid selective layout')
    size=sum(d['bytes'] for d in ds)
    if m['shape']!=[size]:raise ValueError('invalid selective size')
    return size,set(keys)

def scan(root):
    runs=defaultdict(list);warnings=[]
    sources=[(p,False) for p in sorted(root.rglob('manifest.json'))]+[(p,True) for p in sorted(root.rglob('block_*.zip'))]
    for path,zipped in sources:
        try:
            if not path.resolve().is_relative_to(root.resolve()):raise ValueError('outside data directory')
            if zipped:
                with zipfile.ZipFile(path) as z:m=json.loads(z.read('manifest.json'));sizes={i.filename:i.file_size for i in z.infolist()}
            else:m=json.loads(path.read_text(encoding='utf-8'));sizes=None
            size,stored=validate_manifest(m)
            for f in m['frames']:
                name=f['file'];step=f['step']
                if PurePosixPath(name).name!=name or '\\' in name or not name.endswith('.bin'):raise ValueError('invalid frame name')
                if type(step)!=int or step<0 or f['raw_bytes']!=size or not math.isfinite(f['time']):raise ValueError('invalid frame metadata')
                if zipped: valid=sizes.get(name)==size
                else: valid=(path.parent/name).is_file() and (path.parent/name).stat().st_size==size
                if not valid:warnings.append(f'{path.parent.name}/{name}: missing or incomplete');continue
                runs[str(m['run_id'])].append((m,f,path,zipped,stored))
        except Exception as e:warnings.append(f'{path.relative_to(root)}: {e}')
    result=[];lookup={}
    for rid,records in sorted(runs.items()):
        records.sort(key=lambda r:(r[1]['step'],r[3],str(r[2])));m=records[0][0];stored=records[0][4];seen=set();frames=[]
        for mm,f,path,zipped,ss in records:
            if any(mm.get(k)!=m.get(k) for k in ('format','settings','grid','length','dt','datasets','shape','encoding','fields')) or ss!=stored:
                warnings.append(f'{path.name}: inconsistent settings/layout in run {rid}; skipped');continue
            step=f['step']
            if step in seen:continue
            seen.add(step);token=hashlib.sha256(f'{rid}:{step}'.encode()).hexdigest()
            lookup[token]=(path,zipped,f,mm)
            frames.append({**f,'id':token,'encoding':mm['encoding'],'block':mm['block_index']})
        p=m['settings']
        result.append(dict(run_id=rid,grid=m['grid'],length=m['length'],dt=m['dt'],settings=p,
            fields=field_names(p),format=m['format'],frames=frames,stored=sorted(stored),datasets=m.get('datasets'),
            modes=mode_catalog(stored,p),geneNames=gene_names(p),source_commit=m.get('source_commit'),initial_total_mass=m.get('initial_total_mass')))
    return dict(runs=result,warnings=warnings),lookup

def load_payload(record,root):
    path,zipped,f,m=record;name=f['file'];size=f['raw_bytes']
    if zipped:
        with zipfile.ZipFile(path) as z:
            if z.getinfo(name).file_size!=size:raise ValueError('frame size mismatch')
            data=z.read(name)
    else:
        target=(path.parent/name).resolve()
        if not target.is_relative_to(root):raise ValueError('frame outside data directory')
        data=target.read_bytes()
    if len(data)!=size:raise ValueError('frame size mismatch')
    return data

def evaluator(payload,m):
    p=m['settings'];n=m['grid'];enc=m['encoding']
    if enc=='rgb8':return Evaluator(p,stored={'densityRGB':np.frombuffer(payload,np.uint8).reshape(n,n,3).transpose(2,0,1)})
    if enc=='datasets-v1':return Evaluator(p,stored=decode_selective(payload,m['datasets'],p))
    if enc=='f32-byte-shuffle-4':payload=np.frombuffer(payload,np.uint8).reshape(4,-1).T.copy()
    u=np.frombuffer(payload,dtype='<c8').reshape(len(field_names(p)),n,n)
    return Evaluator(p,state=u)

def inspect_point(ev,x,y,mode,gene,component):
    """Point-local diagnostics; avoid recomputing whole-grid neural arrays on click."""
    p=ev.p;g=ev.g
    data={k:a[:,y:y+1,x:x+1] for k,a in ev.cache.items() if isinstance(a,np.ndarray) and a.ndim==3}
    state=ev.state[:,y:y+1,x:x+1] if ev.state is not None else None
    loc=Evaluator({**p,'grid':1},stored=data,state=state)
    def values(k):
        if not loc.has(k):return None
        try:return [float(v) if np.isfinite(v) else None for v in loc.get(k).reshape(-1)]
        except (KeyError,ValueError):return None
    vals={}
    for k in ('rho1','rho2','rho3','totalDensity','phase1','phase3','relativePhase13','hiddenActivations','G12','G13','G23','Gc','C12','C13','C23','referenceFraction','phaseCoherence','populationConcentration','collectivePhase','conjugateMagnitude','Treal','Timag','V1','V3','W','transferA','transferB','transferC','source1','source2','source3','alignment','tailAlignment'):
        v=values(k)
        if v is not None:vals[k]=v
    for k in ('current1','current2','current3','genomeVariation','neighborOverlap'):
        if k in data:vals[k]=values(k)
        elif k in ('current1','current2','current3') and ev.has(k):
            # Exact periodic central difference on the original grid, not a 1x1 slice.
            i=int(k[-1]);N=ev.n;fac=p['d'+str(i)]*N/(2*p['length'])
            if 'fields' in ev.stored:
                u=ev.cfield(slice(1,-1) if i==2 else (0 if i==1 else -1));z=u[...,y,x]
                vals[k]=[float(fac*np.sum((z.conj()*(u[...,y,(x+1)%N]-u[...,y,(x-1)%N])).imag)),float(fac*np.sum((z.conj()*(u[...,(y+1)%N,x]-u[...,(y-1)%N,x])).imag))]
            # For recorded phases without raw fields, show current when selected via renderer; not needed on every inspector update.
    if baked_key(mode) in data:vals[mode+' bytes']=values(baked_key(mode))
    for k in VIEW_BY_ID[mode][4]:
        if k in data and k not in vals and k not in ('fields','genes','spinorPhases','spinorDensities'):vals[k]=values(k)
    genes=values('genes');complex_fields=None
    if 'fields' in ev.stored:
        v=ev.cfield(slice(None))[:,y,x];complex_fields=[[float(a.real),float(a.imag)] for a in v]
    if 'spinorDensities' in data:vals['Selected spinor density']=[float(data['spinorDensities'][component,0,0])]
    if 'spinorPhases' in data:vals['Selected spinor phase']=[float(data['spinorPhases'][component,0,0])]
    return dict(values=vals,genes=genes,complex=complex_fields)

class Server(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,root):
        self.root=root;self.lock=threading.Lock();self.lookup={};self.payloads=OrderedDict();self.payload_bytes=0
        super().__init__(address,Handler)
    def payload(self,token,record):
        with self.lock:
            if token in self.payloads:
                self.payloads.move_to_end(token);return self.payloads[token]
        payload=load_payload(record,self.root)
        with self.lock:
            old=self.payloads.pop(token,None)
            if old is not None:self.payload_bytes-=len(old)
            self.payloads[token]=payload;self.payload_bytes+=len(payload)
            while len(self.payloads)>1 and self.payload_bytes>160*2**20:
                _,old=self.payloads.popitem(last=False);self.payload_bytes-=len(old)
            while len(self.payloads)>4:
                _,old=self.payloads.popitem(last=False);self.payload_bytes-=len(old)
        return payload

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        # Avoid thousands of terminal lines during playback.
        if not self.path.startswith('/api/visualization') and not self.path.startswith('/api/point'):super().log_message(fmt,*args)
    def respond(self,data,content_type='application/json',headers=()):
        self.send_response(200);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
        for key,value in headers:self.send_header(key,value)
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        url=urlsplit(self.path);q=parse_qs(url.query)
        def arg(k,default=''):return q.get(k,[default])[0]
        try:
            if url.path=='/api/catalog':
                with self.server.lock:
                    c,lookup=scan(self.server.root);self.server.lookup=lookup;self.server.payloads.clear();self.server.payload_bytes=0
                self.respond(json.dumps(c,allow_nan=False).encode());return
            if url.path in ('/api/frame','/api/visualization','/api/point'):
                token=arg('id')
                with self.server.lock:record=self.server.lookup.get(token)
                if record is None:self.send_error(404,'Frame not indexed');return
                path,zipped,f,m=record;payload=self.server.payload(token,record)
                if url.path=='/api/frame':self.respond(payload,'application/octet-stream',[('X-C28-Encoding',m['encoding'])]);return
                mode=arg('mode','densityRGB');exposure=float(arg('exposure','3'));tone=int(arg('tone','0'));sensitivity=float(arg('sensitivity','6'));vis=float(arg('visibility','.08'));gene=int(arg('gene','0'));component=int(arg('component','0'))
                g=gene_count(m['settings']);n=m['grid']
                if mode not in VIEW_BY_ID or not (math.isfinite(exposure) and 0<exposure<=1000 and math.isfinite(sensitivity) and 0<=sensitivity<=100 and math.isfinite(vis) and vis>=0 and tone in (0,1,2) and 0<=gene<g and 0<=component<=g):raise ValueError('invalid visualization parameters')
                if m['encoding']=='rgb8' and mode=='densityRGB' and url.path=='/api/visualization':self.respond(payload,'application/octet-stream');return
                ev=evaluator(payload,m)
                if not mode_available(mode,ev.stored,ev.p):self.send_error(400,'Visualization not available from recorded datasets');return
                if url.path=='/api/point':
                    x,y=int(arg('x')),int(arg('y'))
                    if not (0<=x<n and 0<=y<n):raise ValueError('invalid point')
                    self.respond(json.dumps(inspect_point(ev,x,y,mode,gene,component),allow_nan=False).encode());return
                rgb=render(ev,mode,exposure,tone,sensitivity,vis,gene,component,f.get('mass'))
                self.respond(np.ascontiguousarray(rgb.transpose(1,2,0)).tobytes(),'application/octet-stream');return
            static={'/':'index.html','/index.html':'index.html','/viewer.js':'viewer.js','/shaders.js':'shaders.js','/style.css':'style.css'}
            if url.path not in static:self.send_error(404);return
            p=HERE/static[url.path];self.respond(p.read_bytes(),mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
        except (BrokenPipeError,ConnectionResetError):pass
        except (ValueError,KeyError) as e:self.send_error(400,str(e))
        except Exception as e:self.send_error(500,str(e))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,default=HERE/'data');ap.add_argument('--port',type=int,default=8765);a=ap.parse_args()
    root=a.data.resolve();root.mkdir(parents=True,exist_ok=True);s=Server(('127.0.0.1',a.port),root)
    print(f'Data: {root}\nOpen http://127.0.0.1:{a.port}/ in your browser.\nCtrl+C to stop.',flush=True)
    try:s.serve_forever()
    except KeyboardInterrupt:pass
    finally:s.server_close()
if __name__=='__main__':main()
