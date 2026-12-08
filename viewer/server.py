#!/usr/bin/env python3
"""Local, read-only C28 block server. Python standard library only."""
import argparse, hashlib, json, math, mimetypes, threading, zipfile
from pathlib import Path, PurePosixPath
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from collections import defaultdict

HERE = Path(__file__).resolve().parent
FIELDS = ['psi1'] + [f'Z{i}' for i in range(29)] + ['psi3']
FORMAT = 'simnls-c28-raw-block-v1'
RGB_FORMAT = 'simnls-c28-density-rgb-block-v1'

def scan(root):
    runs = defaultdict(list); warnings = []
    # Extract each archive into its own directory (manifest names repeat).
    sources = [(p, False) for p in sorted(root.rglob('manifest.json'))]
    sources += [(p, True) for p in sorted(root.rglob('block_*.zip'))]
    for path, zipped in sources:
        try:
            if zipped:
                with zipfile.ZipFile(path) as z: m = json.loads(z.read('manifest.json'))
            else: m = json.loads(path.read_text(encoding='utf-8'))
            if m['format'] not in (FORMAT,RGB_FORMAT): raise ValueError('unsupported format')
            n=m['grid']; p=m['settings']; rgb=m['format']==RGB_FORMAT
            if not isinstance(n,int) or n<1 or m['order']!='C': raise ValueError('unexpected field layout')
            size=(3 if rgb else 31*8)*n*n
            if rgb:
                if m['shape']!=[n,n,3] or m['dtype']!='|u1' or m['encoding']!='rgb8' or m.get('rendering')!=dict(mode='densityRGB',tone='exponential',exposure=3): raise ValueError('unexpected RGB layout')
            else:
                if m['shape']!=[31,n,n,2] or m['fields']!=FIELDS or m['dtype']!='<f4': raise ValueError('unexpected field layout')
                if m['encoding'] not in ('raw-f32','f32-byte-shuffle-4'): raise ValueError('unknown byte encoding')
            if p['grid'] != n or not math.isfinite(m['length']) or m['length']<=0: raise ValueError('invalid grid/length')
            for f in m['frames']:
                name=f['file']; step=f['step']
                if PurePosixPath(name).name != name or '\\' in name or not name.endswith('.bin'): raise ValueError('invalid frame name')
                if not isinstance(step,int) or step<0 or f['raw_bytes']!=size or not math.isfinite(f['time']): raise ValueError('invalid frame metadata')
                if not zipped and (not (path.parent/name).is_file() or (path.parent/name).stat().st_size!=size):
                    warnings.append(f'{path.parent.name}/{name}: missing or incomplete'); continue
                runs[str(m['run_id'])].append((m,f,path,zipped))
        except Exception as e: warnings.append(f'{path.relative_to(root)}: {e}')
    catalog=[]; lookup={}
    for rid, records in sorted(runs.items()):
        # Prefer extracted data if a ZIP and its extracted copy both exist.
        records.sort(key=lambda r:(r[1]['step'],r[3],str(r[2])))
        m=records[0][0]; seen=set(); frames=[]
        for mm,f,path,zipped in records:
            if mm['format']!=m['format'] or mm['settings']!=m['settings'] or mm['grid']!=m['grid'] or mm['length']!=m['length']:
                warnings.append(f'{path.name}: inconsistent settings in run {rid}; skipped'); continue
            step=f['step']
            if step in seen: continue
            seen.add(step); token=hashlib.sha256(f'{rid}:{step}'.encode()).hexdigest()
            lookup[token]=(path,zipped,f['file'],f['raw_bytes'],mm['encoding'])
            frames.append({**f,'id':token,'encoding':mm['encoding'],'block':mm['block_index']})
        catalog.append(dict(run_id=rid,grid=m['grid'],length=m['length'],dt=m['dt'],settings=m['settings'],fields=m['fields'],format=m['format'],frames=frames,source_commit=m.get('source_commit'),initial_total_mass=m.get('initial_total_mass')))
    return dict(runs=catalog,warnings=warnings),lookup

class Server(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,root):
        self.root=root; self.lock=threading.Lock(); self.lookup={}
        super().__init__(address,Handler)

class Handler(BaseHTTPRequestHandler):
    def respond(self,data,content_type='application/json',headers=()):
        self.send_response(200); self.send_header('Content-Type',content_type); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store')
        for key,value in headers: self.send_header(key,value)
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        url=urlsplit(self.path)
        try:
            if url.path=='/api/catalog':
                with self.server.lock:
                    catalog,lookup=scan(self.server.root); self.server.lookup=lookup
                self.respond(json.dumps(catalog,allow_nan=False).encode()); return
            if url.path=='/api/frame':
                token=parse_qs(url.query).get('id',[''])[0]
                with self.server.lock: record=self.server.lookup.get(token)
                if record is None: self.send_error(404,'Frame not indexed'); return
                path,zipped,name,size,encoding=record
                if zipped:
                    with zipfile.ZipFile(path) as z:
                        if z.getinfo(name).file_size!=size: raise ValueError('frame size mismatch')
                        data=z.read(name)
                else:
                    target=(path.parent/name).resolve()
                    if not target.is_relative_to(self.server.root): raise ValueError('frame outside data directory')
                    data=target.read_bytes()
                if len(data)!=size: raise ValueError('frame size mismatch')
                self.respond(data,'application/octet-stream',[('X-C28-Encoding',encoding)]); return
            static={'/':'index.html','/index.html':'index.html','/viewer.js':'viewer.js','/shaders.js':'shaders.js','/style.css':'style.css'}
            if url.path not in static: self.send_error(404); return
            p=HERE/static[url.path]; self.respond(p.read_bytes(),mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
        except (BrokenPipeError,ConnectionResetError): pass
        except Exception as e: self.send_error(500,str(e))

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--data',type=Path,default=HERE/'data'); ap.add_argument('--port',type=int,default=8765); a=ap.parse_args()
    root=a.data.resolve(); root.mkdir(parents=True,exist_ok=True)
    s=Server(('127.0.0.1',a.port),root)
    print(f'Data: {root}\nOpen http://127.0.0.1:{a.port}/ in your browser.\nCtrl+C to stop.',flush=True)
    try: s.serve_forever()
    except KeyboardInterrupt: pass
    finally: s.server_close()
if __name__=='__main__': main()
