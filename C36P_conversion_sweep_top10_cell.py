# C36-P conversion sweep (after the engine cell).
# Edit SELECTED_BASES below, then execute this cell and the run cell.
import csv, gc, hashlib, html, itertools, shutil
from pathlib import Path

# ===== EDIT THIS SECTION =====
SWEEP_ROOT = Path('c36p_conversion_sweep_A')  # reuse unchanged to resume

# Exactly ten distinct tiles from the FIRST (fluid balance) mosaic.
# Coordinates are (row_from_top, column_from_left), both 1-based.
# Example syntax only: SELECTED_BASES = [(1, 1), (3, 5), (9, 11), ...]
# Alternatively use ten zero-based case IDs from tile_map.csv, or exact
# dictionaries of a1, a2, a3, epsilon2, epsilon3 from the first sweep.
# The order here determines candidate numbering B01 through B10.
SELECTED_BASES = [
    24, 54, 57, 73, 82, 104, 131, 181, 205, 241,
]

SWEEP_AXES = {
    'kappa12': [0.0, 0.35, 1.05],  # absent, original, triple
    'kappa13': [0.0, 0.48, 1.44],
    'kappa23': [0.0, 0.30, 0.90],
}
# ===== END OF EDITABLE SELECTION =====

# Exact axis order and values of the original fluid balance sweep.
FLUID_AXES = {
    'a1':       [0.75, 1.515, 2.25],
    'a2':       [0.25, 0.65, 1.30],
    'a3':       [0.25, 0.65, 1.30],
    'epsilon2': [-0.55, -0.25, 0.0],
    'epsilon3': [-0.55, -0.25, 0.0],
}
SWEEP_BASE = {
    'format':'spinor-nls-settings-v1','architecture':'c36p','mode':'dynamic',
    'grid':128,'length':64.0,'dt':0.02,'seed':423,'noiseScale':16,
    'noiseAmplitude':3,'relativePhases':True,'batch':10,
    'd1':0.5,'d2':0.5,'d3':0.5,'b1':1.6,
    'r1':1.0,'r2':1.0,'r3':0.4,'lambda':3.0,'weightGain':1.0,'biasGain':0.3,
    'kappa12':0.35,'kappa13':0.48,'kappa23':0.3,'interactionRestriction':1.0,
    'midpointIterations':8,
    'output':{'duration':2000.0,'snapshotInterval':1.0,'blockSeconds':86400.0,
              'maxBlockMiB':1024,'compressionLevel':0,'byteShuffle':False,
              'pollSteps':64,'selfTest':True,'cudaGraphSteps':49,
              'visualizations':['densityRGB']}
}
# Keep blocks comfortably below 1 GiB: 64 * 12 MiB = 768 MiB per full block.
MOSAIC_SIDE = 17
MOSAIC_BLOCK_FRAMES = 64


def _atomic_json(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp,path)


def _atomic_npy(path, data):
    tmp = path.with_suffix('.npy.part')
    with tmp.open('wb') as f: np.save(f,data,allow_pickle=False)
    os.replace(tmp,path)


def _case_path(stage, block, case_id):
    return stage / f'time_{block:04d}' / f'case_{case_id:03d}.rgb'


def _resolve_bases(selected):
    """Resolve first-sweep tile references with no dependency on its files."""
    keys=list(FLUID_AXES)
    originals=[dict(zip(keys,v)) for v in itertools.product(*FLUID_AXES.values())]
    if not isinstance(selected,(list,tuple)) or len(selected)!=10:
        raise ValueError('Fill SELECTED_BASES with exactly ten distinct first-sweep tiles before running.')
    result=[]; seen=set()
    for selection in selected:
        if type(selection) is int:
            idx=selection
        elif isinstance(selection,(tuple,list)) and len(selection)==2 and all(type(v) is int for v in selection):
            row,col=selection
            if not (1<=row<=16 and 1<=col<=16):
                raise ValueError(f'Invalid first-sweep tile {selection}: use 1-based row/column, 1..16.')
            idx=(row-1)*16+col-1
        elif isinstance(selection,dict) and set(selection)==set(keys):
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in selection.values()):
                raise ValueError(f'Invalid first-sweep parameters: {selection}')
            try: idx=originals.index(selection)
            except ValueError: raise ValueError(f'Parameters not found in the original fluid sweep: {selection}') from None
        else:
            raise ValueError(f'Invalid selection {selection!r}: use a case ID, (row,col), or five-parameter dictionary.')
        if not 0<=idx<len(originals):
            raise ValueError(f'First-sweep case {idx} is out of range or an unused black tile.')
        if idx in seen: raise ValueError(f'Duplicate first-sweep case {idx}. Choose ten distinct tiles.')
        seen.add(idx)
        result.append({'base_id':len(result)+1,'source_case':idx,'source_row':idx//16+1,
                       'source_column':idx%16+1,'parameters':originals[idx]})
    return result


def _sweep_plan(base, axes, selected, side, block_frames):
    if list(axes)!=['kappa12','kappa13','kappa23'] or any(len(v)!=3 for v in axes.values()):
        raise ValueError('Specify three levels for each of the three conversion parameters.')
    for key,values in axes.items():
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in values) or not values[0]<values[1]<values[2]:
            raise ValueError(f'{key}: three distinct nonnegative levels in increasing order are required.')
    if type(side)!=int or side!=17 or type(block_frames)!=int or block_frames<1:
        raise ValueError('Use the 17×17 mosaic and a positive block size.')
    bases=_resolve_bases(selected)
    cases=[]
    for b in bases:
        for levels in itertools.product(range(3),repeat=3):
            i=len(cases)
            params={**b['parameters'],**{k:float(axes[k][j]) for k,j in zip(axes,levels)}}
            p,o=parse_settings({**base,**params})
            if o['recording']!='densityRGB': raise ValueError('Sweep requires densityRGB only.')
            cases.append({'id':i,'row':i//side,'col':i%side,
                          'base_id':b['base_id'],'source_case':b['source_case'],
                          'source_row':b['source_row'],'source_column':b['source_column'],
                          'levels':list(levels),'parameters':params,'settings':p,'output':o})
    p,o=cases[0]['settings'],cases[0]['output']
    total=round(o['duration']/p['dt']); interval=round(o['snapshotInterval']/p['dt'])
    steps=list(range(0,total+1,interval))
    if steps[-1]!=total: steps.append(total)
    return {'version':2,'sweep_type':'conversion','engine':ENGINE_VERSION,'side':side,'block_frames':block_frames,
            'tile_grid':p['grid'],'tile_length':p['length'],'dt':p['dt'],
            'axes':axes,'fluid_axes':FLUID_AXES,'selected_bases':bases,
            'parameter_names':list(FLUID_AXES)+list(axes),'steps':steps,'cases':cases}


def _case_status(root,i):
    path=root/'status'/f'case_{i:03d}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def _run_case(root,plan,case):
    i=case['id']; stage=root/'stage'; status_dir=root/'status'
    N=plan['tile_grid']; B=plan['block_frames']; steps=plan['steps']
    # Interrupted case starts from the original seed, never from a rendered frame.
    for f in stage.glob(f'time_*/case_{i:03d}.rgb*'): f.unlink()
    sim=None; f=None; mass_rows=[]; started=time.monotonic(); problem=None
    try:
        sim=C36PGPU(case['settings'],case['output'])
        for j,step in enumerate(steps):
            if j: sim.advance(step-steps[j-1],lambda:None)
            try:
                rgb,mass=sim.recorded_frame()
            except FloatingPointError as exc:
                problem=str(exc); break
            if rgb.shape!=(N,N,3) or rgb.dtype!=np.uint8 or not np.isfinite(mass).all():
                problem='Invalid RGB frame or mass'; break
            if j%B==0:
                if f is not None: f.close()
                path=_case_path(stage,j//B,i); path.parent.mkdir(parents=True,exist_ok=True)
                f=path.open('wb')
            f.write(memoryview(np.ascontiguousarray(rgb)).cast('B'))
            mass_rows.append(mass)
    finally:
        if f is not None: f.close()
        if sim is not None: del sim
        gc.collect()
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
    # Unexpected CUDA or compilation errors propagate, rather than marking all cases failed.
    masses_array=np.asarray(mass_rows,dtype=np.float64).reshape(-1,3)
    _atomic_npy(status_dir/f'case_{i:03d}.npy',masses_array)
    initial=float(masses_array[0].sum()) if len(masses_array) else None
    max_drift=float(np.max(np.abs(masses_array.sum(axis=1)/initial-1))) if initial else None
    result={'id':i,'status':'failed' if problem else 'complete','valid_frames':len(mass_rows),
            'last_valid_time':steps[len(mass_rows)-1]*plan['dt'] if mass_rows else None,
            'error':problem,'seconds':time.monotonic()-started,'max_abs_mass_drift':max_drift}
    _atomic_json(status_dir/f'case_{i:03d}.json',result)
    return result


def _write_guide(root,plan,statuses):
    out=root/'mosaic'; out.mkdir(exist_ok=True)
    keys=plan['parameter_names']; N=plan['tile_grid']; side=plan['side']; L=plan['tile_length']
    rows=[]
    for case,st in zip(plan['cases'],statuses):
        rows.append({'case':case['id'],'row_from_top':case['row']+1,'column_from_left':case['col']+1,
                     'viewer_x_min':case['col']*L,'viewer_y_min':(side-1-case['row'])*L,
                     'base_id':case['base_id'],'source_case':case['source_case'],
                     'source_row':case['source_row'],'source_column':case['source_column'],
                     'conversion_code':''.join('LMH'[k] for k in case['levels']),
                     **case['parameters'],**st})
    with (out/'tile_map.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    _atomic_json(out/'tile_map.json',{'description':'Independent experiments, not one PDE domain. Row 1 is the top of the viewer.','plan':plan,'status':statuses})
    # Standalone offline map. Hover or click a tile for its exact parameter settings.
    buttons=[]
    for j in range(side*side):
        if j>=len(rows): buttons.append('<span class="unused">—</span>'); continue
        row=rows[j]; case=plan['cases'][j]; code=''.join('LMH'[k] for k in case['levels'])
        detail='\n'.join(f'{k}: {v}' for k,v in row.items() if k!='id')
        buttons.append(f'<button class="{row["status"]}" title="{html.escape(detail,quote=True)}" data-detail="{html.escape(detail,quote=True)}">{j:03d}<small>B{case["base_id"]:02d} · {code}</small></button>')
    levels=' | '.join(k+': '+', '.join(map(str,plan['axes'][k])) for k in plan['axes'])
    page='''<!doctype html><meta charset="utf-8"><title>C36-P conversion sweep map</title>
<style>body{font:15px system-ui;background:#111827;color:#eee;margin:24px}main{display:grid;grid-template-columns:repeat(17,minmax(45px,1fr));gap:3px;max-width:1000px}button,span{min-height:43px;border:1px solid #536274;border-radius:4px;background:#213449;color:#eee;font:13px monospace;display:grid;place-content:center;text-align:center}button{cursor:pointer}small{font-size:10px;color:#b9c9d7}button.failed{background:#71304e}span.unused{background:#111827}pre{white-space:pre-wrap;background:#202c3b;padding:12px}p{max-width:1000px}</style>
<h1>C36-P · conversion sweep</h1><p>Rows match the existing simNLS viewer from top to bottom. Every square is a separate periodic simulation. B01–B10 identify the nine selected base fluids, in selection order. Each has 27 consecutive tiles. L/M/H codes follow kappa12, kappa13, kappa23 (last varies fastest). Source row and column refer to the first sweep. Click for exact settings and numerical status. Magenta checkerboard in a movie means no valid frame; unused tiles are black.</p>'''+f'<p>{html.escape(levels)}</p><main>'+''.join(buttons)+'''</main><pre id="detail">Click any tile.</pre><script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>document.getElementById('detail').textContent=b.dataset.detail)</script>'''
    (out/'tile_map.html').write_text(page,encoding='utf-8')
    # Small diagnostic archive, indexed [case,frame,fluid]. NaN marks unavailable data.
    all_mass=np.full((len(statuses),len(plan['steps']),3),np.nan,dtype=np.float64)
    for i,st in enumerate(statuses):
        m=np.load(root/'status'/f'case_{i:03d}.npy',allow_pickle=False)
        if m.shape!=(st['valid_frames'],3): raise ValueError(f'Case {i}: invalid mass record')
        all_mass[i,:len(m)]=m
    np.savez_compressed(out/'fluid_masses.npz',mass=all_mass,time=np.array(plan['steps'])*plan['dt'],
                        case_id=np.arange(len(statuses)),base_id=np.array([c['base_id'] for c in plan['cases']]),
                        source_case=np.array([c['source_case'] for c in plan['cases']]),
                        source_row=np.array([c['source_row'] for c in plan['cases']]),
                        source_column=np.array([c['source_column'] for c in plan['cases']]),parameter_names=np.array(keys),
                        parameters=np.array([[c['parameters'][k] for k in keys] for c in plan['cases']]))
    return all_mass


def _assemble_sweep(root,plan,statuses,all_mass,*,remove_staging=True):
    out=root/'mosaic'; stage=root/'stage'; N=plan['tile_grid']; side=plan['side']; B=plan['block_frames']
    M=N*side; steps=plan['steps']; dt=plan['dt']; tile_bytes=N*N*3
    # The existing viewer accepts standard RGB8 archives. This is a display-only synthetic
    # domain, not an actual homogeneous PDE solution; exact case settings are in the map.
    p=dict(plan['cases'][0]['settings']); p.update(grid=M,length=plan['tile_length']*side)
    p['sweep_mosaic']={'independent_tiles':len(statuses),'tile_grid':N,'tile_length':plan['tile_length'],
                       'side':side,'parameter_map':'tile_map.json','case0_settings_only':True}
    o=dict(plan['cases'][0]['output']); o['maxBlockMiB']=B*M*M*3/2**20
    run_id='C36P-CONVERSION-SWEEP-'+hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]+'-'+root.name
    initial_mass=float(np.nansum(all_mass[:,0,:])); missing=np.zeros((N,N,3),np.uint8)
    yy,xx=np.indices((N,N)); checker=((xx//8+yy//8)%2)==0; missing[checker]=[180,0,180];missing[~checker]=[32,0,32]
    for b,start in enumerate(range(0,len(steps),B)):
        end=min(start+B,len(steps)); count=end-start; path=out/f'block_{b:06d}.zip'
        if not path.exists():
            # RAM bounded by one mosaic block. Unused tiles are black.
            frames=np.zeros((count,M,M,3),np.uint8)
            for case,st in zip(plan['cases'],statuses):
                i=case['id']; y=(side-1-case['row'])*N; x=case['col']*N
                view=frames[:,y:y+N,x:x+N,:]; view[:]=missing
                valid=max(0,min(end,st['valid_frames'])-start)
                if not valid: continue
                src=_case_path(stage,b,i)
                if not src.is_file() or src.stat().st_size!=valid*tile_bytes:
                    raise IOError(f'Missing or incomplete staging file: {src}')
                tile=np.memmap(src,dtype=np.uint8,mode='r',shape=(valid,N,N,3))
                view[:valid]=tile; del tile
            # Mass entries sum currently valid independent runs; not a physical global mass.
            records=[(steps[j],0.0,frames[j-start],np.nansum(all_mass[:,j,:],axis=0).tolist()) for j in range(start,end)]
            write_block(out,run_id,b,records,p,o,initial_mass)
            del records,frames
        # Verify exact configuration, frame index, byte lengths and CRCs BEFORE deleting.
        with zipfile.ZipFile(path) as z:
            manifest=json.loads(z.read('manifest.json'))
            if (manifest['run_id']!=run_id or manifest['settings']!=p or
                [f['step'] for f in manifest['frames']]!=steps[start:end] or
                any(z.getinfo(f['file']).file_size!=M*M*3 for f in manifest['frames'])):
                raise IOError(f'Unexpected existing mosaic block {path}')
            bad=z.testzip()
            if bad is not None: raise IOError(f'Corrupt mosaic member {bad} in {path}')
        if remove_staging:
            chunk=stage/f'time_{b:04d}'
            if chunk.exists(): shutil.rmtree(chunk)
        print(f'Mosaic block {b+1}/{math.ceil(len(steps)/B)}: {path.name} ({path.stat().st_size/2**20:.1f} MiB)',flush=True)
    return out


def run_conversion_sweep(root=SWEEP_ROOT,base=SWEEP_BASE,axes=SWEEP_AXES,selected=None,side=MOSAIC_SIDE,block_frames=MOSAIC_BLOCK_FRAMES):
    plan=_sweep_plan(base,axes,SELECTED_BASES if selected is None else selected,side,block_frames)
    root=Path(root); root.mkdir(parents=True,exist_ok=True); (root/'status').mkdir(exist_ok=True)
    manifest_path=root/'sweep_plan.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8'))!=plan:
            raise ValueError('Sweep settings changed: use a NEW SWEEP_ROOT to avoid mixing experiments.')
    else: _atomic_json(manifest_path,plan)
    cases=plan['cases']; F=len(plan['steps']); N=plan['tile_grid']; M=N*side
    final_bytes=F*M*M*3; staging_bytes=len(cases)*F*N*N*3
    # Conservative disk preflight: peak while assembling one block plus its staging data.
    already=sum(f.stat().st_size for f in root.rglob('*') if f.is_file())
    estimate=max(staging_bytes,final_bytes)+min(F,block_frames)*M*M*3+256*2**20
    remaining=max(0,estimate-already)
    free=shutil.disk_usage(root).free
    print(f'{len(cases)} independent runs, {F:,} frames each; {M}² mosaic; '
          f'{final_bytes/1e9:.2f} GB RGB payload. Free disk: {free/1e9:.2f} GB.',flush=True)
    if free<remaining: raise OSError(f'Need about {remaining/1e9:.2f} GB additional free disk to finish (conservative estimate).')
    statuses=[_case_status(root,c['id']) for c in cases]
    if any(s is None for s in statuses) and (root/'mosaic').exists() and list((root/'mosaic').glob('block_*.zip')):
        raise RuntimeError('Mosaic assembly already started but case status is missing. Do not mix or delete individual status files.')
    if any(s is None for s in statuses) and cp is None: raise RuntimeError('Run the CUDA setup and engine cells first.')
    for case in cases:
        i=case['id']
        if statuses[i] is not None: continue
        print(f'[{i+1}/{len(cases)}] B{case["base_id"]:02d}, source tile ({case["source_row"]},{case["source_column"]}), mosaic tile ({case["row"]+1},{case["col"]+1}): {case["parameters"]}',flush=True)
        statuses[i]=_run_case(root,plan,case)
        st=statuses[i]; finished=sum(s is not None for s in statuses)
        mean=sum(s['seconds'] for s in statuses if s is not None)/finished
        print(f'  {st["status"]}; {st["valid_frames"]}/{F} frames; {st["seconds"]:.1f}s; '
              f'rough remaining compute {(len(cases)-finished)*mean/3600:.2f}h; max mass drift {st["max_abs_mass_drift"]}',flush=True)
    all_mass=_write_guide(root,plan,statuses)
    out=_assemble_sweep(root,plan,statuses,all_mass)
    print(f'Finished: {sum(s["status"]=="complete" for s in statuses)}/{len(cases)} complete. Mosaic and tile map: {out.resolve()}',flush=True)
    return out



def preview_conversion_sweep(selected=None):
    plan=_sweep_plan(SWEEP_BASE,SWEEP_AXES,SELECTED_BASES if selected is None else selected,MOSAIC_SIDE,MOSAIC_BLOCK_FRAMES)
    print('Nine selected fluid balances (source coordinates in original mosaic):')
    for b in plan['selected_bases']:
        first=(b['base_id']-1)*27
        print(f"B{b['base_id']:02d} | source case {b['source_case']:03d}, tile ({b['source_row']},{b['source_column']}) | new cases {first:03d}–{first+26:03d} | {b['parameters']}")
    print('Conversion levels:',plan['axes'])
    print(f"{len(plan['cases'])} experiments, {len(plan['steps'])} frames each; dt={plan['dt']}; no simulations started by preview.")
    return plan

if SELECTED_BASES:
    preview_conversion_sweep()
else:
    print('Configuration loaded. Fill SELECTED_BASES with your nine first-sweep tiles before executing the run cell.')
