"""Regenerate the embedded engine cells from the shared source files."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
for arch in ('c28','c34','c36','c36p'):
    nb=HERE/f'{arch.upper()}_CUDA_runner.ipynb';j=json.loads(nb.read_text(encoding='utf-8'))
    engine=(HERE/f'{arch}_cuda_engine.py').read_text(encoding='utf-8')
    engine='\n'.join(line for line in engine.split('\n') if not line.startswith('from visualizations import '))
    code=(HERE/'visualizations.py').read_text(encoding='utf-8')+'\n\n'+engine
    j['cells'][5]['source']=code.splitlines(keepends=True)
    for c in j['cells']:
        if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[]
    nb.write_text(json.dumps(j,indent=1)+'\n',encoding='utf-8')
