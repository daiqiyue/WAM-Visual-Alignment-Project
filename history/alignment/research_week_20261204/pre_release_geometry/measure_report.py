import json,sys
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]);q=[r for t in range(10) for r in json.loads((out/f'task_{t}'/'records.json').read_bytes())]
by={(r['case'],r['arm']):r for r in q};assert len(by)==len(q)==80
cells={}
for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD','All'):
    cases=[r['case'] for r in q if r['arm']=='base' and (cat=='All' or (r['category']!='Clean' if cat=='OOD' else r['category']==cat))]
    ids=[(c,k) for c in cases for k in by[c,'base']['events']]
    matched=[(c,k) for c,k in ids if all('xy_error_cm' in by[c,a]['events'][k] for a in ('base','anchor'))]
    late=[(c,k) for c,k in ids if all('placed16' in by[c,a]['events'][k] for a in ('base','anchor'))]
    cells[cat]=dict(cases=len(cases),selected_events=len(ids),matched_release=len(matched),matched_plus16=len(late))
    for a in ('base','anchor'):
        d=[by[c,a]['events'][k] for c,k in matched]
        cells[cat][a]=dict(error_cm=None if not d else np.mean([x['xy_error_cm'] for x in d]),
            bilateral=sum(v['bilateral'] for v in d),placed16=sum(by[c,a]['events'][k]['placed16'] for c,k in late))
(out/'verified.json').write_text(json.dumps(dict(categories=cells,clean_failures=[r for r in q if r['category']=='Clean' and not r['success']]),indent=2))
