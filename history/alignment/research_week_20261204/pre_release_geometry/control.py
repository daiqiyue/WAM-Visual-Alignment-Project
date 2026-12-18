from pathlib import Path
import json
import hashlib
import numpy as np
from research_week_20261204.scene_visual.commands import commands
HERE=Path(__file__).resolve().parent

def load_events(task):
    proof,=HERE.glob('bank_*/verified.json')
    ref=json.loads(proof.read_bytes())
    p=proof.parent/f'task_{task}'/'records.json'
    assert ref['protocol']==hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()
    assert hashlib.sha256(p.read_bytes()).hexdigest()==ref['assets'][str(p)]
    return json.loads(p.read_bytes())['records']

def at_chunk(events,k):
    return next((v for v in events if str(k) in v['rel']),None)

def chunk(b,shift,hand,k,points,arm,event,actual_relative=None):
    raw=commands(b,shift,hand,k)
    if arm=='base' or event is None:return raw
    if arm=='anchor':
        index=event['role']
        error=b['pose'][k,:2]+(points[index,:2]-b['points'][index,:2])-hand[:2]
    else:
        assert arm=='oracle' and actual_relative is not None
        error=np.asarray(event['rel'][str(k)])-actual_relative
    raw[:,:2]=np.clip(b['cmd'][k:k+8,:2]+np.clip(.25*error/.05,-.4,.4),-1,1)
    return raw
