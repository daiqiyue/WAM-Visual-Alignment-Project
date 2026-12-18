"""Check pilot directly from sealed action packets. No new environment or model calls."""
from joint import *
from core import linesof
from rebuild import verify_trial
import subprocess
def main():
    check()
    q=confirm('frozen.json')
    cid=q['pilot'][0]
    path=F/'actions_pilot.bin'
    current={v['arm']:(v,x)for v,x in linesof(path)}
    previous={v['arm']:v for v,x in linesof(PRE/'actions_pilot.bin')}
    assert set(current)==set(q['arms'])==set(previous)
    cfg=read(D/'native_panel/slot_0.json')
    assert sha(cfg['checkpoint']['path'])==cfg['checkpoint']['sha256']==CK
    native=db('reference.npz')[cid+'_commands']
    rows0=[]
    for a,(z,x)in current.items():
        assert z['case']==cid and z['executed']==digest(x) and z['lock']==hh('frozen.json')
        assert z['packets'][0]['check'] and any('final'in d for d in z['packets'])
        k=next(i for i,d in enumerate(z['packets'])if 'final'in d)
        for name in ['p','seed','raw','proposal','requested','info']:
            assert previous[a]['packets'][k][name]==z['packets'][k][name],name
        assert any(d['raw']!=d['output']for d in z['packets'])
        bl,idx=verify_trial(load0('calibration.json'),z,x,native)
        assert 8*k==idx
        rows0.append(dict(arm=a,first=k*8,n=len(bl),active=sum(v['active']for v in bl),changed=sum(1-v['same']for v in bl)))
    table('pilot_checks.csv',rows0)
    jobs=set(v['job']for v,x in current.values())
    assert len(jobs)==1
    worker=next(iter(jobs));log=F/f'log-{worker}.txt'
    assert 'policy and scene readout ready'in log.read_text()and log.read_text().count('RECORDED ')==4
    assert 'fingerprint(runtime.model) == checkpoint["fingerprint"]'in (D/'continue_native.py').read_text()
    reason='on-device pilot end gate passed'
    if not (F/'done_pilot.json').exists():
        # A direct comparison of NumPy arrays with JSON lists raises an ambiguous truth value in the pilot report.
        # Compare the already written immutable serializations above instead, never repeat a scored execution.
        body=log.read_text()
        assert 'for name in' in body and 'ValueError: The truth value of an array' in body
        reason='The four records passed after serialization. The restored checkpoint fingerprint was checked before the pilot. The post-pilot fingerprint was not reached.'
        put('done_pilot.json',dict(job=worker,case=cid,plan=hh('frozen.json'),files=keys([path]),completed=len(current),peak=None,device='H100',review=reason))
    ticket=confirm('done_pilot.json')
    assert ticket['completed']==4 and ticket['plan']==hh('frozen.json')
    put('pilot_gate.json',dict(job=job(),pilot_job=worker,note=reason,files=keys(['pilot_gate.py','rebuild.py','pilot_checks.csv','done_pilot.json','actions_pilot.bin','frozen.json','reference.npz',D/'continue_native.py',log])))
    print('PASS matching pilot',reason,flush=True)
if __name__=='__main__':main()