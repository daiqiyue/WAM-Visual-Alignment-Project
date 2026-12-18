"""Bundle only the command and wrist traces needed to check the archived comparator."""
from joint import *
def main():
    check()
    confirm('response.json')
    confirm('frozen.json')
    h0=db(G/'verified_starts.npz')
    cases={r['case_id']:r for r in read('panel.json')['cases']}
    z={};evidence=[]
    for r in data('original.csv'):
        c=r['case'];s=cases[c];h,st,cmd,t=tape(s)
        assert r['actions']==digest(cmd) and digest(st)==r['state']
        assert h['success']==bool(int(r['success'])) and h['checkpoint']==CK
        z[c+'_commands']=cmd
        for n in ('wrist','positions','bits'):
            z[c+'_'+n]=h0[c+'_'+n]
        evidence.append(dict(case=c,task=r['t'],instruction=s.get('instruction',s.get('language','')),checkpoint=CK,first=h['first'],actions=r['actions'],success=r['success'],view=r['view']))
    assert len(evidence)==72
    npz(F/'reference.npz',**z)
    put('reference.json',evidence)
    put('reference_check.json',dict(job=job(),files=keys(['bundle_reference.py','reference.npz','reference.json','original.csv',G/'panel.json',G/'verified_starts.npz',G/'transfer.py'])))
if __name__=='__main__':main()
