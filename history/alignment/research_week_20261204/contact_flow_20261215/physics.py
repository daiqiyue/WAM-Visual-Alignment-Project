from joint import *
from core import linesof
from rule import contact
import replay_original as sim
import tempfile
def events(x,bits,positions):
    ix=np.flatnonzero(x[:,6]>0)
    if not len(ix):return [-1,0,0]
    n=int(ix[0])
    return [n,int(np.any(bits[n+1:n+9]==3)),int(np.any(positions[n+1:n+33,:,2]-positions[0,:,2]>.025))]
def main():
    check()
    plan=confirm('frozen.json')
    j=sys.argv[1]if len(sys.argv)>1 else os.environ['SLURM_ARRAY_TASK_ID']
    names=plan['pilot'] if j=='pilot'else plan['groups'][int(j)]
    roster={r['case_id']:r for r in read('panel.json')['cases']}
    path=F/f'actions_{j}.bin';proof=f'done_{j}.json'
    rec=confirm(proof)
    assert rec['completed']==len(names)*4 and rec['plan']==hh('frozen.json')
    q=[];data0={};starts={c:tape(roster[c])[1]for c in names}
    with tempfile.TemporaryDirectory()as td:
        factory=sim.init(Path(td))
        for h,x in linesof(path):
            c=h['case'];a=h['arm'];r=roster[c];s=starts[c]
            assert h['lock']==rec['plan']and digest(s)==h['initial']and digest(x)==h['executed']
            z,mem=sim.observe(factory,r,s,x,contact(x))
            np.testing.assert_array_equal(mem['wrist'],h['wrist'])
            assert z['steps']==h['steps']and z['success']==int(h['success'])==int(all(z['goals']))and z['terminal']==h['terminal']
            for k,v in mem.items():data0[c+'_'+a+'_'+k]=v
            n,t,l=events(x,mem['bits'],mem['positions'])
            q.append(dict(case=c,arm=a,terminal=z['terminal'],steps=len(x),first_close=n,touch=t,lift=l,success=z['success'],goals=''.join(map(str,z['goals'])),cmd=digest(x)))
            print('verified',c,a,flush=True)
    assert {(r['case'],r['arm'])for r in q}==set(itertools.product(names,'ALCB'))and len(q)==len(names)*4
    npz(F/f'physics_{j}.npz',**data0)
    table(f'physics_{j}.csv',q)
    put(f'physics_{j}.json',dict(job=job(),cases=len(q),files=keys([proof,path,'physics.py','audit_plan.md',G/'replay_original.py',f'physics_{j}.npz',f'physics_{j}.csv'])))
    print('PASS physical replay',len(q))
if __name__=='__main__':main()