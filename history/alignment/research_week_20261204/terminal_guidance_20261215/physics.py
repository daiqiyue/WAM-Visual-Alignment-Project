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
import multiprocessing as mp
def replay(factory,j,plan,roster):
    names=plan['pilot'] if j=='pilot'else plan['groups'][int(j)]
    path=F/f'actions_{j}.bin';proof=f'done_{j}.json'
    rec=confirm(proof)
    assert rec['completed']==len(names)*4 and rec['plan']==hh('frozen.json')
    q=[];data0={};starts={c:tape(roster[c])[1]for c in names}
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
    put(f'physics_{j}.json',dict(job=job(),cases=len(q),files=keys([proof,path,'physics.py','protocol.md',G/'replay_original.py',f'physics_{j}.npz',f'physics_{j}.csv'])))
    print('REPLAYED',j,names[0],len(q),flush=True)
    return j
def worker(data):
    index,plan,roster,queue,out=data
    with tempfile.TemporaryDirectory()as td:
        factory=sim.init(Path(td))
        while True:
            tag=queue.get()
            if tag is None:return
            out.put(replay(factory,tag,plan,roster))
def main():
    check()
    plan=confirm('frozen.json')
    confirm('pilot_gate.json')
    roster={r['case_id']:r for r in read('panel.json')['cases']}
    tags=['pilot',*map(str,range(71))]
    for tag in tags:
        if (F/f'physics_{tag}.json').exists():confirm(f'physics_{tag}.json')
    todo=set(t for t in tags if not(F/f'physics_{t}.json').exists())
    ctx=mp.get_context('spawn')
    count=min(len(todo),int(os.environ['SLURM_CPUS_PER_TASK']))
    queue=ctx.Queue();out=ctx.Queue()
    pool=[ctx.Process(target=worker,args=((i,plan,roster,queue,out),))for i in range(count)]
    try:
        for p in pool:p.start()
        start=time.monotonic();active=set()
        while todo or active:
            for t in list(todo):
                if (F/f'done_{t}.json').is_file()and (F/f'done_{t}.json').stat().st_size>0:
                    active.add(t);todo.remove(t)
                    queue.put(t)
            while not out.empty():active.remove(out.get());start=time.monotonic()
            assert all(p.is_alive() for p in pool),[(p.pid,p.exitcode)for p in pool]
            if time.monotonic()-start>540 and not active:
                print('No further sealed cases after nine minutes',sorted(todo),flush=True)
                break
            if todo or active:time.sleep(3)
        for _ in pool:queue.put(None)
        for p in pool:p.join(100);assert p.exitcode==0
    finally:
        for p in pool:
            if p.is_alive():p.terminate();p.join()
    if not todo:
        for t in tags:assert confirm(f'physics_{t}.json')['cases']==4
        put('physics_complete.json',dict(job=job(),n=288,files=keys([f'physics_{t}.json'for t in tags])))
        print('PASS physical replay',len(tags)*4)
    else:print('INCOMPLETE',len(todo))
if __name__=='__main__':main()