"""Two frozen coordinate assignments. The control worker never loads geometry labels."""
from study import *
import run_pairs as sim
import time,numpy as np,multiprocessing as mp
ARMS=('continuous','kernel')
VIEWS=('clean','light','texture','sensor')
def lock():
    return hashes([D/n for n in ['control.py','study.py','protocol.md','control.sbatch','cases.json','routes.py','reproduced.json','verify_pair.py','statistics_new.py','control_checks.py']]+[IR/'run_pairs.py',IR/'control_lock.json',Q/'lab.py',src.cfg.R/'roles.json',A/'second_grasp/cpu.sh'])
def stamp():
    cpu()
    assert lock()==read('execution_lock.json') and sim.freeze()==read(IR/'control_lock.json')
    assert read('reconstruction.json')['decisions']==6144 and read('reconstruction.json')['max_m']<1e-9
    verify(read('route_lock2.json'))
    x=read('ready.json')
    assert x['files'][str(D/'routes.json.gz')]==sha(D/'routes.json.gz')
    assert x['files'][str(D/'reproduced.json')]==sha(D/'reproduced.json')
    return sha(D/'ready.json')+':'+sha(D/'execution_lock.json')
def trace(item,x):
    actual=sim.lab.packet
    cmd=[];poses=[]
    def record(f,b,reg,obs,k):
        q=actual(f,b,reg,obs,k)
        assert k==8*len(cmd)
        cmd.append(q.copy());poses.append(sim.lab.pose(obs).copy())
        return q
    sim.lab.packet=record
    try:r=sim.apply(item,x)
    finally:sim.lab.packet=actual
    action=np.concatenate(cmd)[:r['steps']];pose=np.stack(poses)
    assert sim.lab.digest(action)==r['cmd']and len(poses)==(len(action)+7)//8
    np.testing.assert_array_equal(pose[0],item['pose'])
    return r,action,pose
def apply(job):
    item,idx,pilot=job
    if not hasattr(sim,'ctl'):
        sim.init()
        for t,q in read('cases.json')['templates'].items():assert sim.templates[t]['bddl_hash']==q['bddl_hash']
    args=item['routes']
    assert tuple(u['arm']for u in args)==ARMS
    assert all(u['fold']==idx//4 and u['appearance']==VIEWS[idx%4] and all(u[k]==args[0][k]for k in ['menu','donor'])for u in args)
    assert all(np.array_equal(np.asarray(u['xyz'])[:,2],np.asarray(args[0]['xyz'])[:,2])for u in args)
    records=[trace(item,x)for x in args]
    runs=[x[0]for x in records]
    row=dict(t=item['t'],seed=item['seed'],index=idx,runs=runs)
    for a in records[1:]:
        n=min(len(a[1]),len(records[0][1]));np.testing.assert_array_equal(records[0][1][:n,6],a[1][:n,6])
    if pilot:
        back=[sim.apply(item,x)for x in args[::-1]];assert back==runs[::-1]
        row.update(replays=back)
    seq=np.vstack([p[1]for p in records]);poses=np.vstack([p[2]for p in records])
    return row,seq,poses
def jobs():
    items=read('routes.json.gz');assert len(items)==N*6
    work={j:[] for j in range(N)};pilot=[]
    for item in sorted(items,key=lambda r:(r['seed']%1000,r['t'])):
        j=item['seed']%1000
        for idx in range(8):
            slim={k:item[k]for k in ['seed','t','pose','initial','reset']}
            slim['routes']=item['routes'][3*idx+1:3*idx+3]
            check=j==0 and idx==0
            (pilot if check else work[j]).append((slim,idx,check))
    assert len(pilot)==6 and sum(map(len,work.values()))==6138
    return pilot,{j:sum([work[k]for k in range(j*4,j*4+4)],[]) for j in range(32)}
def ids(jobs):return [(x['seed'],i)for x,i,_ in jobs]
def output(key):return D/(key+'.npz')
def write(key,sig,items,data):
    assert len(items)==len(data)
    plan=ids(items)
    rec=[data[k] for k in plan]
    info=dict(job=os.environ['SLURM_JOB_ID'],stamp=sig,rows=[r[0]for r in rec])
    raw=np.frombuffer(json.dumps(info,separators=(',',':'),allow_nan=False).encode(),dtype='uint8')
    b=io.BytesIO()
    np.savez_compressed(b,json=raw,commands=np.vstack([r[1]for r in rec]),wrist=np.vstack([r[2]for r in rec]))
    with output(key).open('xb')as h:h.write(b.getvalue())
    assert inspect_block(key,sig,items)==info
def inspect_block(key,sig,items):
    with np.load(output(key),allow_pickle=False)as h:
        info=json.loads(h['json'].tobytes());seq=h['commands'];poses=h['wrist']
    assert info['stamp']==sig and [(a['seed'],a['index'])for a in info['rows']]==ids(items)
    i=j=0
    for (item,index,first),q in zip(items,info['rows']):
        if first:assert q['replays']==q['runs'][::-1]
        assert len(q['runs'])==2
        for rec,r in zip(q['runs'],item['routes']):
            n=rec['steps'];m=(n+7)//8
            assert rec['field']==r['field'] and rec['donor']==r['donor'] and rec['initial']==item['initial'][0]
            assert 0<n<=rec['cap']<=520 and (n==rec['cap']or rec['done']or rec['hit'])
            assert len(rec['goals'])==2+(q['t']==6) and bool(rec['hit'])==all(rec['goals'])
            assert sim.lab.digest(seq[i:i+n])==rec['cmd']
            np.testing.assert_array_equal(poses[j],item['pose'])
            i+=n;j+=m
    assert i==len(seq)and j==len(poses)and np.isfinite(poses).all()
    return info
def main(mode):
    sig=stamp();pilot,work=jobs();ncpu=int(os.environ['SLURM_CPUS_PER_TASK'])
    if mode=='pilot':
        assert not output('accept').exists()
        with mp.get_context('spawn').Pool(min(ncpu,6))as pool:pack=pool.map(apply,pilot)
        write('accept',sig,pilot,{(q['seed'],q['index']):(q,b,c) for q,b,c in pack})
        print('PASS 12 technical checks and 12 exact reverse-order repeats',sha(output('accept')))
        return
    inspect_block('accept',sig,pilot)
    ix=int(os.environ['SLURM_ARRAY_TASK_ID']);total=int(mode);assert 0<=ix<total<=32
    mapping={};queue=[];buf={}
    for j in range(ix,32,total):
        key=f'batch{j:03d}'
        if output(key).exists():inspect_block(key,sig,work[j]);continue
        mapping.update({k:j for k in ids(work[j])});buf[j]={};queue.extend(work[j])
    if not queue:return
    t0=time.monotonic();print('begin',len(queue),ncpu,flush=True)
    with mp.get_context('spawn').Pool(ncpu)as pool:
        for n,(row,actions,poses)in enumerate(pool.imap_unordered(apply,queue,chunksize=1),1):
            k=(row['seed'],row['index']);j=mapping[k]
            assert k not in buf[j];buf[j][k]=row,actions,poses
            if len(buf[j])==len(work[j]):
                write(f'batch{j:03d}',sig,work[j],buf.pop(j))
                print('stored',j,len(work[j]),n,len(queue),round(time.monotonic()-t0,1),flush=True)
            elif n%30==0:print('processed',n,len(queue),round(time.monotonic()-t0,1),flush=True)
    assert not buf
if __name__=='__main__':
    if sys.argv[1]=='pin':save('execution_lock.json',lock())
    else:main(sys.argv[1])
