from mbase import *
import run_phase as driver
import multiprocessing as mp
def init():
    global bank
    driver.setup('custom')
    v=ar('combo_policy.npz')
    bank={key:{k[3:]:x for k,x in v.items()if k.startswith(key+'_')}for key in [a+str(t)for t in T for a in 'fuv']}
def task(x):
    q,mode=x
    driver.models[q['t']]=bank[q['fit']+str(q['t'])]
    return driver.run((q,mode))
def main():
    check();verify('combo_plan.json');spec=verify('combo_lock.json')
    tech=sys.argv[1]=='tech'
    qs=[q for q in spec['cases']if (q['block']==0 and q['view']=='clean')==tech]
    assert len(qs)==(18 if tech else 2286)
    if tech:name='combo_tech.npz'
    else:
        assert verify('combo_tech.json')['m']==72 and int(os.environ['SLURM_ARRAY_TASK_COUNT'])==16
        i=int(os.environ['SLURM_ARRAY_TASK_ID'])
        qs=qs[i::16];name=f'combo_run{i:02d}.npz'
    assert not (F/name).exists()
    out=[];start=time.monotonic();nc=min(len(qs),int(os.environ['SLURM_CPUS_PER_TASK']))
    print('launching',len(qs),nc)
    with mp.get_context('spawn').Pool(nc,initializer=init)as pool:
        for j,rec in enumerate(pool.imap(task,[(q,'tech'if tech else 'combo')for q in qs])):
            out+=rec
            if (j+1)%40==0:print('progress',j+1,round(time.monotonic()-start,2))
    rec,u,p=zip(*out)
    metadata=dict(job=job(),lock=code('combo_lock.json'),rows=rec)
    pack(name,meta=np.frombuffer(json.dumps(metadata,separators=(',',':')).encode(),dtype=np.uint8),u=np.vstack(u),p=np.vstack(p))
    if tech:put('combo_tech.json',dict(m=len(out),files=local(name,'combo_lock.json',Path(__file__).name)))
    print('PASS simulation',name,len(out),round(time.monotonic()-start,2))
if __name__=='__main__':main()