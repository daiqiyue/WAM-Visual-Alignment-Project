from study import *
import control as shared
import run_pairs as sim
import time,numpy as np,multiprocessing as mp
M=D/'projection'
def execute(job):
    item,i=job
    if not hasattr(sim,'ctl'):
        sim.init()
        for t,q in read('cases.json')['templates'].items():assert sim.templates[t]['bddl_hash']==q['bddl_hash']
    x=item['routes'][i]
    r,cmd,pos=shared.trace(item,x)
    rec=dict(seed=item['seed'],index=i,t=item['t'],run=r)
    if item['seed']%1000==0 and i==0:
        chk=sim.apply(item,x);assert chk==r;rec.update(repeat=chk)
    return rec,cmd,pos
def main():
    cpu();v=read(M/'ready.json')
    verify(read(M/'lock.json'))
    assert sim.freeze()==read(IR/'control_lock.json')and sha(M/'lock.json')==v['lock']and sha(M/'proposals.json.gz')==v['proposals']
    k=int(os.environ['SLURM_ARRAY_TASK_ID'])
    jobs=[(c,j)for c in read(M/'proposals.json.gz')if (c['seed']%1000)%32==k for j in range(8)]
    assert len(jobs)==192
    outfile=M/f'record{k:02d}.npz';assert not outfile.exists()
    items={};t0=time.monotonic()
    with mp.get_context('spawn').Pool(int(os.environ['SLURM_CPUS_PER_TASK']))as pool:
        for a in pool.imap_unordered(execute,jobs):
            r=a[0];items[r['seed'],r['index']]=a
            if len(items)%48==0:print('checked',len(items),round(time.monotonic()-t0,1))
    results=[items[row['seed'],i]for row,i in jobs]
    meta=dict(job=os.environ['SLURM_JOB_ID'],stamp=sha(M/'ready.json'),rows=[a[0]for a in results])
    raw=np.frombuffer(json.dumps(meta,separators=(',',':'),allow_nan=False).encode(),dtype='uint8')
    buf=io.BytesIO()
    np.savez_compressed(buf,json=raw,commands=np.vstack([a[1]for a in results]),wrist=np.vstack([a[2]for a in results]))
    with outfile.open('xb')as f:f.write(buf.getvalue())
    print('PASS',len(results),sha(outfile))
if __name__=='__main__':main()
