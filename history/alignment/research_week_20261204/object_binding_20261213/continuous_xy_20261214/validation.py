"""Gate for this protocol only. Never select runs by success."""
from verify import *
def gate():
    cpu()
    old=read('reproduced.json');assert old['n']==48 and old['max_abs_m']<1e-10
    v=read('location_check.json')
    for p,h in v['receipts'].items():assert hashfile(p)==h
    assert v['max_abs_mm']<1e-8 and v['observations']==6144
    fc=read('frame_check.json');assert fc['states']==768 and fc['images']==3072 and fc['repeat']<1.5
    assert fc['files']==read('feature_map.json')['files']
    cases=read('cases.json')['cases'];assert len(cases)==768
    for h in ('route_lock2.json','execution_lock.json','encoder_lock.json','pixel_lock.json'):
        for n,g in read(h).items():assert hashfile(Path(n))==g
    new,cmp,d=decode([-1],False)
    assert len(new)==18 and d['replays']==18 and d['max_command_error']<1.e-8
    assert all(row['fold']==0 and row['view']=='clean'for row in new)
    assert sorted(set(row['task']for row in new))==sorted(T)
    d['locked']={k:hashfile(k)for k in ['study.py','protocol.md','diagnostics.md','ready.json','execution_lock.json','route_lock2.json','location_check.json','validation.py','control.py','verify.py','control.sbatch','estimand.py','geometry.py']}
    d['job']=os.environ['SLURM_JOB_ID']
    put('launch_receipt.json',d)
    print('PASS all pilot packets and signatures',d['packets'],d['max_command_error'],d['replays'])
if __name__=='__main__':gate()
