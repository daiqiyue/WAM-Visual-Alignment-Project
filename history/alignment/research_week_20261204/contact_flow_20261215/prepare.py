from joint import *
def main():
    check()
    assert confirm('validation.json')['passed']
    confirm('calibration.json')
    names='protocol.md calibration.json validation.json grasp_field.py joint.py prepare.py actor_flow.py guide_sampler.py actor.sbatch node_copy.py run.sbatch'.split()
    files=keys(names+[G/'transfer.py',G/'actor2.py',G/'rule.py',G/'response_20261215/core.py',E,D/'continue_native.py',Z/'fit.py',Z/'predict.py',old.W/'alignment/v6/runtime.py',old.W/'alignment/v7/readout.py',old.W/'alignment/v6/readout.py'])
    pc=read('panel.json');records=pc['cases']
    first=sorted(x['case_id']for x in records if x['category']=='Clean')[0]
    remain=sorted(x['case_id']for x in records if x['case_id']!=first)
    arms='ALCB'
    n=12
    groups=[remain[i::n]for i in range(n)]
    assert len(set(remain))==71 and first not in remain and len(set(r['state']for r in data('original.csv')))==24
    put('frozen.json',dict(job=job(),checkpoint=CK,pilot=[first],groups=groups,arms=arms,files=files))
    print('PASS lock',first,[len(q)for q in groups])
if __name__=='__main__':main()