from joint import *
def main():
    check()
    prev=confirm(PRE/'frozen.json')
    assert hh(PRE/'evidence.zip')==load0(PRE/'receipt.json')['archive']=='6fd9557bb3a2bd8269f2029023b7cdefc1a639cf0877964ff5085a35af62e85c'
    assert confirm(PRE/'all_checks.json')['executions']==288
    assert confirm(PRE/'validation.json')['passed']
    assert confirm('calibration.json')==confirm(PRE/'calibration.json')
    for k in ['grasp_field.py','calibration.json','original.csv','reference.npz','reference.json','node_copy.py']:
        assert hh(k)==hh(PRE/k)
    names='protocol.md calibration.json grasp_field.py joint.py prepare.py actor_flow.py guide_sampler.py actor.sbatch node_copy.py run.sbatch renderer.py original.csv'.split()
    files=keys(names+[G/'transfer.py',G/'actor2.py',G/'rule.py',G/'response_20261215/core.py',E,D/'continue_native.py',Z/'fit.py',Z/'predict.py',old.W/'alignment/v6/runtime.py',old.W/'alignment/v7/readout.py',old.W/'alignment/v6/readout.py',PRE/'all_checks.json',PRE/'frozen.json',PRE/'receipt.json',PRE/'guide_sampler.py',PRE/'actions_pilot.bin',PRE/'all_pairs.csv',PRE/'local.csv',PRE/'results.json',old.W/'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py'])
    first=prev['pilot'];remain=sorted(k for z in prev['groups']for k in z)
    assert first==['clean_t00_i04']and len(set(remain))==71 and first[0]not in remain
    assert set(remain+first)==set(x['case']for x in data('original.csv')) and CK==prev['checkpoint']
    put('frozen.json',dict(job=job(),checkpoint=CK,pilot=first,groups=[[k]for k in remain],arms=prev['arms'],files=files,change='Apply the same correction at velocity four after computing it at three'))
    print('PASS plan',hh('frozen.json'))
if __name__=='__main__':main()