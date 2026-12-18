from joint import *
import tempfile
def main():
    import torch
    from expanded_plus.environment import initialized,current_observation,bind_renderer
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    assert live_allocation()['JobId']==job()
    z=sys.argv[1];q=confirm('frozen.json');name=(q['pilot'] if z=='pilot'else q['groups'][0])[0]
    r=next(v for v in read('panel.json')['cases']if v['case_id']==name)
    header,state,_,_=tape(r)
    with tempfile.TemporaryDirectory()as td:
        info,factory=bind_renderer(Path(td)/'render')
        with initialized(factory,r,10)as (env,obs):
            np.testing.assert_array_equal(env.get_sim_state(),state)
            ds=[digest(j)for j in current_observation(obs)]
            ref=[header['first'][k+'_sha256']for k in ('image','wrist','proprio')]
            mask=[a==b for a,b in zip(ds,ref)]
            put('render_'+job()+'.json',dict(case=name,job=job(),device=os.environ['SLURM_JOB_GPUS'],checks=mask,observed=ds,reference=ref))
            print('first observation',name,mask,os.environ['SLURM_JOB_GPUS'])
            assert all(mask)
if __name__=='__main__':main()