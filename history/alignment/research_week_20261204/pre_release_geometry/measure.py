import json,os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha
from v291_refresh_failure_physics import replay
from simulator_logging import prepare_simulator_logging
from .bank import position
from .control import HERE,load_events
W=HERE.parent
def read(p):return json.loads(Path(p).read_bytes())

def measure(t,out):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    sys.path.insert(0,str(replay.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(W.parents[1]/'phase1/configs/libero')
    root=replay.VENDOR/'libero/libero';registry=read(W/'motion_direct/lock.json')
    names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    targets={v['case']:v['target'] for v in rows(W/'initial_visual_grasp/results/paired_stages.csv') if v['arm']=='dino'}
    previous=W/'scene_retrieval_alignment';old_cases={};results=[]
    for c in registry['cases']:
        if c['task_index']!=t:continue
        cid=c['case_id'];name=c['spec']['base_task_name']
        entry=dict(case=c,target=targets[cid],initial=str(root/'init_files/libero_10'/(name+'.pruned_init')),bddl=str(root/'bddl_files/libero_10'/(name+'.bddl')))
        task=names[read(c['canonical_start_reference'])['instruction']]
        gold,=previous.glob(f'direct_*/base/{cid}/verified.json')
        new,=HERE.glob(f'direct_*/anchor/{cid}/verified.json');o,n=read(gold),read(new)
        assert n['source']==o['source'] and n['initial']==o['initial'] and n['matched']==sha(gold)
        events=load_events(task).get(str(n['source']),[])
        for arm,p,v in [('base',gold,o),('anchor',new,n)]:
            assert sha(p.parent/'actions.npy')==v['actions'] and sha(p.parent/'initial_sim_state.npy')==v['initial']
            observations={str(ev['release']):{'goal':ev['goal']} for ev in events}
            if arm=='anchor' and n['actions']==o['actions']:
                assert (v['steps'],v['success'])==(o['steps'],o['success'])
                observations,unmet=old_cases[cid]
            else:
                class Observe(replay.Trace):
                    def record(self,env,close):
                        k=len(self.samples)
                        super().record(env,close)
                        for ev in events:
                            r=ev['release'];obs=observations[str(r)]
                            if k==r-1:
                                xy=position(env,ev['subject'])-position(env,ev['target'])
                                obs['xy_error_cm']=float(np.linalg.norm(xy-ev['end'])*100)
                                obs['bilateral']=self.samples[-1][1][self.names.index(ev['subject'])]==3
                            if k==r+15:obs['placed16']=bool(env.env._eval_predicate(ev['goal']))
                with TemporaryDirectory() as tmp,patch.object(replay,'Trace',Observe):
                    trace=Path(tmp)/'trace.json'
                    result=replay.simulate(entry,dict(path=str(p.parent),score=bool(v['success']),steps=v['steps'],action_sha256=v['actions']),trace)
                    assert result['same_recorded_outcome']
                    traj=read(trace);unmet=[g for g,ok in zip(traj['goals'],traj['samples'][-1][-1]) if not ok]
                if arm=='base':old_cases[cid]=observations,unmet
            results.append(dict(case=cid,category=c['category'],arm=arm,source=n['source'],actions=v['actions'],success=v['success'],
                                remaining=unmet,events=observations))
    assert len(results)==8
    (dest/'records.json').write_text(json.dumps(results))
if __name__=='__main__':measure(int(sys.argv[1]),Path(sys.argv[2]))
