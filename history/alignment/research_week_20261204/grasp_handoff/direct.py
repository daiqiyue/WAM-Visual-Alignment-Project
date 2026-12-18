import json,sys
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from research_week_20261204.scene_retrieval_alignment.direct import (ApproachPolicy as ScenePolicy,Policy,
    run_trial,array_hash,checked_renderer,CONTRACT,numerical_renderer,live_allocation,read,sha,ALIGN,
    Extractor,W,V,load,CATEGORIES)
from .model import HERE,load_policy,opening,flag

class Handoff(ScenePolicy):
    def reset(self):
        self.switched=None
        self.checks=[]
        return super().reset()

    def action(self,current,seed):
        k=8*self.calls
        if self.selected is not None and self.switched is None:
            row=self.grasp['tables'][str(self.selected['e'])].get(str(k))
            if row and row['eligible']:
                low=self.grasp['floor'];fired=flag(row,low,current.proprio)
                self.checks.append(dict(k=k,target=row['target'],live=opening(current.proprio),
                    reference=row['donor_open'],threshold=.5*(low+row['donor_open']),narrow=fired))
                if self.mode=='scheduled' or fired:self.switched=k
        if self.switched is None:return super().action(current,seed)
        result=Policy.action(self,current,seed)
        self.trace.append(dict(k=k,sha=array_hash(result),skill_commands=0,native_seed=seed+k//8))
        return result

@torch.no_grad()
def main(n):
    cat=CATEGORIES[n];alloc=live_allocation();gate=HERE/'fit/verified.json'
    assert read(gate)['protocol']==sha(HERE/'protocol.md')
    lock=read(HERE/'development_lock.json')
    assert all(sha(f)==v for f,v in lock['sources'].items())
    fit,=V.glob('GPU_*/verified.json');coeff=fit.parent/'models.json'
    assert sha(coeff)==read(fit)['assets'][str(coeff)]
    controls=read(W/'motion_direct/lock.json');cases=[c for c in controls['cases'] if c['category']==cat];assert len(cases)==10
    ref={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    out=HERE/('direct_'+alloc['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'rt');assert ext.point['receipt']['sha256']==controls['checkpoint_sha256']
        cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
        names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
        models=read(coeff);bank={}
        for t in range(10):
            receipt,bank[t]=load(t)
            assert receipt['names']==[item['name'] for item in models[str(t)]]
        policy=Handoff(ext,models,cal,bank,names)
        policy.grasp=load_policy()
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe();proc=ctx.Process(target=numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        proc.start();child.close();rows=[]
        try:
            for c in cases:
                cid=c['case_id'];r=ref[cid];old=Path(r['metadata']).parent
                assert sha(old/'metadata.json')==r['metadata_sha256'] and sha(old/'actions.npy')==r['executed_action_array_sha256'] and r['policy_seed']==7
                policy.start=read(old/'first_input.json');policy.raw=read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics=array_hash(np.load(old/'initial_sim_state.npy'));policy.first_native=json.loads((old/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                for a in ('selective','scheduled'):
                    folder=out/a/cid;folder.mkdir(parents=True);policy.dest=folder;policy.arm='base';policy.mode=a
                    result=run_trial(policy,proc,parent,c['spec'],folder)
                    assert result['status']=='completed' and result['success'] is not None
                    actual=np.load(folder/'actions.npy');trace=[json.loads(x) for x in (folder/'action_trace.jsonl').read_text().splitlines()]
                    assert [q['sha'] for q in policy.trace]==[q['action_sha256'] for q in trace]
                    horizon=len(policy.selected['cmd'])
                    assert sum(min(q['skill_commands'],len(actual)-q['k']) for q in policy.trace)==min(horizon,len(actual),policy.switched if policy.switched is not None else horizon)
                    row=dict(case=cid,task=c['task_index'],arm=a,category=cat,source=policy.selected['e'],scene_xyz=policy.target.tolist(),
                        horizon=horizon,steps=len(actual),success=int(result['success']),native=int(r['success']),loc_ms=policy.loc_ms,
                        metadata=sha(folder/'metadata.json'),actions=sha(folder/'actions.npy'),initial=sha(folder/'initial_sim_state.npy'),anchor=r['metadata_sha256'])
                    matched,=(W/'scene_retrieval_alignment').glob(f'direct_*/base/{cid}/verified.json')
                    gold=read(matched)
                    assert sha(matched.parent/'actions.npy')==gold['actions']
                    assert [row[key] for key in ('source','initial','scene_xyz')]==[gold[key] for key in ('source','initial','scene_xyz')]
                    baseline=np.load(matched.parent/'actions.npy')
                    if policy.switched is None:
                        assert row['actions']==gold['actions'] and row['success']==gold['success']
                    else:
                        k=policy.switched;assert 0<k<len(actual) and k<len(baseline)
                        np.testing.assert_array_equal(actual[:k],baseline[:k])
                    row.update(base=gold['success'],base_actions=gold['actions'],handoff=policy.switched,checks=policy.checks,matched=sha(matched))
                    (folder/'verified.json').write_text(json.dumps(row));rows.append(row);print('verified',a,cid,flush=True)
            ext.verify()
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close();proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()
    assert len(rows)==20
    (out/'completed.json').write_text(json.dumps(dict(job=alloc['JobId'],rows=rows,gate=sha(gate),coeff=sha(coeff),lock=sha(HERE/'development_lock.json'))))
if __name__=='__main__':main(int(sys.argv[1]))
