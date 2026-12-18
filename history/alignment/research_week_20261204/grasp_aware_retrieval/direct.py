"""Run each new relation-selected transfer under the existing policy contract."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
import torch

from research_week_20261204.scene_retrieval_alignment import direct as base
from research_week_20261204.scene_registered_demo.run import displacement
from research_week_20261204.scene_visual.commands import commands
from .prepare_direct import ARMS, geometry_scores
from .relation import compare_roles
from .selection import HERE, read, sha


class RelationPolicy(base.ApproachPolicy):
    def action(self, current, seed):
        if self.calls:
            return super().action(current, seed)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        actual = dict(zip(('image_sha256','wrist_sha256','proprio_sha256'),
            map(base.array_hash,(current.image,current.wrist_image,current.proprio))),
            instruction=current.instruction)
        if actual != self.start:
            (self.dest/'start_comparison.json').write_text(json.dumps(dict(
                actual=actual,matches={k:v==self.start[k] for k,v in actual.items()})))
        assert actual==self.start and seed==7
        assert base.array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
        assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        assert base.array_hash(self.runtime.predict_action(current,seed))==self.first_native
        t=self.names[current.instruction]
        assert t==self.item['bank_task']
        cams=self.cal[current.instruction]['geometry']
        imgs=[np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX))
              for x in (current.image,current.wrist_image)]
        obs=base.CurrentObservation(*imgs,current.proprio,current.instruction)
        grid=(base.teacher_grid(self.ext.teacher,obs,self.ext.dino_proj)@self.ext.dino_out)
        self.target,_=base.posterior(grid.reshape(2,14,14,32).cpu().numpy(),current.proprio,cams,self.coeff[str(t)])
        np.testing.assert_array_equal(self.target,read(self.item['base'])['scene_xyz'])
        self.initial_pose=np.asarray(current.proprio,dtype=float).copy()
        library=self.bank[t]
        scores=geometry_scores(library,self.initial_pose,self.target)
        choice=compare_roles(library,self.target,scores,self.item['roles'])
        ids={a:min(choice,key=lambda r:r[a])['source'] for a in ARMS}
        assert ids==self.item['choices']
        self.selected=next(v for v in library if v['e']==self.requested)
        r=self.selected['pose']
        self.shifts=displacement(r[:,:3],np.vstack([r[0,:3],self.selected['points']]),
                                 np.vstack([self.initial_pose[:3],self.target]))
        result=commands(self.selected,self.shifts,current.proprio,0).astype(np.float64)
        assert result.shape==(8,7)
        self.calls+=1
        self.trace.append(dict(k=0,skill_commands=8,sha=base.array_hash(result),native_seed=None))
        torch.cuda.synchronize()
        self.latencies.append(time.perf_counter()-begin)
        return result


def recorded(plan,case,donor):
    files=sorted(HERE.glob(f'direct_*/{case}/donor_{donor}/verified.json'))
    if not files:
        return None
    assert len(files)==1
    path=files[0]
    row=read(path)
    assert row['plan']==sha(plan) and row['case']==case and row['donor']==donor
    metadata=read(path.parent/'metadata.json')
    for name,k in [('actions.npy','actions'),('metadata.json','metadata'),('initial_sim_state.npy','initial')]:
        assert sha(path.parent/name)==row[k]
    assert metadata['status']=='completed' and row['steps']==metadata['steps'] and row['success']==int(metadata['success'])
    return path,row


@torch.no_grad()
def main(index, plan_path):
    alloc=base.live_allocation()
    plan=read(plan_path)
    assert all(sha(p)==h for p,h in plan['sources'].items())
    assert plan['protocol']==sha(HERE/'direct_protocol.md')
    category=base.CATEGORIES[index]
    entries=[x for x in plan['cases'] if x['case']['category']==category]
    assert len(entries)==10
    todo=[(item,d) for item in entries for d in item['run']
          if recorded(plan_path,item['case']['case_id'],d) is None]
    if not todo:
        print('no unseen transfer needs a rollout in',category,flush=True)
        return
    controls=read(base.W/'motion_direct/lock.json')
    ref_dir=base.ALIGN/'v184_query_free_wrist_policy/development'
    ref={r['case_id']:r for r in read(ref_dir/'summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert base.checked_renderer(base.CONTRACT)['identity_sha256']==read(ref_dir/'plan.json')['renderer']
    out=HERE/f"direct_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    fit=base.V/'GPU_7557977'
    file=fit/'models.json'
    assert sha(file)==read(fit/'verified.json')['assets'][str(file)]
    coeff=read(file)
    with TemporaryDirectory() as tmp:
        ext=base.Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==controls['checkpoint_sha256']
        cal=read(base.ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
        names=read(base.W/'motion_direct/clean_motion_weights.json')['instruction_map']
        bank={}
        for t in range(10):
            s,bank[t]=base.load(t)
            assert s['names']==[x['name'] for x in coeff[str(t)]]
        model=RelationPolicy(ext,coeff,cal,bank,names)
        ctx=mp.get_context('spawn')
        parent,child=ctx.Pipe()
        proc=ctx.Process(target=base.numerical_renderer,args=(child,entries[0]['case']['suite'],str(out),ext.rt.mode))
        proc.start()
        child.close()
        try:
            for item,donor in todo:
                c=item['case']
                cid=c['case_id']
                r=ref[cid]
                old=Path(r['metadata']).parent
                assert sha(old/'metadata.json')==r['metadata_sha256']
                assert sha(old/'actions.npy')==r['executed_action_array_sha256'] and r['policy_seed']==7
                model.start=read(old/'first_input.json')
                model.raw=read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                model.physics=base.array_hash(np.load(old/'initial_sim_state.npy'))
                model.first_native=json.loads((old/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                model.item=item
                model.requested=donor
                folder=out/cid/f'donor_{donor}'
                folder.mkdir(parents=True)
                model.dest=folder
                result=base.run_trial(model,proc,parent,c['spec'],folder)
                assert result['status']=='completed' and result['success'] is not None
                actual=np.load(folder/'actions.npy')
                traces=[json.loads(line) for line in (folder/'action_trace.jsonl').read_text().splitlines()]
                assert [q['sha'] for q in model.trace]==[q['action_sha256'] for q in traces]
                horizon=len(model.selected['cmd'])
                assert sum(min(q['skill_commands'],len(actual)-q['k']) for q in model.trace)==min(horizon,len(actual))
                row=dict(case=cid,category=category,task=c['task_index'],donor=donor,
                         success=int(result['success']),steps=len(actual),actions=sha(folder/'actions.npy'),
                         initial=sha(folder/'initial_sim_state.npy'),metadata=sha(folder/'metadata.json'),plan=sha(plan_path))
                assert row['initial']==read(item['base'])['initial']
                (folder/'verified.json').write_text(json.dumps(row))
                print('verified',cid,donor,row['success'],flush=True)
            ext.verify()
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close()
            proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()


if __name__=='__main__':
    main(int(sys.argv[1]),Path(sys.argv[2]))
