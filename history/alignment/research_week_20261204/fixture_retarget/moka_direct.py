"""Run the clean-qualified local-anchor warp at the usual online entry point."""

import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import torch

from research_week_20261204.scene_retrieval_alignment import direct as base
from research_week_20261204.scene_registered_demo.run import displacement
from .moka_compose import HERE, W, TASK


class PhaseWarp(base.ApproachPolicy):
    def reset(self):
        self.cut = None
        return super().reset()

    def action(self, current, seed):
        k = 8*self.calls
        if k == 0:
            observed = dict(image_sha256=base.array_hash(current.image),
                            wrist_sha256=base.array_hash(current.wrist_image),
                            proprio_sha256=base.array_hash(current.proprio),instruction=current.instruction)
            if observed != self.start:
                differences = [name for name in observed if observed[name] != self.start[name]]
                (self.dest/'start_comparison.json').write_text(json.dumps(dict(fields=differences,
                                                                              actual=observed),indent=2))
        if self.selected is not None and k == self.cuts.get(self.selected['e']):
            ref = self.selected['pose'][:,:3]
            links = self.active
            self.shifts = displacement(ref, np.vstack([ref[k], self.selected['points'][links]]),
                                       np.vstack([current.proprio[:3], self.target[links]]))
            self.cut = k
        return super().action(current, seed)


@torch.no_grad()
def main(n):
    clean_path=HERE/'moka_compose_7575023/verified.json'
    clean=base.read(clean_path)
    assert all(base.sha(f)==h for f,h in clean['sources'].items())
    paired={}
    for row in clean['rows']:
        paired.setdefault(row['episode'],{})[row['arm']]=row['success']
    assert len(paired)==5 and all(p['same_local']>=p['base'] for p in paired.values())
    assert clean['scores']['same_local']>clean['scores']['base']
    cuts={int(k):v for k,v in clean['train_cuts'].items()}
    lock=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    item,=(i for i in base.read(lock)['cases'] if i['case']['task_index']==8
           and i['case']['category']==base.CATEGORIES[n])
    c=item['case']
    assert item['bank_task']==TASK
    p=Path(item['base'])
    reference=base.read(p)
    assert base.sha(p.parent/'actions.npy')==reference['actions']
    assert base.sha(p.parent/'metadata.json')==reference['metadata']
    assert base.sha(p.parent/'initial_sim_state.npy')==reference['initial']
    if reference['source'] not in cuts:
        print(c['case_id'],'the registered donor has no phase switch; unchanged case',flush=True)
        return
    allocation=base.live_allocation()
    out=HERE/f"moka_direct_{allocation['JobId']}"
    out.mkdir()
    run=out/c['case_id']
    run.mkdir()
    controls=base.read(W/'motion_direct/lock.json')
    native=base.ALIGN/'v184_query_free_wrist_policy/development'
    r,=(x for x in base.read(native/'summary.json')['rows'] if x['arm']=='query_free_wrist_alignment'
        and x['case_id']==c['case_id'])
    assert base.checked_renderer(base.CONTRACT)['identity_sha256']==base.read(native/'plan.json')['renderer']
    old=Path(r['metadata']).parent
    assert base.sha(old/'metadata.json')==r['metadata_sha256']
    assert base.sha(old/'actions.npy')==r['executed_action_array_sha256'] and r['policy_seed']==7
    f=base.V/'GPU_7557977/models.json'
    assert base.sha(f)==base.read(f.parent/'verified.json')['assets'][str(f)]
    coeff=base.read(f)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    with TemporaryDirectory() as tmp:
        ext=base.Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==controls['checkpoint_sha256']
        spec,bank=base.load(TASK)
        assert spec['names']==[x['name'] for x in coeff[str(TASK)]]
        cal=base.read(base.ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
        names=base.read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
        model=PhaseWarp(ext,coeff,cal,{TASK:bank},names)
        model.active=np.array([spec['names'].index('moka_pot_1'),spec['names'].index('flat_stove_1_cook_region')])
        model.cuts=cuts
        model.arm='base'
        model.dest=run
        model.start=base.read(old/'first_input.json')
        model.raw=base.read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
        model.physics=base.array_hash(np.load(old/'initial_sim_state.npy'))
        model.first_native=json.loads((old/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
        ctx=mp.get_context('spawn')
        parent,child=ctx.Pipe()
        proc=ctx.Process(target=base.numerical_renderer,args=(child,c['suite'],str(out),ext.rt.mode))
        proc.start()
        child.close()
        try:
            result=base.run_trial(model,proc,parent,c['spec'],run)
            assert result['status']=='completed' and result['success'] is not None
            actual=np.load(run/'actions.npy')
            archived=np.load(p.parent/'actions.npy')
            step=cuts[reference['source']]
            assert model.cut==step and len(actual)>step and len(archived)>step
            np.testing.assert_array_equal(actual[:step],archived[:step])
            assert model.selected['e']==reference['source']
            np.testing.assert_array_equal(model.target,reference['scene_xyz'])
            assert base.sha(run/'initial_sim_state.npy')==reference['initial']
            traces=[json.loads(s) for s in (run/'action_trace.jsonl').read_text().splitlines()]
            assert [x['sha'] for x in model.trace]==[x['action_sha256'] for x in traces]
            ext.verify()
            row=dict(case=c['case_id'],category=c['category'],source=reference['source'],cut=step,
                     base=reference['success'],candidate=int(result['success']),steps=len(actual),
                     clean_proof=base.sha(clean_path),protocol=base.sha(HERE/'moka_direct_protocol.md'),
                     plan=base.sha(lock),reference=str(p),initial=reference['initial'],actions=base.sha(run/'actions.npy'),
                     metadata=base.sha(run/'metadata.json'),job=allocation['JobId'])
            (run/'verified.json').write_text(json.dumps(row,indent=2)+'\n')
            print('verified direct task8',row,flush=True)
        finally:
            if proc.is_alive():
                parent.send(('stop',))
            parent.close()
            proc.join(timeout=12)
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__=='__main__':
    main(int(sys.argv[1]))
