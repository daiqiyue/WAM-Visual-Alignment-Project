"""CPU check of retained paired weights and callback state before raw-curve output."""
import argparse
import datetime
import json
import os
from pathlib import Path
from v16.prepare_training import ROOT,BASE,PLAN,MODES,sha,read

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser();parser.add_argument('--through',type=int,required=True);args=parser.parse_args()
    frozen=read(BASE/'monitoring/milestone_plan.json');plan=read(PLAN)
    assert frozen['training_plan_sha256']==plan['identity_sha256'] and args.through in frozen['retained_checkpoints']
    for name,expected in frozen['sources'].items():assert sha(ROOT/name)==expected,name
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    import torch
    from v6.checkpoint import source_identity
    payloads=[];rows=[]
    def finite(value):
        if isinstance(value,torch.Tensor):return bool(torch.isfinite(value).all())
        if isinstance(value,dict):return all(finite(v) for v in value.values())
        if isinstance(value,(list,tuple)):return all(finite(v) for v in value)
        return True
    for mode in MODES:
        out=BASE/'outputs'/plan['labels']['full']/mode/'seed0';checkpoint=out/f'step_{args.through:05d}_locked.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['step']==args.through and state['sources']==source_identity()
        assert state['initialization']['v16_training_plan_sha256']==plan['identity_sha256'] and state['initialization']['mode']==mode
        assert len(state['parameters'])==336 and finite(state['parameters']) and finite(state['optimizer'])
        expected=set(plan['training_sequence'][:args.through]);assert set(state['coverage']['windows'])==expected
        assert state['coverage']['unique_episodes']==308 and state['coverage']['unique_windows']==len(expected)
        if args.through in [500,1000,2000,3500]:
            callback=read(out/f'validation{args.through}_instrumentation.json')
            assert callback['passed'] and callback['RNG_unchanged'] and callback['module_modes_restored']
        validation=read(out/f'validation_{args.through:05d}.json');assert validation['windows']==20 and validation['episodes']==10
        updates=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()[:args.through]]
        assert [r['sample'] for r in updates]==plan['training_sequence'][:args.through]
        rows.append(dict(mode=mode,step=args.through,checkpoint=str(checkpoint),shared_checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),
            trainable_tensors=336,finite_weights_and_optimizer=True,coverage=state['coverage'],validation_sha256=sha(out/f'validation_{args.through:05d}.json')))
        payloads.append(state['parameters'])
    assert set(payloads[0])==set(payloads[1])
    changes={};diff2=reference2=0.
    for name,a in payloads[0].items():
        b=payloads[1][name];assert a.shape==b.shape and a.dtype==b.dtype
        if not torch.equal(a,b):changes[name]=dict(max_abs_difference=float((a.float()-b.float()).abs().max()),dtype=str(a.dtype))
        diff2+=float((a.float()-b.float()).square().sum());reference2+=float(a.float().square().sum())
    assert changes,'Alignment must actually change the trained parameters in the paired run'
    result=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],recorded_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],through=args.through,models=rows,parameters_changed_between_arms=len(changes),
        changed_parameters=changes,relative_joint_parameter_L2_difference=(diff2/max(reference2,1e-30))**.5,
        interpretation='Parameter differences confirm distinct optimization, not useful representation, convergence or control improvement',
        new_GPU_jobs=0,new_policy_rollouts=0)
    target=BASE/'monitoring'/f'milestone_{args.through:05d}_admission.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['models','changed_parameters']},indent=2),flush=True)

if __name__=='__main__':main()
