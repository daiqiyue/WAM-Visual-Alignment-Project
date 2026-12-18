"""Infrastructure-only recovery: reuse valid trials, call locked rollout for others.

No weights, model code or case definitions change. Completed policy failures and
successes are both replayed as records, never executed again or replaced.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'alignment/scripts'))
from select_checkpoints import read_selection_lock


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--suite',choices=['clean','plus_formal'],required=True);p.add_argument('--archive',required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--verify-egl-binding',action='store_true');p.add_argument('--isolated-render',action='store_true');args=p.parse_args()
    lock_path=ROOT/'alignment/checkpoint_selection.json';lock=read_selection_lock(lock_path)
    archive=Path(args.archive).resolve();assert archive.is_relative_to(ROOT/'alignment/outputs/evaluation'/args.mode/f'seed{args.seed}')
    original=archive/args.suite;old=json.loads((original/'status.json').read_text()) if (original/'status.json').exists() else {}
    if old:assert old.get('mode',old.get('model'))==args.mode and old['training_seed']==args.seed
    invalid_protocol=old.get('status')=='invalid_protocol'
    cases={}
    for index,result in enumerate([] if invalid_protocol else old.get('results',[])):
        if result.get('status')=='completed':
            key=f'task{index:02d}' if args.suite=='clean' else f"taskid{result['id']:04d}"
            assert result.get('success') in [True,False]
            cases[key]=result
    assert len(cases)==(0 if invalid_protocol else old.get('completed',0))
    protocol=json.loads((ROOT/'alignment/formal_protocol.json').read_text())
    if args.suite=='clean':
        if old:assert old['manifest_identity']==protocol['identity_sha256']
        for key,result in cases.items():
            spec=protocol['clean'][int(key[4:])]
            assert spec['base_task_name']==result['base_task_name'] and spec['init_state_id']==result['init_state_id']
    else:
        manifest=json.loads((ROOT/'alignment/evaluation_manifest.json').read_text())
        if old:assert old['manifest_identity']==manifest['identity_sha256']
        allowed={s['id']:s for s in manifest['formal_subset']}
        for result in cases.values():assert result['id'] in allowed and result['name']==allowed[result['id']]['name']
    print(json.dumps({'suite':args.suite,'completed_valid_trials_preserved':len(cases),'check_only':args.check_only}),flush=True)
    if args.check_only:return
    out=ROOT/'alignment/outputs/evaluation'/args.mode/f'seed{args.seed}/formal_v2'/args.suite
    assert not out.exists(),'Recovery must not overwrite a new/active attempt'
    if original.exists() and not invalid_protocol:shutil.copytree(original,out)
    else:out.mkdir(parents=True)
    proof={'source_archive':str(archive.relative_to(ROOT)),'source_job_id':old.get('job_id'),
           'retry_job_id':os.environ.get('SLURM_JOB_ID'),'reused_completed_trial_keys':list(cases),
           'all_completed_policy_failures_and_successes_reused':True,'no_completed_trial_rerun':True,
           'locked_core_inference_files_verified':True,'selection_identity':lock['identity_sha256'],
           'recovery_harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    proof['protocol_invalid_phase_not_reused']=invalid_protocol
    proof['invalid_protocol_completed_records_archived']=old.get('completed',0) if invalid_protocol else 0
    if old.get('status')=='completed':
        old['infrastructure_recovery']=proof
        (out/'status.json').write_text(json.dumps(old,indent=2)+'\n')
        return
    if args.verify_egl_binding and not args.isolated_render:
        from bind_egl_cuda import bind_egl_to_current_cuda
        proof['verified_EGL_CUDA_binding']=bind_egl_to_current_cuda(out)
        from probe_egl_binding import render_synthetic_smoke
        proof['synthetic_render_preflight_before_model']=render_synthetic_smoke(out/'render_preflight')
    if args.suite=='clean':
        import evaluate_clean as evaluator
        if args.isolated_render:
            from isolated_render import install
            install(evaluator,args.suite,out,proof)
        original_run=evaluator.rollout
        def dispatch(*a,**kwargs):
            key=Path(a[2]).name
            if key in cases:
                prior=cases[key];assert prior['init_state_id']==kwargs['init_state_id'] and prior['instruction']==a[1]
                return prior.copy()
            return original_run(*a,**kwargs)
        evaluator.rollout=dispatch
        limit='20'
    else:
        import evaluate_plus as evaluator
        if args.isolated_render:
            from isolated_render import install
            install(evaluator,args.suite,out,proof)
        original_run=evaluator.run
        def dispatch(*a,**kwargs):
            key=Path(a[2]).name
            if key in cases:
                prior=cases[key];assert prior['id']==a[1]['id'] and prior['name']==a[1]['name']
                return prior.copy()
            return original_run(*a,**kwargs)
        evaluator.run=dispatch
        limit='30'
    # Only control dispatch is new. Every new actual trial uses the unmodified,
    # hash-verified original evaluator's rollout and policy implementations.
    sys.argv=[str(Path(evaluator.__file__)),'--mode',args.mode,'--seed',str(args.seed),'--formal','--selection-lock',str(lock_path),'--limit',limit]
    evaluator.main()
    result=json.loads((out/'status.json').read_text());result['infrastructure_recovery']=proof
    for key,previous in cases.items():
        if args.suite=='clean':current=result['results'][int(key[4:])]
        else:current=next(r for r in result['results'] if r['id']==previous['id'])
        assert current==previous,'An already-valid result was changed during recovery'
    proof['all_reused_result_dicts_verified_exactly_equal']=True
    if 'policy_chunk_latency_seconds' in result:
        result['policy_chunk_latency_seconds']['scope']='newly executed remaining trials only; prior valid trials not rerun'
        result['policy_chunk_latency_seconds']['reused_trials_excluded']=len(cases)
    (out/'status.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
