"""Direct, exposed140-case development evaluation of the locked final20k arm.

Reuse the verified native actor, renderer, reset, IPC and per-trial RNG contract.
No teacher/readout/mean-specific module is loaded into the executing policy.
"""
import argparse
import csv
from functools import partial
import os
from pathlib import Path
import subprocess
from time import monotonic
from unittest.mock import patch

from native_kv_weight_followup.common import write as atomic_write
from .study_common import BASE,ROOT,ASSETS,ARMS,read,write,sha,digest,done,storage_room
from .train import checked as training_plan

EVAL_BYTES=128000000


def freeze(arm,out):
    from v121_adapter_interpolation import evaluation as reference
    from v125_plus_glass_replay import production_renderer as renderer
    p=training_plan(arm);verified_pointer=read(BASE/f'{arm}_TRAINING_VERIFIED.json');done(verified_pointer['job'])
    assert sha(verified_pointer['path'])==verified_pointer['sha256'];verified=read(verified_pointer['path'])
    assert verified['full20000_schedule_exact'] and verified['plan']==p['identity_sha256']
    r=verified['result'];assert r['step']==30000 and r['new_retained_updates_including_qualification']==20000
    manifest,protocol=reference.checked();contract=p['development']
    assert manifest['case_ids']==contract['cases'] and len(manifest['case_ids'])==140
    assert protocol['identity_sha256']==contract['protocol'] and sha(reference.MANIFEST)==contract['manifest_sha256']
    files=[Path(__file__),BASE/'EVAL_GPU.sbatch',BASE/'EVAL_CPU.sbatch',BASE/'REPORT_CPU.sbatch',BASE/'report.py',
        BASE/'training_plans'/f'{arm}.json',Path(verified_pointer['path']),renderer.CONTRACT,reference.MANIFEST,
        ROOT/'alignment/cosmos_eval_shard.py',ROOT/'alignment/v133_new_visual_motion/development.py',
        ROOT/'alignment/policy_reference_alignment/inference_metrics.py',ROOT/'alignment/v110_key_selected_evaluation/policy.py',
        ROOT/'alignment/v154_wrist_metric_correspondence/compact_video.py',ROOT/'alignment/v34/evaluation_claim.py']
    plan=dict(cases=manifest['case_ids'],protocol=protocol['identity_sha256'],training_plan=p['identity_sha256'],
        arm=arm,point=dict(step=30000,receipt=r['checkpoint'],fingerprint=r['fingerprint']),
        clean_fixture=manifest['fixtures']['clean_t00_i07'],renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'],
        new_final_holdout_accessed=False,exposed_development_only=True,original_clean_only=True,
        per_arm_evaluation_bytes=EVAL_BYTES,
        fixed_checkpoint_selection='Predeclared final20k budget, no Plus selection.',
        sources={str(f):sha(f) for f in files})
    plan['identity_sha256']=digest(plan);write(out/'plan.json',plan)


def summarize(arm,out,p):
    rows=[];proofs={}
    for shard in range(7):
        path=out/f'verified_shard{shard}.json';checked=read(path)
        assert checked['eval_plan_sha256']==p['identity_sha256']
        rows+=checked['rows'];proofs[str(path)]=sha(path)
    assert [r['case_id'] for r in rows]==p['cases'] and len(rows)==140
    assert all(r['arm']==arm and r['checkpoint_sha256']==p['point']['receipt']['sha256'] and r['protocol_sha256']==p['protocol'] for r in rows)
    metrics={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        metrics[group]=dict(successes=sum(r['success'] for r in selected),trials=len(selected))
    write(out/'summary.json',dict(arm=arm,plan=p['identity_sha256'],metrics=metrics,rows=rows,proof_sources=proofs,
        new_rollouts=140,scope='Seed0 exposed LIBERO10/Long Plus visual development subset; not full/unseen Plus.'))
    with (out/'rollouts.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['case_id','arm','suite','category','task_index','success','steps','checkpoint_sha256','protocol_sha256','source'],extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def execute(arm,shard):
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    with patch.object(common,'allocation',live_allocation):
        from v133_new_visual_motion import development as runner
        from v125_plus_glass_replay import production_renderer as renderer
        from v173_full_motion_alignment.development import scoped_budget
        from policy_reference_alignment.inference_metrics import score_cases as measured_score_cases
        namespace=BASE/'evaluations'/arm;out=namespace/'development';out.mkdir(parents=True,exist_ok=True)
        plan=out/'plan.json'
        if shard is None and not plan.exists():
            with storage_room() as capacity:write(out/'capacity_at_dispatch.json',capacity)
            freeze(arm,out)

        def submit(args):
            assert args[-2]==str(namespace/'DEVELOPMENT_GPU.sbatch')
            flags=[a for a in args[:-2] if not a.startswith('--nodelist=') and not a.startswith('--time-min=')]
            # Resource placement only. This node passed original strict RGB
            # reset diagnostics; every new shard still runs all original guards.
            errors=[]
            placements=[['--partition=coe-gpu','--qos=coe-ice','--nodelist=compute-node'],
                        ['--partition=ice-gpu','--qos=coc-ice','--nodelist=compute-node']]
            for placement in placements:
                command=['sbatch','--parsable',*placement,*flags,str(BASE/'EVAL_GPU.sbatch'),arm,args[-1]]
                proc=subprocess.run(command,text=True,capture_output=True)
                if proc.returncode==0:
                    job=proc.stdout.strip().split(';')[0];assert job.isdecimal();return job
                errors.append(dict(command=command,stderr=proc.stderr))
            atomic_write(out/'last_submit_error.json',dict(attempts=errors));return None

        def tag(path,value):
            if Path(path).name.startswith('verified_shard'):
                for row in value['rows']:
                    assert row['arm']==arm
                    row['source']='teacher_mean_alignment fixed20k direct exposed development'
            atomic_write(path,value)

        with patch.multiple(runner,BASE=namespace,OUT=out,PLAN=plan,ARM=arm,ASSET_ROOT=ASSETS/'evaluation'/arm,
            LAST=30000,EVAL_BYTES=EVAL_BYTES,fit_plan=lambda:training_plan(arm),NODES=('historical_pin_unused',),
            Budget=scoped_budget,write=tag,submit=submit,summarize=lambda p:summarize(arm,out,p)):
            if shard is None:
                # ice-cpu currently permits18h. Persist the exact controller
                # job map and requeue only this CPU observer before that limit.
                # Existing live GPU handles remain unchanged across requeues.
                started=monotonic();original_sleep=runner.time.sleep
                def sleep_or_requeue(seconds):
                    if monotonic()-started>=17*3600:
                        state=read(out/'dispatch.json');job=os.environ['SLURM_JOB_ID']
                        assert state['cpu_job']==job
                        attempt=os.environ.get('SLURM_RESTART_COUNT','0')
                        write(out/f'CPU_{job}_attempt_{attempt}_durable_observer.json',dict(
                            dispatch=state,dispatch_sha256=sha(out/'dispatch.json'),
                            live_GPU_jobs_not_restarted=True,reason='18h CPU partition wall limit, observer only.'))
                        subprocess.run(['scontrol','requeue',job],check=True)
                        while True:original_sleep(2)
                    original_sleep(seconds)
                with patch.object(runner.time,'sleep',sleep_or_requeue):runner.dispatch()
                assert read(out/'dispatch.json')['status']=='both_fixed_endpoints_independently_verified'
            else:
                with storage_room() as capacity:write(out/f'capacity_before_shard{shard}.json',capacity)
                measured=partial(measured_score_cases,fixture=read(plan)['clean_fixture'])
                with patch.object(renderer,'score_cases',measured):runner.score(shard)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=ARMS);parser.add_argument('--shard',type=int,choices=range(7))
    args=parser.parse_args();execute(args.arm,args.shard)
