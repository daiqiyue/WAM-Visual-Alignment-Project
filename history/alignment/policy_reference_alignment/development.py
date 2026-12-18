"""Same locked exposed development cases; native inference, no new teacher.

Each model has an independent128MB budget, combined256MB. Only infrastructure
errors may be reviewed for recovery; genuine policy/step-limit failures remain.
"""
import argparse
import csv
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
from .common import BASE,ROOT,ASSETS,ARMS,read,write,sha,digest,done,storage_room
from .segments import checked as training_plan

EVAL_BYTES=128_000_000
NATIVE=ROOT/'alignment/v216_contact_direct/development/matched_native'


def freeze(arm,out):
    from v121_adapter_interpolation import evaluation as reference
    from v125_plus_glass_replay import production_renderer as renderer
    p=training_plan(arm);verified=read(BASE/f'{arm}_training_verified.json');done(verified['audit_job'])
    assert verified['completed'] and verified['plan']==p['identity_sha256'];r=verified['result']
    assert r['step']==15000 and r['newly_retained_updates_including_qualification']==5000
    manifest,protocol=reference.checked();contract=read(BASE/'development_contract.json')
    assert contract['case_ids']==manifest['case_ids'] and len(contract['case_ids'])==140
    assert protocol['identity_sha256']==contract['protocol_sha256'] and sha(reference.MANIFEST)==contract['manifest_sha256']
    files=[Path(__file__),BASE/'inference_metrics.py',BASE/'EVAL_CPU.sbatch',BASE/'EVAL_GPU.sbatch',BASE/'development_contract.json',
           BASE/f'{arm}_training_verified.json',BASE/'training_plans'/f'{arm}.json',renderer.CONTRACT,
           reference.MANIFEST,ROOT/'alignment/cosmos_eval_shard.py',ROOT/'alignment/v133_new_visual_motion/development.py',
           ROOT/'alignment/v110_key_selected_evaluation/policy.py',ROOT/'alignment/v154_wrist_metric_correspondence/compact_video.py']
    plan=dict(cases=manifest['case_ids'],protocol=protocol['identity_sha256'],training_plan=p['identity_sha256'],
      condition=arm,point=dict(step=15000,receipt=r['checkpoint'],fingerprint=r['fingerprint']),
      matched_native_sha256=p['matched_native_endpoint']['receipt']['sha256'],
      clean_fixture=manifest['fixtures']['clean_t00_i07'],renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'],
      original_clean_only=True,new_final_holdout_accessed=False,per_arm_evaluation_bytes=EVAL_BYTES,
      inference_metrics='Original synchronized policy_timing.json plus per-trial policy-process PyTorch peaks; two same-fixture forward qualification calls preserve physical actions/counter/RNG; no extra scored trials.',
      sources={str(f):sha(f) for f in files})
    plan['identity_sha256']=digest(plan);write(out/'plan.json',plan)


def summarize(arm,out,p):
    from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
    from v94_parallel_predictive_evaluation.result_audit.audit import paired
    rows=[];proofs={}
    for shard in range(7):
        native_path=NATIVE/f'verified_shard{shard}.json';candidate_path=out/f'verified_shard{shard}.json'
        native=read(native_path)['rows'];candidate=read(candidate_path)
        assert candidate['eval_plan_sha256']==p['identity_sha256']
        assert [r['case_id'] for r in native]==[r['case_id'] for r in candidate['rows']]
        assert all(r['checkpoint_sha256']==p['matched_native_sha256'] and r['protocol_sha256']==p['protocol'] for r in native)
        assert all(r['checkpoint_sha256']==p['point']['receipt']['sha256'] and r['protocol_sha256']==p['protocol'] for r in candidate['rows'])
        rows.extend(native+candidate['rows']);proofs.update({str(native_path):sha(native_path),str(candidate_path):sha(candidate_path)})
    assert len(rows)==280 and len({(r['arm'],r['case_id']) for r in rows})==280
    metrics={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        metrics[group]=dict(**paired(selected,'contact_native_15k',arm),
          successes={a:sum(r['success'] for r in selected if r['arm']==a) for a in ('contact_native_15k',arm)},
          task_cluster_95pp=cluster_interval(selected,'contact_native_15k',arm))
    write(out/'summary.json',dict(plan=p['identity_sha256'],metrics=metrics,rows=rows,proof_sources=proofs,
      new_scored_rollouts=140,reused_native_rollouts=140,scope='Single seed, exposed LIBERO10/Long Plus visual development subset; not unseen/full benchmark. Main causal contrast is between the two new equally anchored arms.'))
    with (out/'paired_rollouts.csv').open('x',newline='') as f:
        columns=['case_id','arm','suite','category','task_index','success','steps','checkpoint_sha256','protocol_sha256','source']
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)


def execute(arm,shard):
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    with patch.object(common,'allocation',live_allocation):
        from v133_new_visual_motion import development as runner
        from v125_plus_glass_replay import production_renderer as renderer
        from v154_wrist_metric_correspondence import compact_video
        from v173_full_motion_alignment.development import scoped_budget
        namespace=BASE/'evaluations'/arm;out=namespace/'development';out.mkdir(parents=True,exist_ok=True)
        plan=out/'plan.json'
        if shard is None and not plan.exists():
            with storage_room() as capacity:write(out/'capacity_at_dispatch.json',capacity)
            freeze(arm,out)

        def submit(args):
            assert args[-2]==str(namespace/'DEVELOPMENT_GPU.sbatch')
            # Reuse the node that passed all recent canonical-reset diagnostics.
            flags=[a for a in args[:-2] if not a.startswith('--nodelist=') and not a.startswith('--time-min=')]
            command=['sbatch','--parsable','--nodelist=compute-node',*flags,str(BASE/'EVAL_GPU.sbatch'),arm,args[-1]]
            proc=subprocess.run(command,text=True,capture_output=True)
            if proc.returncode==0:
                job=proc.stdout.strip().split(';')[0];assert job.isdecimal();return job
            write(out/'last_submit_error.json',dict(command=command,stderr=proc.stderr));return None

        def tag(path,value):
            if Path(path).name.startswith('verified_shard'):
                for r in value['rows']:
                    assert r['arm']==arm
                    r['source']='policy_reference_alignment fixed15k direct exposed development'
            write(path,value)

        with patch.multiple(runner,BASE=namespace,OUT=out,PLAN=plan,ARM=arm,ASSET_ROOT=ASSETS/'evaluation'/arm,
          LAST=15000,EVAL_BYTES=EVAL_BYTES,fit_plan=lambda:training_plan(arm),NODES=('historical_pin_unused',),
          Budget=scoped_budget,write=tag,submit=submit,summarize=lambda p:summarize(arm,out,p)):
            if shard is None:
                runner.dispatch()
                assert read(out/'dispatch.json')['status']=='both_fixed_endpoints_independently_verified'
            else:
                with storage_room() as capacity:write(out/f'capacity_before_shard{shard}.json',capacity)
                from .inference_metrics import score_cases as measured_score_cases
                from functools import partial
                measured=partial(measured_score_cases,fixture=read(plan)['clean_fixture'])
                with patch.object(renderer,'score_cases',measured):runner.score(shard)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('arm',choices=ARMS);cli.add_argument('--shard',type=int,choices=range(7))
    args=cli.parse_args();execute(args.arm,args.shard)
