"""Reuse the locked native simulator protocol for the new fixed 15k endpoint."""

from argparse import ArgumentParser
import csv
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from .common import ASSETS, BASE, ROOT, checked as original_training_plan, digest, done, read, sha, storage_room, write


def training_plan():
    if (BASE/'segmented_plan.json').exists():
        from .segments import checked
        return checked()
    return original_training_plan()


OUT = BASE/'development'
PLAN = OUT/'plan.json'
ARM = 'joint_current_kv'
EVAL_BYTES = 256_000_000
NATIVE = ROOT/'alignment/v216_contact_direct/development/matched_native'
PARENT = ROOT/'alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'


def freeze():
    from v121_adapter_interpolation import evaluation as reference
    from v125_plus_glass_replay import production_renderer as renderer
    training = training_plan()
    verified = read(BASE/'training_verified.json')
    done(verified['audit_job'])
    assert verified['completed'] and verified['plan']==training['identity_sha256']
    result = verified['result']
    assert result['step']==15000 and result['coverage']['unique_episodes']==308
    assert result['newly_retained_updates_including_qualification']==5000
    assert result['full_optimizer_rng_parameter_restore'] and result['physical_action_restore_exact']
    point = dict(step=15000,receipt=result['checkpoint'],fingerprint=result['fingerprint'])
    assert sha(point['receipt']['path'])==point['receipt']['sha256']
    manifest,protocol = reference.checked()
    contract = read(BASE/'development_contract.json')
    assert manifest['case_ids']==contract['case_ids'] and len(manifest['case_ids'])==140
    assert protocol['identity_sha256']==contract['protocol_sha256']
    assert sha(reference.MANIFEST)==contract['manifest_sha256']
    paths = (Path(__file__),BASE/'EVAL_GPU.sbatch',BASE/'EVAL_CPU.sbatch',BASE/'training_verified.json',
             BASE/'execution_plan.json',renderer.CONTRACT,reference.MANIFEST,ROOT/'alignment/cosmos_eval_shard.py',
             ROOT/'alignment/v133_new_visual_motion/development.py',
             ROOT/'alignment/v110_key_selected_evaluation/policy.py',PARENT,BASE/'development_contract.json')
    out = dict(cases=manifest['case_ids'],protocol=protocol['identity_sha256'],
               training_plan=training['identity_sha256'],point=point,
               matched_native_sha256=training['matched_native_endpoint']['receipt']['sha256'],
               parent_sha256=training['initialization']['receipt']['sha256'],
               clean_fixture=manifest['fixtures']['clean_t00_i07'],
               renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'],
               original_clean_only=True,new_final_holdout_accessed=False,
               sources={str(p):sha(p) for p in paths})
    out['identity_sha256']=digest(out)
    write(PLAN,out)


def submit(args):
    # The reused controller supplies its historical node pin. Keep this experiment
    # schedulable on authorized H100 queues, while retaining all renderer guards.
    args=[a for a in args if not a.startswith('--nodelist=') and not a.startswith('--time-min=')]
    assert args[-2]==str(BASE/'DEVELOPMENT_GPU.sbatch')
    args[-2]=str(BASE/'EVAL_GPU.sbatch')
    for override in (['--partition=coe-gpu','--qos=coe-ice'],[]):
        p=subprocess.run(['sbatch','--parsable',*override,*args],text=True,capture_output=True)
        if p.returncode==0:
            job=p.stdout.strip().split(';')[0]
            assert job.isdecimal()
            return job
        if 'limit' not in p.stderr.lower() and 'qos' not in p.stderr.lower():
            write(OUT/'last_submit_error.json',dict(stderr=p.stderr,args=args))
            return None
    return None


def summarize(p):
    from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
    from v94_parallel_predictive_evaluation.result_audit.audit import paired
    rows=[]
    proof_sources={}
    for shard in range(7):
        native_path=NATIVE/f'verified_shard{shard}.json'
        candidate_path=OUT/f'verified_shard{shard}.json'
        native=read(native_path)['rows']
        candidate_proof=read(candidate_path)
        assert candidate_proof['eval_plan_sha256']==p['identity_sha256']
        candidate=candidate_proof['rows']
        assert [r['case_id'] for r in native]==[r['case_id'] for r in candidate]
        assert all(r['checkpoint_sha256']==p['matched_native_sha256'] and r['protocol_sha256']==p['protocol'] for r in native)
        assert all(r['checkpoint_sha256']==p['point']['receipt']['sha256'] and r['protocol_sha256']==p['protocol'] for r in candidate)
        assert all(r['arm']=='contact_native_15k' for r in native)
        proof_sources[str(native_path)]=sha(native_path)
        proof_sources[str(candidate_path)]=sha(candidate_path)
        rows.extend(native+candidate)
    assert len(rows)==280 and len({(r['arm'],r['case_id']) for r in rows})==280
    metrics={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        metrics[group]=dict(**paired(selected,'contact_native_15k',ARM),
            successes={a:sum(r['success'] for r in selected if r['arm']==a) for a in ('contact_native_15k',ARM)},
            task_cluster_95pp=cluster_interval(selected,'contact_native_15k',ARM))
    parent_receipt=read(PARENT)
    assert parent_receipt['checkpoints']['candidate']==p['parent_sha256']
    assert len(parent_receipt['rows'])==140
    parent_rows=[dict(case_id=r['case_id'],task_index=r['task_index'],category=r['category'],suite=r['suite'],
                      arm='parent_v184',success=r['candidate'],steps=r['candidate_steps'],
                      protocol_sha256=r['protocol_sha256'],checkpoint_sha256=p['parent_sha256'],
                      source='Reused v184 paired development receipt, no new rollout') for r in parent_receipt['rows']]
    assert all(r['protocol_sha256']==p['protocol'] for r in parent_rows)
    candidate=[r for r in rows if r['arm']==ARM]
    parent_metrics={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected=[r for r in parent_rows+candidate if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        parent_metrics[group]=dict(**paired(selected,'parent_v184',ARM),
            successes={a:sum(r['success'] for r in selected if r['arm']==a) for a in ('parent_v184',ARM)},
            task_cluster_95pp=cluster_interval(selected,'parent_v184',ARM))
    report=dict(plan=p['identity_sha256'],metrics=metrics,versus_parent=parent_metrics,
                parent_receipt_sha256=sha(PARENT),proof_sources=proof_sources,
                rows=rows,new_scored_rollouts=140,
                baseline_rollouts_reused=140,scope='One training seed; already exposed LIBERO10/Long Plus visual development subset; not final/full benchmark.')
    write(OUT/'summary.json',report)
    with (OUT/'paired_rollouts.csv').open('x',newline='') as f:
        columns=['case_id','arm','suite','category','task_index','success','steps','checkpoint_sha256','protocol_sha256','source']
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)


def execute(shard):
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    with patch.object(common,'allocation',live_allocation):
        from v133_new_visual_motion import development as runner
        from v125_plus_glass_replay import production_renderer as renderer
        from v154_wrist_metric_correspondence import compact_video
        from v173_full_motion_alignment.development import scoped_budget
        OUT.mkdir(exist_ok=True,parents=True)
        if shard is None and not PLAN.exists():
            with storage_room() as capacity:
                write(OUT/'capacity_at_dispatch.json',capacity)
            freeze()

        def tag(path,value):
            if Path(path).name.startswith('verified_shard'):
                for r in value['rows']:
                    assert r['arm']==ARM
                    r['source']='native_kv_alignment_followup fixed direct development, original clean training only'
            write(path,value)

        with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSETS/'evaluation',
                LAST=15000,EVAL_BYTES=EVAL_BYTES,fit_plan=training_plan,
                NODES=('unused_historical_pin',),Budget=scoped_budget,write=tag,submit=submit,summarize=summarize):
            if shard is None:
                runner.dispatch()
                assert read(OUT/'dispatch.json')['status']=='both_fixed_endpoints_independently_verified'
            else:
                with storage_room() as capacity:
                    write(OUT/f'capacity_before_shard{shard}.json',capacity)
                with patch.object(renderer,'score_cases',compact_video.score_cases):
                    runner.score(shard)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--shard',type=int,choices=range(7))
    execute(parser.parse_args().shard)
