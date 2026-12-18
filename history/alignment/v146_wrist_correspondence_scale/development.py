"""Evaluate the fixed 20k wrist checkpoint on directly paired Plus cases."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired, read
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked
from v133_new_visual_motion import development as runner

from .control import PROOF
from .prepare import BASE,FIRST,LAST,PLAN as CORRESPONDENCES
from .storage import ASSETS,EVAL_BYTES,capacity
from .training import OUT as TRAIN,PLAN as TRAIN_PLAN,checked as training_plan


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ARM='wrist_correspondence_20k'
V129=ROOT/'alignment/v129_motion_correspondence/development/summary.json'


def freeze(job):
    assert observe(job)==('COMPLETED','0:0')
    fit=training_plan();data=read(CORRESPONDENCES)
    manifest,protocol=reference.checked()
    assert fit['cases']==manifest['case_ids'] and fit['protocol']==protocol['identity_sha256']
    old=read(PROOF)
    assert observe(old['job'])==('COMPLETED','0:0') and old['fixed_protocol']==fit['protocol']
    assert old['model']['step']==LAST and len(old['rows'])==140 and old['new_evaluations']==0
    assert all(sha(k)==v for k,v in old['sources'].items())
    source=TRAIN/f'GPU_{job}/completed.json'; record=read(source)
    assert record['status']=='complete_wrist_correspondence_20000' and record['plan']==fit['identity_sha256']
    assert record['coverage']['split']=='train' and record['coverage']['unique_episodes']==308
    assert record['clean_only'] and record['new_steps']==LAST-FIRST and record['new_Plus_rollouts']==0
    log=source.with_name('updates.jsonl'); assert sha(log)==record['update_log_sha256']
    with log.open() as stream:
        rows=[json.loads(line) for line in stream]
    expected={r['index'] for r in data['records']}
    assert [r['index'] for r in rows]==list(range(FIRST,LAST))
    assert {r['index'] for r in rows if r['used_pair']}==expected and len(expected)==9744
    assert len([r for r in rows if r['gradients'] is not None])==1
    assert [m['step'] for m in record['milestones']]==fit['points']
    point=record['milestones'][-1]
    assert point['restored_exact'] and point['step']==LAST
    for m in record['milestones']:
        assert sha(m['receipt']['path'])==m['receipt']['sha256'] and sha(m['validation'])==m['validation_sha256']
        assert len(read(m['validation'])['rows'])==141 and m['restored_exact']
    with storage_snapshot_lock():
        space=capacity()
        cap_path=OUT/'capacity.json';write(cap_path,space)
        if not space['admitted']:
            return False
        sources=(Path(__file__),Path(runner.__file__),BASE/'DEVELOPMENT_GPU.sbatch',source,log,TRAIN_PLAN,PROOF,V129,
                 CONTRACT,reference.MANIFEST,cap_path,BASE.parent/'v143_spatial_grasp_policy/GPU_ENV.sh')
        p=dict(utc=now(),training_plan=fit['identity_sha256'],cases=manifest['case_ids'],protocol=fit['protocol'],point=point,
               clean_fixture=manifest['fixtures']['clean_t00_i07'],renderer=renderer_checked(CONTRACT)['identity_sha256'],
               matched_native=old['model']['sha256'],sources={str(path):sha(path) for path in sources})
        p['identity_sha256']=digest(p)
        write(PLAN,p)
    return True


def checked():
    p=read(PLAN);_,protocol=reference.checked()
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items())
    assert protocol['identity_sha256']==p['protocol'] and p['cases']==[r['case_id'] for r in protocol['cases']]
    return p,protocol


def proof(shard):
    return OUT/f'verified_shard{shard}.json'


def context():
    def provenance(path,value):
        if Path(path).name.startswith('verified_shard'):
            assert all(r['arm']==ARM for r in value['rows'])
            for row in value['rows']:
                row['source']='v146 fixed direct LIBERO-10 and LIBERO-Plus 20k evaluation'
        write(path,value)

    return patch.multiple(runner,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSETS/'evaluation',LAST=LAST,
                          EVAL_BYTES=EVAL_BYTES,fit_plan=training_plan,checked=checked,write=provenance)


def paired_metrics(candidates,reference_rows,reference_arm):
    for x,y in zip(candidates,reference_rows,strict=True):
        assert all(x[k]==y[k] for k in ('case_id','suite','category','policy_seed','init_state_id'))
        paths=[Path(r['metadata']) for r in (x,y)]
        assert [sha(p) for p in paths]==[x['metadata_sha256'],y['metadata_sha256']]
        guards=[read(p.with_name('canonical_start_guard.json')) for p in paths]
        assert all(g['passed'] for g in guards) and guards[0]['actual']==guards[1]['actual']
    rows=reference_rows+candidates
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    metrics={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        metrics[group]=dict(**paired(selected,reference_arm,ARM),task_cluster_95pp=cluster_interval(selected,reference_arm,ARM),
                            successes={a:sum(r['success'] for r in selected if r['arm']==a) for a in (reference_arm,ARM)})
    return metrics,rows


def summarize(p):
    packets=[read(proof(shard)) for shard in range(7)]
    assert all(x['eval_plan_sha256']==p['identity_sha256'] and observe(x['job'])==('COMPLETED','0:0') for x in packets)
    candidates=[r for x in packets for r in x['rows']]
    assert [r['case_id'] for r in candidates]==p['cases']
    reference_rows=read(PROOF)['rows']
    assert all(r['checkpoint_sha256']==p['matched_native'] for r in reference_rows)
    prior={r['case_id']:r for r in read(V129)['rows'] if r['arm']=='correspondence'}
    matched, kept=paired_metrics(candidates,reference_rows,'native_20k')
    scale_only,_=paired_metrics(candidates,[prior[cid] for cid in p['cases']],'correspondence')
    write(OUT/'summary.json',dict(utc=now(),scope='complete fixed exposed clean and Plus development',
                                 eval_plan_sha256=p['identity_sha256'],metrics=matched,rows=kept, scaling_vs_aligned_10k=scale_only))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'dispatch.json'; record=read(path) if path.exists() else dict(jobs={})

        def commit(status,**extra):
            record.update(status=status,utc=now(),cpu_job=os.environ['SLURM_JOB_ID'],**extra)
            write(path,record)

        start=TRAIN/'submission.json'
        if not start.exists():
            commit('training_not_admitted');return
        job=read(start)['training_job']
        while not PLAN.exists():
            state=observe(job)
            if state==('COMPLETED','0:0'):
                if not freeze(job):
                    commit('storage_wait');return
                break
            if state[0] not in reference.LIVE:
                commit('training_terminal_requires_review',training_terminal=state);return
            commit('waiting_for_actual_training');time.sleep(45)
        p,protocol=checked()
        for shard in range(7):
            while not proof(shard).exists():
                key=str(shard)
                old=record['jobs'].get(key)
                if old:
                    current=observe(old)
                    if current==('COMPLETED','0:0'):
                        with context():
                            runner.audit(shard,old,p,protocol)
                        commit('verified_fixed_shard');break
                    if current[0] not in reference.LIVE:
                        commit('shard_terminal_requires_review',terminal=[shard,old,*current]);return
                else:
                    new=submit(['--time-min=00:35:00','--nodelist='+NODES[0],str(BASE/'DEVELOPMENT_GPU.sbatch'),key])
                    if new:
                        record['jobs'][key]=new;commit('submitted_fixed_shard')
                time.sleep(30)
        summarize(p);commit('completed_all_fixed_development_cases')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--shard',type=int,choices=range(7))
    shard=cli.parse_args().shard
    if shard is None:
        dispatch()
    else:
        with context():
            runner.score(shard)
