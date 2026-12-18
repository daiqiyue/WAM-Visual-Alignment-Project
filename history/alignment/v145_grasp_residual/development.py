"""Evaluate the full residual branch against the already-matched detached control."""

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import digest,now,sha,write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay.production_renderer import CONTRACT,checked as renderer_checked
from v133_new_visual_motion import development as roller
from v143_spatial_grasp_policy.qualify import checked as schedule_checked
from v146_wrist_correspondence_scale import development as controller

from .prepare import BASE
from .production import OUT as TRAIN,PLAN as TRAIN_PLAN,checked as fit_plan
from .storage import ASSETS,EVAL_BYTES,capacity


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ARM='local_wrist_residual_10k'
CONTROL=BASE.parent/'v143_spatial_grasp_policy'
LAST=10000


def freeze(job):
    assert observe(job)==('COMPLETED','0:0')
    p=fit_plan();schedule=schedule_checked();manifest,protocol=reference.checked()
    assert manifest['case_ids']==p['cases'] and protocol['identity_sha256']==p['protocol']
    source=TRAIN/f'GPU_{job}/completed.json';item=read(source)
    assert item['status']=='complete_clean_grasp_residual' and item['plan']==p['identity_sha256']
    assert item['new_updates']==5000 and item['qualification_prefix_replayed']==128 and not item['Plus_training']
    assert not item['teacher_or_head_in_policy'] and item['coverage']['unique_episodes']==308 and item['coverage']['split']=='train'
    trace=source.with_name('updates.jsonl');assert sha(trace)==item['updates_sha256']
    with trace.open() as stream:
        actual=[json.loads(line) for line in stream]
    for record,rule in zip(actual,schedule['schedule'],strict=True):
        w=rule['window']; assert record['key']==f"episode{w['episode_index']}:frame{w['frame']}" and record['step']==rule['index']+1
        assert (record['auxiliary'] is not None)==(rule['label'] is not None)
    assert len(actual)==5000 and sum(row['auxiliary'] is not None for row in actual)==1250
    assert [x['step'] for x in item['checkpoint_points']]==p['milestones']
    for x in item['checkpoint_points']:
        assert x['restored_exact'] and sha(x['receipt']['path'])==x['receipt']['sha256']
        assert sha(x['auxiliary'])==x['auxiliary_sha256'] and sha(x['validation'])==x['validation_sha256']
    point=item['checkpoint_points'][-1]
    with storage_snapshot_lock():
        space=capacity();path=OUT/'capacity.json';write(path,space)
        if not space['admitted']:return False
        files=(Path(__file__),Path(roller.__file__),BASE/'DEVELOPMENT_GPU.sbatch',TRAIN_PLAN,source,trace,
               CONTRACT,path,reference.MANIFEST,CONTROL/'GPU_ENV.sh')
        record=dict(utc=now(),cases=p['cases'],protocol=p['protocol'],point=point,
                    matched_detached_job=p['matched_detached_job'],clean_fixture=manifest['fixtures']['clean_t00_i07'],
                    renderer=renderer_checked(CONTRACT)['identity_sha256'],sources={str(f):sha(f) for f in files})
        record['identity_sha256']=digest(record);write(PLAN,record)
    return True


def checked():
    p=read(PLAN);_,protocol=reference.checked()
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items()) and p['protocol']==protocol['identity_sha256']
    assert p['cases']==[c['case_id'] for c in protocol['cases']]
    return p,protocol


def context():
    def tag(path,value):
        if Path(path).name.startswith('verified_shard'):
            for row in value['rows']:
                assert row['arm']==ARM
                row['source']='v145 fixed direct residual alignment development'
        write(path,value)

    return patch.multiple(roller,OUT=OUT,PLAN=PLAN,ARM=ARM,LAST=LAST,ASSET_ROOT=ASSETS/'evaluation',
                          EVAL_BYTES=EVAL_BYTES,fit_plan=fit_plan,checked=checked,write=tag)


def proof(shard):
    return OUT/f'verified_shard{shard}.json'


def summarize(p):
    ctrl_eval=CONTROL/'development'
    source=ctrl_eval/'dispatch.json'
    while not (ctrl_eval/'summary.json').exists():
        assert source.is_file() and observe(str(read(source)['CPU_job']))[0] in reference.LIVE
        time.sleep(45)
    control=read(ctrl_eval/'summary.json')
    assert len(control['rows'])==280
    baseline=CONTROL/f"production/detached/GPU_{p['matched_detached_job']}"
    expected=read(baseline/'completed.json')
    old_plan=read(CONTROL/'production/plan.json');new_plan=fit_plan()
    assert expected['identity_sha256']==old_plan['identity_sha256'] and observe(p['matched_detached_job'])==('COMPLETED','0:0')
    assert expected['new_updates']==5000 and expected['coverage']['split']=='train'
    assert old_plan['native_sha256']==new_plan['native'] and new_plan['schedule']==schedule_checked()['identity_sha256']
    a=baseline/'updates.jsonl';b=(Path(p['point']['validation']).parent/'updates.jsonl')
    left,right=([json.loads(line) for line in q.read_text().splitlines()] for q in (a,b))
    assert sha(a)==expected['updates_sha256'] and len(left)==len(right)==5000
    assert [(r['step'],r['key']) for r in left]==[(r['step'],r['key']) for r in right]
    candidates=[r for i in range(7) for r in read(proof(i))['rows']]
    detached=[r for r in control['rows'] if r['arm']=='detached']
    digest_set={r['checkpoint_sha256'] for r in detached}
    assert digest_set=={expected['checkpoints'][-1]['receipt']['sha256']} and expected['checkpoints'][-1]['step']==LAST
    with patch.object(controller,'ARM',ARM):
        metrics,rows=controller.paired_metrics(candidates,detached,'detached')
    write(OUT/'summary.json',dict(utc=now(),scope='fixed exposed 20 clean and 120 Plus development per policy',
                eval_plan_sha256=p['identity_sha256'],same_5000_clean_windows=True,metrics=metrics,rows=rows,
                detached_source_sha256=sha(ctrl_eval/'summary.json')))


def dispatch():
    with patch.multiple(controller,BASE=BASE,OUT=OUT,PLAN=PLAN,TRAIN=TRAIN,ARM=ARM,LAST=LAST,
                        checked=checked,freeze=freeze,proof=proof,context=context,summarize=summarize):
        controller.dispatch()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--shard',type=int,choices=range(7))
    shard=cli.parse_args().shard
    if shard is None:dispatch()
    else:
        with context():roller.score(shard)
