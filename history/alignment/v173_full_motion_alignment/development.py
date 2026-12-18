"""Direct evaluation of the full gated-motion policy on the fixed development cases."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v129_motion_correspondence import development as prior
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video

from .production import ARM, ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, checked as fit_plan, read
from .storage import CASE_LIMIT


OUT=BASE/'development'
PLAN=OUT/'plan.json'


def freeze(job):
    p=fit_plan();manifest,protocol=reference.checked()
    assert manifest['case_ids']==p['cases'] and protocol['identity_sha256']==p['protocol']
    assert observe(job)==('COMPLETED','0:0')
    receipt=TRAIN/f'GPU_{job}'/'completed.json';done=read(receipt)
    assert done['plan']==p['identity_sha256'] and done['job']==job and done['new_updates']==5000
    assert done['original_clean_only'] and done['no_teacher_in_policy'] and done['new_rollouts']==0
    assert done['coverage']['split']=='train' and done['coverage']['unique_episodes']==308
    trace=receipt.with_name('updates.jsonl');assert sha(trace)==done['updates_sha256']
    with trace.open() as f:
        for line,spec in zip(f,p['matched_schedule'],strict=True):
            row=json.loads(line)
            assert row['step']==spec['index']+1 and row['key']==spec['reference']['key']
            assert (row['auxiliary'] is None)==(spec['label'] is None)
    point=done['point'];assert point['step']==LAST and point['full_restore_exact']
    assert sha(point['receipt']['path'])==point['receipt']['sha256'] and sha(point['validation'])==point['validation_sha256']
    summary=read(done['comparison']);assert sha(done['comparison'])==done['comparison_sha256']
    assert summary['control_sha256']==sha(done['matched_validation']) and summary['candidates_sha256']==point['validation_sha256']
    control=p['control']['receipt']['sha256']
    assert prior.checked()[0]['models']['matched_native']['receipt']['sha256']==control
    inputs=(Path(__file__),BASE/'DEVELOPMENT_GPU.sbatch',receipt,renderer.CONTRACT,reference.MANIFEST,ROOT/'alignment/cosmos_eval_shard.py')
    record=dict(utc=now(),cases=p['cases'],protocol=p['protocol'],training_plan=p['identity_sha256'],point=point,
                control_10k=control,clean_fixture=manifest['fixtures']['clean_t00_i07'],
                renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'],sources={str(f):sha(f) for f in inputs})
    record['identity_sha256']=digest(record);write(PLAN,record)


def scoped_budget(*args,**kwargs):
    kwargs['per_case']=CASE_LIMIT
    return Budget(*args,**kwargs)


def tag(path,value):
    if Path(path).name.startswith('verified_shard'):
        for row in value['rows']:
            assert row['arm']==ARM
            row['source']='v173 fixed direct LIBERO-10 and exposed LIBERO-Plus development'
    write(path,value)


def execute(shard):
    if shard is None and not (TRAIN/'submission.json').exists():
        OUT.mkdir(exist_ok=True)
        write(OUT/'not_run.json',dict(utc=now(),admission=read(TRAIN/'admission.json')))
        return
    with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSETS/'evaluation',
                        LAST=LAST,TRAIN=TRAIN,EVAL_BYTES=EVAL_BYTES,fit_plan=fit_plan,freeze=freeze,
                        NODES=('compute-node',),Budget=scoped_budget,write=tag):
        if shard is None:
            runner.dispatch()
        else:
            with patch.object(renderer,'score_cases',compact_video.score_cases):
                runner.score(shard)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--shard',type=int,choices=range(7));execute(cli.parse_args().shard)
