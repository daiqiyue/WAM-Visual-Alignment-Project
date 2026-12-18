"""Direct evaluation of the one new clean-trained object-motion checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v129_motion_correspondence import development as prior
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video, storage

from .production import ASSETS, BASE, END, EVAL_BYTES, OUT as TRAIN, checked as fit_plan, read
from .qualify import STEPS


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ARM='clean_object_motion_alignment'


def freeze(job):
    p=fit_plan();manifest,protocol=reference.checked()
    assert manifest['case_ids']==p['cases'] and protocol['identity_sha256']==p['protocol']
    assert observe(job)==('COMPLETED','0:0')
    receipt=TRAIN/f'GPU_{job}'/'completed.json';done=read(receipt)
    assert done['plan']==p['identity_sha256'] and done['job']==job and done['new_updates']==5000 and done['exact_short_prefix']==STEPS
    assert done['original_clean_only'] and done['no_teacher_in_policy'] and done['new_rollouts']==0
    assert done['coverage']['split']=='train' and done['coverage']['unique_episodes']==308
    assert sha(receipt.with_name('updates.jsonl'))==done['updates_sha256']
    point=done['point'];assert point['step']==END and point['full_restore_exact']
    assert sha(point['receipt']['path'])==point['receipt']['sha256'] and sha(point['validation'])==point['validation_sha256']
    control=p['control']['receipt']['sha256']
    assert prior.checked()[0]['models']['matched_native']['receipt']['sha256']==control
    inputs=(Path(__file__),BASE/'DEVELOPMENT_GPU.sbatch',receipt,renderer.CONTRACT,reference.MANIFEST,ROOT/'alignment/cosmos_eval_shard.py')
    record=dict(utc=now(),cases=p['cases'],protocol=p['protocol'],training_plan=p['identity_sha256'],point=point,
                control_10k=control,clean_fixture=manifest['fixtures']['clean_t00_i07'],
                renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'],sources={str(f):sha(f) for f in inputs})
    record['identity_sha256']=digest(record);write(PLAN,record)


def scoped_budget(*args,**kwargs):
    kwargs['per_case']=storage.CASE_LIMIT
    return Budget(*args,**kwargs)


def tag(path,value):
    if Path(path).name.startswith('verified_shard'):
        for row in value['rows']:
            assert row['arm']==ARM
            row['source']='v168 fixed direct LIBERO-10 and exposed LIBERO-Plus development'
    write(path,value)


def execute(shard):
    if shard is None and not (TRAIN/'submission.json').exists():
        OUT.mkdir(exist_ok=True)
        write(OUT/'not_run.json',dict(utc=now(),admission=read(TRAIN/'admission.json')))
        return
    with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSETS/'evaluation',
                        LAST=END,TRAIN=TRAIN,EVAL_BYTES=EVAL_BYTES,fit_plan=fit_plan,freeze=freeze,
                        NODES=('compute-node',),Budget=scoped_budget,write=tag):
        if shard is None:
            runner.dispatch()
        else:
            with patch.object(renderer,'score_cases',compact_video.score_cases):
                runner.score(shard)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--shard',type=int,choices=range(7));execute(cli.parse_args().shard)
