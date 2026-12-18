"""Extend the original wrist-action correspondence sampler through 20k clean updates."""

import os
from pathlib import Path

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v129_motion_correspondence import mine as original


BASE=Path(__file__).resolve().parent
PLAN=BASE/'continued_correspondences.json'
FIRST,LAST=10_000,20_000


def run():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    parent=original.BASE/'production/GPU_7192668/completed.json'
    paired=original.BASE/'development/verified_paired_10k_clean20_plus120.json'
    source=read(parent)
    comparison=read(paired)
    assert comparison['complete_protocol'] and source['exact_parameters_optimizer_rng_and_actions'] and source['no_Plus_frames']
    assert source['checkpoint']['sha256']==comparison['checkpoints']['candidate'] and source['checkpoint']['exact_training_resume_available']
    assert comparison['metrics']['Clean']['candidate']==comparison['metrics']['Clean']['native']==20
    assert comparison['metrics']['Plus']['candidate'] - comparison['metrics']['Plus']['native'] == 7
    assert sha(source['checkpoint']['path'])==source['checkpoint']['sha256']
    # All partner mining uses the original clean parquet only and the same train-derived scales.
    data, validation = Windows('train'), Windows('validation')
    split_ids=[{e['episode_index'] for e in d.episodes} for d in (data,validation)]
    assert tuple(map(len,split_ids))==(308,71) and split_ids[0].isdisjoint(split_ids[1])
    bank,scales=original.pack(data)
    held_bank,_=original.pack(validation,scales)
    records,missing=original.mine(data,bank,range(FIRST,LAST))
    held,held_missing=original.mine(validation,held_bank,range(142))
    previous=read(original.PLAN)
    assert held==previous['validation_records'] and held_missing==previous['missing_validation']
    assert len(records)+len(missing)==LAST-FIRST and {r['index'] for r in records+missing}==set(range(FIRST,LAST))
    for rows,support in zip((records,held),split_ids,strict=True):
        assert all(r[key]['episode_index'] in support for r in rows for key in ('anchor','positive','negative'))
    stats=original.summarize(records,missing)
    assert stats['anchor_episodes']==308 and stats['tasks']==10
    files=(Path(__file__),Path(original.__file__),original.PLAN,parent,paired,ROOT/'dataset_split_v3.json')
    result=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],identity_scope='v129 objective continuation, unchanged pairing rule',
                start=FIRST,end=LAST,initial_checkpoint=source['checkpoint']['sha256'],
                only_original_clean_training=True,read_development_scores_for_method_selection=True,
                Plus_frames_or_actions_used_in_training=False,prior_validation_pairs_exact=True,train=stats,
                records=records,missing_train=missing,validation_records=held,missing_validation=held_missing,
                tests=original.self_test(),sources={str(p):sha(p) for p in files})
    result['identity_sha256']=digest(result)
    write(PLAN,result)
    reread=read(PLAN)
    assert reread.pop('identity_sha256')==digest(reread)
    print(stats,flush=True)


if __name__=='__main__':
    run()
