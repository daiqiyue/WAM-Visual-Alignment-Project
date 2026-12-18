"""Verify and preserve the frozen readouts and their paired clean evidence."""

from argparse import ArgumentParser

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish
from .fit import FIT_LOCK, HERE, PLAN
from .shared_readout import LOCK as SHARED_LOCK


def standard_files(job):
    out=HERE/f'GPU_{job}'
    result=out/'verified.json'
    model=out/'heads.json'
    frames=out/'frame_hashes.json'
    proof=read(result)
    lock=read(PLAN)
    assert proof['fit']==sha(FIT_LOCK) and proof['plus_training_inputs']==proof['new_policy_rollouts']==0
    assert proof['heads_sha256']==sha(model) and proof['frames_sha256']==sha(frames)
    expected={str(r['episode']) for r in lock['registered'] if r['split']=='validation'}
    record=read(frames)
    assert len(record['train'])==proof['train_examples']==lock['summary']['train']['examples']
    assert set(record['validation'])==expected and set(record['train']).isdisjoint(expected)
    assert len(proof['rows'])==len(expected) and {str(r['episode']) for r in proof['rows']}==expected
    return result,model,frames


def shared_files(job):
    out=HERE/f'shared_GPU_{job}'
    result=out/'verified.json'
    model=out/'models.json'
    frames=out/'frame_hashes.json'
    proof=read(result)
    assert proof['lock']==sha(SHARED_LOCK) and proof['plus_training_inputs']==proof['new_policy_rollouts']==0
    assert proof['models_sha256']==sha(model) and proof['frames_sha256']==sha(frames)
    input_keys=read(frames)
    assert input_keys['train'].keys().isdisjoint(input_keys['validation'])
    assert {str(r['episode']) for r in proof['rows']}==input_keys['validation'].keys()
    return result,model,frames


def archive(job, pooled_job):
    files=(*standard_files(job),*shared_files(pooled_job))
    publish(HERE,{str(p):sha(p) for p in files},f'late_grasp_alignment_{job}_{pooled_job}',
            'shared_receipt.json',reserved_bytes=512_000_000)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('job',type=int)
    cli.add_argument('pooled_job',type=int)
    args=cli.parse_args()
    archive(args.job,args.pooled_job)
