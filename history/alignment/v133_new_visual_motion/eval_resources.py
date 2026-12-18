"""Admit the untouched v133 evaluation with measured storage and an exact renderer node."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v137_event_waypoint.train import capacity

from . import development as previous
from .production import checked as training


OUT = previous.OUT
PLAN = OUT/'resource_amendment.json'
SCRIPT = previous.BASE/'RESERVED_GPU.sbatch'
OLD_CPU = '7193456'
LIMIT = 475_000_000
NODE = 'compute-node'
SOURCE_JOB = '7194429'


def evidence(protocol):
    root = ROOT/'alignment/v114_dino_spatial_relation'
    manifest = root/'closed_loop_manifest.json'
    status = root/'closed_loop/evaluation/spatial/shard4/status.json'
    lock, proof = (previous.read(path) for path in (manifest, status))
    assert lock['protocol_sha256']==protocol and lock['identity_sha256']==proof['manifest_sha256']
    assert proof['GPU_job']==SOURCE_JOB and proof['status']=='completed' and len(proof['results'])==20
    assert proof['renderer_probe']['all_four_exact'] and proof['IPC']['bitwise_equal_physical_actions']
    node = subprocess.check_output(['sacct','-X','-n','-P','-j',SOURCE_JOB,'-o','State,ExitCode,NodeList'],text=True).strip()
    assert node==f'COMPLETED|0:0|{NODE}', node
    return manifest,status


def admit():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    p = training()
    current, protocol = previous.reference.checked()
    assert p['cases']==current['case_ids'] and p['protocol']==protocol['identity_sha256']
    files = evidence(p['protocol'])
    status = previous.read(OUT/'dispatch.json')
    assert status['cpu_job']==OLD_CPU and not status['jobs'] and not previous.PLAN.exists()
    with storage_snapshot_lock():
        measured=capacity()
        guard=ROOT/'alignment/v134_wrist_appearance_basis/development/larger_budget_plan.json'
        guard_delta=previous.read(guard)['additional_bytes'] if guard.exists() else 0
        allocated=used_bytes(previous.ASSET_ROOT)
        own=max(0,LIMIT-allocated)-max(0,previous.EVAL_BYTES-allocated)
        total=measured['projected_bytes']+guard_delta+own
        assert total<=previous.reference.CAP, total
        files += (Path(__file__),SCRIPT,Path(previous.__file__),previous.TRAIN/'plan.json')
        result=dict(utc=now(),projected_bytes=total,cap=previous.reference.CAP,added_for_v133=own,
                    counted_v134_expansion=guard_delta,limit=LIMIT,previous_limit=previous.EVAL_BYTES,
                    training_plan=p['identity_sha256'],protocol=p['protocol'],node=NODE,
                    sources={str(path):sha(path) for path in files},model_cases_and_seed_unchanged=True)
        result['identity_sha256']=digest(result)
        write(PLAN,result)
    print(total,NODE,flush=True)


def checked():
    p=previous.read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['projected_bytes']<=p['cap'] and p['node']==NODE
    assert p['previous_limit']==previous.EVAL_BYTES and p['limit']==LIMIT
    assert all(sha(path)==value for path,value in p['sources'].items())
    assert p['training_plan']==training()['identity_sha256']
    return p


def run(shard):
    p=checked()
    if shard is not None:
        with patch.object(previous,'EVAL_BYTES',p['limit']):
            previous.score(shard)
        return
    assert observe(OLD_CPU)[0].startswith('CANCELLED')
    original=previous.submit
    replaced=str(previous.BASE/'DEVELOPMENT_GPU.sbatch')

    def submit(args):
        return original([str(SCRIPT) if x==replaced else x for x in args])

    write(OUT/'resource_handoff.json',dict(utc=now(),old_cpu=OLD_CPU,new_cpu=os.environ['SLURM_JOB_ID'],
          capacity_plan_sha256=sha(PLAN),preserved_schedule=previous.read(OUT/'dispatch.json')['jobs']))
    with patch.multiple(previous,EVAL_BYTES=p['limit'],NODES=(p['node'],),submit=submit):
        previous.dispatch()


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--admit',action='store_true')
    cli.add_argument('--shard',type=int,choices=range(7))
    args=cli.parse_args()
    admit() if args.admit else run(args.shard)
