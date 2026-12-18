"""Score both exact 10k checkpoints in the fixed clean and visual Plus cases."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v133_new_visual_motion import development as runner
from v143_spatial_grasp_policy import development as controller
from v154_wrist_metric_correspondence import compact_video, storage

from .capacity import ASSETS, EVAL_BYTES, measure
from .production import OUT as TRAIN, END, checked as fit_plan
from .qualify import ARMS, BASE, FULL_STEPS, PLAN as SHORT, STEPS, read


OUT = BASE / 'development'
PLAN = OUT / 'plan.json'
NODES = ('compute-node', 'compute-node')


def freeze(jobs):
    fit = fit_plan()
    manifest, protocol = reference.checked()
    assert fit['cases'] == manifest['case_ids'] and fit['protocol'] == protocol['identity_sha256']
    expected = [(v['index']+1, f"episode{v['window']['episode_index']}:frame{v['window']['frame']}") for v in read(SHORT)['schedule']]
    models, evidence = {}, []
    for arm in ARMS:
        assert observe(jobs[arm]) == ('COMPLETED', '0:0')
        base = TRAIN / arm / f"GPU_{jobs[arm]}"
        receipt, trace = base / 'completed.json', base / 'updates.jsonl'
        model = read(receipt)
        assert model['job'] == jobs[arm] and model['arm'] == arm and model['plan'] == fit['identity_sha256']
        assert model['new_updates'] == FULL_STEPS and model['exact_qualification_prefix'] == STEPS
        assert model['coverage']['unique_episodes'] == 308 and model['coverage']['split'] == 'train'
        assert model['frozen_readout_never_in_policy'] and model['new_rollouts'] == 0 and sha(trace) == model['updates_sha256']
        records = [json.loads(s) for s in trace.read_text().splitlines()]
        assert [(r['step'],r['key']) for r in records] == expected
        assert sum(r['focal_nll'] is not None for r in records) == 1250
        point = model['point']
        assert point['step'] == END and point['full_restore_exact']
        assert sha(point['receipt']['path']) == point['receipt']['sha256'] and sha(point['validation']) == point['validation_sha256']
        models[arm] = point
        evidence.extend((receipt, trace))
    assert models['detached']['fingerprint'] != models['aligned']['fingerprint']
    contract = renderer.CONTRACT
    sources = (Path(__file__), Path(runner.__file__), Path(compact_video.__file__), BASE / 'DEVELOPMENT_GPU.sbatch',
               contract, reference.MANIFEST, ROOT / 'alignment/cosmos_eval_shard.py', *evidence)
    p = dict(utc=now(), cases=fit['cases'], protocol=fit['protocol'], models=models, training_plan=fit['identity_sha256'],
             clean_fixture=manifest['fixtures']['clean_t00_i07'], renderer=renderer.checked(contract)['identity_sha256'],
             sources={str(f):sha(f) for f in sources}, all_video_frames_retained=True)
    p['identity_sha256'] = digest(p)
    with storage_snapshot_lock():
        capacity = measure()
        write(OUT / 'capacity_before_eval.json', capacity)
        assert capacity['admitted']
        write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(k) == v for k,v in p['sources'].items())
    _, protocol = reference.checked()
    assert protocol['identity_sha256'] == p['protocol'] and p['cases'] == [r['case_id'] for r in protocol['cases']]
    return p, protocol


def arm_context(arm):
    def arm_checked():
        p, protocol = checked()
        return dict(p, point=p['models'][arm]), protocol

    def compact_budget(*args, **kwargs):
        kwargs['per_case'] = storage.CASE_LIMIT
        return Budget(*args, **kwargs)

    def tag(path, value):
        if Path(path).name.startswith('verified_shard'):
            assert all(row['arm'] == arm for row in value['rows'])
            for row in value['rows']:
                row['source'] = 'v159 fixed original clean and exposed Plus development cases'
        write(path, value)

    return patch.multiple(runner, BASE=BASE, OUT=OUT / arm, PLAN=PLAN, ARM=arm, LAST=END, fit_plan=fit_plan,
                          ASSET_ROOT=ASSETS / arm / 'evaluation', EVAL_BYTES=EVAL_BYTES, checked=arm_checked,
                          Budget=compact_budget, write=tag)


def proof(arm, shard):
    return OUT / arm / f'verified_shard{shard}.json'


def run(arm, shard):
    if arm is None:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        with patch.multiple(controller, BASE=BASE, TRAIN=TRAIN, OUT=OUT, PLAN=PLAN, ARMS=ARMS, NODES=NODES,
                            freeze=freeze, checked=checked, arm_context=arm_context, proof=proof):
            controller.dispatch()
    else:
        with arm_context(arm), patch.object(renderer, 'score_cases', compact_video.score_cases):
            runner.score(shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--shard', type=int, choices=range(7))
    args = parser.parse_args()
    assert (args.arm is None) == (args.shard is None)
    run(args.arm, args.shard)
