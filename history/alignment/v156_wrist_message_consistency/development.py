"""Run the existing fixed clean and Plus comparison on the new 10k weights."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video, storage

from .production import ASSETS, BASE, END, OUT as TRAIN, START, capacity, checked as fit_plan, read


OUT = BASE / 'development'
PLAN = OUT / 'plan.json'
ARM = 'wrist_message_consistency'


def freeze(job):
    plan = fit_plan()
    manifest, protocol = reference.checked()
    done_file = TRAIN / f'GPU_{job}' / 'completed.json'
    done = read(done_file)
    assert observe(job) == ('COMPLETED', '0:0') and done['job'] == job
    assert done['plan'] == plan['identity_sha256'] and not done['plus_training_access']
    assert done['new_updates'] == END - START and done['coverage']['unique_episodes'] == 308
    assert done['coverage']['split'] == 'train' and not done['new_rollouts']
    assert sha(done_file.with_name('updates.jsonl')) == done['updates_sha256']
    point = done['selected']
    assert point['step'] == END and point['full_restore_exact'] and sha(point['receipt']['path']) == point['receipt']['sha256']
    assert sha(point['validation']) == point['validation_sha256']
    assert plan['cases'] == manifest['case_ids'] and plan['protocol'] == protocol['identity_sha256']
    contract = production_renderer.CONTRACT
    files = (Path(__file__), Path(runner.__file__), Path(compact_video.__file__), BASE / 'DEVELOPMENT_GPU.sbatch',
             contract, reference.MANIFEST, done_file, ROOT / 'alignment/cosmos_eval_shard.py')
    result = dict(utc=now(), point=point, cases=plan['cases'], protocol=plan['protocol'],
                  training_plan=plan['identity_sha256'], control_10k=plan['native_10k']['receipt']['sha256'],
                  clean_fixture=manifest['fixtures']['clean_t00_i07'],
                  renderer=production_renderer.checked(contract)['identity_sha256'],
                  video_export=dict(width=384, height=192, fps=20, all_frames_retained=True, policy_observations_native=True),
                  sources={str(path): sha(path) for path in files})
    result['identity_sha256'] = digest(result)
    with storage_snapshot_lock():
        disk = capacity()
        write(OUT / 'capacity_before_eval.json', disk)
        assert disk['admitted']
        write(PLAN, result)


def storage_budget(*args, **kwargs):
    kwargs['per_case'] = storage.CASE_LIMIT
    return Budget(*args, **kwargs)


def tagged_write(path, result):
    if Path(path).parent == OUT and Path(path).name.startswith('verified_shard'):
        assert all(row['arm'] == ARM for row in result['rows'])
        for row in result['rows']:
            row['source'] = 'v156 fixed direct clean and exposed Plus development, compact full-rate video'
    write(path, result)


def run(shard):
    if shard is None and not (TRAIN / 'submission.json').exists():
        reason = read(TRAIN / 'admission_status.json')['status']
        OUT.mkdir(exist_ok=True)
        write(OUT / 'prepare_status.json', dict(utc=now(), status=reason))
        return
    with patch.multiple(runner, BASE=BASE, TRAIN=TRAIN, OUT=OUT, PLAN=PLAN, ARM=ARM,
                        ASSET_ROOT=ASSETS / 'evaluation', LAST=END, fit_plan=fit_plan, freeze=freeze,
                        EVAL_BYTES=storage.EVAL_BYTES, Budget=storage_budget, write=tagged_write):
        with patch.object(production_renderer, 'score_cases', compact_video.score_cases):
            runner.dispatch() if shard is None else runner.score(shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, choices=range(7))
    run(parser.parse_args().shard)
