"""Score both fixed grasp-alignment endpoints on the same direct development cases."""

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
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked
from v133_new_visual_motion import development as runner

from .production import ARMS, ASSETS, BASE, END, EVAL_BYTES_PER_ARM, NEXT_UPDATES, OUT as TRAIN, production_plan, read
from .qualify import checked as smoke_plan


OUT = BASE / 'development'
PLAN = OUT / 'plan.json'


def freeze(jobs):
    training, smoke = production_plan(), smoke_plan()
    manifest, protocol = reference.checked()
    assert manifest['case_ids'] == training['case_ids'] and training['protocol'] == protocol['identity_sha256']
    renderer = renderer_checked(CONTRACT)
    assets = (Path(__file__), Path(runner.__file__), BASE / 'DEVELOPMENT_GPU.sbatch', BASE / 'GPU_ENV.sh',
              TRAIN / 'plan.json', reference.MANIFEST, CONTRACT, ROOT / 'alignment/cosmos_eval_shard.py')
    sources = {str(p): sha(p) for p in assets}
    models = {}
    expected = [f"episode{r['window']['episode_index']}:frame{r['window']['frame']}" for r in smoke['schedule']]
    for arm in ARMS:
        job = jobs[arm]
        assert observe(job) == ('COMPLETED', '0:0')
        folder = TRAIN / arm / f'GPU_{job}'
        receipt = folder / 'completed.json'
        record = read(receipt)
        assert record['status'] == 'complete_clean_grasp_alignment_training'
        assert record['identity_sha256'] == training['identity_sha256'] and record['arm'] == arm
        assert record['new_updates'] == NEXT_UPDATES and record['plus_training_windows'] == record['rollouts'] == 0
        assert record['coverage']['split'] == 'train' and record['coverage']['unique_episodes'] == 308
        log = folder / 'updates.jsonl'
        assert sha(log) == record['updates_sha256']
        updates = [json.loads(line) for line in log.read_text().splitlines()]
        assert [r['key'] for r in updates] == expected
        assert len(updates) == NEXT_UPDATES and record['qualification_prefix_reproduced'] == len(smoke['train'])
        assert [r['step'] for r in updates] == list(range(training['start'] + 1, END + 1))
        assert [r['step'] for r in record['checkpoints']] == training['checkpoints']
        point = record['checkpoints'][-1]
        assert point['step'] == END and point['restored_exact']
        for field, expected_sha in ((point['receipt']['path'], point['receipt']['sha256']),
                                    (point['auxiliary'], point['auxiliary_sha256']),
                                    (point['validation'], point['validation_sha256'])):
            assert sha(field) == expected_sha
        sources.update({str(p): sha(p) for p in (receipt, log)})
        models[arm] = point
    assert models[ARMS[0]]['fingerprint'] != models[ARMS[1]]['fingerprint']
    p = dict(utc=now(), training_plan=training['identity_sha256'], cases=manifest['case_ids'], models=models,
             protocol=protocol['identity_sha256'], clean_fixture=manifest['fixtures']['clean_t00_i07'],
             renderer=renderer['identity_sha256'], fixed_final_step=END, sources=sources)
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in p['sources'].items())
    _, protocol = reference.checked()
    assert protocol['identity_sha256'] == p['protocol'] and [r['case_id'] for r in protocol['cases']] == p['cases']
    assert Counter(r['suite'] for r in protocol['cases']) == {'clean': 20, 'plus': 120}
    return p, protocol


def arm_context(arm):
    def get_arm_plan():
        p, protocol = checked()
        return dict(p, point=p['models'][arm]), protocol

    def tag_source(path, value):
        if Path(path).name.startswith('verified_shard'):
            assert all(row['arm'] == arm for row in value['rows'])
            for row in value['rows']:
                row['source'] = 'v143 clean wrist grasp alignment, fixed exposed development cases'
        write(path, value)

    return patch.multiple(runner, OUT=OUT / arm, PLAN=PLAN, ARM=arm, ASSET_ROOT=ASSETS / arm / 'evaluation',
                          EVAL_BYTES=EVAL_BYTES_PER_ARM, LAST=END, fit_plan=production_plan,
                          checked=get_arm_plan, write=tag_source)


def proof(arm, shard):
    return OUT / arm / f'verified_shard{shard}.json'


def summarize(p):
    from v94_parallel_predictive_evaluation.result_audit.audit import paired

    rows = []
    for shard in range(7):
        parts = [read(proof(arm, shard)) for arm in ARMS]
        assert all(part['eval_plan_sha256'] == p['identity_sha256'] for part in parts)
        for x, y in zip(*(part['rows'] for part in parts), strict=True):
            assert all(x[k] == y[k] for k in ('suite', 'category', 'case_id', 'policy_seed', 'init_state_id', 'protocol_sha256'))
            guards = [read(Path(r['metadata']).with_name('canonical_start_guard.json')) for r in (x, y)]
            assert all(guard['passed'] for guard in guards) and guards[0]['actual'] == guards[1]['actual']
        rows.extend(parts[0]['rows'] + parts[1]['rows'])
    assert len(rows) == len({(row['arm'], row['case_id']) for row in rows}) == 280
    metrics = {}
    for name in ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        cohort = [r for r in rows if r['category'] == name or (name == 'OOD' and r['suite'] == 'plus')]
        metrics[name] = dict(**paired(cohort, *ARMS), task_cluster_95pp=cluster_interval(cohort, *ARMS),
                             successes={arm: sum(r['success'] for r in cohort if r['arm'] == arm) for arm in ARMS})
    write(OUT / 'summary.json', dict(utc=now(), scope='fixed exposed clean and Plus development subset',
               eval_plan_sha256=p['identity_sha256'], metrics=metrics, rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT / 'dispatch.json'
        state = read(path) if path.exists() else dict(jobs={})

        def record(status, **detail):
            state.update(utc=now(), status=status, CPU_job=os.environ['SLURM_JOB_ID'], **detail)
            write(path, state)

        submission = TRAIN / 'submission.json'
        if not submission.exists():
            record('no_admitted_training')
            return
        training = read(submission)['jobs']
        if set(training) != set(ARMS):
            record('both_training_submissions_required', training=training)
            return
        while not PLAN.exists():
            states = {arm: observe(job) for arm, job in training.items()}
            if all(value == ('COMPLETED', '0:0') for value in states.values()):
                freeze(training)
                break
            if any(value[0] not in reference.LIVE and value != ('COMPLETED', '0:0') for value in states.values()):
                record('training_terminal_requires_review', training_states=states)
                return
            record('waiting_for_verified_training', training_states=states)
            time.sleep(45)
        p, protocol = checked()
        for shard in range(7):
            while not all(proof(arm, shard).exists() for arm in ARMS):
                for node, arm in zip(NODES, ARMS):
                    if proof(arm, shard).exists():
                        continue
                    key = f'{arm}_{shard}'
                    job = state['jobs'].get(key)
                    if job is None:
                        job = submit(['--time-min=00:25:00', '--nodelist=' + node, str(BASE / 'DEVELOPMENT_GPU.sbatch'), arm, str(shard)])
                        if job is not None:
                            state['jobs'][key] = job
                            record('submitted_fixed_shard')
                        continue
                    current = observe(job)
                    if current == ('COMPLETED', '0:0'):
                        with arm_context(arm):
                            runner.audit(shard, job, dict(p, point=p['models'][arm]), protocol)
                        record('verified_fixed_shard')
                    elif current[0] not in reference.LIVE:
                        record('shard_terminal_requires_review', terminal=dict(arm=arm, shard=shard, job=job, state=current))
                        return
                if not all(proof(arm, shard).exists() for arm in ARMS):
                    time.sleep(30)
        summarize(p)
        record('completed_all_280_development_cases')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--arm', choices=ARMS)
    args.add_argument('--shard', type=int, choices=range(7))
    options = args.parse_args()
    if options.arm is None:
        dispatch()
    else:
        with arm_context(options.arm):
            runner.score(options.shard)
