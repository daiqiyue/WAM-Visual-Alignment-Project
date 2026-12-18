"""Score a completed matched cohort from verified executed simulator actions."""
from argparse import ArgumentParser
import csv
import json
import os

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v111_scratch_multilayer_head.common import plan as reference_plan

from .deployment import pinned_model
from .evaluate_pair import EVAL, OUTPUT, case_slice
from .evaluation_manifest import ARMS, FAMILY, checked_evaluation
from .train_pair import configuration


def read(path):
    return json.loads(path.read_text())


def audit_case(case, model, manifest, protocol, saved, job):
    dest = OUTPUT / 'rollouts' / model['arm'] / case['suite'] / case['case_id']
    assert saved['metadata'] == str(dest / 'metadata.json')
    row = check_trial(dest, case, model, protocol['identity_sha256'], require_v94_observer=False)
    metadata, trial = (read(dest / name) for name in ('metadata.json', 'trial_contract.json'))
    assert metadata['v113_completed'] and metadata['evaluation_family'] == trial['evaluation_family'] == FAMILY
    assert metadata['manifest_sha256'] == trial['manifest_sha256'] == manifest['identity_sha256']
    assert metadata['checkpoint_step'] == trial['checkpoint_step'] == model['step'] == 5000
    assert metadata['job_id'] == trial['started_job_id'] == job
    assert saved['steps'] == row['steps'] and int(saved['success']) == row['success']
    observation = read(dest / 'first_current_before_guard.json')
    assert observation['original_guard_unchanged'] and all(observation['field_exact'].values())
    return dict(row, checkpoint_step=model['step'], actual_GPU_job=job, source=FAMILY)


def aggregate(rows, categories):
    rates, contrasts = [], []
    for category in categories:
        part = [row for row in rows if row['suite']=='plus'] if category == 'OOD' else [
            row for row in rows if row['category']==category]
        for arm in ARMS:
            subset = [row for row in part if row['arm'] == arm]
            assert subset
            successes = sum(row['success'] for row in subset)
            rates.append(dict(arm=arm, category=category, successes=successes, trials=len(subset), rate=successes/len(subset)))
        delta = paired(part, *ARMS)
        contrasts.append(dict(delta, category=category, task_bootstrap_descriptive95_pp=cluster_interval(part, *ARMS)))
    return rates, contrasts


def main():
    parser = ArgumentParser()
    parser.add_argument('--scope', choices=('clean', 'full'), required=True)
    args = parser.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    manifest, protocol = checked_evaluation()
    config = configuration(reference_plan())
    rows, provenance = [], []
    for arm in ARMS:
        receipt, _, _, _ = pinned_model(arm, config)
        model = dict(arm=arm, step=5000, sha256=receipt['sha256'])
        for shard in range(7 if args.scope == 'full' else 1):
            path = EVAL / arm / f'shard{shard}' / 'status.json'
            state = read(path)
            assert state['status'] == 'completed' and state['arm'] == arm and state['shard'] == shard
            assert state['family'] == FAMILY and state['manifest_sha256'] == manifest['identity_sha256']
            assert state['renderer_probe']['all_four_exact'] and state['renderer_probe']['policy_actions'] == 0
            contract = state['inference_contract']
            assert contract['checkpoint_sha256'] == model['sha256'] and contract['true_future_in_actor_input'] is False
            assert contract['teacher_absent'] and contract['projector_removal_physical_actions_exact']
            saved = {row['case_id']: row for row in state['results']}
            cases = case_slice(manifest, protocol, shard)
            assert set(saved) == {case['case_id'] for case in cases} and len(state['results']) == 20
            rows.extend(audit_case(case, model, manifest, protocol, saved[case['case_id']], state['GPU_job']) for case in cases)
            provenance.append(dict(arm=arm, shard=shard, GPU_job=state['GPU_job'], sha256=sha(path)))
    n = 280 if args.scope == 'full' else 40
    assert len(rows) == len({(row['case_id'], row['arm']) for row in rows}) == n
    categories = ['Clean'] if args.scope == 'clean' else [*manifest['counts_per_arm'], 'OOD']
    rates, contrasts = aggregate(rows, categories)
    out = EVAL / (args.scope + '_results')
    out.mkdir()
    for filename, values in [('rollouts.csv', rows), ('rates.csv', rates)]:
        with (out / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write(out / 'summary.json', dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          family=FAMILY, scope=args.scope, scientific_scope=manifest['role'], valid_rollouts=n, rates=rates,
          contrasts=contrasts, provenance=provenance, manifest_sha256=manifest['identity_sha256']))


if __name__ == '__main__':
    main()
