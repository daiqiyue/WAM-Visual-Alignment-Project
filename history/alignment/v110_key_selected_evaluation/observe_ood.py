"""Read only completed OOD cases, and match them to the same 5k dev starts."""
from collections import Counter
import csv
import hashlib
import json

from v33.common import now, sha, write
from v100_native_relation_evaluation.common import BASE as PRIOR, checked_plan as prior_plan

from .audit import check_trial, read
from .common import ASSETS, BASE, checked_plan
from .inference import ARMS, pinned_model


def collect():
    execution, protocol = checked_plan()
    _, previous_protocol = prior_plan()
    assert protocol['cases'] == previous_protocol['cases']
    prior_complete = read(PRIOR/'full_completed.json')
    assert sha(prior_complete['summary']) == prior_complete['sha256']
    prior_data = PRIOR/'full_results/rollouts.csv'
    with prior_data.open(newline='') as stream:
        previous = {r['case_id']: r for r in csv.DictReader(stream) if r['arm']=='none' and r['suite']=='plus'}
    assert len(previous) == 120
    rows, shard_proofs = [], []
    for arm in ARMS:
        for shard in range(1, 7):
            folder = BASE/'evaluation'/arm/f'shard{shard}'
            status_file = folder/'status.json'
            if not status_file.is_file():
                continue
            snapshot = status_file.read_bytes()
            status = json.loads(snapshot)
            assert status['execution_plan_sha256'] == execution['identity_sha256']
            assert status['protocol_sha256'] == protocol['identity_sha256']
            assert status['arm'] == arm and status['shard'] == shard and status['family']=='v110_action_key_selected'
            assert len(status['results']) == status['completed_trials']
            if not status['results']:
                continue
            _,model = pinned_model(arm)
            assert status['renderer_probe']['all_four_exact'] and status['checkpoint_sha256'] == model['sha256']
            contract = read(folder/'inference_contract.json')
            assert contract['checkpoint_sha256'] == model['sha256'] and contract['original_native784_retained']
            assert contract['teacher_objects_absent'] and not contract['true_future_in_actor_input']
            expected = {c['case_id']: c for c in protocol['cases'][shard*20:(shard+1)*20]}
            assert len(expected) == 20
            assert len({r['case_id'] for r in status['results']}) == len(status['results'])
            for record in status['results']:
                key = record['case_id']
                case = expected[key]
                root = ASSETS/'rollouts'/arm/case['suite']/key
                assert record['metadata']==str(root/'metadata.json')
                row = check_trial(root, case, model, protocol['identity_sha256'])
                assert row['success'] == record['success'] and row['steps'] == record['steps']
                assert read(root/'metadata.json')['job_id'] == status['GPU_job']
                before = previous[key]
                assert before['category'] == row['category']
                rows.append(dict(arm=arm, case_id=key, category=row['category'], step=model['step'],
                                 success=row['success'], native5k_success=int(before['success']),
                                 metadata_sha256=sha(record['metadata']), GPU_job=status['GPU_job']))
            shard_proofs.append(dict(arm=arm, shard=shard, path=str(status_file),
                                     snapshot_sha256=hashlib.sha256(snapshot).hexdigest(), scored=status['completed_trials']))
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})
    results = []
    for arm in ARMS:
        for category in ('OOD', 'Background Textures', 'Light Conditions', 'Sensor Noise'):
            group = [r for r in rows if r['arm']==arm and (category=='OOD' or r['category']==category)]
            if group:
                counts=Counter((r['native5k_success'],r['success']) for r in group)
                results.append(dict(arm=arm, category=category, paired_cases=len(group),
                                    native5k_successes=sum(r['native5k_success'] for r in group),
                                    selected_successes=sum(r['success'] for r in group),
                                    gains=counts[0,1], losses=counts[1,0]))
    return dict(utc=now(), status='partial_ood_development_audit', rows=rows, results=results,
                shard_provenance=shard_proofs, previous_full_csv_sha256=sha(prior_data),
                protocol_sha256=protocol['identity_sha256'],
                scope='Cases completed so far in locked order. No generalization from the partial subset.')


def selected_pairs(rows):
    arms = {arm: {row['case_id']: row for row in rows if row['arm']==arm} for arm in ARMS}
    reference = arms['none']
    contrasts = []
    for arm in ('current', 'future'):
        aligned = arms[arm]
        shared = sorted(reference.keys() & aligned.keys())
        for category in ('OOD', 'Background Textures', 'Light Conditions', 'Sensor Noise'):
            keys = [key for key in shared if category=='OOD' or reference[key]['category']==category]
            if not keys:
                continue
            assert all(aligned[key]['category']==reference[key]['category'] for key in keys)
            contrasts.append(dict(arm=arm, category=category, pairs=len(keys),
                reference_successes=sum(reference[key]['success'] for key in keys),
                aligned_successes=sum(aligned[key]['success'] for key in keys),
                gains=[key for key in keys if aligned[key]['success'] and not reference[key]['success']],
                losses=[key for key in keys if reference[key]['success'] and not aligned[key]['success']]))
    return contrasts


if __name__=='__main__':
    result = collect()
    source = BASE/'observed_partial_ood.json'
    write(source, result)
    matched = selected_pairs(result['rows'])
    write(BASE/'matched_selected_progress.json', dict(utc=now(), source_sha256=sha(source), partial=True, paired=matched,
        scope='Exposed dev cases completed on both arms. The clean-selected checkpoints can have different update counts.'))
    print(matched, flush=True)
