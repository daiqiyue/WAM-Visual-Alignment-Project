"""CPU-only delivery audit of immutable sources, checkpoints and actual trials."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from select_checkpoints import MODES, ROOT, read_selection_lock


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    lock = read_selection_lock(ROOT / 'alignment/checkpoint_selection.json')
    protocol = read(ROOT / 'alignment/formal_protocol.json')
    manifest = read(ROOT / 'alignment/evaluation_manifest.json')
    for file in ['configs/C0.json', 'data_manifest.json', 'evaluation_manifest.json']:
        value = read(ROOT / 'alignment' / file)
        body = {k: v for k, v in value.items() if k != 'identity_sha256'}
        assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == value['identity_sha256'], file
    training = []
    for mode in MODES:
        for seed in [0, 1, 2]:
            directory = ROOT / 'alignment/outputs' / mode / f'seed{seed}/v2_pilot1000'
            status = read(directory / 'status.json')
            updates = status.get('updates_completed', status.get('action_updates'))
            assert status['status'] == 'completed' and updates == 1000, str(directory)
            resume = status['resume_test']
            assert resume['passed'] and resume['parameter_max_abs_difference'] == 0
            assert resume['loss_abs_difference'] == 0
            if 'next_sample_same' in resume:
                assert resume['next_sample_same']
            training.append({'mode': mode, 'seed': seed, 'updates': updates,
                             'next_update_parameter_error': 0, 'next_update_loss_error': 0})
    for selected in lock['selected']:
        checkpoint = ROOT / selected['source'] / 'latest.pt'
        assert checkpoint.stat().st_size == selected['checkpoint_bytes']
        assert sha(checkpoint) == selected['checkpoint_sha256'], str(checkpoint)
    teacher = read(ROOT / 'alignment/teacher_cache_manifest.json')
    for item in teacher['real_frame_training_caches']:
        assert item['training_only'] and sha(ROOT / item['path']) == item['sha256']
    assert teacher['no_formal_OOD_or_validation_in_training_cache']
    policies = [('released', 0), ('C0_lora_interface', 0)]
    policies += [(mode, seed) for mode in MODES for seed in [0, 1, 2]]
    phases = []
    outcomes = Counter()
    traces = 0
    for mode, seed in policies:
        base = ROOT / 'alignment/outputs/evaluation' / mode / f'seed{seed}/formal_v2'
        for suite, expected in [('clean', 20), ('plus_formal', 30)]:
            status = read(base / suite / 'status.json')
            results = status['results']
            assert len(results) == status['completed']
            assert status['successes'] == sum(int(r['success']) for r in results)
            assert status['infrastructure_errors'] == 0
            assert all(r['status'] == 'completed' and isinstance(r['success'], bool) for r in results)
            assert status['planned'] == expected
            if suite == 'clean':
                expected_keys = [(r['base_task_name'], r['init_state_id']) for r in protocol['clean']]
                keys = [(r['base_task_name'], r['init_state_id']) for r in results]
                assert status['manifest_identity'] == protocol['identity_sha256']
            else:
                expected_keys = [(r['id'], r['name']) for r in manifest['formal_subset']]
                keys = [(r['id'], r['name']) for r in results]
                assert status['manifest_identity'] == manifest['identity_sha256']
                assert all(r['policy_seed'] == 7 for r in results)
            assert keys == expected_keys[:len(keys)] and len(set(keys)) == len(keys)
            recovery = status.get('infrastructure_recovery')
            if recovery:
                archive = ROOT / recovery['source_archive'] / suite
                old = read(archive / 'status.json') if (archive / 'status.json').exists() else {}
                if old.get('status') == 'invalid_protocol':
                    assert not recovery['reused_completed_trial_keys']
                    assert recovery['protocol_invalid_phase_not_reused']
                else:
                    prior = [r for r in old.get('results', []) if r['status'] == 'completed']
                    assert results[:len(prior)] == prior
            if mode == 'robustwam_cosmos' and seed == 0 and suite == 'plus_formal':
                invalid = read(base.parent / 'formal_v2_isolation_v1_seed_protocol_error/plus_formal/status.json')
                assert invalid['status'] == 'invalid_protocol' and invalid['completed'] == 7
                assert invalid['valid_official_scores'] is False
                assert status['job_id'] == '6617558'
                for result in results:
                    assert result['policy_seed_reset_each_trial']
                    case = base / suite / f"taskid{result['id']:04d}"
                    trace = [json.loads(line) for line in (case / 'actor_action_trace.jsonl').read_text().splitlines()]
                    assert trace and len(trace) == (result['steps'] + 7) // 8
                    for index, entry in enumerate(trace):
                        assert entry['chunk_index'] == entry['policy_calls_before'] == index
                        assert entry['seed_base'] == 7
                        assert entry['video_noise_seed'] == 7 + index
                        assert entry['action_noise_seed'] == 8 + index and entry['all_finite']
                    traces += 1
            complete = status['status'] == 'completed' and len(results) == expected
            phases.append({'mode': mode, 'seed': seed, 'suite': suite,
                           'completed': len(results), 'planned': expected, 'complete': complete})
            outcomes.update(r['termination_reason'] for r in results)
    all_complete = all(row['complete'] for row in phases)
    report = {'collected_UTC': datetime.now(timezone.utc).isoformat(),
              'all_complete': all_complete, 'training': training,
              'selected_checkpoints_verified': len(lock['selected']),
              'locked_inference_sources_verified': len(lock['inference_source_sha256']),
              'real_frame_teacher_cache_hashes_verified': 2,
              'selection_identity': lock['identity_sha256'], 'phases': phases,
              'valid_episode_count': sum(row['completed'] for row in phases),
              'planned_episode_count': 1000, 'termination_reason_counts': dict(outcomes),
              'corrected_Robust_seed0_Plus_trials_with_all_chunk_seeds_verified': traces,
              'invalid_archived_Plus7_not_included': True,
              'scope': 'bounded subsets; no full-benchmark or human failure annotation claim'}
    destination = ROOT / 'alignment/evidence/delivery_audit.json'
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['training', 'phases']}, indent=2))
    if args.require_complete:
        assert all_complete, 'Some final evaluations have not completed'


if __name__ == '__main__':
    main()
