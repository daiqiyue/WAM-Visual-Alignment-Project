"""Independent final checks on saved actions, resets, sources and artifacts."""
import json
import numpy as np
from .common import ASSETS, BASE, load_plan, sha, storage_check, now, write
from .evaluate import array_hash


def main():
    plan = load_plan()
    revision = json.loads((BASE / 'cross_view_revision1.json').read_text())
    assert all(sha(BASE / path) == expected for path, expected in revision['sources'].items())
    analysis = json.loads((BASE / 'analysis_plan.json').read_text())
    assert sha(BASE / 'analyze.py') == analysis['source_sha256']
    results = json.loads((BASE / 'results/summary.json').read_text())
    assert results['status'] == 'completed' and results['trials'] == 700
    models = json.loads((BASE / 'evaluation_models.json').read_text())['models']
    records = []
    for arm, model in models.items():
        assert sha(model['checkpoint']) == model['sha256']
        for case in plan['evaluation']['cases']:
            directory = ASSETS / 'rollouts' / arm / case['suite'] / case['case_id']
            metadata = json.loads((directory / 'metadata.json').read_text())
            assert metadata['status'] == 'completed' and metadata['v33_completed']
            assert metadata['checkpoint_sha256'] == model['sha256']
            reset = json.loads((directory / 'reset.json').read_text())
            assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == 7
            trace = [json.loads(line) for line in (directory / 'action_trace.jsonl').read_text().splitlines()]
            assert len(trace) == (metadata['steps'] + 7) // 8
            assert all(row['chunk'] == i and row['counter_before'] == i and row['video_seed'] == 7 + i
                       and row['action_seed'] == 8 + i and row['all_finite'] for i, row in enumerate(trace))
            actual = json.loads((directory / 'canonical_start_guard.json').read_text())['actual']
            expected = json.loads((ASSETS / 'canonical_starts' / (case['case_id'] + '.json')).read_text())
            assert actual == expected
            state = np.load(directory / 'initial_sim_state.npy', allow_pickle=False)
            assert array_hash(state) == actual['post_warmup_simulator_state_sha256']
            raw = json.loads((directory / 'raw_initial_state_guard.json').read_text())
            assert raw['passed'] and raw['requested_init_state_id'] == case['spec']['init_state_id']
            actions = np.load(directory / 'actions.npy', allow_pickle=False)
            assert actions.shape == (metadata['steps'], 7) and np.isfinite(actions).all()
            files = ['metadata.json', 'actions.npy', 'simulator_rollout.mp4', 'action_trace.jsonl',
                     'reset.json', 'canonical_start_guard.json', 'initial_sim_state.npy']
            records.append(dict(arm=arm, case_id=case['case_id'], hashes={name: sha(directory / name) for name in files}))
    assert len(records) == 700
    write(BASE / 'results/artifact_hashes.json', records)
    figures = ['success_rates.png', 'learning_curves.png', 'validation_comparison.png']
    write(BASE / 'completion.json', dict(status='completed', utc=now(), valid_rollouts=700,
          independent_initial_state_action_reset_and_trace_checks=True,
          source_hashes_verified=True, artifact_hashes_sha256=sha(BASE / 'results/artifact_hashes.json'),
          figures_sha256={name: sha(BASE / 'results' / name) for name in figures},
          temporal_bank_sha256=sha(ASSETS / 'temporal_bank.pt'),
          report_sha256=sha(BASE / 'REPORT.md'), storage=storage_check(),
          training_complete=True, evaluation_complete=True, analysis_complete=True,
          video_human_reviews=0, chart_layouts_inspected_by_assistant=3))
    print('Verified 700 saved rollouts, all sources, checkpoints and result artifacts')


if __name__ == '__main__':
    main()
