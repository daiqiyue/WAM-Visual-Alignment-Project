"""Lock archived actions for all clean and background cases of the native 20k policy."""

from collections import Counter
import json
from pathlib import Path

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
REFERENCE = ROOT / 'alignment/v146_wrist_correspondence_scale/native_control_verified.json'
PROTOCOL = ROOT / 'alignment/v110_key_selected_evaluation/evaluation_protocol.json'


def read(path):
    return json.loads(Path(path).read_text())


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(ROOT / f) == expected for f, expected in p['sources'].items())
    return p


def freeze():
    assert not PLAN.exists()
    reference, protocol = read(REFERENCE), read(PROTOCOL)
    assert reference['fixed_protocol'] == protocol['identity_sha256']
    cases = {r['case_id']: r for r in protocol['cases']}
    records = {}
    for row in reference['rows']:
        case = cases[row['case_id']]
        if case['category'] not in ('Clean', 'Background Textures'):
            continue
        recorded = Path(row['metadata'])
        actions = recorded.with_name('actions.npy')
        guard = recorded.with_name('canonical_start_guard.json')
        assert sha(recorded) == row['metadata_sha256'] and sha(actions) == row['executed_action_array_sha256']
        assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
        assert read(guard)['passed'] and read(guard)['actual'] == read(case['canonical_start_reference'])
        meta = read(recorded)
        assert meta['checkpoint_step'] == reference['model']['step'] == 20000
        assert meta['status'] == 'completed' and meta['success'] == bool(row['success']) and meta['steps'] == row['steps']
        records[case['case_id']] = dict(case=case, actions=str(actions), actions_sha256=sha(actions),
                  metadata=str(recorded), metadata_sha256=sha(recorded), steps=meta['steps'],
                  success=meta['success'], termination=meta['termination_reason'])
    assert Counter(r['case']['category'] for r in records.values()) == {'Clean': 20, 'Background Textures': 40}
    pairs = {}
    for label, row in records.items():
        if row['case']['suite'] == 'clean':
            continue
        case = row['case']
        clean = f"clean_t{case['task_index']:02d}_i{case['spec']['init_state_id']:02d}"
        x, y = (read(r['canonical_start_reference']) for r in (case, records[clean]['case']))
        assert all(x[key] == y[key] for key in ('instruction', 'proprio_sha256', 'post_warmup_simulator_state_sha256'))
        pairs[label] = clean
    smoke = ['clean_t00_i07', 'plus_t00_c1_v0_i07', 'plus_t03_c1_v0_i07']
    assert all(label in records for label in smoke)
    shards = {'smoke': smoke}
    for shard, tasks in [('early', range(5)), ('late', range(5, 10))]:
        shards[shard] = [k for k, r in records.items() if k not in smoke and r['case']['task_index'] in tasks]
    assert len({label for labels in shards.values() for label in labels}) == sum(map(len, shards.values())) == 60
    sources = (Path(__file__), BASE/'replay.py', BASE/'verify.py', BASE/'REPLAY_GPU.sbatch', BASE/'VERIFY_CPU.sbatch',
               REFERENCE, PROTOCOL, ROOT/'alignment/v33/evaluate.py', ROOT/'alignment/v3/evaluate.py',
               ROOT/'phase1/scripts/run_diagnostic.py', ROOT/'alignment/scripts/evaluate_plus.py',
               ROOT/'alignment/v125_plus_glass_replay/transport_gpu.py')
    p = dict(utc=now(), archived_checkpoint=reference['model']['sha256'], protocol=protocol['identity_sha256'],
             records=records, paired_clean=pairs, shards=shards,
             source_success_not_used_to_select_cases=True, all_background_cases=True, new_scored_rollouts=0,
             training_updates=0, replay_only=True, simulator_samples_after_each_20Hz_control_step=True,
             movement_threshold_metres=.02, contact_delay_steps=30,
             sources={str(f.relative_to(ROOT)): sha(f) for f in sources})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print({k: len(v) for k, v in shards.items()}, p['identity_sha256'])


if __name__ == '__main__':
    freeze()
