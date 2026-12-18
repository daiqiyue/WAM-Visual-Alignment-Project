"""Freeze diagnostic inputs and compare existing records without GPU computation."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
SHARED = Path('/path/to/shared')
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v68_interface_audit'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    assert not (BASE / 'diagnostic_plan.json').exists()
    new = json.loads((ROOT / 'alignment/v67_arps/evaluation_plan.json').read_text())
    old = json.loads((ROOT / 'alignment/v34/evaluation_models.json').read_text())['models']['baseline']
    models = {a: dict(new['models'][a], arm=a) for a in ['none', 'current', 'future']}
    models['warm_baseline'] = dict(old, arm='baseline')
    clean = [c for c in new['cases'] if c['suite'] == 'clean']
    assert len(clean) == 20
    old_root = SHARED / 'assets/cosmos_visual_alignment/v34_action_sensitive_alignment/rollouts/baseline/clean'
    new_root = SHARED / 'assets/cosmos_visual_alignment/v67_arps/rollouts'
    starts = []
    action_summaries = []
    for case in clean:
        cid = case['case_id']
        original = json.loads((old_root / cid / 'canonical_start_guard.json').read_text())
        for arm in ['none', 'current', 'future']:
            actual = json.loads((new_root / arm / 'clean' / cid / 'canonical_start_guard.json').read_text())
            assert actual['passed'] and original['passed'] and actual['actual'] == original['actual']
        starts.append(dict(case_id=cid, old_and_three_new_starts_exact=True))
    for label, folder in [('warm_baseline', old_root)] + [(a, new_root / a / 'clean') for a in ['none', 'current', 'future']]:
        successes = 0
        reasons = {}
        for case in clean:
            meta = json.loads((folder / case['case_id'] / 'metadata.json').read_text())
            assert meta['status'] == 'completed' and meta['reset_and_all_chunk_seeds_verified']
            successes += int(meta['success'])
            key = meta.get('termination_reason', 'unavailable')
            reasons[key] = reasons.get(key, 0) + 1
        action_summaries.append(dict(model=label, successes=successes, trials=20, termination_reasons=reasons))
    val_sources = {'warm_baseline': ROOT / 'alignment/v34/outputs/baseline_full_to20000_attempt0/warm_baseline/seed0/validation_20000.json'}
    val_sources.update({a: ROOT / f'alignment/v67_arps/outputs/{a}_main20000_attempt0/validation_20000.json' for a in ['none', 'current', 'future']})
    validation = {}
    for a, path in val_sources.items():
        d = json.loads(path.read_text())
        validation[a] = dict(source=str(path), keys=list(d), means={k:v for k,v in d.items() if k not in ['samples', 'rows']})
    # Sample indices depend only on episode/task order, not model performance.
    manifest = json.loads((ROOT / 'dataset_split_v3.json').read_text())
    episodes = sorted([e for e in manifest['episodes'] if e['split']=='validation' and e['length']>=9], key=lambda e:(e['task_index'],e['episode_index']))
    indices = []
    for task in range(10):
        first = next(i for i,e in enumerate(episodes) if e['task_index']==task)
        indices.extend([2*first, 2*first+1])
    capture = [c for c in clean if c['spec']['init_state_id']==7]
    assert len(capture)==10
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Read-only diagnose low clean control: compact interface, action training, train/deploy parity, good warm baseline',
        optimizer_updates=0, new_closedloop_rollouts=0, no_continuation=True,
        models=models, validation_indices=indices, validation_selection='first validation episode of each task; both existing25/75percent windows',
        initial_capture_cases=capture, capture_selection='one clean initial state7 per task; no policy actions or outcome selection',
        metrics=['strict_restore_and_checkpoint_hash','all_trainable_group_updates_and_dtypes',
                 'same_fixed_window_FM_and_sampled_normalized_action_MSE',
                 'train_eval_context_and_frozen_deployment_equivalence','native_vs_explicit_context_sampling',
                 'exact_first_action_replay_existing_recordings','memory_RMS_token_diversity_effective_rank',
                 'native_cross_attention_query_key_value_RMS','C0_native_dense_vs_untrained32_state_loss',
                 'teacher_free_parameter_and_no_update_proofs'],
        sources={}, shared_cap_bytes=400_000_000_000, extra_asset_bound_bytes=100_000_000)
    for file in BASE.glob('*.py'):
        plan['sources'][str(file.relative_to(ROOT))] = sha(file)
    for d in ['alignment/v67_arps','alignment/v66_arps','alignment/v7','alignment/v6','alignment/v3','alignment/src']:
        for file in (ROOT/d).glob('*.py'):
            plan['sources'][str(file.relative_to(ROOT))] = sha(file)
    for k,v in models.items():
        assert sha(v['checkpoint']) == v['sha256'], k
    plan['identity_sha256'] = hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(BASE/'diagnostic_plan.json',plan)
    write(BASE/'existing_records.json',dict(status='completed',all20_starts_exact=starts,
        existing_clean_results=action_summaries,existing_validation=validation,
        new_updates=0,new_rollouts=0))
    print(json.dumps(dict(status='fixed_readonly_plan',sha256=plan['identity_sha256'],validation_indices=indices,existing_clean=action_summaries),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
