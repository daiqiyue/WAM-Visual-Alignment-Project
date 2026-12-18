"""Freeze the previously audited initialization panel before policy scoring."""

from collections import Counter
from datetime import datetime
import hashlib
from pathlib import Path
import sys

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .development import LOCK as DEVELOPMENT, contract


HERE = Path(__file__).resolve().parent
RESERVATION = panel.ALIGN/'v77_confirmation_case_lock/case_manifest.json'
SMOKE = HERE/'fresh_smoke_7582038/verified.json'
LOCK = HERE/'fresh_panel_lock.json'
ARMS = ('native', 'retrieval', 'router')


def check_audit(audit):
    assert not audit['new_policy_rollouts'] and not audit['updated_init_row_references']
    if not audit['errors']:
        assert audit['audit_status'] == 'no_recent_row_reference_found'
        return (),[]
    from .fresh_case_audit import collect_rows

    assert audit['audit_status'] == 'needs_reference_review'
    diagnostic = panel.ALIGN/'v18/diagnostics/feature_drift'
    alias = diagnostic/'measurements.csv'
    reviewed, notes = [], []
    for error in sorted(set(audit['errors'])):
        name,reason = error.rsplit(': ',1)
        path = Path(name)
        if reason == 'updated metadata too large for single-document parser':
            assert path.stat().st_size <= 512_000_000
            assert not collect_rows(path).intersection(audit['candidate_rows'])
            reviewed.append(path)
            notes.append(dict(path=name,disposition='individually parsed; no candidate initialization fields'))
            continue
        assert path == alias and reason == 'FileNotFoundError',error
        status_path,plan_path = diagnostic/'status.json',diagnostic/'plan.json'
        status,plan = panel.read(status_path),panel.read(plan_path)
        cutoff = datetime.fromisoformat(audit['cutoff_utc']).timestamp()
        assert alias.is_symlink() and not alias.exists()
        assert alias.lstat().st_mtime < cutoff and status_path.stat().st_mtime < cutoff
        assert Path(plan['measurements_path']) == alias.resolve()
        assert status['state'] == 'failed_diagnostic_not_model_result' and status['completed_states'] == []
        assert status['new_rollouts'] == plan['new_policy_rollouts'] == 0
        assert status['plan_sha256'] == plan['identity_sha256']
        reviewed.extend((status_path,plan_path,diagnostic/'measure.py'))
        notes.append(dict(path=name,disposition='historical failed offline feature diagnostic; no policy rollouts',
                          evidence=str(status_path)))
    return reviewed,notes


def checked_lock():
    plan = panel.read(LOCK)
    assert plan['scope'] == 'known visual perturbations on independent initialization rows'
    assert all(panel.sha(Path(path)) == digest for path,digest in plan['sources'].items())
    assert not plan['plus_training_inputs']
    return plan


def freeze(audit_path):
    import numpy as np
    import torch
    from v77_confirmation_case_lock.prepare import digest, state_hash

    assert not LOCK.exists() and not list(HERE.glob('fresh_panel_run_*'))
    torch.set_num_threads(1)
    manifest = panel.read(RESERVATION)
    identity = manifest['identity_sha256']
    assert identity == digest({k:v for k,v in manifest.items() if k != 'identity_sha256'})
    audit = panel.read(audit_path)
    assert audit['original_identity'] == identity and audit['manifest_sha256'] == panel.sha(RESERVATION)
    assert audit['candidate_rows'] == [40,41,42] and audit['audited_recent_metadata'] > 0
    audit_sources,audit_disposition = check_audit(audit)
    smoke = panel.read(SMOKE)
    assert smoke['development_lock'] == panel.sha(DEVELOPMENT)
    assert smoke['audit_code'] == panel.sha(HERE/'fresh_evaluation.py')
    assert smoke['old_case_rollouts'] == 12 and smoke['fresh_case_rollouts'] == 0
    assert [r['category'] for r in smoke['rows']] == list(panel.CATEGORIES)
    development, retrieval = contract(), panel.checked_lock()
    rank = panel.read(panel.W/'scene_retrieval_alignment/visual_candidate_manifest.json')
    assert rank['actuator_checkpoint_sha256'] == smoke['checkpoint'] and rank['plus_training_inputs'] == 0
    assert smoke['renderer'] == panel.read(panel.BASE/'plan.json')['renderer']
    bank_sources = {}
    for asset in rank['libraries'].values():
        path = Path(asset['path'])
        split = path.with_name('verified.json')
        assert asset['sha256'] == panel.sha(path) == panel.read(split)['bank']
        bank_sources[str(path)] = asset['sha256']
        bank_sources[str(split)] = panel.sha(split)
    assert len(bank_sources) == 20

    arrays = {}
    for record in manifest['raw_initialization_file_bindings']:
        source = Path(record['path'])
        assert panel.sha(source) == record['sha256']
        arrays[str(source)] = torch.load(source,map_location='cpu',weights_only=False)
        assert len(arrays[str(source)]) == record['rows']
    assert len(arrays) == 20
    cases = []
    for candidate in manifest['cases']:
        assert candidate['post_warmup_canonical_state_sha256'] is None
        spec = candidate['spec']
        row = spec['init_state_id']
        assert row in (40,41,42) and spec['policy_seed'] == 7
        assert candidate['variant_previously_exposed'] == (candidate['suite'] == 'plus')
        value = arrays[candidate['raw_initial_state_file']][row]
        assert state_hash(value) == candidate['raw_stored_state_sha256']
        raw = np.asarray(value,dtype=np.float64)
        raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
        cases.append(dict(candidate,raw_float64_sha256=raw_sha))

    case_counts = Counter((c['task_index'],c['category']) for c in cases)
    assert len(case_counts) == 40 and len(cases) == len({c['case_id'] for c in cases}) == 210
    assert all(n == (3 if category == 'Clean' else 6) for (_,category),n in case_counts.items())
    shards = []
    for task in range(10):
        task_cases = [c['case_id'] for c in cases if c['task_index'] == task]
        assert len(task_cases) == 21
        arms = ARMS if task%2 == 0 else (ARMS[0],ARMS[2],ARMS[1])
        shards.append(dict(shard=task,case_ids=task_cases,execution_order=arms))
    source_paths = (Path(__file__),RESERVATION,Path(audit_path),SMOKE,DEVELOPMENT,panel.LOCK,
                    HERE/'fresh_evaluation.md',HERE/'fresh_evaluation.py',HERE/'fresh_panel_run.py',
                    HERE/'fresh_panel_report.py',HERE/'FRESH_PANEL.sbatch',HERE/'analyze.py',HERE/'route_diagnostic.py',
                    panel.W/'scene_retrieval_alignment/visual_candidate_manifest.json')
    sources = {str(p):panel.sha(p) for p in (*source_paths,*audit_sources)}
    sources.update(development['sources'])
    sources.update(retrieval['sources'])
    sources.update(bank_sources)
    runtime_paths = ('v3/evaluate.py','v33/evaluate.py','scripts/evaluate_plus.py',
        'v125_plus_glass_replay/production_renderer_contract.json',
        'research_week_20261204/motion_direct/run.py','research_week_20261204/local_grasp_likelihood/run.py',
        'research_week_20261204/scene_retrieval_alignment/direct.py','research_week_20261204/scene_retrieval_alignment/rank.py',
        'research_week_20261204/scene_visual/commands.py','research_week_20261204/scene_registered_demo/run.py',
        'assets/facebook/dinov2-with-registers-base/config.json',
        'assets/facebook/dinov2-with-registers-base/model.safetensors')
    sources.update({str(panel.ALIGN/name):panel.sha(panel.ALIGN/name) for name in runtime_paths})
    rollout = panel.ALIGN.parent/'phase1/scripts/run_diagnostic.py'
    sources[str(rollout)] = panel.sha(rollout)
    assert sources[str(RESERVATION)] == audit['manifest_sha256']
    result = dict(scope='known visual perturbations on independent initialization rows',
                  cases=cases,shards=shards,arms=ARMS,checkpoint=smoke['checkpoint'],renderer=smoke['renderer'],
                  weights=development['weights'],positive_control='fixed DINOv2 retrieval',
                  ranking_models=retrieval['models'],camera_calibration=retrieval['calibration'],
                  instruction_map=retrieval['names'],start_files=manifest['raw_initialization_file_bindings'],
                  sources=sources,audit_disposition=audit_disposition,planned_rollouts=630,plus_training_inputs=0)
    panel.write(LOCK,result)
    print('Locked 210 cases, 10 shards, 3 physical rollout arms',panel.sha(LOCK),flush=True)


def verified_arms(case):
    cid = case['case_id']
    results = {}
    for arm in ARMS:
        matches = list(HERE.glob(f'fresh_panel_run_*/{cid}/{arm}/verified.json'))
        if not matches:
            continue
        file, = matches
        row = panel.read(file)
        assert row['case'] == cid and row['arm'] == arm and row['plan'] == panel.sha(LOCK)
        assert row['first']['raw'] == case['raw_float64_sha256']
        assert row['success'] in (0,1) and 1 <= row['steps'] <= 520
        assert all(panel.sha(file.parent/name) == digest for name,digest in row['assets'].items())
        assert row['assets']['first_input.json'] and row['first_packet']
        info = panel.read(file.parent/'metadata.json')
        assert info['status'] == 'completed' and info['reset_and_all_chunk_seeds_verified']
        assert (int(info['success']),info['steps'],info['termination_reason']) == (
            row['success'],row['steps'],row['termination_reason'])
        results[arm] = row
    if results:
        anchor = results['native']
        assert all(row['first'] == anchor['first'] for row in results.values())
    if len(results) == 3:
        switched = results['router']
        control = results[switched['choice']]
        assert switched['choice'] in ('native','retrieval')
        for key in ('success','steps','termination_reason','first_packet'):
            assert switched[key] == control[key]
        assert switched['assets']['actions.npy'] == control['assets']['actions.npy']
        assert switched['assets']['action_trace.jsonl'] == control['assets']['action_trace.jsonl']
    return results


if __name__ == '__main__':
    freeze(Path(sys.argv[1]).resolve())
