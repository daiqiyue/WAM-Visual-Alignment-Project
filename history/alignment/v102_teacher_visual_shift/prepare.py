"""Select every old none-policy initial input, without reading its success/failure."""
import json
import os
import numpy as np
from v33.common import ROOT, SHARED, now, write, sha, digest
from v34 import safe_storage
from v67_arps.common import ASSETS as TEACHER_ASSETS
from .common import BASE, ASSETS


def array_sha(value):
    import hashlib
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE / 'plan.json').exists()
    # A deterministic identity/reference fixture checks the reused 4-D relation
    # contract before any GPU is allocated; no random teacher data is generated.
    import torch
    from .analyze import measure
    fixture = torch.arange(64 * 1024, dtype=torch.float32).reshape(64, 1024) / 65536
    identity = measure(fixture, fixture)
    assert identity['patch_MSE'] == identity['spatial_relation_KL'] == 0
    assert abs(identity['patch_cosine'] - 1) < 1e-6 and abs(identity['pooled_cosine'] - 1) < 1e-6
    protocol_path = ROOT / 'alignment/v99_native_relation_main/evaluation_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    source_root = SHARED / 'assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/rollouts/none'
    cases = []
    arrays = {}
    for case in protocol['cases']:
        folder = source_root / case['suite'] / case['case_id']
        image_path = folder / 'first_current_before_guard.npz'
        state_path = folder / 'initial_sim_state.npy'
        canonical = json.loads(open(case['canonical_start_reference']).read())
        assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
        with np.load(image_path, allow_pickle=False) as image:
            fields = {key: image[key] for key in ['image', 'wrist_image', 'proprio', 'instruction']}
        assert fields['image'].dtype == fields['wrist_image'].dtype == np.uint8
        assert fields['image'].shape == fields['wrist_image'].shape == (256, 256, 3)
        state = np.load(state_path, allow_pickle=False)
        actual = dict(image_sha256=array_sha(fields['image']), wrist_sha256=array_sha(fields['wrist_image']),
                      proprio_sha256=array_sha(fields['proprio']), instruction=str(fields['instruction'].item()),
                      post_warmup_simulator_state_sha256=array_sha(state))
        assert actual == canonical, case['case_id']
        cases.append(dict(case_id=case['case_id'], task_index=case['task_index'], suite=case['suite'],
                          category=case['category'], init_state_id=case['spec']['init_state_id'],
                          input_npz=str(image_path), input_sha256=sha(image_path),
                          simulator_state_path=str(state_path), simulator_state_sha256=sha(state_path),
                          canonical_reference=case['canonical_start_reference'], canonical_sha256=case['canonical_reference_sha256']))
        arrays[case['case_id']] = (fields, state)
    assert len(cases) == 140 and len({c['case_id'] for c in cases}) == 140
    clean = {(c['task_index'], c['init_state_id']): c for c in cases if c['suite'] == 'clean'}
    pairs = []
    for case in cases:
        if case['suite'] != 'plus':
            continue
        ref = clean[(case['task_index'], case['init_state_id'])]
        a, astate = arrays[case['case_id']]
        b, bstate = arrays[ref['case_id']]
        checks = dict(simulator_state_exact=np.array_equal(astate, bstate),
                      proprio_exact=np.array_equal(a['proprio'], b['proprio']),
                      instruction_exact=np.array_equal(a['instruction'], b['instruction']))
        pairs.append(dict(case_id=case['case_id'], reference_case_id=ref['case_id'],
                          task_index=case['task_index'], category=case['category'],
                          state_and_proprio_paired=all(checks.values()), checks=checks))
    assert len(pairs) == 120
    assets_receipt = json.loads((ROOT / 'alignment/v67_arps/teacher_assets_completed.json').read_text())
    assert assets_receipt['status'] == 'completed'
    teacher_files = []
    for entry in assets_receipt['files']:
        path = TEACHER_ASSETS / 'teacher' / entry['name']
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        teacher_files.append(dict(path=str(path), sha256=entry['sha256']))
    stats = TEACHER_ASSETS / 'teacher_stats.json'
    assert json.loads(stats.read_text())['fitted_split'] == 'train'
    sources = {str(p.relative_to(ROOT)): sha(p) for p in BASE.iterdir() if p.suffix in ['.py', '.sbatch']}
    for name in ['alignment/v67_arps/teacher.py', 'alignment/v66_arps/teacher_fields.py',
                 'alignment/v97_temporal_correspondence/objective.py', 'alignment/v34/safe_storage.py',
                 'alignment/v99_native_relation_main/evaluation_protocol.json']:
        sources[name] = sha(ROOT / name)
    # Conservatively retain the entire original main/evaluation reserve even
    # though some of those files already exist. No model or result is removed.
    old_reserve = json.loads((ROOT / 'alignment/v99_native_relation_main/plan.json').read_text())['all_new_reservation_bytes']
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(old_reserve + 128_000_000)
    value = dict(utc=now(), version='v102_frozen_VJEPA2_saved_visual_shift', sources=sources,
                 protocol_sha256=protocol['identity_sha256'], cases=cases, pairs=pairs,
                 teacher_files=teacher_files, teacher_stats=str(stats), teacher_stats_sha256=sha(stats),
                 selection='All140 prelocked old v94 none-policy first inputs; no outcome read or sample selection by success',
                 input='One saved actual current RGB per camera repeated4times; no true future/history or new rendering',
                 metrics=['train-standardized patchMSE', 'mean patchcosine', 'meanpooled cosine',
                          'symmetric centered within-view spatial relationKL temperature0.1'],
                 clean_reference='Same task/init_state7 or8; require actual saved simulator state/proprio/instruction exact. Unmatched pairs remain recorded but not called visual-only comparisons.',
                 additional_reference='Each task clean init7 versus init8: physical variation reference, not an invariant or equal-state baseline',
                 scope='Already exposed LIBERO10/Long visual development initial inputs only. Static4frame proxy, not actual historical/future training clips or control robustness.',
                 interpretation='State equality does not establish exact camera extrinsics; category labels do not independently isolate texture/view/physics causes. Sensitivity is not task information or policy failure causation.',
                 maximum_added_shared_bytes=128_000_000, existing_reservation_retained=old_reserve, capacity=capacity,
                 optimizer_updates=0, new_rollouts=0, policy_checkpoint_read=False, OOD_training=False)
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    write(BASE / 'prepare_completed.json', dict(status='completed_saved140_input_source_and_capacity_lock',
          CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=value['identity_sha256'],
          valid_state_pairs=sum(x['state_and_proprio_paired'] for x in pairs), total_pairs=120,
          new_training_updates=0, new_rollouts=0))
    print('SOURCE_AND_PAIRING_LOCKED', sum(x['state_and_proprio_paired'] for x in pairs), flush=True)


if __name__ == '__main__':
    main()
