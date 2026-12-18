"""Lock the seven-category expansion to the existing score-blind selection."""
from collections import Counter
import json
import os
from pathlib import Path
import re

from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).resolve().parent
EXPOSURE = ROOT / 'alignment/evaluation_exposure'
CANDIDATES = EXPOSURE / 'heldout_environment_candidates.json'
PHYSICS = EXPOSURE / 'heldout_full_physics_summary.json'
VENDOR = ROOT / 'alignment/vendor/LIBERO-plus'
PACKAGE = VENDOR / 'libero/libero'
CONFIG = ROOT / 'alignment/configs/libero_plus'
PLAN = BASE / 'protocol.json'
SOURCE_PATHS = (
    BASE / 'protocol.py', BASE / 'environment.py', BASE / 'qualify.py',
    BASE / 'aggregate.py', BASE / 'PROBE_GPU.sbatch', BASE / 'AGGREGATE_CPU.sbatch',
    PACKAGE / 'envs/env_wrapper.py', PACKAGE / 'envs/bddl_utils.py',
    PACKAGE / 'benchmark/__init__.py', CONFIG / 'config.yaml',
    ROOT / 'alignment/scripts/bind_egl_cuda.py',
    ROOT / 'alignment/scripts/simulator_logging.py',
    EXPOSURE / 'heldout_candidates.py', EXPOSURE / 'smoke_layout_reset.py',
)


def read(path):
    return json.loads(Path(path).read_text())


def case_key(row):
    return row['category'], row['task_index'], row.get('official_id'), row['init_state_id']


def case_id(row):
    if row['category'] == 'Clean':
        return f"clean_t{row['task_index']:02d}_i{row['init_state_id']:02d}"
    return f"plus_long_{row['official_id']:04d}_i{row['init_state_id']:02d}"


def physical_rows():
    proof = read(PHYSICS)
    assert proof['manifest_sha256'] == sha(CANDIDATES)
    assert proof['status'] == 'all_locked_physics_passed' and proof['physical_resets_verified'] == 160
    rows = {}
    for name, expected in proof['sources'].items():
        assert sha(name) == expected
        for row in read(name)['cases']:
            key = case_key(row)
            assert key not in rows and row['repeated_reset_exact']
            rows[key] = row
    assert len(rows) == 160
    return rows


def build():
    candidates = read(CANDIDATES)
    assert not candidates['scores_used_to_select'] and candidates['policy_rollouts'] == 0
    assert digest({k: v for k, v in candidates.items() if k != 'identity_sha256'}) == candidates['identity_sha256']
    physics = physical_rows()
    records = []
    for source in candidates['clean'] + candidates['ood']:
        key = case_key(source)
        row = physics.pop(key)
        state_path, bddl = Path(source['state_path']), Path(source['bddl'])
        assert state_path.is_relative_to(PACKAGE / 'init_files') and bddl.is_relative_to(PACKAGE / 'bddl_files/libero_10')
        assert sha(state_path) == source['state_file_sha256'] and sha(bddl) == source['bddl_sha256']
        name = source.get('name', source['task'])
        code = re.search(r'_initstate_(\d+)(?:_noise_(\d+))?$', name)
        robot_variant = int(code[1]) if code else 0
        noise = int(code[2]) if code and code[2] else 0
        assert bool(robot_variant) == (source['category'] == 'Robot Initial States')
        assert bool(noise) == (source['category'] == 'Sensor Noise')
        assert ('libero_newobj' in state_path.parts) == (source['category'] == 'Objects Layout')
        physical = row['physical_reset']
        assert source.get('state_width', physical['state_width']) == physical['state_width']
        records.append(dict(source, case_id=case_id(source), state_width=physical['state_width'],
                            virtual_bddl=str(bddl.with_name(name + '.bddl')),
                            expected_robot_variant=robot_variant, expected_noise_code=noise,
                            raw_float64_sha256=row['raw_sha256'], CPU_warm_physics_sha256=physical['after_ten_steps_sha256']))
    assert not physics and len({r['case_id'] for r in records}) == len(records) == 160
    class_counts = Counter(r['category'] for r in records)
    assert len(class_counts) == 8 and set(class_counts.values()) == {20}
    probe, shards = [], [[] for _ in range(4)]
    for label in sorted(class_counts):
        ids = [r['case_id'] for r in records if r['category'] == label]
        probe.append(ids[0])
        for number, case in enumerate(ids[1:]):
            shards[number % len(shards)].append(case)
    assert set(probe + [case for shard in shards for case in shard]) == {r['case_id'] for r in records}
    protocol = dict(
        candidate_sha256=sha(CANDIDATES), physics_sha256=sha(PHYSICS), source_hashes={str(p): sha(p) for p in SOURCE_PATHS},
        cases=records, category_counts=dict(class_counts), probe=probe, shards=shards,
        policy_seed=7, warmup_steps=10, step_limit=520, replanning_steps=8,
        clean_definition='Unperturbed Long tasks through the same Plus runtime and renderer as the perturbed tasks',
        prompt_definition='Official BDDL language for all cases, including the paraphrase in language perturbations',
        qualification='No policy or future input; two independent simulator reconstructions per official case',
        scope='Preselected official Long subset. No policy outcomes used for case selection.',
    )
    protocol['identity_sha256'] = digest(protocol)
    return protocol


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['candidate_sha256'] == sha(CANDIDATES) and plan['physics_sha256'] == sha(PHYSICS)
    for source, expected in plan['source_hashes'].items():
        assert sha(source) == expected, source
    return plan


if __name__ == '__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    plan = build()
    write(PLAN, plan)
    assert checked() == plan
    print(now(), plan['identity_sha256'], plan['category_counts'], [len(shard) for shard in plan['shards']], flush=True)
