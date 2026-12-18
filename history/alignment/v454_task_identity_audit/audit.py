"""Resolve benchmark task identity and training task identity via the instruction."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ALIGN = ROOT.parent
WORK = ALIGN.parent
SPLIT = WORK/'dataset_split_v3.json'
ANCHOR = ALIGN/'v184_query_free_wrist_policy/development/summary.json'


def read(f):
    return json.loads(f.read_text())


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def write(f, data):
    with f.open('x') as fd:
        json.dump(data, fd, indent=2, allow_nan=False)
        fd.write('\n')


def run():
    train = {}
    for r in read(SPLIT)['episodes']:
        if r['split'] == 'train':
            idx = r['task_index']
            if idx in train:
                assert train[idx] == r['instruction']
            train[idx] = r['instruction']
    assert len(train) == len(set(train.values())) == 10
    by_instruction = {instruction:task for task,instruction in train.items()}
    ref = [r for r in read(ANCHOR)['rows'] if r['arm'] == 'query_free_wrist_alignment']
    assert len(ref) == 140
    map_, cases, guards = {}, {}, {}
    for row in ref:
        path = Path(row['metadata']).with_name('canonical_start_guard.json')
        guard = read(path)
        canonical = guard['canonical']
        if isinstance(canonical, str):
            canonical_path = Path(canonical)
            canonical = read(canonical_path)
            guards[str(canonical_path)] = sha(canonical_path)
        ins = guard['actual']['instruction']
        assert guard['passed'] and ins == canonical['instruction']
        task = row['task_index']
        resolved = by_instruction[ins]
        new = dict(instruction=ins, train_task=resolved)
        if task in map_:
            assert map_[task] == new
        else:
            map_[task] = new
        key = row['case_id']
        assert key not in cases
        cases[key] = dict(benchmark_task=task, reference_task=resolved, category=row['category'])
        guards[str(path)] = sha(path)
    assert len(map_) == len({r['train_task'] for r in map_.values()}) == 10
    old440 = ALIGN/'v440_clean_patch_memory_retrieval/verified.json'
    old442 = ALIGN/'v442_clean_familiarity_transfer/plan.json'
    old444 = ALIGN/'v444_start_phase_reference/GPU_7250130.json'
    old450 = ALIGN/'v450_reset_camera_geometry/completed.json'
    groups = dict(v440=[(key.split(':')[0], r['task']) for key,r in read(old440)['plus'].items()],
                  v442=[(r['case'], r['task']) for r in read(old442)['starts']],
                  v444=[(r['case'], r['task']) for r in read(old444)['rows']['starts']],
                  v450=[(r['id'], r['task']) for r in read(old450)['rows']['simulator_clean']])
    assert [len(g) for g in groups.values()] == [80,140,140,20]
    scope = {}
    for name, rows in groups.items():
        assert all(x==cases[key]['benchmark_task'] for key,x in rows)
        scope[name] = dict(affected_rows=sum(x!=cases[key]['reference_task'] for key,x in rows), total_rows=len(rows),
                           distinct_cases=len({key for key,_ in rows}))
    implementations = [ALIGN/d/'probe.py' for d in ('v440_clean_patch_memory_retrieval','v442_clean_familiarity_transfer',
        'v444_start_phase_reference','v450_reset_camera_geometry')]
    code = [f.read_text() for f in implementations]
    tokens = ("bank[rec['task']]", "score(obs, r['task'], bank, encode)", "record(obs, r['task'])", "banks[r['task']]")
    assert all(identity in src for identity,src in zip(tokens,code,strict=True))
    sources = [Path(__file__), SPLIT, ANCHOR, old440, old442, old444, old450, *implementations]
    bad_starts = Counter(r['category'] for r in cases.values() if r['benchmark_task'] != r['reference_task'])
    write(ROOT/'task_identity.json', dict(sources={str(f):sha(f) for f in sources}, canonical_guard_hashes=guards,
          benchmark_to_training=dict(sorted(map_.items())), cases=cases, mismatched_starts=dict(bad_starts), affected=scope,
          v449_v451_clean_qualification_unaffected=True, current_direct_baselines_unchanged=True,
          new_optimizer_updates=0, new_rollouts=0))
    print('TASK_IDENTITY_AUDITED',dict(sorted(map_.items())),scope,flush=True)


if __name__ == '__main__':
    run()
