"""Describe donor and guard changes from the complete paired command tapes."""

from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .compare import HERE, LOCK, checked, later, read, sha, write


def compatible(actions, bank, switch):
    emitted = actions if switch is None else actions[:switch]
    choices = []
    for donor, commanded in bank.items():
        overlap = min(len(emitted), len(commanded))
        if switch is not None and len(commanded) <= switch:
            continue
        if np.array_equal(emitted[:overlap], commanded[:overlap]):
            choices.append(int(donor))
    return choices


def first_difference(before, after):
    count = min(len(before), len(after))
    changed = np.flatnonzero((before[:count] != after[:count]).any(axis=1))
    if len(changed):
        return int(changed[0])
    return count if len(before) != len(after) else None


def run():
    _, baseline = checked()
    source = HERE/'development_verified.json'
    verified = read(source)
    assert verified['lock'] == sha(LOCK) and len(verified['rows']) == 320 and verified['direct'] == 221
    assert verified['plus_training_inputs'] == 0
    baseline_switches = {}
    for path, marker_key, step_key, digest_key in (
            (later.EARLIER, 'receipt', 'identity_prefix', 'source'),
            (later.HERE/'direct_verified.json', 'new_direct_receipt', 'tick', 'receipt')):
        for row in read(path)['rows']:
            marker = row[marker_key]
            if marker:
                record = read(Path(marker))
                item = baseline['cases'][row['case']]
                assert record[digest_key] == sha(Path(item['reference']))
                assert row['case'] not in baseline_switches
                baseline_switches[row['case']] = record[step_key]

    bank, _, bank_evidence = later.read_bank()
    mapping_path = Path(read(later.first.PLAN)['mapping'])
    instruction_tasks = read(mapping_path)['instruction_map']
    results, cases = Counter(), []
    for row in verified['rows']:
        if row['source'] is None:
            continue
        cid, official_task = row['case'], row['task']
        ref = Path(baseline['cases'][cid]['reference'])
        original = ref.with_name('actions.npy')
        receipt = read(ref)
        assert sha(original) == receipt['assets']['actions.npy']
        policy_task = instruction_tasks[receipt['first']['instruction']]
        before = np.load(original, allow_pickle=False)
        info = row['source']
        assert policy_task == int(info['repair']['task'])
        with ZipFile(info['archive']) as pack:
            payload = pack.read(f'{cid}/actions.npy')
        assert hashlib.sha256(payload).hexdigest() == info['assets']['actions.npy']
        after = np.load(BytesIO(payload), allow_pickle=False)
        early, late = info['early_switch'], info['later_switch']
        assert early is None or late is None
        switch = early if early is not None else late
        donor = info['donor']
        old_switch = baseline_switches.get(cid)
        prior = compatible(before[:,6], bank[policy_task], old_switch)
        posterior = compatible(after[:,6], bank[policy_task], switch)
        assert prior and donor in posterior, (cid, donor, prior, posterior)
        changed = bool(info['repair']['altered'])
        first = first_difference(before, after)
        if not changed:
            assert first is None and donor in prior and old_switch == switch
        donor_relation = ('different' if donor not in prior else
                          'same' if len(prior) == 1 else 'unresolved')
        results[changed, donor_relation, row['before'], row['after']] += 1
        cases.append(dict(case=cid, category=row['category'], official_task=official_task, policy_task=policy_task,
                          repair=changed,
                          original_compatible_donors=prior, selected_donor=donor,
                          donor_relation=donor_relation, before=row['before'], after=row['after'],
                          baseline_switch=old_switch, candidate_switch=switch, first_action_difference=first))
    cells = [dict(repaired=k[0], donor_relation=k[1], before=k[2], after=k[3], count=n)
             for k,n in sorted(results.items())]
    ood = [row for row in verified['rows'] if row['category'] != 'Clean']
    by_task = np.array([sum(r['after'] - r['before'] for r in ood if r['task'] == t) for t in range(10)])
    task_counts = np.array([sum(r['task'] == t for r in ood) for t in range(10)])
    assert np.all(task_counts == 28)
    draws = np.random.default_rng(61207).integers(0, 10, size=(20000, 10))
    samples = 100 * by_task[draws].sum(1) / task_counts[draws].sum(1)
    assert len(cases) == 221
    write(HERE/'attribution_verified.json', dict(source=sha(source), lock=sha(LOCK), rows=cases, counts=cells,
                instruction_mapping=sha(mapping_path),
                bank={str(p): d for p,d in bank_evidence.items()},
                task_resample_ood_95pp=np.quantile(samples,(.025,.975)).tolist(),
                policy_steps=0, plus_training_inputs=0))
    print('Donor and guard attribution', cells, flush=True)


if __name__ == '__main__':
    run()
