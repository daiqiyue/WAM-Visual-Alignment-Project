"""Produce paired development scores from the complete first-grasp experiment."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .first_grasp_control import ARMS, CATEGORIES, HERE, LOCK, OUT, SHARDS, confirm, read, sha, write


def paired(rows, arm, baseline):
    gains = [r['case'] for r in rows if r[arm] and not r[baseline]]
    losses = [r['case'] for r in rows if not r[arm] and r[baseline]]
    return dict(gains=gains,losses=losses,net=len(gains)-len(losses))


def report():
    lock = confirm.checked(LOCK)
    identity = sha(LOCK)
    output = HERE/'first_grasp_control_results'
    assert not output.exists()
    original, renderer = confirm.original, confirm.renderer
    checkpoint = lock['checkpoint']['digest']
    matched, proofs, scopes = defaultdict(dict), {}, set()
    for path in sorted(OUT.glob('GPU_*/verified.json')):
        result = read(path)
        assert result['lock']==identity and result['plus_training_inputs']==0
        assert result['scope'] not in scopes
        scopes.add(result['scope'])
        proofs[str(path)] = sha(path)
        for row in result['rows']:
            cid, arm = row['case'], row['arm']
            assert arm in ARMS and arm not in matched[cid]
            dest = Path(row['receipt'])
            verified = renderer.checked_arm(dest,lock['cases'][cid],identity)
            assert verified['success']==row['success'] and verified['checkpoint']==checkpoint
            assert verified['condition']==arm and verified['choice']==row['choice']
            assert read(dest.with_name('refresh.json')) == row
            matched[cid][arm] = row
    assert scopes=={'pilot',*(str(i) for i in range(SHARDS))}
    assert matched.keys()==lock['cases'].keys() and all(set(m)==set(ARMS) for m in matched.values())
    rows = []
    for cid, data in sorted(matched.items()):
        case = lock['cases'][cid]
        anchor = original.checked_group(original.RUNS/'order_0',case,lock['parent'],0,checkpoint)['router']
        reference = np.load(Path(anchor['receipt']).with_name('actions.npy'),allow_pickle=False)
        combined = dict(case=cid,task=case['task_index'],category=case['category'],router=int(anchor['success']),
                        router_receipt=anchor['receipt'],actor=anchor['choice'])
        for arm, observed in data.items():
            assert observed['reference_receipt']==anchor['receipt'] and observed['original']==anchor['success']
            trial = np.load(Path(observed['receipt']).with_name('actions.npy'),allow_pickle=False)
            changed = observed['changed_commands']
            prefix = changed[0] if changed else len(reference)
            np.testing.assert_array_equal(reference[:prefix],trial[:prefix])
            if not changed:
                np.testing.assert_array_equal(reference,trial)
            effect = observed['effect']
            combined.update({arm:int(observed['success']),arm+'_changed':bool(changed),arm+'_modified_commands':len(changed),
                             arm+'_first_changed':prefix if changed else None,arm+'_receipt':observed['receipt'],
                             arm+'_first_role':effect['role'] if effect else None,arm+'_donor':effect['donor'] if effect else None,
                             arm+'_shift_cm':float(np.linalg.norm(effect['translation_cm'])) if effect else None})
        rows.append(combined)
    groups = {}
    for category in CATEGORIES:
        group = [r for r in rows if r['category']==category]
        assert len(group)==20
        groups[category] = dict(cases=len(group),successes={m:sum(r[m] for r in group) for m in ('router',*ARMS)},
                                modified={m:sum(r[m+'_changed'] for r in group) for m in ARMS},
                                shared_vs_router=paired(group,'shared','router'),
                                shared_vs_late_frozen=paired(group,'shared','late_frozen'),
                                late_frozen_vs_router=paired(group,'late_frozen','router'))
    output.mkdir()
    csv_path = output/'paired.csv'
    with csv_path.open('x',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(output/'verified.json',dict(lock=identity,scope='exposed order-zero development only',
                                       actual_rollouts=len(rows)*len(ARMS),original_archived_pairs=len(rows),
                                       groups=groups,job_proofs=proofs,rows=rows,csv=sha(csv_path),plus_training_inputs=0,
                                       report_code=sha(Path(__file__))))
    print(groups,flush=True)


if __name__=='__main__':
    report()
