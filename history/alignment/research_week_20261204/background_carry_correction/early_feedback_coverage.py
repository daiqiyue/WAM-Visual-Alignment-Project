"""Bound clean donor schedule coverage before new feedback results are read."""

import json
from pathlib import Path

import numpy as np

from research_week_20261204.grasp_handoff.model import opening
from .early_feedback import HERE, LOCK, confirmation, frozen_readout, load_policy, placement, read, schedule, sha, write


def audit():
    lock = read(LOCK)
    _, identity = confirmation.original.inputs()
    assert lock['parent'] == identity
    parent_report = confirmation.original.HERE/'results_all_orders/verified.json'
    full = read(parent_report)
    assert full['lock']==identity
    other_orders = {(row['case'],row['order']):row for row in full['rows'] if row['order'] in (1,2)}
    names_path = Path(confirmation.renderer.checked_lock()['instruction_map'])
    names = read(names_path)['instruction_map']
    plans = schedule(frozen_readout()[1])
    floor = load_policy()['floor']
    cache, rows = {}, []
    for cid, case in sorted(lock['cases'].items()):
        pair = confirmation.original.checked_group(confirmation.original.RUNS/'order_0',case,identity,0,
                                                    lock['checkpoint']['digest'])
        archived = pair['router']
        task = names[archived['first']['instruction']]
        source_ids = set()
        potential, divergences = {}, set()
        if archived['choice']=='retrieval':
            assets = placement.original.LIBRARY/f'task_{task}'/'library.npz'
            if task not in cache:
                with np.load(assets,allow_pickle=False) as bank:
                    ids = read(assets.with_name('verified.json'))['train_ids']
                    cache[task] = {e:(bank[f'e{e}_cmd'],bank[f'e{e}_pose']) for e in ids}
            commands = np.load(Path(archived['receipt']).with_name('actions.npy'),allow_pickle=False)
            for order in (1,2):
                row = other_orders[cid,order]
                path = Path(row['receipts']['router'])
                pair_record = read(path)
                assert pair_record['execution']==identity and pair_record['first']==archived['first']
                if pair_record['choice']!='retrieval':
                    continue
                actions = path.with_name('actions.npy')
                assert sha(actions)==pair_record['assets']['actions.npy']
                other = np.load(actions,allow_pickle=False)
                common = min(len(commands),len(other))
                differences = np.flatnonzero(np.any(other[:common]!=commands[:common],axis=1))
                if differences.size:
                    divergences.add(int(differences[0]))
            for e, (donor, poses) in cache[task].items():
                if len(divergences)==1 and len(donor) not in divergences:
                    continue
                prefix = min(len(commands),len(donor))
                if not np.array_equal(donor[:prefix,6],commands[:prefix,6]):
                    continue
                source_ids.add(e)
                starts = []
                for release, goal in plans[task].get(e,{}).items():
                    k = goal['replan']
                    if (4<=k<min(release,archived['steps']) and opening(poses[k])>=floor+.006
                        and np.all(donor[k-4:k,6]>0) and np.all(donor[k:min(k+8,release),6]>0)):
                        starts.append(dict(activate_at=k,release=release,goal=goal['goal']))
                potential[e] = starts
        possible = any(potential.values())
        robust = bool(potential) and all(potential.values())
        rows.append(dict(case=cid, category=case['category'], actor=archived['choice'],
                         archived_success=archived['success'], matched_donors=sorted(source_ids),
                         cross_order_first_differences=sorted(divergences),fits_at_least_one=possible,
                         fits_every_donor=robust,possible=potential))
    summaries = {}
    for category in ('Clean','Background Textures'):
        subset = [row for row in rows if row['category']==category]
        assert len(subset)==20
        summaries[category] = dict(cases=len(subset),retrieval=sum(r['actor']=='retrieval' for r in subset),
            any_candidate_support=sum(r['fits_at_least_one'] for r in subset),
            every_candidate_support=sum(r['fits_every_donor'] for r in subset),
            failed_any_candidate_support=sum(r['fits_at_least_one'] and not r['archived_success'] for r in subset),
            failures=sum(not r['archived_success'] for r in subset))
    path = HERE/'early_feedback_archived_coverage.json'
    write(path,dict(fit_lock=sha(LOCK), archive_source=sha(parent_report), summaries=summaries, rows=rows,
                    inputs='Original command prefix, divergence across weights and clean donor pose. Current aperture is unobserved.',
                    new_rollouts=0, new_development_feedback_scores_used=0))
    print(json.dumps(summaries),flush=True)


if __name__=='__main__':
    audit()
