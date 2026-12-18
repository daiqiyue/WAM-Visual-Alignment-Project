"""Report paired task uncertainty and the gap at the same physical starts."""

from collections import defaultdict
import random

from .full_panel import HERE, LOCK, locate, read, sha, write


def cluster_interval(cells):
    groups = defaultdict(list)
    for row in cells:
        groups[row['task']].append(row['retrieval'] - row['native'])
    rng = random.Random(20261205)
    totals = [(sum(group), len(group)) for _,group in sorted(groups.items())]
    scores = []
    for _ in range(10000):
        draw = rng.choices(totals, k=len(totals))
        scores.append(100 * sum(w for w,_ in draw) / sum(n for _,n in draw))
    scores.sort()
    return [scores[249], scores[9749]]


def stats(rows):
    clean = [r for r in rows if r['suite'] == 'clean']
    ood = [r for r in rows if r['suite'] == 'plus']
    assert clean and ood and len(clean)+len(ood) == len(rows)
    result = dict(clean_n=len(clean), ood_n=len(ood),
                  paired_ood_pp=100*sum(r['retrieval']-r['native'] for r in ood)/len(ood),
                  ood_paired95_task_cluster_pp=cluster_interval(ood))
    for arm in ('native','retrieval'):
        clean_rate = sum(r[arm] for r in clean)/len(clean)
        ood_rate = sum(r[arm] for r in ood)/len(ood)
        result[arm] = dict(clean=clean_rate, ood=ood_rate, clean_minus_ood_pp=100*(clean_rate-ood_rate))
    return result


def main():
    lock = read(LOCK)
    rows = []
    for case in lock['cases']:
        result = locate(case)
        if result is not None:
            _, trial = result
            rows.append(dict(case=case['case_id'], task=case['task_index'], suite=case['suite'],
                             init=case['spec']['init_state_id'], reused='reuse' in case,
                             native=int(case['reference']['success']), retrieval=trial['success']))
    if len(rows) == 140:
        groups = {'all140': rows, 'reused40': [r for r in rows if r['reused']],
                  'new100': [r for r in rows if not r['reused']]}
    else:
        # The partial prefixes differ by shard and are unsuitable for this whole-panel summary.
        groups = {'reused40': [r for r in rows if r['reused']]}
    assert len(groups['reused40']) == 40
    result = {'design_sha256': sha(LOCK), 'source_cases': len(rows),
              'scope': 'Exposed development; paired bootstrap resamples tasks, not training seeds',
              'by_group': {k:stats(v) for k,v in groups.items()}}
    if len(rows) == 140:
        starts = defaultdict(list)
        for row in rows:
            starts[row['task'], row['init']].append(row)
        details = []
        for (task, init), subset in sorted(starts.items()):
            clean, = [r for r in subset if r['suite'] == 'clean']
            ood = [r for r in subset if r['suite'] == 'plus']
            assert len(ood) == 6
            detail = dict(task=task, init=init)
            for arm in ('native','retrieval'):
                detail[arm] = dict(clean=clean[arm], ood_count=sum(r[arm] for r in ood))
            details.append(detail)
        assert len(details) == 20
        result['by_physical_start'] = details
        result['clean_and_all_six_ood'] = {
            arm:sum(d[arm]['clean']==1 and d[arm]['ood_count']==6 for d in details)
            for arm in ('native','retrieval')}
    write(HERE/'full_panel_results/paired_gap.json', result)
    print(result['by_group'], flush=True)


if __name__ == '__main__':
    main()
