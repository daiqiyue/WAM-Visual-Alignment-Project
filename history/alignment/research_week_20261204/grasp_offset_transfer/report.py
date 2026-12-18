"""Verify the paired clean episodes and quantify the sealed transfer test."""
import csv
import json
from pathlib import Path
import statistics
import sys

from hashlib import sha256


def describe(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values)) if values else None


def run(out):
    paths = [out / f'task_{t}/audit.jsonl' for t in range(10)]
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    pairs = {(r['episode'], r['arm']): r for r in rows}
    episodes = sorted({r['episode'] for r in rows})
    assert len(episodes) == 70 and len(pairs) == len(rows) == 140
    wins, losses, common = [], [], []
    for e in episodes:
        base, offset = [pairs[e, arm] for arm in ('base', 'offset')]
        assert [base[k] for k in ('initial', 'source', 'available')] == [
            offset[k] for k in ('initial', 'source', 'available')]
        # The policies diverge only after the first accepted measurement.
        first_base = min(base['captured'], key=int, default=None)
        first_offset = min(offset['captured'], key=int, default=None)
        assert first_base == first_offset
        if first_base is None:
            assert base['commands'] == offset['commands'] and base['success'] == offset['success']
        else:
            assert base['captured'][first_base] == offset['captured'][first_offset]
        if offset['success'] > base['success']:
            wins.append(e)
        if offset['success'] < base['success']:
            losses.append(e)
        for k in sorted(base['releases'].keys() & offset['releases'].keys(), key=int):
            r0, r1 = base['releases'][k], offset['releases'][k]
            common.append(dict(episode=e, step=int(k), source=base['source'], task=base['task'],
                               base_cm=r0['destination_xy_cm'], offset_cm=r1['destination_xy_cm']))
    control_only = [r for e in episodes for r in pairs[e, 'base']['releases'].values()]
    metrics = [f'{who}_prediction_{space}_cm' for who in ('live', 'donor') for space in ('xy', 'xyz')]
    readout = {k: describe([r[k] for r in control_only]) for k in metrics}
    pair_geometry = {arm: describe([r[arm + '_cm'] for r in common]) for arm in ('base', 'offset')}
    passes = (len(wins) - len(losses) >= 2 and bool(common)
              and pair_geometry['offset']['mean'] < pair_geometry['base']['mean'])
    condition = {}
    for arm in ('base', 'offset'):
        selected = [pairs[e, arm] for e in episodes]
        condition[arm] = dict(success=sum(v['success'] for v in selected),
                              available_episodes=sum(v['available'] > 0 for v in selected),
                              captured_episodes=sum(bool(v['captured']) for v in selected),
                              captured_events=sum(len(v['captured']) for v in selected),
                              measured_releases=sum(len(v['releases']) for v in selected),
                              changed_commands=sum(pairs[e, arm]['commands'] !=
                                                   pairs[e, 'base']['commands'] for e in episodes))
    if common:
        with (out / 'paired_release_errors.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(common[0]))
            writer.writeheader()
            writer.writerows(common)
    summary = dict(episodes=len(episodes), arms=condition, wins=wins, losses=losses,
                   common_captured_releases=len(common), paired_destination_xy_cm=pair_geometry,
                   base_readout_releases=len(control_only), base_readout=readout, visual_fit_gate=passes,
                   source_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in paths})
    (out / 'verified.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
