"""Read measured validation only; no weights, model, training or simulator."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent
SOURCE = Path('/path/to/shared/assets/cosmos_visual_alignment/v111_scratch_multilayer_head/GPU_7181030')
STEPS = (5000, 10000, 15000, 20000)
PAIRS = ((10000, 15000), (10000, 20000), (5000, 20000))


def main():
    plan = json.loads((BASE / 'protocol.json').read_text())
    assert plan['steps'] == list(STEPS) and plan['pairs'] == [list(p) for p in PAIRS]
    sources, samples = {}, {}
    for step in STEPS:
        path = SOURCE / f'validation_full_{step:05d}.json'
        raw = path.read_bytes()
        x = json.loads(raw)
        rows = x['samples']
        assert x['windows'] == len(rows) == 142 and x['episodes'] == 71
        assert len({r['sample'] for r in rows}) == 142
        assert len({r['episode_index'] for r in rows}) == 71
        assert len({r['task_index'] for r in rows}) == 10
        assert all(math.isfinite(r['action_FM']) and r['action_FM'] >= 0 for r in rows)
        assert abs(mean(r['action_FM'] for r in rows) - x['mean_action_loss']) < 1e-12
        samples[step] = {r['sample']: r for r in rows}
        sources[str(step)] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), mean_action_FM=x['mean_action_loss'])
    keys = sorted(samples[STEPS[0]])
    assert all(sorted(samples[s]) == keys for s in STEPS)
    for key in keys:
        assert all(all(samples[s][key][field] == samples[STEPS[0]][key][field]
                       for field in ('index', 'episode_index', 'task_index')) for s in STEPS)
    output, summaries = [], []
    for earlier, later in PAIRS:
        for level, field in [('window', 'sample'), ('episode', 'episode_index'), ('task', 'task_index')]:
            grouped = defaultdict(list)
            for key in keys:
                grouped[samples[earlier][key][field]].append(key)
            deltas = []
            for group, members in sorted(grouped.items()):
                before = mean(samples[earlier][key]['action_FM'] for key in members)
                after = mean(samples[later][key]['action_FM'] for key in members)
                delta = after - before
                deltas.append(delta)
                output.append(dict(earlier_step=earlier, later_step=later, level=level, group=group,
                    windows=len(members), earlier_action_FM=before, later_action_FM=after,
                    delta=delta, relative_change=delta/before,
                    total_mean_change_contribution=delta * len(members)/142))
            summaries.append(dict(earlier_step=earlier, later_step=later, level=level,
                groups=len(deltas), improved=sum(d < 0 for d in deltas),
                worsened=sum(d > 0 for d in deltas), unchanged=sum(d == 0 for d in deltas),
                mean_group_delta=mean(deltas), median_group_delta=median(deltas)))
    with (BASE / 'all_paired_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)
    result = dict(utc=datetime.now(timezone.utc).isoformat(), status='completed_existing_validation_CPU_analysis',
        protocol_sha256=hashlib.sha256((BASE/'protocol.json').read_bytes()).hexdigest(),
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources=sources, summaries=summaries, training_updates=0, new_rollouts=0, GPU_hours=0,
        checkpoint_selection_changed=False, scope='Same fixed 142 validation windows / 71 episodes; offline FM, not policy success')
    (BASE / 'completed.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
