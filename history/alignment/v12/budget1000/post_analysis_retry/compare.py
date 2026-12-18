"""CPU-only descriptive comparison of all fixed paired1000 trials."""
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def main():
    out = Path(__file__).resolve().parent
    base = out.parent
    protocol = json.loads((out / 'protocol.json').read_text())
    proof_path = base / 'evidence/closedloop_summary.json'
    proof = json.loads(proof_path.read_text())
    assert proof['status'] == 'completed_fixed_development_subset'
    assert proof['valid_new_trials'] == protocol['required_valid_trials'] == 60
    assert proof['paired_starts_verified'] == protocol['required_paired_starts'] == 30
    assert proof['accounting']['evaluation']['state'] in ['COMPLETED', 'TIMEOUT']
    # A terminal timeout is accepted only with all60 original complete metadata
    # hashes and both fully committed statuses, never for partial trials.
    root = base.parents[2]
    assert len(proof['metadata_sha256']) == 60
    for name, expected in proof['metadata_sha256'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    for mode in ['memory_consistency', 'action_readout_consistency']:
        folder = base / 'outputs/matched1000_attempt0' / mode / 'seed0'
        status = json.loads((folder / 'status.json').read_text())
        assert status['status'] == 'completed' and len(status['results']) == 30
        assert json.loads((folder / 'checkpoint_restore_exact.json').read_text())['passed']
    plan = json.loads((base / 'evidence/control1000_plan.json').read_text())
    assert plan['identity_sha256'] == protocol['plan_sha256']
    rows = list(csv.DictReader((base / 'closedloop_paired_cases.csv').open()))
    trials = list(csv.DictReader((base / 'closedloop_by_case.csv').open()))
    assert len(rows) == 30 and len({r['case_id'] for r in rows}) == 30
    groups = [('Clean', 'suite', 'clean'), ('OOD', 'suite', 'plus'),
              ('Light', 'category', 'Light Conditions'),
              ('Background', 'category', 'Background Textures'),
              ('Sensor', 'category', 'Sensor Noise')]
    records = []
    for group, key, value in groups:
        selected = [r for r in rows if r[key] == value]
        a = np.asarray([r['control_success'] == 'True' for r in selected], dtype=np.int64)
        b = np.asarray([r['method_success'] == 'True' for r in selected], dtype=np.int64)
        tasks = sorted({r['task_index'] for r in selected})
        per_task = np.asarray([np.mean([int(r['method_success'] == 'True') - int(r['control_success'] == 'True')
                                      for r in selected if r['task_index'] == task]) for task in tasks])
        rng = np.random.default_rng(protocol['bootstrap_seed'])
        sampled = per_task[rng.integers(0, len(tasks), size=(protocol['task_cluster_resamples'], len(tasks)))].mean(1) * 100
        gains = [r['case_id'] for r in selected if r['comparison'] == 'gain']
        losses = [r['case_id'] for r in selected if r['comparison'] == 'loss']
        n = len(gains) + len(losses)
        p = min(1., 2 * sum(math.comb(n, k) for k in range(min(len(gains), len(losses)) + 1)) / 2 ** n) if n else 1.
        records.append(dict(group=group, trials=len(selected), tasks=len(tasks),
                            control_successes=int(a.sum()), method_successes=int(b.sum()),
                            difference_percentage_points=float((b.mean() - a.mean()) * 100),
                            descriptive_task_cluster_percentile95_pp=np.quantile(sampled, [.025, .975]).tolist(),
                            discordance_exact_two_sided_probability=p, gains=gains, losses=losses))
    examples = []
    for kind in ['gain', 'loss', 'both_success', 'both_failure']:
        candidates = sorted([r for r in rows if r['comparison'] == kind], key=lambda r: r['case_id'])
        if candidates:
            pair = candidates[0]
            videos = [dict(model=t['model'], video=t['video'], success=t['success'])
                      for t in trials if t['case_id'] == pair['case_id']]
            assert len(videos) == 2 and all(Path(t['video']).is_file() for t in videos)
            examples.append(dict(comparison=kind, case_id=pair['case_id'], videos=videos))
    result = dict(status='completed_CPU_descriptive_pairing', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  groups=records, examples=examples, GPU_used=False, human_reviews=0, scheduler_evaluation_state=proof['accounting']['evaluation']['state'],
                  limits=protocol['limits'], sample_selection='Fixed protocol, not selected by outcomes; examples explicitly outcome-stratified',
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__), out / 'protocol.json', proof_path,
                                           base / 'closedloop_paired_cases.csv', base / 'closedloop_by_case.csv']})
    target = out / 'paired_findings.json'
    assert not target.exists(), 'Preserve completed evidence'
    target.write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Fixed1000: descriptive paired control comparison', '',
             'Both checkpoints: seed0,1000 updates. All60 trials and30 paired starts audited. GPU job TIMEOUT after all results were committed; not a successfully terminated job. Exposed development subset, not full LIBERO-Plus.', '',
             '|Group|Memory successes/trials|Readout successes/trials|Difference (pp)|Task-cluster descriptive 95% interval (pp)|',
             '|---|---:|---:|---:|---:|']
    for r in records:
        low, high = r['descriptive_task_cluster_percentile95_pp']
        lines.append(f'|{r["group"]}|{r["control_successes"]}/{r["trials"]}|{r["method_successes"]}/{r["trials"]}|{r["difference_percentage_points"]:+.1f}|[{low:+.1f}, {high:+.1f}]|')
    for r in records[:2]:
        lines += ['', r['group'] + ' paired cases:', '- Gains: ' + (', '.join(r['gains']) or 'none'),
                  '- Losses: ' + (', '.join(r['losses']) or 'none')]
    lines += ['', 'Uncertainty is conditional on one trained seed and these exposed cases; intervals omit training-seed/unseen-perturbation uncertainty. Categories cover different task subsets. No population robustness or OOD-near-clean conclusion follows from this pilot.', '',
              'Examples below are selected by outcome category and case-ID order; they are not unbiased samples or human-reviewed judgments. Full videos remain in the per-case CSV.']
    for example in examples:
        lines += ['', f'## {example["comparison"]}: {example["case_id"]}']
        for v in example['videos']:
            lines.append(f'- [{v["model"]}, success={v["success"]}]({v["video"]})')
    (out / 'paired_findings.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=result['status'], groups=records)), flush=True)


if __name__ == '__main__':
    main()
