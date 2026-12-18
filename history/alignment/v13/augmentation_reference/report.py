"""CPU audit of30 new null-alignment references; preserve all existing results."""
import datetime
import json
from pathlib import Path
import subprocess
from v13.orchestration.common import ROOT, read, verify_plan, write_new, sha
from v13.orchestration.audit import audit_case, paired, references, write_csv

BASE = Path(__file__).resolve().parent


def main():
    plan = verify_plan(BASE / 'evidence/reference_plan.json')
    job = read(BASE / 'evidence/evaluation_job.json')['job_id']
    raw = subprocess.check_output(['sacct', '-j', job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'], text=True, timeout=20)
    record = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
    assert record[1] in ['COMPLETED', 'TIMEOUT']
    model = plan['models'][0]; out = BASE / 'outputs/reference1000_attempt0/augmentation_only/seed0'
    missing = [c['case_id'] for c in plan['cases'] if not (out / c['suite'] / c['case_id'] / 'metadata.json').exists()]
    if missing:
        write_new(BASE / 'evidence/partial_reference.json', dict(status='partial_not_completed', missing=missing, GPU_seconds=int(record[2]), scheduler_state=record[1]))
        print('Incomplete reference cases retained separately'); return
    status = read(out / 'status.json'); assert status['status'] == 'completed' and status['completed_trials'] == 30
    restore = read(out / 'checkpoint_restore_exact.json'); assert restore['passed'] and restore['tensors'] == 336
    old, old_rows, observed = references(); assert old['cases'] == plan['cases']
    rows, pairs = [], []
    for case in plan['cases']:
        row, value = audit_case(plan, model, out, case); row.update(model='augmentation_only', source='new30 reference evaluations, existing1000 checkpoint, no retraining')
        rows.append(row)
        for mode in ['memory_consistency', 'action_readout_consistency']:
            p = paired(value, observed[mode, case['case_id']], case, 'augmentation_only')
            p['method'] = mode; pairs.append(p)
    summary = []
    for group, key, value in [('Clean','suite','clean'),('OOD','suite','plus'),('Light','category','Light Conditions'),('Background','category','Background Textures'),('Sensor','category','Sensor Noise')]:
        selected = [r for r in rows if r[key] == value]
        summary.append(dict(group=group, successes=sum(r['success'] for r in selected), trials=len(selected)))
    proof = dict(status='completed_fixed_reference_subset', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        valid_new_reference_trials=30, new_training_updates=0, reused_reference_trials=60, start_comparison_pairs=60,
        checkpoint_step=1000, source_checkpoint_sha256=model['sha256'], plan_sha256=plan['identity_sha256'],
        scheduler_state=record[1], allocated_GPU_seconds=int(record[2]), accounting_raw=raw,
        cost_scope='additional null-alignment reference evaluation, separate from originalv13 candidate stage envelope; user has no GPU-hour cap',
        summary=summary, metadata_sha256={str(Path(r['metadata']).relative_to(ROOT)): sha(r['metadata']) for r in rows},
        scope='one training seed, original exposed development30; not formal or full LIBERO-Plus', human_reviews=0)
    write_new(BASE / 'evidence/closedloop_summary.json', proof)
    write_csv(BASE / 'closedloop_by_case.csv', rows); write_csv(BASE / 'paired_existing_methods.csv', pairs)
    lines = ['# Existing1000-update augmentation-only checkpoint: new30 reference evaluations', '',
             'No model retraining. All30 reference trials and60 comparisons to the existing two methods have exact initial states/inputs and verified reset/cache/RNG/actions.', '',
             '|Group|Successes/trials|', '|---|---:|']
    lines += [f'|{r["group"]}|{r["successes"]}/{r["trials"]}|' for r in summary]
    lines += ['', 'All per-case videos, true step-limit failures and both improvement directions are preserved in CSV. No candidate-calibration result is inferred from this reference.', '', 'Scheduler state: '+record[1]+f'; allocated GPU seconds:{record[2]}. This cost is additional and separately recorded.']
    (BASE / 'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(proof), flush=True)


if __name__ == '__main__': main()
