"""Report complete clean10 only, after the temporal-prefix pairing audit."""
import datetime
import json
from pathlib import Path
from v11.monitoring import prefix_audit
from v11.evaluation import analyze

BASE = Path(__file__).resolve().parents[1]


def main():
    # This freezes the committed prefix in analyze.read and verifies both
    # references, initial physics/input arrays, trial reset and every RNG trace.
    prefix_audit.main()
    cases, rows, pairs, statuses, hashes = analyze.collect()
    new = [r for r in rows if r['model']=='Theia_augmented' and r['suite']=='clean']
    assert len(new)==10 and all(r['status']=='completed' for r in new), 'Wait for all ten clean cases; no favorable subset'
    matched = [r for r in pairs if r['method']=='Theia_augmented' and r['suite']=='clean']
    assert len(matched)==20 and all(r['paired'] for r in matched)
    summaries = []
    for label in analyze.LABELS:
        selected = [r for r in rows if r['model']==label and r['suite']=='clean']
        assert len(selected)==10 and all(r['status']=='completed' for r in selected)
        summaries.append(dict(model=label, successes=sum(r['success'] for r in selected), trials=10))
    flips = [{k:r[k] for k in ['method','control','case_id','task_index','comparison']}
             for r in matched if r['comparison'] in ['gain','loss']]
    proof = dict(status='completed_clean10_with20_exact_reference_pairs',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), training_seed=0,
        locked_step=2000, primary_evaluation_job='6868936', summaries=summaries, all_clean_flips=flips,
        all_initial_state_input_pairs_verified=20, all_trial_counter_cache_RNG_actions_verified=True,
        new_OOD_full_cohort_success_rate=None, new_GPU_computation=False, new_rollouts=0,
        source_metadata_sha256=hashes, limitations='Clean-only result. Full30 OOD still required; no checkpoint/config selection from this snapshot.')
    (BASE/'evaluation/evidence/clean_completed_review.json').write_text(json.dumps(proof,indent=2)+'\n')
    lines = ['# Fixed clean10 completed; full OOD pending', '',
        'All ten predetermined clean cases at fixed2000/seed0. All20 initial-state/input comparisons with both completed v8 references matched exactly; trial counter/cache/RNG/action traces passed. No simulator re-run by this analysis.', '',
        '|Setting|Clean successes|', '|---|---:|']
    for r in summaries: lines.append(f"|{r['model']}|{r['successes']}/{r['trials']}|")
    lines += ['', 'Every clean flip versus both references:', '']
    for r in flips: lines.append(f"- {r['case_id']} versus {r['control']}: {r['comparison']}.")
    if not flips: lines.append('No clean success-label flips.')
    lines += ['', 'Full30-case OOD success remains unavailable until the complete fixed cohort. This is not a full LIBERO-Plus result or proof of OOD robustness. Later rollout states naturally diverge despite paired starts/RNG rules. Teacher and train-only projector are absent from policy action inference. No human failure annotation performed.']
    (BASE/'clean_completed_findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=proof['status'], clean=summaries, all_clean_flips=flips, full_OOD_success_rate=None)))


if __name__=='__main__': main()
