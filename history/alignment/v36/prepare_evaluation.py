"""Freeze existing cases and actual 5k checkpoints after completed pilot review."""
import json

from v33.common import ROOT, digest, now, sha, write
from .inference import ARMS

BASE = ROOT / 'alignment/v36'


def main():
    destination = BASE / 'evaluation_plan.json'
    assert not destination.exists(), 'Do not revise a locked evaluation protocol'
    cases = json.loads((BASE / 'closedloop_pilot_cases.json').read_text())
    assert cases['identity_sha256'] == digest({k: v for k, v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases']) and len(cases['cases']) == 40
    continuation = json.loads((BASE / 'continuation_plan.json').read_text())
    assert continuation['identity_sha256'] == digest({k: v for k, v in continuation.items() if k != 'identity_sha256'})
    for relative, expected in continuation['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    review = json.loads((BASE / 'pilot_review.json').read_text())
    assert review['status'] == 'completed' and review['decision'] == 'run_prelocked_development'
    for relative, expected in review['evidence_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    probe = json.loads((BASE / 'inference_probe_result.json').read_text())
    assert probe['status'] == 'completed'
    assert sha(BASE / 'inference_probe_result.json') == review['inference_probe_sha256']
    models = dict(cases['controls'])
    for arm in ['online_current', 'distilled_current']:
        checkpoint = ROOT / 'alignment/v36/outputs' / f'{arm}_pilot5000_attempt0/warm_theia/seed0/step_05000_locked.pt'
        assert checkpoint.is_symlink() and checkpoint.exists()
        models[arm] = dict(checkpoint=str(checkpoint), sha256=sha(checkpoint), step=5000,
            training='new independent-C0 clean-only pilot, prelocked5000 endpoint')
    assert set(models) == set(ARMS)
    for model in models.values():
        assert model['step'] == 5000 and sha(model['checkpoint']) == model['sha256']
    training = json.loads((BASE / 'training_plan.json').read_text())
    sources = dict(training['sources'])
    for name in ['inference.py', 'evaluate.py', 'evaluate.sbatch', 'prepare_evaluation.py',
                 'review_pilot.py', 'analyze_evaluation.py', 'submit_evaluation.py']:
        path = 'alignment/v36/' + name
        sources[path] = sha(ROOT / path)
    for path in ['alignment/v34/evaluate.py', 'alignment/v34/evaluate_repair.py',
                 'alignment/v34/evaluation_claim.py', 'alignment/v33/evaluate.py',
                 'alignment/v3/evaluate.py', 'alignment/v7/evaluate.py', 'alignment/scripts/isolated_render.py']:
        sources[path] = sha(ROOT / path)
    for path, expected in sources.items():
        assert sha(ROOT / path) == expected, path
    plan = dict(created_utc=now(), cases=cases['cases'], models=models, sources=sources,
        continuation_plan_sha256=continuation['identity_sha256'],
        case_protocol_sha256=cases['identity_sha256'], case_list_sha256=cases['case_list_sha256'],
        pilot_review_sha256=sha(BASE / 'pilot_review.json'),
        inference_probe_sha256=sha(BASE / 'inference_probe_result.json'),
        shards_per_arm=4, trials_per_shard=10, trials_per_arm=40, maximum_new_rollouts=160,
        role=cases['role'], future_labels_at_inference=False,
        pairing=cases['pairing'], policy_rng=cases['policy_rng'],
        shared_storage_cap_bytes=400000000000, checkpoint_selection='prelocked5000 for all arms',
        no_automatic_training_extension=True, no_success_based_retries=True)
    plan['identity_sha256'] = digest(plan)
    write(destination, plan)
    print(json.dumps(dict(status='locked; not submitted', identity_sha256=plan['identity_sha256'],
                          actual_checkpoints=4, planned_rollouts=160)), flush=True)


if __name__ == '__main__':
    main()
