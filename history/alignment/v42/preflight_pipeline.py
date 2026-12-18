"""CPU-only source, case and inference-contract checks before long continuation."""
from collections import Counter
import json
from v33.common import digest, now, write
from .train import BASE, ARMS, plan
from .prepare_evaluation import pipeline_plan


def main():
    training, pipeline = plan(), pipeline_plan()
    assert pipeline['training_plan_sha256'] == training['identity_sha256']
    cases = json.loads((BASE / 'closedloop_protocol.json').read_text())
    assert cases['identity_sha256'] == digest({k: v for k, v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases']) == training['case_list_sha256']
    assert Counter(c['category'] for c in cases['cases']) == {
        'Clean': 10, 'Light Conditions': 10, 'Background Textures': 10, 'Sensor Noise': 10}
    assert Counter(c['task_index'] for c in cases['cases']) == {i: 4 for i in range(10)}
    assert pipeline['inference_projector_retained'] is False
    assert tuple(cases['arms']) == ARMS
    write(BASE / 'pipeline_preflight.json', dict(status='completed', utc=now(), source_count=len(pipeline['sources']),
        training_plan_sha256=training['identity_sha256'], pipeline_plan_sha256=pipeline['identity_sha256'],
        cases_per_arm=40, maximum_new_rollouts=80, online_teacher=False, inference_loss_projector=False,
        actual_training_or_rollout_claim=False))


if __name__ == '__main__':
    main()
