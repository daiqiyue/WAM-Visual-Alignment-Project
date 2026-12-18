"""CPU source, real5k gate, paired cases and fixed protocol admission."""
import json
from collections import Counter
from v33.common import digest, now, sha, write
from .runtime import BASE, ARMS
from .train import plan
from .continue_train import continuation_plan, checkpoint


def main():
    original, continuation = plan(), continuation_plan()
    decision = json.loads((BASE / 'decision_after5000.json').read_text())
    assert decision['continue_both_unchanged_to20000']
    review = json.loads((BASE / 'review5000.json').read_text())
    assert review['status'] == 'completed_requires_agent_review' and review['new_rollouts'] == 0
    cases = json.loads((BASE / 'continuation_case_protocol.json').read_text())
    assert cases['identity_sha256'] == digest({k: v for k, v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases']) == '062d4438381921ec7a80a392b4f2f62c01d3441c79c5202aadf5036a37b26aaa'
    assert Counter(c['category'] for c in cases['cases']) == {
        'Clean': 10, 'Light Conditions': 10, 'Background Textures': 10, 'Sensor Noise': 10}
    assert Counter(c['task_index'] for c in cases['cases']) == {i: 4 for i in range(10)}
    initial = set()
    for arm in ARMS:
        proof = json.loads((BASE / f'{arm}_5000_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == 5000
        assert proof['parameters_optimizer_RNG_exact'] and proof['native4step8action_verified']
        assert sha(checkpoint(arm, 5000)) == proof['checkpoint_sha256']
        initial.add((proof['initial_actor_sha256'], proof['initial_projector_sha256']))
    assert len(initial) == 1
    write(BASE / 'continuation_preflight.json', dict(status='completed', utc=now(),
        original_plan_sha256=original['identity_sha256'], continuation_plan_sha256=continuation['identity_sha256'],
        source_count=len(continuation['sources']), cases=40, maximum_new_rollouts=80,
        own5000_checkpoints_verified=True, common_initialization=True, no_new_Plus_training=True,
        original_head_teacher_loss_learning_rate_unchanged=True))


if __name__ == '__main__':
    main()
