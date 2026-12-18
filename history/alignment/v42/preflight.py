"""Validate an individually admitted own20k continuation, with no GPU use."""
from argparse import ArgumentParser
import json
from pathlib import Path
from v33.common import digest, now, sha, write
from .train import BASE, ARMS, MODES, plan


def main():
    parser = ArgumentParser(); parser.add_argument('--arm', required=True, choices=ARMS)
    args = parser.parse_args(); identity = plan()
    admission = json.loads((BASE / f'{args.arm}_admission.json').read_text())
    assert admission['identity_sha256'] == digest({k: v for k, v in admission.items() if k != 'identity_sha256'})
    assert admission['training_plan_sha256'] == identity['identity_sha256']
    assert admission['agent_review_completed'] and admission['extend_unchanged_to50000']
    assert admission['selection_used_only_clean_validation'] and not admission['Plus_outcomes_used']
    review = json.loads(Path(admission['review']).read_text())
    assert sha(admission['review']) == admission['review_sha256']
    assert review['status'] == 'completed_requires_agent_decision'
    assert review['checkpoint_sha256'] == admission['checkpoint_sha256'] == sha(admission['checkpoint'])
    assert sha(admission['source_endpoint_proof']) == admission['source_endpoint_proof_sha256']
    assert review['original_initialization'] == admission['original_initialization']
    assert admission['original_initialization']['mode'] == MODES[args.arm]
    write(BASE / f'{args.arm}_preflight.json', dict(status='completed', utc=now(), arm=args.arm,
        training_plan_sha256=identity['identity_sha256'], admission_sha256=admission['identity_sha256'],
        sources_verified=len(identity['sources']), actual20k_gate_verified=True, future_update_targets=[30000, 40000, 50000],
        new_updates=0, new_rollouts=0))


if __name__ == '__main__':
    main()
