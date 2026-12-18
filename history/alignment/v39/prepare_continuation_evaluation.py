"""Lock both real20k endpoints to the predeclared40 cases, before rollouts."""
import json
import subprocess
from v33.common import digest, now, sha, write
from .runtime import BASE, ARMS
from .continue_train import continuation_plan


def main():
    identity = continuation_plan()
    assert not (BASE / 'continuation_evaluation_plan.json').exists()
    cases = json.loads((BASE / 'continuation_case_protocol.json').read_text())
    assert cases['identity_sha256'] == digest({k: v for k, v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases'])
    assert len(cases['cases']) == 40
    deployment = json.loads((BASE / 'deployment_probe_result.json').read_text())
    assert deployment['status'] == 'completed' and deployment['actual_projector_retained']
    assert deployment['teacher_absent'] and deployment['actual_policy_and_IPC_bitwise_native']
    models, ids, initial, coverage = {}, set(), set(), set()
    for arm in ARMS:
        proof = json.loads((BASE / f'{arm}_20000_continuation_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == 20000
        assert proof['parameters_optimizer_RNG_exact'] and proof['native_sampler_exact']
        assert proof['teacher_absent_from_action_input'] and proof['projector_retained']
        assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
        assert proof['train_episodes'] == 308 and proof['validation_windows'] == 142
        initial.add((proof['initial_actor_sha256'], proof['initial_projector_sha256']))
        coverage.add(proof['train_windows'])
        ids.update([proof['training_job'], proof['CPU_job']])
        models[arm] = dict(checkpoint=proof['checkpoint'], sha256=proof['checkpoint_sha256'], step=20000,
            teacher_loss_weight=.1 if arm == 'semantic_theia' else 0., projector_retained=True,
            initialization='sameC0/fresh native actor/sharedP; independent model training from step0')
    assert len(initial) == len(coverage) == 1
    ids = {str(i) for i in ids}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    states = {p[0]: p[1:3] for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(v == ['COMPLETED', '0:0'] for v in states.values())
    value = dict(created_utc=now(), cases=cases['cases'], case_list_sha256=cases['case_list_sha256'],
        models=models, sources=identity['sources'], continuation_plan_sha256=identity['identity_sha256'],
        case_protocol_sha256=cases['identity_sha256'], gates_scheduler=states,
        maximum_new_rollouts=80, shards_per_arm=4, trials_per_shard=10,
        checkpoint_selection='fixed20000, no outcome-based checkpoint/case selection',
        scope='one seed, exposed LIBERO10/Long visual development subset; not full or unseen LIBERO-Plus',
        future_labels_at_inference=False, shared_storage_cap_bytes=400000000000,
        interpretation='Only Theia H8 cosine0.1 differs within identical action-visible768P structure; teacher absent and P retained in both deployed models. RGB+2 represents a compressed future group, not dense future-frame supervision.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'continuation_evaluation_plan.json', value)


if __name__ == '__main__':
    main()
