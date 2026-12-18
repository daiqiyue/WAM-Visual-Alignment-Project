"""Bind both completed50k weights to the common predeclared development cases."""
import json
import subprocess
from v33.common import ROOT, digest, now, sha, write
from .train import BASE, ARMS, plan as training_plan


def pipeline_plan():
    value = json.loads((BASE / 'pipeline_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def main():
    pipeline, training = pipeline_plan(), training_plan()
    assert not (BASE / 'evaluation_plan.json').exists()
    cases = json.loads((BASE / 'closedloop_protocol.json').read_text())
    assert cases['identity_sha256'] == digest({k: v for k, v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases']) == training['case_list_sha256']
    models, ids, coverage, admissions = {}, set(), set(), {}
    for arm in ARMS:
        proof = json.loads((BASE / f'{arm}_50000_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == 50000
        assert proof['optimizer_RNG_parameters_exact'] and proof['native_sampler_exact']
        assert proof['inference_never_calls_label_teacher'] and proof['initialization_unchanged']
        assert proof['train_episodes'] == 308 and proof['validation_windows'] == 142
        assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
        coverage.add(proof['train_windows']); ids.update([str(proof['training_job']), str(proof['CPU_job'])])
        admissions[arm] = sha(BASE / f'{arm}_admission.json')
        models[arm] = dict(checkpoint=proof['checkpoint'], sha256=proof['checkpoint_sha256'], step=50000,
            teacher_loss_weight=.1 if arm == 'full_head_theia' else 0.,
            initialization='commonC0/fresh native actor; own independent lineage; common50k budget',
            inference_reads='eight raw video memory depths; loss-only teacher/projector absent')
    assert len(coverage) == 1
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    states = {p[0]: p[1:3] for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(v == ['COMPLETED', '0:0'] for v in states.values())
    value = dict(created_utc=now(), cases=cases['cases'], case_list_sha256=cases['case_list_sha256'],
        models=models, sources=pipeline['sources'], pipeline_plan_sha256=pipeline['identity_sha256'],
        training_plan_sha256=training['identity_sha256'], case_protocol_sha256=cases['identity_sha256'],
        admission_evidence_sha256=admissions, gates_scheduler=states,
        maximum_new_rollouts=80, shards_per_arm=4, trials_per_shard=10, shared_storage_cap_bytes=400000000000,
        future_labels_at_inference=False, checkpoint_selection='fixed50k; no success-based checkpoint/case choice',
        scope='one seed, exposed LIBERO10/Long visual development subset; not full/unseen LIBERO-Plus',
        interpretation='Matched native167287560-parameter random actionhead, commonvideoC0/rank8LoRA, eight rawmemory depths, sameclean data/LRs/action-video objectives and50k budget. Theia adds frozen teacher and loss-only projector in training; teacher/projector absent at inference. RGB+2 remains a representative target for compressed future[2,4,6,8].')
    value['identity_sha256'] = digest(value); write(BASE / 'evaluation_plan.json', value)


if __name__ == '__main__':
    main()
