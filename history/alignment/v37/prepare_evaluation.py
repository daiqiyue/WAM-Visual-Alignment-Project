"""Lock the actual preselected20k checkpoint only after completed audit gates."""
import json
import subprocess

from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v37'


def main():
    assert not (BASE / 'evaluation_plan.json').exists()
    orchestration = json.loads((BASE / 'continuation_plan.json').read_text())
    assert orchestration['identity_sha256'] == digest({k: v for k, v in orchestration.items() if k != 'identity_sha256'})
    for path, expected in orchestration['sources'].items():
        assert sha(ROOT / path) == expected, path
    cases = json.loads((BASE / 'closedloop_protocol.json').read_text())
    assert cases['identity_sha256'] == digest({k: v for k, v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases'])
    endpoint = json.loads((BASE / 'endpoint_20000_verified.json').read_text())
    assert endpoint['status'] == 'completed' and endpoint['target'] == 20000
    assert endpoint['locked_equals_restore_tested_latest']
    assert endpoint['optimizer_RNG_next_update_exact'] and endpoint['physical_inference_repeat_exact']
    assert endpoint['verifier_sha256'] == sha(BASE / 'verify.py')
    probe = json.loads((BASE / 'deployment_probe_result.json').read_text())
    assert probe['status'] == 'completed' and probe['actual_native_physical_actions_equal_policy']
    assert probe['IPC_equivalence']['passed'] and probe['full_head_parameters_unchanged']
    probe_plan = json.loads((BASE / 'deployment_probe_plan.json').read_text())
    assert probe['plan_sha256'] == probe_plan['identity_sha256']
    jobs = json.loads((BASE / 'jobs.json').read_text())
    ids = {str(jobs[role]) for role in ['baseline20000', 'verify20000', 'deployment_probe']}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    states = {parts[0]: parts[1:] for line in raw.splitlines() if (parts := line.split('|'))[0] in ids}
    assert set(states) == ids and all(value[:2] == ['COMPLETED', '0:0'] for value in states.values())
    checkpoint = endpoint['checkpoint']
    assert sha(checkpoint) == endpoint['checkpoint_sha256']
    for reference in cases['reference'].values():
        assert sha(reference['metadata']) == reference['metadata_sha256']
    model = dict(checkpoint=checkpoint, sha256=endpoint['checkpoint_sha256'], step=20000,
        training='original full scratch action-head baseline, clean LIBERO10, fixed20000 endpoint',
        initialization='video C0; fresh full action head in v6, seed0; exact5000 continuation')
    plan = dict(created_utc=now(), cases=cases['cases'], case_list_sha256=cases['case_list_sha256'],
        case_protocol_sha256=cases['identity_sha256'], models=dict(scratch_baseline=model),
        reference=cases['reference'], sources=orchestration['sources'],
        continuation_plan_sha256=orchestration['identity_sha256'],
        endpoint_evidence_sha256=sha(BASE / 'endpoint_20000_verified.json'),
        deployment_probe_sha256=sha(BASE / 'deployment_probe_result.json'),
        gates_scheduler=states, shards_per_arm=4, trials_per_shard=10,
        trials_per_arm=40, maximum_new_rollouts=40, reused_reference_rollouts=40,
        role=cases['role'], future_labels_at_inference=False,
        checkpoint_selection=cases['checkpoint_selection'],
        shared_storage_cap_bytes=400000000000, no_success_based_retries=True,
        interpretation=cases['interpretation'])
    plan['identity_sha256'] = digest(plan)
    write(BASE / 'evaluation_plan.json', plan)
    print(json.dumps(dict(status='locked', plan_sha256=plan['identity_sha256'], checkpoint_step=20000)), flush=True)


if __name__ == '__main__':
    main()
