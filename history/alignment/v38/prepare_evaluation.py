"""Bind only completed20k endpoints to the previously fixed40 paired cases."""
import json
import subprocess
from v33.common import ROOT, SHARED, digest, now, sha, write

BASE = ROOT / 'alignment/v38'
CONTROL = ROOT / 'alignment/v37'


def main():
    assert not (BASE / 'evaluation_plan.json').exists()
    orchestration = json.loads((BASE / 'continuation_plan.json').read_text())
    assert orchestration['identity_sha256'] == digest({k:v for k,v in orchestration.items() if k != 'identity_sha256'})
    for path, expected in orchestration['sources'].items():
        assert sha(ROOT / path) == expected, path
    cases = json.loads((BASE / 'closedloop_protocol.json').read_text())
    assert cases['identity_sha256'] == digest({k:v for k,v in cases.items() if k != 'identity_sha256'})
    assert cases['case_list_sha256'] == digest(cases['cases'])
    baseline = json.loads((CONTROL / 'evaluation_plan.json').read_text())
    assert baseline['identity_sha256'] == digest({k:v for k,v in baseline.items() if k != 'identity_sha256'})
    assert baseline['cases'] == cases['cases'] and baseline['case_list_sha256'] == cases['case_list_sha256']
    endpoint = json.loads((BASE / 'endpoint_20000_verified.json').read_text())
    control_endpoint = json.loads((CONTROL / 'endpoint_20000_verified.json').read_text())
    for proof in [endpoint, control_endpoint]:
        assert proof['status'] == 'completed' and proof['target'] == 20000
        assert proof['locked_equals_restore_tested_latest'] and proof['original_initialization_unchanged']
        assert proof['optimizer_RNG_next_update_exact'] and proof['physical_inference_repeat_exact']
        assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
        assert proof['train_episodes'] == 308 and proof['validation_windows'] == 142
    assert endpoint['train_windows'] == control_endpoint['train_windows']
    assert endpoint['verifier_sha256'] == sha(BASE / 'verify.py')
    assert endpoint['inference_never_calls_label_teacher']
    model_reference = baseline['models']['scratch_baseline']
    assert model_reference['sha256'] == control_endpoint['checkpoint_sha256']
    probe = json.loads((BASE / 'deployment_probe_result.json').read_text())
    probe_plan = json.loads((BASE / 'deployment_probe_plan.json').read_text())
    assert probe['status'] == 'completed' and probe['plan_sha256'] == probe_plan['identity_sha256']
    assert probe['actual_native_physical_actions_equal_policy'] and probe['IPC_equivalence']['passed']
    assert probe['full_head_parameters_unchanged']
    assert not probe['inference_contract']['alignment_projector_retained']
    jobs = json.loads((BASE / 'jobs.json').read_text())
    ids = {str(jobs[k]) for k in ['theia20000','verify20000','deployment_probe']}
    raw = subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states = {p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states) == ids and all(v == ['COMPLETED','0:0'] for v in states.values())
    reference = {}
    for case in cases['cases']:
        metadata = SHARED / 'assets/cosmos_visual_alignment/v37_scratch_head_adequacy/rollouts/scratch_baseline' / case['suite'] / case['case_id'] / 'metadata.json'
        reference[case['case_id']] = dict(metadata=str(metadata),checkpoint_sha256=model_reference['sha256'],
            actual_metadata_hash='bind only after the completed v37 evaluation, never from a partial outcome')
    model = dict(checkpoint=endpoint['checkpoint'],sha256=endpoint['checkpoint_sha256'],step=20000,
        training='own independent full-random native actor, video rank8LoRA, cleanLIBERO10, Theia H8 cosine0.1',
        initialization='common released videoC0 and same fresh native actor asv37, seed0')
    plan = dict(created_utc=now(),cases=cases['cases'],case_list_sha256=cases['case_list_sha256'],
        case_protocol_sha256=cases['identity_sha256'],models=dict(full_head_theia=model),reference=reference,
        reference_plan=str(CONTROL / 'evaluation_plan.json'),reference_plan_sha256=baseline['identity_sha256'],
        reference_completion=str(CONTROL / 'evaluation_completion.json'),
        reference_model=model_reference,reference_arm='scratch_baseline',
        sources=orchestration['sources'],continuation_plan_sha256=orchestration['identity_sha256'],
        endpoint_evidence_sha256=sha(BASE/'endpoint_20000_verified.json'),
        control_endpoint_evidence_sha256=sha(CONTROL/'endpoint_20000_verified.json'),
        deployment_probe_sha256=sha(BASE/'deployment_probe_result.json'),gates_scheduler=states,
        shards_per_arm=4,trials_per_shard=10,trials_per_arm=40,maximum_new_rollouts=40,reused_reference_rollouts=40,
        role='single-seed matched20k exposed visual development comparison; not full/unseen LIBERO-Plus or v3final',
        future_labels_at_inference=False,checkpoint_selection='fixed20k endpoint, locked before outcomes; no favorable checkpoint or case filtering',
        shared_storage_cap_bytes=400000000000,no_success_based_retries=True,
        interpretation='Same videoC0, fresh actor, eight raw memory depths, clean data and action/video objectives. Difference includes frozen Theia supervisor and loss-onlyP training; teacher/P removed at inference. Small one-seed exposed development comparison cannot establish general robust improvement.')
    plan['identity_sha256'] = digest(plan)
    write(BASE/'evaluation_plan.json',plan)
    print(json.dumps(dict(status='locked',plan_sha256=plan['identity_sha256'],checkpoint_step=20000)),flush=True)


if __name__ == '__main__':
    main()
