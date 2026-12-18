"""Bind actual20k weights to the previously locked140 exposed development cases."""
import json
from .common import BASE, ROOT, digest, now, sha, write
from .main_train import execution_plan


def pipeline_plan():
    value = json.loads((BASE / 'evaluation_execution_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items(): assert sha(ROOT / name) == expected, name
    return value


def main():
    identity, pipeline = execution_plan(), pipeline_plan()
    assert not (BASE / 'evaluation_plan.json').exists()
    proof = json.loads((BASE / 'main_endpoint_20000_verified.json').read_text())
    assert proof['status'] == 'completed' and proof['native_sampler_label_free']
    assert proof['all340_parameters_optimizer_RNG_nextupdate_verified']
    assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
    assert json.loads((BASE / 'deployment_verified.json').read_text())['status'] == 'completed'
    reference = json.loads((ROOT / identity['evaluation']['reference_source']).read_text())
    assert reference['identity_sha256'] == digest({k: v for k, v in reference.items() if k != 'identity_sha256'})
    assert reference['reference_rows'] == 280
    cases = identity['evaluation']['cases']
    value = dict(created_utc=now(), cases=cases, case_list_sha256=digest(cases),
        models=dict(dinov3=dict(checkpoint=proof['checkpoint'], sha256=proof['checkpoint_sha256'], step=20000,
            training='Independent C0, cleanLIBERO10only, samewarmhead/LoRA/readers/H17DINOv3densepatch and matching teacherpreprocessing')),
        sources=pipeline['sources'], main_execution_plan_sha256=identity['identity_sha256'],
        evaluation_execution_plan_sha256=pipeline['identity_sha256'], reference_pairs=reference['references'],
        reference_evidence_sha256=sha(ROOT / identity['evaluation']['reference_source']),
        max_new_rollouts=140, reused_control_rollouts=280, shards=7, trials_per_shard=20,
        scope='one seed, exposed LIBERO10/Long visual development subset; not full or unseen benchmark',
        selection='Fixed20k, all140 cases, sameinitialstates/RNGrules, no success-based retries or selection',
        shared_storage_cap_bytes=400000000000, future_GT_in_action_inputs=False,
        interpretation='PrimarycomparisondenseDINOv3 versusuniformTheia; also comparestronger noalignment. Same C0/nativehead/LoRA/readers/layer/LR/data/budget. Teacher and appropriatepreprocessingonly, not RGBaugmentation. One-seed exposed subset cannot establish universal OOD robustness.')
    value['identity_sha256'] = digest(value); write(BASE / 'evaluation_plan.json', value)


if __name__ == '__main__':
    main()
