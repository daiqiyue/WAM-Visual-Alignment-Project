"""Bind both actual20k endpoints to cases fixed before either main trial."""
import json
from ..common import ROOT, BASE, ARMS, execution_plan, digest, now, sha, write


def pipeline_plan():
    value = json.loads((BASE / 'closedloop/execution_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def main():
    identity, pipeline = execution_plan(), pipeline_plan()
    assert not (BASE / 'evaluation_plan.json').exists()
    models = {}
    for arm in ARMS:
        proof = json.loads((BASE / f'{arm}_endpoint_20000_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['native_sampler_label_free']
        assert proof['all340_parameters_optimizer_RNG_nextupdate_verified']
        assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
        models[arm] = dict(checkpoint=proof['checkpoint'], sha256=proof['checkpoint_sha256'], step=20000,
            training='independentC0, all308cleanLIBERO10episodes, same actor/videoLoRA/readers/H17pointloss, fixedattentionweight; onlyattentiontarget differs')
    original = json.loads((ROOT / 'alignment/v45/evaluation_plan.json').read_text())
    assert original['identity_sha256'] == identity['evaluation_case_source_plan_sha256']
    reference = json.loads((ROOT / 'alignment/v44/reference_pairs.json').read_text())
    assert reference['reference_rows'] == 280
    assert sha(ROOT / 'alignment/v44/reference_pairs.json') == identity['reference_pairs_sha256']
    value = dict(created_utc=now(), cases=original['cases'], case_list_sha256=digest(original['cases']),
        models=models, sources=pipeline['sources'], main_execution_plan_sha256=identity['identity_sha256'],
        evaluation_execution_plan_sha256=pipeline['identity_sha256'], reference_pairs=reference['references'],
        reference_evidence_sha256=identity['reference_pairs_sha256'], max_new_rollouts=280,
        reused_control_rollouts=280, shards_per_arm=7, trials_per_shard=20,
        scope='one trainingseed, exposedLIBERO10/Long threevisualcategory developmentsubset; not fullPlus, not v3final or unseen test',
        selection='Fixed20k/all140cases perarm; directnative/Policy IPCequivalence must pass before any trial; remaining120 perarm admitted oninfrastructure notsuccess',
        shared_storage_cap_bytes=400000000000, future_GT_in_action_inputs=False,
        interpretation='Primarymotionvsuniformsamearchitecture/data/C0/lossbudget. Also compareplainTheia andstronger noalignment20k. No actorinputteacher, noaugmentation. Unavoidablecachetransport/runtimecostdifferences reported; no universalsignificanceclaim.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'evaluation_plan.json', value)


if __name__ == '__main__':
    main()
