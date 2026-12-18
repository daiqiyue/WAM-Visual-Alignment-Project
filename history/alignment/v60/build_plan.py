"""Freeze finite training qualification after actual no-update GPU evidence."""
import json
from pathlib import Path
from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).resolve().parent


def main():
    assert not (BASE / 'plan.json').exists()
    prior = json.loads((ROOT / 'alignment/v59/plan.json').read_text())
    proof = json.loads((ROOT / 'alignment/v59/probe_completed.json').read_text())
    assert proof['status'] == 'completed_readonly_GPU_kinematic_attention_probe'
    assert proof['new_optimizer_updates'] == proof['new_rollouts'] == 0
    assert proof['all_trainable_parameters_unchanged'] and proof['native_forward_and_RNG_exact']
    original = json.loads((ROOT / 'alignment/v55/plan.json').read_text())
    initialization = json.loads((ROOT / 'alignment/v59/probe_attempt0/initialization.json').read_text())
    assert initialization['initial_action_and_bridge_sha256'] == original['initial_action_and_bridge_sha256']
    sources = dict(prior['sources'])
    paths = [ROOT / 'alignment/v59/plan.json', ROOT / 'alignment/v59/probe_completed.json',
             ROOT / 'alignment/v58/future_current_displacement.json',
             ROOT / 'alignment/v55/plan.json', Path(original['control_prefix'])]
    paths += list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch'))
    for path in paths:
        sources[str(path.relative_to(ROOT))] = sha(path)
    value = dict(created_utc=now(), readonly_probe='alignment/v59/probe_completed.json',
        attention_weight=proof['coefficient_calibrated_on_clean_train_only'],
        initial_action_and_bridge_sha256=original['initial_action_and_bridge_sha256'],
        control_prefix=original['control_prefix'], sources=sources,
        arms=['point_control', 'uniform_attention', 'kinematic_attention'],
        stages=['independentC0_smoke16_then_strictCPU', 'all3pass_then_independentC0_fourwindow512_then_strictCPU'],
        main_training_admitted=False, max_new_rollouts=0,
        qualification_storage_reserve_bytes=1500000000,
        existing_pipeline_forecast_upper_bytes=390197328983,
        excluded_GPU_nodes=prior['excluded_GPU_nodes'],
        validation_indices=prior['validation_indices'],
        hypothesis='Geometricspatialfocus may differ from diffuse Theiachange maps. Current/futureEEFaverage0.22patchapart, so no futureanticipationcausalclaim fromuniformcomparison.',
        extra_information='Officialclean camera calibration beyond LeRobot8Dproprio; no Plusinputs/generatedRGB/newvisualteacher. FutureXYZloss-only.',
        controls='Uniform196 uses identical geometric visibility/futureeligibility and coefficient. Pointcontrol updates must exactly reproduce known16prefix; its original pointloss is unchanged.',
        optimizer='Same original pretrained actor/readers/videoLoRA340tensors; mainLR1e-5,batch1,accum1,originalaction+videoFM and0.1Theiapoint; no newpolicyparameters.',
        invariants='RealRNG/position/mask/gradient/absenceoffutureinputs; restoreall340/optimizer/RNG/nextupdate and removegeometry/teacher/projector fornativeinference.',
        interpretation='512fourwindowtrain/20window10episodeheldout are qualification, not convergence/control or fullcoverage. Preserve allrawpoints/unfavorable results; no automaticmaintraining.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    print(json.dumps(dict(plan_sha256=value['identity_sha256'], sources=len(sources),
                          attention_weight=value['attention_weight'], new_rollouts=0)))


if __name__ == '__main__':
    main()
