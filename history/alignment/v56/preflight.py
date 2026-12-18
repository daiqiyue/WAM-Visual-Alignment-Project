"""CPU gates: real qualification, cache hits/RNG, full data and fixed cases."""
import ast
import json
import os
from pathlib import Path
import subprocess
import torch
from v6.data import Windows
from v55.cache_interface.teacher import ReadOnlyTheiaTeacher
from v55.cache_interface.check import state
from v34.verify_training import same_values
from v34 import safe_storage
from .common import BASE, ROOT, ARMS, STOPS, execution_plan, now, sha, write


def main():
    identity = execution_plan()
    torch.set_num_threads(1)
    assert json.loads((ROOT / 'alignment/v55/learning512_v1/visual_review.json').read_text())['all8panels_AI_viewed']
    ids = set()
    for arm in ['point_control', *ARMS]:
        for stage in ['smoke16', 'smallfit512']:
            value = json.loads((ROOT / f'alignment/v55/{arm}_{stage}_verified.json').read_text())
            assert value['status'] == 'completed' and value['all340_parameters_optimizer_RNG_nextupdate_exact']
            ids.update([str(value['GPU_job']), str(value['CPU_job'])])
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
                                  '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    states = {p[0]: p[1:3] for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(v == ['COMPLETED', '0:0'] for v in states.values())
    for name in identity['sources']:
        if name.endswith('.py'):
            ast.parse((ROOT / name).read_text(), filename=name)
    train, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in train.episodes}
    val_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    before = state()
    teacher = ReadOnlyTheiaTeacher(device='cpu')
    assert same_values(before, state())
    item = train.get(0)
    first = teacher.targets(item, train)
    cost_before = teacher.cost()
    loader = torch.load
    def forbidden_load(*args, **kwargs):
        raise AssertionError('Identical RGB cache hit unexpectedly loaded a feature file')
    before = state()
    torch.load = forbidden_load
    try:
        repeated = teacher.targets(item, train)
    finally:
        torch.load = loader
    assert torch.equal(first, repeated) and same_values(before, state())
    cost_after = teacher.cost()
    assert cost_after['misses'] == cost_before['misses'] and cost_after['hits'] - cost_before['hits'] == 4
    # Choose diagnostics by clean label eligibility, never policy outcomes.
    diagnostics = {}
    for start in [0, 5000, 10000, 15000]:
        for index in range(start, start + 16):
            item = train.get(index)
            target = teacher.targets(item, train)
            from v54.attention import teacher_motion
            _, moving = teacher_motion(target)
            if moving and bool(item['future_valid'][0]):
                diagnostics[str(start)] = index
                break
        assert str(start) in diagnostics, f'No eligible diagnostic near segment start {start}'
    assert diagnostics['0'] == 0
    coverage = {f"episode{train.spec(i)['episode_index']}:frame{train.spec(i)['frame']}" for i in range(20000)}
    assert len(coverage) == 17788
    for arm in ARMS:
        for target in STOPS:
            assert not (BASE / 'outputs' / f'{arm}_full{target}_attempt0').exists()
    cases = json.loads((ROOT / 'alignment/v45/evaluation_plan.json').read_text())
    assert cases['identity_sha256'] == identity['evaluation_case_source_plan_sha256']
    assert len(cases['cases']) == 140
    assert sha(ROOT / 'alignment/v44/reference_pairs.json') == identity['reference_pairs_sha256']
    for arm in ['baseline', 'patch']:
        proof = json.loads((ROOT / f'alignment/v34/verification/{arm}_completed.json').read_text())
        assert proof['status'] == 'completed'
        checkpoint = proof['checkpoint']
        assert sha(checkpoint['path']) == checkpoint['sha256']
        saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=False)
        assert saved['step'] == 20000
        assert saved['initialization']['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
        assert len(saved['parameters']) == (336 if arm == 'baseline' else 340)
        del saved
    storage_forecast = json.loads((ROOT / 'alignment/storage_refresh_20261116_v2/result.json').read_text())
    assert storage_forecast['optional_two20k_scenario_upper_bytes'] < 400000000000
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(3_000_000_000)
    result = dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
                  execution_plan_sha256=identity['identity_sha256'], qualification_job_states=states,
                  readonly_teacher_cache_hit_exact=True, cache_hit_file_IO_forbidden_passed=True,
                  cache_hit_RNG_unchanged=True, teacher_model_absent=True,
                  diagnostic_index_by_start=diagnostics, train_episodes=308, train_distinct_windows20k=17788,
                  validation_episodes=71, validation_windows=142,
                  cases_locked_before_main=True, planned_new_development_trials=280,
                  actual_storage=storage, conditional_forecast_bytes=storage_forecast['optional_two20k_scenario_upper_bytes'],
                  new_GPU_compute=0, new_rollouts=0,
                  training_permission='two independent C0 main20k trials; actual16-prefix must match qualified live-encoder runs')
    write(BASE / 'preflight_completed.json', result)
    print(json.dumps({k: result[k] for k in ['status', 'diagnostic_index_by_start', 'readonly_teacher_cache_hit_exact', 'conditional_forecast_bytes']}))


if __name__ == '__main__':
    main()
