"""Fixed clean-only gradient measurements; no optimizer or policy updates.

The diagonal-moment metric is a diagnostic geometry, not a simulated AdamW
update: momentum, clipping and the next second-moment update are not modeled.
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import torch

from .common import BASE, ROOT, digest, done, read, sha, write

OUT = BASE/'gradient_diagnosis'
PLAN = OUT/'plan.json'


def geometry(main, auxiliary, diagonal):
    m, a, d = (x.detach().double() for x in (main, auxiliary, diagonal))
    assert m.shape == a.shape == d.shape
    assert all(torch.isfinite(x).all() for x in (m, a, d)) and (d > 0).all()
    return dict(main_squared=float(m.square().sum()), auxiliary_squared=float(a.square().sum()),
                dot=float((m*a).sum()), main_metric_squared=float((m.square()*d).sum()),
                auxiliary_metric_squared=float((a.square()*d).sum()), metric_dot=float((m*a*d).sum()))


def combine(parts):
    keys = ('main_squared', 'auxiliary_squared', 'dot', 'main_metric_squared',
            'auxiliary_metric_squared', 'metric_dot')
    r = {k: sum(x[k] for x in parts) for k in keys}
    for label, m, a, dot in (('euclidean', r['main_squared'], r['auxiliary_squared'], r['dot']),
                             ('diagonal_moment_metric', r['main_metric_squared'],
                              r['auxiliary_metric_squared'], r['metric_dot'])):
        r[label+'_cosine'] = dot/math.sqrt(m*a) if m > 0 and a > 0 else None
        r[label+'_auxiliary_to_main_norm'] = math.sqrt(a/m) if m > 0 else None
    return r


def admit():
    from .segments import checked
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ['SLURM_JOB_ID'].isdecimal()
    torch.set_num_threads(1)
    p = checked()
    v = read(BASE/'training_verified.json'); done(v['audit_job'])
    s = read(BASE/'final_state_verified.json'); done(s['cpu_job'])
    assert v['completed'] and s['checkpoint'] == v['result']['checkpoint']
    fixtures = []
    for main, aux, cosine in (([1., 0.], [1., 0.], 1.), ([1., 0.], [-1., 0.], -1.),
                              ([1., 0.], [0., 2.], 0.)):
        before = torch.tensor(main)
        measured = combine([geometry(before, torch.tensor(aux), torch.ones(2))])
        assert abs(measured['euclidean_cosine']-cosine) < 1e-12
        assert measured['diagonal_moment_metric_cosine'] == measured['euclidean_cosine']
        assert torch.equal(before, torch.tensor(main))
        fixtures.append(measured)
    zero = combine([geometry(torch.ones(2), torch.zeros(2), torch.ones(2))])
    assert zero['euclidean_cosine'] is None and zero['euclidean_auxiliary_to_main_norm'] == 0
    weighted = combine([geometry(torch.tensor([1., 1.]), torch.tensor([1., -1.]), torch.tensor([3., 1.]))])
    assert weighted['euclidean_cosine'] == 0 and abs(weighted['diagonal_moment_metric_cosine']-.5) < 1e-12
    rows = p['schedule'][:30]
    manifest = read(ROOT/'dataset_split_v3.json')
    episodes = {e['episode_index']: e for e in manifest['episodes']}
    assert len({x['window']['episode_index'] for x in rows}) == 30
    for task in range(10):
        selected = [x for x in rows if x['window']['task_index'] == task]
        assert len(selected) == 3
        assert all(x['window']['split'] == 'train' for x in selected)
        stages = []
        for row in selected:
            e = episodes[row['window']['episode_index']]
            assert e['split'] == 'train' and e['task_index'] == task
            stages.append(min(2, int(3*row['window']['frame']/e['length'])))
        # Metadata bins, not claims about the physical task's true phases.
        assert sorted(stages) == [0, 1, 2], (task, stages)
    points = [dict(label='common_start', step=10000, **{k:p['initialization'][k] for k in ('receipt','fingerprint')},
                   checkpoint_plan=p['parent_checkpoint_plan']),
              dict(label='no_added_KV_15k', step=15000, **{k:p['matched_native_endpoint'][k] for k in ('receipt','fingerprint')},
                   checkpoint_plan=str(ROOT/'alignment/v216_contact_direct/production/plan.json')),
              dict(label='current_KV_15k', step=15000, receipt=v['result']['checkpoint'],
                   fingerprint=v['result']['fingerprint'], checkpoint_plan=str(BASE/'segmented_plan.json'))]
    paths = (Path(__file__), BASE/'GRADIENT_DIAG_CPU.sbatch', BASE/'GRADIENT_DIAG_GPU.sbatch',
             BASE/'checkpoint_effect.py', ROOT/'alignment/v216_contact_direct/production/plan.json',
             BASE/'training_verified.json', BASE/'final_state_verified.json')
    sources = dict(p['sources']); sources.update({str(x.relative_to(ROOT)): sha(x) for x in paths})
    plan = dict(cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
                parent_plan=p['identity_sha256'], points=points, rows=rows, sources=sources,
                auxiliary_weight=p['alignment_weight'], no_optimizer_step=True,
                teacher_scope='Same current/past V-JEPA2 targets as locked training',
                primary_gradient='Original action FM plus video FM where future_valid.all()',
                intended_measurements=90, clean_train_episodes=30,
                selection='First30 frozen training rows: three episodes/metadata thirds per task; no rollout-outcome selection.',
                metric_scope='Frozen AdamW second-moment diagonal geometry; excludes momentum, clipping and next-moment changes. Not an actual AdamW update.',
                new_training_or_evaluation=False, synthetic_geometry_fixtures_passed=5)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('CLEAN_GRADIENT_DIAGNOSTIC_ADMITTED', plan['identity_sha256'], flush=True)


def run():
    from unittest.mock import patch
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    allocation = live_allocation()
    with patch.object(common, 'allocation', live_allocation):
        from v6.data import Windows
        from v6.checkpoint import rng, restore_rng
        from v92_checkpoint_io.checkpoint import load
        from v83_policy_head_integration.checkpoint import named_trainables
        from .checkpoint_effect import group
        from .segments import checked
        from .state_digest import digest_state
        from .training import restore, state
        from .update import CurrentTeacher, action_seed, action_and_alignment
        original = checked(); plan = read(PLAN)
        assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
        assert plan['parent_plan'] == original['identity_sha256']
        done(plan['cpu_job'])
        for path, value in plan['sources'].items():
            assert sha(ROOT/path) == value, path
        assert 'H100' in torch.cuda.get_device_name().upper()
        torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        job = os.environ['SLURM_JOB_ID']; out = OUT/('GPU_'+job)
        out.mkdir(parents=True)
        (out/'source_at_execution.py').write_text(Path(__file__).read_text())
        runtime, opt = restore(out/'runtime', original)
        teacher, data = CurrentTeacher(), Windows('train')
        all_rows = []
        for point in plan['points']:
            payload = load(point['receipt'], runtime, read(point['checkpoint_plan']), opt)
            assert payload['step'] == point['step']; del payload
            before = state(runtime, opt); before_sha = digest_state(before)
            from v67_arps.utils import fingerprint
            assert fingerprint(runtime.model) == point['fingerprint']
            params = named_trainables(runtime); names = list(params); tensors = list(params.values())
            assert len(tensors) == 336
            per_parameter = {id(p): g for g in opt.param_groups for p in g['params']}
            diagonal = []
            for p in tensors:
                s, g = opt.state[p], per_parameter[id(p)]
                step = int(s['step']); assert step == point['step']
                d = (s['exp_avg_sq'].double()/(1-g['betas'][1]**step)).sqrt().add(g['eps']).reciprocal()
                diagonal.append(d)
            with (out/(point['label']+'.jsonl')).open('x', buffering=1) as stream:
                for row in plan['rows']:
                    item = data.at(row['window']); assert item['split'] == 'train'
                    assert item['key'] == row['reference']['key']
                    runtime.train_mode(); opt.zero_grad(set_to_none=True)
                    target = teacher.current(item, data)
                    features, mapping = runtime.action_conditioning_pass(item['current'], 100000+row['index'])
                    assert not mapping['GT_future_in_condition']
                    memories = runtime.memories(features, item['current'])
                    with action_seed(row['index']):
                        action, auxiliary = action_and_alignment(runtime, memories, item, target)
                    auxiliary_grads = torch.autograd.grad(auxiliary, tensors, allow_unused=True, retain_graph=True)
                    action_grads = torch.autograd.grad(action, tensors, allow_unused=True)
                    losses = dict(action=float(action), auxiliary=float(auxiliary), video=None)
                    del features, memories, target, action, auxiliary
                    if bool(item['future_valid'].all()):
                        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000+row['index'])
                        video_grads = torch.autograd.grad(video, tensors, allow_unused=True)
                        losses['video'] = float(video); del video
                    else:
                        video_grads = (None,)*len(tensors)
                    groups = {}
                    for name, parameter, ga, gv, gt, d in zip(names, tensors, action_grads, video_grads, auxiliary_grads, diagonal):
                        primary = torch.zeros_like(parameter)
                        if ga is not None: primary.add_(ga)
                        if gv is not None: primary.add_(gv)
                        auxiliary = gt*plan['auxiliary_weight'] if gt is not None else torch.zeros_like(parameter)
                        groups.setdefault(group(name), []).append(geometry(primary, auxiliary, d))
                    total = combine([x for values in groups.values() for x in values])
                    metrics = {label:combine(values) for label,values in groups.items()}
                    metrics['all_trainables'] = total
                    record = dict(point=point['label'], checkpoint_step=point['step'], index=row['index'],
                                  key=item['key'], episode=item['episode_index'], task=item['task_index'],
                                  losses=losses, metrics=metrics, policy_optimizer_updates=0)
                    stream.write(json.dumps(record)+'\n'); all_rows.append(record)
                    del primary, auxiliary, action_grads, auxiliary_grads, video_grads, groups
                    assert runtime.model.action_model._memories is None and runtime.teacher is None
                    print('READ_ONLY_CLEAN_GRADIENT', point['label'], item['key'], flush=True)
            restore_rng(before['rng'])
            assert digest_state(state(runtime, opt)) == before_sha
            assert all(p.grad is None for p in runtime.model.parameters())
            write(out/(point['label']+'_state_unchanged.json'), dict(full_parameters_optimizer_rng_exact=True,
                  fingerprint=point['fingerprint'], before_after_sha256=before_sha,
                  RNG_restored_after_diagnostic=True, policy_optimizer_updates=0))
            del before, diagonal
        assert len(all_rows) == 90
        result = dict(job=job, node=allocation['NodeList'], plan=plan['identity_sha256'],
                      actual_measurements=90, rows=all_rows, teacher_cost=teacher.cost(),
                      policy_optimizer_updates=0, closed_loop_rollouts=0,
                      any_checkpoint_or_hidden_state_written=False,
                      scope=plan['metric_scope'])
        write(out/'completed.json', result)
        write(OUT/'completed.json', dict(job=job, path=str(out/'completed.json'), sha256=sha(out/'completed.json')))
        print('READ_ONLY90_CLEAN_GRADIENT_DIAGNOSTIC_COMPLETED', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(); cli.add_argument('stage', choices=('admit','run'))
    {'admit':admit, 'run':run}[cli.parse_args().stage]()
