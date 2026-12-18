"""Measure remaining-goal readouts at archived viewpoint handoffs."""

from argparse import ArgumentParser
import os
from pathlib import Path
import traceback

import numpy as np
from scipy.special import expit

from ..camera_geometry_gate.qualify import read, sha, write
from . import extract, oracle


HERE = extract.HERE
FIT = HERE/'fit_CPU_7606870'/'verified.json'
BUDGET = HERE/'remaining_CPU_7607206'/'paired_readback.json'
LOCK = HERE/'viewpoint_readout_lock.json'
ARMS = ('proprio_time', 'fixed_raw', 'fixed_registered')


def freeze():
    design, fit, budget = read(oracle.LOCK), read(FIT), read(BUDGET)
    assert design['plus_training_inputs'] == fit['plus_training_inputs'] == budget['plus_training_inputs'] == 0
    assert fit['episodes'] == {'train':308, 'validation':70} and fit['lock'] == sha(extract.LOCK)
    roles = {row['task']:{item['role'] for item in row['roles']} for row in fit['fit']}
    files = [Path(__file__), extract.LOCK, oracle.LOCK, FIT, BUDGET, HERE/'VIEWPOINT_READOUT.sbatch',
             HERE/'viewpoint_readout_protocol.md']
    files += [Path(row['path']) for row in fit['fit']]
    for row in fit['fit']:
        assert sha(Path(row['path'])) == row['sha256']
    for cid, item in design['cases'].items():
        paths = {k:Path(v) for k,v in item['paths'].items()}
        reference = read(paths['receipt'])
        assert reference['case'] == cid and reference['decision']['applied']
        assert item['prefix'] < reference['steps'] and item['case']['expected_noise_code'] == 0
        assert {'/'.join(r['goal']) for r in item['goals']} == roles[item['task']]
        files += list(paths.values())
    assert len(design['cases']) == 8
    write(LOCK, dict(sources={str(p):sha(p) for p in files}, halves=[sorted(design['cases'])[i::2] for i in range(2)],
                    arms=list(ARMS), plus_training_inputs=0, new_policy_scores=0))


def checked():
    plan = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in plan['sources'].items())
    return plan


def descriptor(vision, image, wrist):
    grid = vision.grid((image,wrist))
    points = extract.PATCHES
    features = grid[:,points[:,None],points,:].transpose(1,2,0,3).ravel()
    assert features.shape == (576,) and np.isfinite(features).all()
    return features


def infer(vision, inputs, fit, poses, step):
    from ..camera_geometry_gate.canonical_view.geometry import warp_rgb
    from ..registered_continuation.experiment import observed_to_nominal

    image, wrist, matrix = inputs
    warped = warp_rgb(image, observed_to_nominal(matrix))
    elapsed = max(step-1, 0)/520.
    proprio = np.r_[elapsed, elapsed**2, poses.astype(np.float64)]
    choices = (proprio,np.r_[proprio,descriptor(vision,image,wrist)],np.r_[proprio,descriptor(vision,warped,wrist)])
    results = {}
    with np.load(fit['path'],allow_pickle=False) as weights:
        for role in fit['roles']:
            probabilities = {}
            for arm, feat in zip(ARMS, choices, strict=True):
                name = f"role_{role['index']}_{arm if arm == 'proprio_time' else 'fixed_image_grid'}"
                coeff = weights[name+'_linear']
                delta = (feat-weights[name+'_mean'])/weights[name+'_scale']
                probabilities[arm] = float(expit(delta @ coeff[:-1] + coeff[-1]))
            results[role['role']] = probabilities
    return results


def run_half(half):
    import torch
    from expanded_plus.environment import bind_renderer, current_observation, hash_array, initialized, signature
    from ..grasp_offset_transfer.visual_fit import Vision, setup

    plan, roster = checked(), read(oracle.LOCK)['cases']
    models = {m['task']:m for m in read(FIT)['fit']}
    allocation = setup()
    out = HERE/f"viewpoint_readout_GPU_{allocation['JobId']}"
    out.mkdir()
    _, environment = bind_renderer(out)
    vision = Vision()
    errors = []
    for cid in plan['halves'][half]:
        try:
            item, model = roster[cid], models[roster[cid]['task']]
            prefix, case = item['prefix'], item['case']
            paths = item['paths']
            receipt = read(Path(paths['receipt']))
            actions = np.load(paths['actions'],allow_pickle=False)
            assert len(actions) == receipt['steps']
            with initialized(environment,case,10) as (env,obs):
                actual = signature(env,obs,case)
                assert actual == receipt['first'], [k for k in actual if actual[k] != receipt['first'][k]]
                np.testing.assert_array_equal(env.get_sim_state(),np.load(paths['initial'],allow_pickle=False))
                for action in actions[:prefix]:
                    obs,_,done,_ = env.step(action.tolist())
                    assert not done and not env.check_success()
                image,wrist,poses = current_observation(obs)
                with torch.inference_mode():
                    decisions = infer(vision,(image,wrist,np.asarray(receipt['decision']['matrix'])),model,poses,prefix)
                # The physical predicates are used only after inference.
                truth = {'/'.join(g['goal']):bool(env.env._eval_predicate(tuple(g['goal']))) for g in item['goals']}
                assert truth == {'/'.join(g['goal']):g['at_handoff'] for g in item['goals']}
            assert truth.keys() == decisions.keys()
            write(out/f'{cid}.json',dict(lock=sha(LOCK),case=cid,prefix=prefix,roles=truth,probabilities=decisions,
                observation_hashes=[hash_array(v) for v in (image,wrist,poses)]))
            print('Matched archived handoff',cid, prefix,flush=True)
        except Exception:
            errors.append(cid)
            write(out/f'{cid}.error.json',dict(case=cid,error=traceback.format_exc()))
            print(cid, errors[-1],traceback.format_exc(),flush=True)
    assert not errors, errors
    write(out/'completed.json',dict(lock=sha(LOCK),half=half,cases=plan['halves'][half],policy_scores=0))


def report():
    plan = checked()
    cases = sorted(plan['halves'][0] + plan['halves'][1])
    rows, sources = [], {}
    for cid in cases:
        path, = HERE.glob(f'viewpoint_readout_GPU_*/{cid}.json')
        row = read(path)
        assert row['lock'] == sha(LOCK) and row['case'] == cid
        rows.append(row)
        sources[str(path)] = sha(path)
    summary = {}
    for arm in ARMS:
        predicted = [{goal:ps[arm] >= .5 for goal,ps in row['probabilities'].items()} for row in rows]
        truth = [row['roles'] for row in rows]
        summary[arm] = dict(exact=sum(g == y for g,y in zip(predicted,truth,strict=True)),
            falsely_completed=sum(not y[role] and g[role] for g,y in zip(predicted,truth,strict=True) for role in y),
            mistakenly_pending=sum(y[role] and not g[role] for g,y in zip(predicted,truth,strict=True) for role in y),
            cases={row['case']:g == row['roles'] for row,g in zip(rows,predicted,strict=True)})
    promoted = (summary['fixed_registered']['exact'] >= 6
                and summary['fixed_registered']['exact'] > summary['proprio_time']['exact']
                and summary['fixed_registered']['falsely_completed'] == 0)
    write(HERE/'viewpoint_readout_verified.json',dict(lock=sha(LOCK),summary=summary,rows=rows,sources=sources,
          one_diagnostic_gate_passed=promoted, plus_training_inputs=0,new_policy_scores=0))
    print('Causal readout at old handoffs',summary,'gate',promoted,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('half',nargs='?',type=int,choices=(0,1))
    params = cli.parse_args()
    if params.mode == 'run':
        run_half(params.half)
    elif params.mode == 'freeze':
        freeze()
    else:
        report()
