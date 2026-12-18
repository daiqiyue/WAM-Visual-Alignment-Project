"""Compare scene-conditioned and additive physical readouts without new policy draws."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

import numpy as np

from v33.common import digest, now, sha, write
from v195_clean_action_response import screen as physical
from v196_visual_action_response import probe as source_probe

from . import model


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARMS = {'state_additive': (False, None), 'visual_additive': (True, None),
        'state_interaction': (True, 'state'), 'visual_interaction': (True, 'visual')}


def freeze():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists() and model.self_test()
    old = source_probe.checked()
    source = physical.read(physical.SOURCE)
    assert old['clean_only'] and source['original_clean_only']
    files = (Path(__file__), Path(model.__file__), BASE/'AUDIT_CPU.sbatch', source_probe.PLAN, physical.PLAN,
             physical.SOURCE, physical.SPLIT, source_probe.BASE/'submission.json')
    plan = dict(utc=now(), clean_only=True, source_plan=old['identity_sha256'], arms=ARMS,
                sources={str(f): sha(f) for f in files},
                primary=['moving conditional vs additive paired displacement', 'moving visual vs state interaction capacity control',
                         'static error reported separately', 'matched command substitution without true current coordinates'])
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def load_inputs(array):
    plan = physical.read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['clean_only'] and all(sha(f) == h for f, h in plan['sources'].items())
    lines = subprocess.check_output(['sacct','-X','-j',array,'-n','-P','-o',
                                      'JobIDRaw,JobID,State,ExitCode'], text=True).splitlines()
    jobs = {}
    for line in lines:
        job, label, status, code = line.split('|')
        prefix, sep, index = label.partition('_')
        if prefix == array and sep:
            assert status == 'COMPLETED' and code == '0:0'
            jobs[source_probe.PHASES[int(index)]] = job
    assert set(jobs) == {'train', 'validation'}
    source, dataset = (physical.read(f) for f in (physical.SOURCE, physical.SPLIT))
    tracked = sorted({r['object'] for r in source['rows']['train']})
    objects = {name:i for i, name in enumerate(tracked)}
    episodes = {int(Path(f).stem.split('_')[1]):(f,h) for f,h in source['sources'].items() if Path(f).name.startswith('episode_')}
    results = {}
    sources = {}
    for phase, job in jobs.items():
        proof = source_probe.BASE/f'GPU_{job}_{phase}'/'completed.json'
        report = physical.read(proof)
        assert report['plan']==plan['source_plan'] and report['job']==job and report['phase']==phase
        assert report['policy_weights_unchanged'] and report['only_current_clean_images'] and report['no_teacher']
        assert report['policy_updates']==report['new_rollouts']==0 and sha(report['path'])==report['sha256']
        sources[str(proof)] = sha(proof)
        d = physical.samples(dataset, source['rows'][phase], episodes, phase, objects)
        with np.load(report['path'],allow_pickle=False) as f:
            values = {tuple(k):v for k,v in zip(f['keys'],f['vision'],strict=True)}
        assert len(values)==report['keys'] and set(values)=={tuple(r[:2]) for r in d['keys']}
        state = np.column_stack((d['context'][:, :-4], d['context'][:, -1]))
        match = np.column_stack((d['control'][:, :-4], d['control'][:, -1]))
        assert state.shape[1] == match.shape[1] + 10 + len(objects)
        results[phase] = dict(state=state, visual=np.stack([values[tuple(r[:2])] for r in d['keys']]),
                              actions=d['actions'], moving=d['moving'], target=d['target'], keys=d['keys'], control=match)
    return plan, results['train'], results['validation'], sources


def run(array):
    plan, train, test, sources = load_inputs(array)
    donors, distance = physical.matching(train,test)
    episodes = np.asarray([r[0] for r in train['keys']])
    forward = {}
    swapped = {}
    for name,(visual, source) in ARMS.items():
        cfg = dict(use_visual=visual, interaction_source=source)
        x,y = model.designs(train,test,train['actions'],test['actions'],**cfg)
        fit = model.fit_response(x, train['target'], episodes)
        forward[name] = model.predict(fit, y)
        _,alternative = model.designs(train,test,train['actions'],train['actions'][donors],**cfg)
        swapped[name] = model.predict(fit, alternative)
    controls = {}
    for reference in ('visual_additive','state_interaction'):
        controls[reference] = physical.score(test, dict(actual_actions=forward['visual_interaction'],state_only=forward[reference],
                                                        swapped_train_actions=swapped['visual_interaction']))
    diagnostic = physical.score(test,dict(forward,actual_actions=forward['visual_interaction'],state_only=forward['state_additive'],
                                        swapped_train_actions=swapped['visual_interaction']))
    dest = BASE/'verified.json'
    assert not dest.exists()
    write(dest,dict(utc=now(),plan=plan['identity_sha256'],array=array,usable_online_inputs=True,
                    controls=controls, diagnostic=diagnostic, sources=sources,
                    targets=test['target'].tolist(), windows=test['keys'], moving=test['moving'].tolist(),
                    matched_action_pose_distance=distance,
                    predictions={a:v.tolist() for a,v in forward.items()}, swapped={a:v.tolist() for a,v in swapped.items()},
                    policy_updates=0, new_rollouts=0))
    print(diagnostic, {name:r['moving']['contrast']['state_only'] for name,r in controls.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    cli.add_argument('--array')
    args = cli.parse_args()
    freeze() if args.freeze else run(args.array)
