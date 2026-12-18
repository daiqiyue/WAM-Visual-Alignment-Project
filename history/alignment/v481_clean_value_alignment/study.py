"""Evaluate a clean-only image-spectrum reference through isolated action visual values."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v429_phase_preserving_spectrum import held_actions as spectrum_held, spectrum
from v479_action_key_value import diagnose as split


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
BASE = split.ROOT / 'verified.json'
ARMS = ('native', 'keys_only', 'values_only', 'both')
BRANCHES = (('to_k',), ('to_v',), ('to_k','to_v'))
read, regional, upstream = split.read, split.regional, split.upstream


def freeze():
    assert not PLAN.exists()
    torch.set_num_threads(1)
    split.fixture()
    spectrum.fixture()
    earlier = read(BASE)
    proof = split.checked()
    assert earlier['plan'] == proof['identity_sha256'] and earlier['privileged_diagnostic']
    assert len(earlier['rows']) == 80
    assert all(sha(path) == h for path,h in earlier['sources'].items())
    # This rule only decides whether a key/value comparison is worth testing.
    late = earlier['metrics']['16_common_failures']['modes']
    assert late['values']['mean_xyz_rms'] < late['keys']['mean_xyz_rms'] < late['native']['mean_xyz_rms']
    fit = spectrum.Operator().fit
    train = {episode for task in fit['task_bank'].values() for kind in ('fit_ids','calibration_ids') for episode in task[kind]}
    held = {episode for task in fit['task_bank'].values() for episode in task['held_ids']}
    assert len(train) == 308 and len(held) == 71 and not train & held
    held_proof = read(spectrum.BASE / 'held_actions_verified.json')
    assert sha(held_proof['source']) == held_proof['source_sha256'] and len(held_proof['rows']) == 142
    core = (Path(__file__), ROOT/'GPU.sbatch', ROOT/'CPU.sbatch', BASE, split.PLAN, Path(split.__file__),
            spectrum.FIT, Path(spectrum.__file__), Path(spectrum_held.__file__), spectrum.BASE/'held_actions_verified.json',
            Path(held_proof['source']), upstream.parent.OLD_ACTIONS)
    plan = dict(sources={str(path):sha(path) for path in core},
                cases=proof['parts'], leads=proof['leads'], checkpoint=proof['checkpoint'], hard_cases=proof['hard_cases'],
                pairs=proof['pairs'], archived_render=proof['archive_render'], snapshot=proof['snapshot'], renderer=proof['renderer'],
                held_source=held_proof['source'], arms=ARMS, candidate='values_only',
                operator='Same v429 mask and thresholds fitted only to 308 original clean episodes. Both current views.',
                deployment='Original current observation drives native. Spectrum-corrected current RGB separately produces substitute current visual values. No future slot changed.',
                comparison='Same observation, seed and current replacement mask for K-only, V-only and both.',
                gate='V-only late common-failure mean XYZ improves >=5%, early common-failure mean XYZ grows <=1%, late gripper disagreement does not grow, held first-four MAE grows <=1%.',
                optimizer_updates=0, plus_fit_inputs=0, scored_rollouts=0, formal_holdout_accessed=False)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('CLEAN_VALUE_ALIGNMENT_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(path) == expected for path,expected in plan['sources'].items())
    return plan


def forward(runtime, current, seed, operator):
    """Use native keys and original future slots in the values-only path."""
    alternate, activation = spectrum_held.annotate(current, operator)
    raw = regional.memory(runtime, current, seed)
    native = regional.action(runtime, current, seed, raw)
    changed = (not np.array_equal(alternate.image, current.image), not np.array_equal(alternate.wrist_image, current.wrist_image))
    if not any(changed):
        return dict.fromkeys(ARMS, native.tolist()), dict(changed=changed, activation=activation, hooks=[0,0,0])
    clean_reference = regional.memory(runtime, alternate, seed)
    mixed = regional.swap(clean_reference, raw, upstream.INDICES['current_both'])
    assert all(torch.equal(a[:,392:], b[:,392:]) for a,b in zip(raw,mixed,strict=True))
    layers = runtime.model.action_model.native.model.transformer_blocks
    blocks = [layers[2*i].attn1 for i in range(8)]
    actions, counts = {'native':native.tolist()}, []
    for arm, paths in zip(ARMS[1:], BRANCHES, strict=True):
        with split.substitute(blocks, raw, mixed, paths) as routes:
            commands = regional.action(runtime, current, seed, raw)
        assert routes == [(layer,path) for layer in range(8) for path in paths] * 4
        counts.append(len(routes))
        actions[arm] = commands.tolist()
    return actions, dict(changed=changed, activation=activation, hooks=counts)


def render(part, suite, scratch):
    checked()
    with patch.object(split,'ROOT',ROOT):
        split.render(part, suite, scratch)


def background(runtime, operator, part, out):
    from wrappers.models import CurrentObservation

    p = checked()
    previous = split.checked()
    _, _, starts, archive = upstream.replay.inputs(p['snapshot'])
    anchors = read(upstream.parent.OLD_ACTIONS)['rows']
    rows = []
    with TemporaryDirectory(dir='/tmp', prefix='researcher_clean_value_alignment_') as temp:
        scratch = Path(temp)
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-u','-m','v481_clean_value_alignment.study','render',
                            part,suite,str(scratch)], check=True)
        receipts={str(path):sha(path) for suite in ('clean','plus') for path in (out/suite).glob('*.json')
                  if path.stem in p['archived_render']}
        assert len(receipts)==30 and all(previous['sources'][p['archived_render'][Path(path).stem]] == h for path,h in receipts.items())
        for case in p['cases'][part]:
            parent = p['pairs'][case]
            instruction = starts['cases'][case]['actual']['instruction']
            assert instruction == starts['cases'][parent]['actual']['instruction']
            with (np.load(scratch/f'{parent}.npz',allow_pickle=False) as a,
                  np.load(scratch/f'{case}.npz',allow_pickle=False) as b):
                for lead in p['leads']:
                    target = anchors[f'{case}:{lead}']
                    regional.check_pair((a,b),out,parent,case,lead,target,p,archive)
                    observation = CurrentObservation(*(b[f'{lead}_{t}'] for t in ('image','wrist','pose')), instruction)
                    commands, note = forward(runtime,observation,target['seed'],operator)
                    assert commands['native'] == target['blocks']['ood']
                    rows.append(dict(case=case, lead=lead, task=target['task'],seed=target['seed'],physics=target['exact_physics'],
                                     commands=commands, evidence=note))
            if len(rows)%10==0:
                print('CLEAN_VALUE_BACKGROUND_STATES',part,len(rows),flush=True)
    assert len(rows)==40
    return rows, receipts


def validation(runtime, operator, p):
    from v6.data import Windows
    from v124_future_noise_medoid.consensus import normalized_actions

    ds = Windows('validation')
    prior = read(p['held_source'])['rows']
    assert len(ds.episodes)==71 and len(prior)==142
    results = []
    for idx, original in enumerate(prior):
        item = ds.get(idx)
        episode, frame = item['episode_index'], item['current_index']
        seed = 246000 + 2000*episode + frame
        assert (episode,frame,seed)==tuple(original[k] for k in ('episode','frame','seed'))
        actions, note = forward(runtime,item['current'],seed,operator)
        normalized = {name:normalized_actions(np.asarray(commands),runtime.adapter.stats).tolist()
                      for name,commands in actions.items()}
        assert normalized['native']==original['evaluations'][0]
        assert bool(any(note['changed']))==original['modified']
        results.append(dict(episode=episode,frame=frame,seed=seed,normalized=normalized,evidence=note))
        if len(results)%40==0:
            print('CLEAN_VALUE_HELD',len(results),flush=True)
    return results


@torch.no_grad()
def run(part):
    from v259_gallery_attention import probe as gallery
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    p=checked()
    out=ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    spec=gallery.checked()
    point=spec['source_checkpoint']
    runtime=regional.restored(out,p,point,spec)
    fingerprint=FrozenCheckpointFingerprint()
    before=fingerprint(runtime.model)
    assert before==point['fingerprint']
    runtime.model.requires_grad_(False)
    operator=spectrum.Operator()
    if part=='held':
        rows, receipts=validation(runtime,operator,p),{}
    else:
        rows, receipts=background(runtime,operator,part,out)
    assert fingerprint(runtime.model)==before
    write(out/'completed.json',dict(part=part,plan=p['identity_sha256'],rows=rows,render_receipts=receipts,
                                   optimizer_updates=0,scored_rollouts=0,fingerprint=before))


def audit(jobs):
    p=checked()
    packets, sources={},{}
    for part,job in zip(('0','1','held'),jobs,strict=True):
        slurm_done(job)
        path=ROOT/f'GPU_{job}/completed.json'
        packet=read(path)
        assert packet['part']==part and packet['plan']==p['identity_sha256']
        assert packet['optimizer_updates']==packet['scored_rollouts']==0
        sources[str(path)]=sha(path)
        packets[part]=packet
    train_free=read(upstream.parent.OLD_ACTIONS)['rows']
    background_rows={}
    renderer_sources=split.checked()['sources']
    for part in ('0','1'):
        packet=packets[part]
        feature_check=packet['render_receipts']
        assert len(feature_check)==30 and all(sha(path)==h==renderer_sources[p['archived_render'][Path(path).stem]]
                                             for path,h in feature_check.items())
        assert {(r['case'],r['lead']) for r in packet['rows']}=={(c,lead) for c in p['cases'][part] for lead in p['leads']}
        for row in packet['rows']:
            key=f"{row['case']}:{row['lead']}"
            old=train_free[key]
            assert row['physics']==old['exact_physics'] and row['seed']==old['seed']
            assert row['commands']['native']==old['blocks']['ood']
            active=any(row['evidence']['changed'])
            assert row['evidence']['hooks']==([32,32,64] if active else [0,0,0])
            clean=np.asarray(old['blocks']['clean'])
            background_rows[key]=dict(case=row['case'],lead=row['lead'],changed=active,
                                      metrics={name:split.action_metrics(commands,clean) for name,commands in row['commands'].items()})
    assert len(background_rows)==80
    roster=read(p['held_source'])['rows']
    held_rows=[]
    for row, old in zip(packets['held']['rows'],roster,strict=True):
        assert tuple(row[k] for k in ('episode','frame','seed'))==tuple(old[k] for k in ('episode','frame','seed'))
        assert row['normalized']['native']==old['evaluations'][0] and bool(any(row['evidence']['changed']))==old['modified']
        goal=np.asarray(old['target'])[:4,:6]
        mask=np.asarray(old['action_mask'],dtype=bool)[:4,:6]
        held_rows.append({name:float(abs(np.asarray(actions)[:4,:6]-goal)[mask].mean()) for name,actions in row['normalized'].items()})
    held={name:float(np.mean([r[name] for r in held_rows])) for name in ARMS}
    result={}
    for lead in p['leads']:
        for group in ('all','hard'):
            rows=[r for r in background_rows.values() if r['lead']==lead and (group=='all' or r['case'] in p['hard_cases'])]
            result[f'{lead}_{group}']={name:dict(xyz=float(np.mean([r['metrics'][name]['xyz_rms'] for r in rows])),
                rotation=float(np.mean([r['metrics'][name]['rotation_rms'] for r in rows])),
                grip=sum(r['metrics'][name]['gripper_disagreement'] for r in rows)) for name in ARMS}
    later, earlier=result['16_hard'],result['32_hard']
    eligible=(later['values_only']['xyz'] <= .95*later['native']['xyz']
              and earlier['values_only']['xyz'] <= 1.01*earlier['native']['xyz']
              and later['values_only']['grip'] <= later['native']['grip']
              and held['values_only'] <= 1.01*held['native'])
    target=ROOT/'verified.json'
    assert not target.exists()
    write(target,dict(plan=p['identity_sha256'],sources=sources,states=background_rows,matched_background=result,
                      held_clean_142_first4_mae=held,eligible_for_clean_rollout=eligible,optimizer_updates=0,scored_rollouts=0))
    print('CLEAN_VALUE_ALIGNMENT_VERIFIED',result,held,'eligible',eligible,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest='mode',required=True)
    commands.add_parser('freeze')
    commands.add_parser('run').add_argument('part',choices=('0','1','held'))
    r=commands.add_parser('render')
    r.add_argument('part',choices=('0','1'))
    r.add_argument('suite',choices=('clean','plus'))
    r.add_argument('scratch')
    commands.add_parser('audit').add_argument('jobs',nargs=3)
    args=vars(cli.parse_args())
    {'freeze':freeze,'run':run,'render':render,'audit':audit}[args.pop('mode')](**args)
