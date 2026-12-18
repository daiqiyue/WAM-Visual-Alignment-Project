"""At later replans, repeat the already fixed camera attention intervention."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from v33.common import allocation, digest, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v395_causal_sensor_history import probe as simulator
from v395_causal_sensor_history.action_readback import error
from v484_camera_reliability_attention import study as attention


ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'plan.json'
RESULT=attention.ROOT/'verified.json'
STEPS=(64,128)
ARMS=attention.ARMS
read=simulator.read


def freeze():
    assert not PLAN.exists()
    result, original=read(RESULT),attention.checked()
    assert result['plan']==original['identity_sha256'] and result['new_scored_rollouts']==0
    assert not result['eligible_for_clean_rollout']
    base, test, counter=(result['metrics'][name] for name in ARMS)
    assert test['xyz_rot'][0]<base['xyz_rot'][0]<counter['xyz_rot'][0]
    cases=simulator.checked()['cases']
    keys=sorted(cases)
    assert len(keys)==40 and min(r['steps'] for r in cases.values())>=max(STEPS)+8
    inputs=(Path(__file__),ROOT/'GPU.sbatch',ROOT/'CPU.sbatch', RESULT, attention.PLAN, Path(attention.__file__),
            simulator.PLAN, Path(simulator.__file__), attention.edges.CAL)
    p=dict(sources={str(path):sha(path) for path in inputs},cohorts=[keys[i::4] for i in range(4)],steps=STEPS,
           candidate='Unchanged v484 checkpoint, gains, controls, and clean-only edge bank. No tuning between stage tests.',
           primary='First-four physical XYZ RMS relative to same-state raw reference, both fixed late replans, cases equally weighted.',
           gate='Late average XYZ improves >=5% versus native, no step has increased mean XYZ, no extra late gripper errors, and better than opposite-camera control.',
           scope='Stage transfer on the same 40 exposed sensor trajectories. No generalization claim from these cases.',
           optimizer_updates=0,new_scored_rollouts=0,plus_fit_inputs=0)
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print('LATER_CAMERA_RELIABILITY_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    return p


def capture(p, part, output, temporary):
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    settings=simulator.checked()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH']=str(simulator.ROOT/'alignment/configs/libero_plus')
    sys.path.insert(0,str(simulator.PACKAGE))
    bind_egl_to_current_cuda(output/'binding')
    from libero.libero.envs import OffScreenRenderEnv, env_wrapper
    assert Path(env_wrapper.__file__).resolve()==simulator.VENDOR/'envs/env_wrapper.py'
    snapshots=[]
    with patch.object(simulator,'LEADS',tuple(p['steps'])):
        for case in p['cohorts'][part]:
            state=simulator.replay(OffScreenRenderEnv, settings['cases'][case], temporary)
            assert state['canonical_start'] and state['case']==case
            snapshots.append(state)
            print('LATER_CAMERA_REPLAY_CASE',part,case,len(snapshots),flush=True)
    return snapshots


def measure(runtime,p, snapshots):
    from wrappers.models import CurrentObservation

    rules=read(attention.edges.CAL)['rules']
    cases=simulator.checked()['cases']
    records=[]
    for row in snapshots:
        key=row['case']
        record=cases[key]
        assert sha(record['actions'])==row['archive_actions_sha256']
        assert sha(row['pixel_receipt'])==row['pixel_receipt_sha256']
        commands=np.load(record['actions'],allow_pickle=False)
        instruction=read(record['case']['canonical_start_reference'])['instruction']
        result=[]
        with np.load(row['pixel_receipt'],allow_pickle=False) as values:
            for step in p['steps']:
                seed=record['case']['spec']['policy_seed']+step//8
                raw,noisy,hand,pose=(values[f'{name}_{step}'] for name in ('raw','distorted','wrist','proprio'))
                observed=CurrentObservation(noisy,hand,pose,instruction)
                reference=runtime.predict_action(CurrentObservation(raw,hand,pose,instruction),seed)
                predictions,gain,calls=attention.predict(runtime,observed,seed,rules)
                actual=commands[step:step+8].copy()
                actual[:,6]=actual[:,6]<0
                np.testing.assert_array_equal(predictions['native'],actual)
                assert calls==([32,32] if gain else [0,0])
                result.append(dict(step=step,seed=seed,raw_sha256=array_hash(raw),noisy_sha256=array_hash(noisy),
                      wrist_sha256=array_hash(hand),proprio_sha256=array_hash(pose),gain=gain,
                      native_action_sha256=array_hash(actual),results={name:dict(xyz_rot=error(prediction,reference),
                        grip=int(np.count_nonzero(prediction[:4,6]!=reference[:4,6])))
                        for name,prediction in predictions.items()}))
        records.append(dict(case=key,task=row['task'],noise=row['noise'],canonical_start=True,
                            windows=result,archived_command_sha256=row['archive_actions_sha256']))
        if len(records)%5==0:
            print('LATER_CAMERA_ACTION_MEASURED',len(records),flush=True)
    return records


@torch.no_grad()
def run(part):
    from v390_directional_camera_attention import screen as native

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)
    p=checked()
    output=ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    with TemporaryDirectory(dir='/tmp',prefix='researcher_later_camera_') as directory:
        snapshots=capture(p,part,output,Path(directory))
        previous,gallery=native.checked(),native.gallery.checked()
        runtime=native.native.restored(output,previous,gallery['source_checkpoint'],gallery)
        stamp=native.FrozenCheckpointFingerprint()
        before=stamp(runtime.model)
        assert before==gallery['source_checkpoint']['fingerprint']
        runtime.model.eval().requires_grad_(False)
        rows=measure(runtime,p,snapshots)
        assert before==stamp(runtime.model)
    write(output/'completed.json',dict(part=part,plan=p['identity_sha256'],rows=rows,fingerprint=before,
                                       optimizer_updates=0,new_scored_rollouts=0,temporary_images_removed=True))


def audit(jobs):
    p=checked()
    sources,rows={},[]
    settings=simulator.checked()['cases']
    for part,job in enumerate(jobs):
        slurm_done(job)
        source=ROOT/f'GPU_{job}/completed.json'
        result=read(source)
        assert result['part']==part and result['plan']==p['identity_sha256'] and result['temporary_images_removed']
        assert result['optimizer_updates']==result['new_scored_rollouts']==0
        assert [r['case'] for r in result['rows']]==p['cohorts'][part]
        sources[str(source)]=sha(source)
        rows.extend(result['rows'])
    assert len({r['case'] for r in rows})==40
    for row in rows:
        case=settings[row['case']]
        commands=np.load(case['actions'],allow_pickle=False)
        assert row['canonical_start'] and sha(case['actions'])==case['actions_sha256']==row['archived_command_sha256']
        assert [w['step'] for w in row['windows']]==p['steps']
        for w in row['windows']:
            step=w['step']
            array=commands[step:step+8].copy()
            array[:,6]=array[:,6]<0
            assert w['seed']==case['case']['spec']['policy_seed']+step//8 and array_hash(array)==w['native_action_sha256']
    windows=[w for row in rows for w in row['windows']]
    reports={}
    for group in ('all',*[str(step) for step in p['steps']]):
        used=[w for w in windows if group=='all' or str(w['step'])==group]
        reports[group]={name:dict(xyz_rot=np.mean([w['results'][name]['xyz_rot'] for w in used],axis=0).tolist(),
                                  grip=sum(w['results'][name]['grip'] for w in used))
                        for name in ARMS}
    all_group=reports['all']
    a,b,c=(all_group[name] for name in ARMS)
    eligible=(b['xyz_rot'][0]<=.95*a['xyz_rot'][0] and b['grip']<=a['grip'] and b['xyz_rot'][0]<c['xyz_rot'][0]
              and all(reports[str(s)]['less_external']['xyz_rot'][0]<=reports[str(s)]['native']['xyz_rot'][0] for s in p['steps']))
    out=ROOT/'verified.json'
    assert not out.exists()
    write(out,dict(plan=p['identity_sha256'],sources=sources,stats=reports,rows=rows,
                   triggered_windows=sum(w['gain']>0 for w in windows),eligible_for_clean_rollout=eligible,
                   optimizer_updates=0,new_scored_rollouts=0,plus_fit_inputs=0))
    print('LATER_CAMERA_RELIABILITY_VERIFIED',reports,eligible,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('part',type=int,choices=range(4))
    stages.add_parser('audit').add_argument('jobs',nargs=4)
    args=vars(cli.parse_args())
    {'freeze':freeze,'run':run,'audit':audit}[args.pop('stage')](**args)
