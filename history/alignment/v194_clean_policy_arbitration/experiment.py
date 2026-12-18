"""Freeze the clean protocol and obtain native action draws from each checkpoint."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import random
from types import MethodType

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write

from .selection import ARMS


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SPLIT = ROOT / 'dataset_split_v3.json'
ALIGNMENT = BASE.parent
WRIST = ALIGNMENT / 'v129_motion_correspondence/development'
MOTION = ALIGNMENT / 'v173_full_motion_alignment/development'
VIDEO_OFFSET = 1_000_003


def read(path):
    return json.loads(Path(path).read_text())


def first_action(shard):
    from v166_clean_object_motion_readout.probe import slurm_done

    packet = read(shard)
    slurm_done(packet['job'])
    row = packet['rows'][0]
    assert row['case_id'] == 'clean_t00_i07' and row['suite'] == 'clean'
    metadata = Path(row['metadata'])
    assert sha(metadata) == row['metadata_sha256']
    trace = metadata.with_name('action_trace.jsonl')
    with trace.open() as stream:
        first = json.loads(next(stream))
    assert first['chunk'] == 0 and first['all_finite'] and first['shape'] == [8,7]
    return first['action_sha256'], first['video_seed'], row['checkpoint_sha256'], trace


def freeze():
    from v124_future_noise_medoid import screen
    from v129_motion_correspondence import development as wrist
    from v173_full_motion_alignment import production as motion
    from v107_action_key_main.common import BASE as CONTROL
    from v6.data import Windows

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    native_eval, _ = wrist.checked()
    motion_eval = read(MOTION/'plan.json')
    assert motion_eval['point']['full_restore_exact'] and motion_eval['point']['step'] == native_eval['steps'] == 10_000
    assert motion_eval['control_10k'] == native_eval['models']['matched_native']['receipt']['sha256']
    assert motion_eval['clean_fixture'] == native_eval['fixture']
    assert all(sha(f) == h for f,h in motion_eval['sources'].items())
    motion_training = motion.checked()
    assert wrist.training_plan()['clean_train_only'] and motion_training['original_clean_only']
    assert motion_training['control']['receipt']['sha256'] == motion_eval['control_10k']
    arms = dict(native=native_eval['models']['matched_native'], wrist=native_eval['models']['correspondence'],
                motion={k:v for k,v in motion_eval['point'].items() if k in ('receipt','fingerprint')})
    inputs = [Path(__file__), BASE/'selection.py', BASE/'audit.py', BASE/'PROBE_GPU.sbatch', BASE/'AUDIT_CPU.sbatch',
              SPLIT, screen.PLAN, WRIST/'plan.json', MOTION/'plan.json', motion.PLAN, CONTROL/'plan.json']
    proofs = (WRIST/'matched_native/verified_shard0.json', WRIST/'correspondence/verified_shard0.json', MOTION/'verified_shard0.json')
    for name, proof in zip(ARMS, proofs, strict=True):
        expected, seed, model_hash, trace = first_action(proof)
        model = arms[name]
        assert model['receipt']['sha256'] == model_hash == sha(model['receipt']['path'])
        assert seed == native_eval['fixture']['video_seed']
        model['clean_fixture_action_sha256'] = expected
        inputs.extend((proof,trace))
    split = read(SPLIT)
    training = [dict(episode_index=row['episode_index'], frame=int((row['length']-1)*q), task_index=row['task_index'], split='train')
                for row in sorted(split['episodes'],key=lambda r:r['episode_index']) if row['split']=='train' for q in (.25,.75)]
    eval_data = Windows('validation')
    validation = [eval_data.spec(index) for index in screen.checked()['validation_indices']]
    assert len(training) == 616 and len(validation) == 142
    assert len({r['episode_index'] for r in training}) == 308 and len({r['episode_index'] for r in validation}) == 71
    assert not {r['episode_index'] for r in training} & {r['episode_index'] for r in validation}
    p = dict(utc=now(), models=arms, order=list(ARMS), step=10_000, clean_only=True, fixture=native_eval['fixture'],
             phases=dict(train=training, validation=validation), offset=VIDEO_OFFSET,
             clean_continuous_margin=.98, source_sha256={str(path):sha(path) for path in inputs})
    p['identity_sha256'] = digest(p)
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['clean_only'] and p['offset']==VIDEO_OFFSET and p['order']==list(ARMS)
    assert all(sha(f)==h for f,h in p['source_sha256'].items())
    return p


def frozen_fingerprint(model, names):
    import torch

    assert names and not any(parameter.requires_grad for parameter in model.parameters())
    sha256 = hashlib.sha256()
    observed = []
    for name, parameter in model.named_parameters():
        if name in names:
            sha256.update(name.encode())
            sha256.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            observed.append(name)
    assert set(observed) == names
    return sha256.hexdigest()


def restore(p, arm, directory):
    import torch
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v98_native_relation_qualification.runtime import Runtime
    from v104_action_key_runtime.runtime import Runtime as ControlRuntime
    from v107_action_key_main.common import plan as control
    from v124_future_noise_medoid import screen
    from v129_motion_correspondence.development import training_plan
    from v173_full_motion_alignment import production as motion
    from v121_adapter_interpolation.evaluate_gpu import fixture_current

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if arm == 'native':
        rt, origin = ControlRuntime(directory,'none',inference=True), control()
    elif arm == 'wrist':
        rt, origin = Runtime(directory,'none',inference=True), training_plan()
    else:
        rt, origin = screen.restore(directory,screen.checked()), motion.checked()
    receipt = p['models'][arm]
    record = load(receipt['receipt'],rt,origin)
    assert record['step']==p['step'] and fingerprint(rt.model)==receipt['fingerprint']
    assert rt.teacher is None
    del record
    rt.arbitration_parameters = {name for name, parameter in rt.model.named_parameters() if parameter.requires_grad}
    rt.model.eval().requires_grad_(False)
    assert frozen_fingerprint(rt.model,rt.arbitration_parameters)==receipt['fingerprint']
    fixture = p['fixture']
    original = fixture_current(fixture)
    seed = fixture['video_seed']
    action = rt.predict_action(original,seed)
    assert screen.action_sha(action)==receipt['clean_fixture_action_sha256']
    assert rt.model.action_model.routing_trace == list(range(8))*4
    previous = rt.action_conditioning_pass
    rt.arbitration_video_offset = 0

    def shifted(self,current,seed,layers=None):
        return previous(current,seed+self.arbitration_video_offset,layers)

    rt.action_conditioning_pass = MethodType(shifted,rt)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    assert np.array_equal(draw(rt,original,seed)[0],action)
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    return rt


def draw(runtime, observation, seed):
    chunks = []
    assert runtime.arbitration_video_offset == 0
    try:
        for offset in (0, VIDEO_OFFSET):
            runtime.arbitration_video_offset = offset
            chunks.append(runtime.predict_action(observation,seed))
    finally:
        runtime.arbitration_video_offset = 0
    assert np.shape(chunks)==(2,8,7) and np.isfinite(chunks).all()
    return np.stack(chunks)


def run():
    import torch
    from v6.data import Windows
    from v124_future_noise_medoid.consensus import normalized_actions

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    arm=ARMS[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}_{arm}'
    out.mkdir()
    rt=restore(p,arm,out/'runtime')
    write(out/'initial_readback.json',dict(utc=now(),job=job,arm=arm,plan=p['identity_sha256'],
          checkpoint=p['models'][arm]['receipt']['sha256'],named_weight_digest=p['models'][arm]['fingerprint'],
          named_weight_count=len(rt.arbitration_parameters),first_clean_action_exact=True,
          global_rng_unchanged=True,all_parameters_frozen=True,policy_updates=0,new_rollouts=0))
    records={}
    for split, samples in p['phases'].items():
        ds=Windows(split)
        commands, states, targets, masks, ids = [], [], [], [], []
        for index, window in enumerate(samples):
            item=ds.at(window)
            assert item['split']==split and item['current_index']==window['frame']
            seed=194000+10000*window['episode_index']+window['frame']
            physical=draw(rt,item['current'],seed)
            commands.append(normalized_actions(physical,rt.adapter.stats))
            states.append(item['current'].proprio)
            targets.append(item['actions'][:,:6]); masks.append(item['action_mask'][:,:6])
            ids.append(item['key'])
            if (index+1)%50==0 or index+1==len(samples):
                print(arm,split,index+1,len(samples),flush=True)
        arrays=dict(commands=commands,states=states,targets=targets,masks=masks,ids=ids)
        path=out/f'{split}.npz'
        np.savez_compressed(path,**{k:np.asarray(value) for k,value in arrays.items()})
        records[split]=dict(path=str(path),sha256=sha(path),windows=len(samples))
    assert frozen_fingerprint(rt.model,rt.arbitration_parameters)==p['models'][arm]['fingerprint'] and rt.teacher is None
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],arm=arm,plan=p['identity_sha256'],
          checkpoint=p['models'][arm]['receipt']['sha256'],fixed_clean_draws=records,
          policy_updates=0,new_rollouts=0,first_clean_action_exact=True,weights_unchanged=True))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true')
    freeze() if parser.parse_args().freeze else run()
