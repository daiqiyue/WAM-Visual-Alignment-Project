"""Clean-only feasibility of teacher-predicted absolute action-readout means.

No policy updates, Plus observations, simulator, or checkpoint writes. Store
only per-view means at the already registered current 8x8 sample locations.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
PRIOR = ROOT / 'alignment/policy_reference_alignment'
SHARED = Path('/path/to/shared')
ASSETS = SHARED / 'assets/cosmos_visual_alignment/absolute_kv_teacher_feasibility'
CAP, RESERVATION, OTHER = 400_000_000_000, 500_000_000, 512_000_000


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def du(path):
    return int(subprocess.check_output(['du', '-sx', '-B1', '--', str(path)], text=True).split()[0]) if Path(path).exists() else 0


@contextmanager
def admission():
    # Conservatively retain the remaining reservation of the live paired study.
    with (ROOT/'alignment/v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        actual, own = du(SHARED), du(ASSETS)
        current = du(SHARED/'assets/cosmos_visual_alignment/policy_reference_alignment')
        remaining_current = max(0, 1_000_000_000-current)
        projected = actual + max(0, RESERVATION-own) + remaining_current + OTHER
        assert own <= RESERVATION and projected <= CAP, (actual, own, projected, CAP)
        yield dict(actual_Shared_bytes=actual, own_bytes=own,
                   new_study_reservation=RESERVATION,
                   current_study_remaining_reservation=remaining_current,
                   other_reserved_bytes=OTHER, projected_bytes=projected, hard_cap=CAP)


def prepare():
    assert not (BASE/'plan.json').exists()
    original = read(PRIOR/'training_plans/reference_control.json')
    manifest = read(ROOT/'dataset_split_v3.json')
    episodes = sorted([e for e in manifest['episodes'] if e['length'] >= 9],
                      key=lambda e: (e['task_index'], e['episode_index']))
    train = [e for e in episodes if e['split'] == 'train']
    val = [e for e in episodes if e['split'] == 'validation']
    assert len(train) == 308 and len(val) == 71
    samples = []
    for episode in train:
        for phase, fraction in enumerate((.25, .5, .75)):
            spec = dict(episode_index=episode['episode_index'],
                        frame=int((episode['length']-1)*fraction),
                        task_index=episode['task_index'], split='train')
            samples.append(dict(index=900000+len(samples), spec=spec, phase=phase))
    for index in original['validation_indices']:
        episode = val[index//2]
        spec = dict(episode_index=episode['episode_index'],
                    frame=int((episode['length']-1)*(.25 if index%2 == 0 else .75)),
                    task_index=episode['task_index'], split='validation')
        samples.append(dict(index=index, spec=spec, phase=index%2))
    assert len(samples) == 924+142
    assert len({(x['spec']['episode_index'],x['spec']['frame']) for x in samples}) == 1066
    # Noise repeats are a measurement, never additional independent examples.
    noise = []
    for task in range(10):
        noise.extend([i for i,x in enumerate(samples[:924]) if x['spec']['task_index']==task][:2])
    own_sources = [Path(__file__), BASE/'fit.py', BASE/'GPU.sbatch', BASE/'FIT_CPU.sbatch',
                   BASE/'CPU_math.json', ROOT/'dataset_split_v3.json', PRIOR/'training_plans/reference_control.json',
                   PRIOR/'loss_invariance/CPU_7291376/summary.json']
    sources = dict(original['sources'])
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in own_sources})
    for name, expected in sources.items():
        assert sha(ROOT/name) == expected, name
    validation_path = Path(original['initialization']['validation'])
    assert sha(validation_path) == original['initialization']['validation_sha256']
    with admission() as capacity:
        write(BASE/'capacity_at_preparation.json', capacity)
    plan = dict(utc=datetime.now(timezone.utc).isoformat(), checkpoint=original['initialization'],
        source_training_plan=str(PRIOR/'training_plans/reference_control.json'),
        common_validation=str(validation_path), common_validation_sha256=sha(validation_path),
        samples=samples, noise_repeat_ordinals=noise, readers=[4,5,6,7], fields=['k','v'],
        mapping='Existing native_fields, current T0, external/wrist, registered central 8x8 positions. Spatial mean is before centered_unit; not full 14x14 raster mean.',
        teacher='Existing frozen V-JEPA2 FP32 H100 causal current/past four-frame teacher and original train-only whitening. No Plus or real-future teacher input.',
        regression='Per-view task-centered ridge from teacher mean to actual K/V means. Five episode-level training folds; all phases of an episode stay in one fold. One shared ridge chosen by training CV only; independent142 windows/71episodes used once.',
        ridge_grid=[.001,.01,.1,1.,10.], fold_seed='absolute_kv_mean_episode_folds_v1',
        baselines=['training task mean', 'within-task shuffled teacher, same chosen ridge'],
        metrics=['held-out standardized MSE relative to training-task-mean baseline',
                 'per-reader/view/kind errors', 'per-episode win/loss',
                 'same-window alternate-future-noise sensitivity'],
        feasibility_gate='Both views beat task-mean validation baseline and correctly paired teacher beats shuffled-teacher fit. This permits consideration only, never automatic policy training or a robustness claim.',
        source_code_unchanged_for_live_policy_study=True, retained_policy_updates=0,
        new_rollouts=0, Plus_inputs=0, new_checkpoint_files=0, asset_ceiling=RESERVATION,
        sources=sources)
    plan['identity_sha256'] = digest(plan)
    write(BASE/'plan.json', plan)
    print('ABSOLUTE_KV_CLEAN_FEASIBILITY_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    p = read(BASE/'plan.json')
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==expected for name,expected in p['sources'].items())
    return p


def run():
    import numpy as np
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v6.data import Windows
    from v6.checkpoint import rng
    from v34.verify_training import same_values
    from native_kv_weight_followup.training import restore, state
    from native_kv_weight_followup.segments import checked as original_plan
    from native_kv_weight_followup.state_digest import digest_state
    from native_kv_weight_followup.update import CurrentTeacher, action_seed
    from v508_paired_visual_training_path.losses import capture
    from v97_temporal_correspondence.objective import native_fields
    from v67_arps.utils import fingerprint

    live_allocation()
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked(); job = os.environ['SLURM_JOB_ID']; out = BASE/('GPU_'+job)
    out.mkdir(); write(out/'plan_at_execution.json',p)
    runtime, opt = restore(out/'runtime', original_plan())
    assert runtime.teacher is None and runtime.video_offset == 0
    assert fingerprint(runtime.model)==p['checkpoint']['fingerprint']
    teacher = CurrentTeacher(); runtime.model.eval()
    initial_state = digest_state(state(runtime,opt))
    datasets = {s:Windows(s) for s in ('train','validation')}
    fixture=datasets['validation'].get(0)['current']
    physical_before=runtime.predict_action(fixture,81)
    assert physical_before.shape==(8,7) and np.isfinite(physical_before).all()
    old = read(p['common_validation']); assert sha(p['common_validation'])==p['common_validation_sha256']
    old_rows = {r['index']:r for r in old['windows']}
    xs, ys, noise, records = [], [], [], []

    @torch.no_grad()
    def extract(item,index,verify_hook=False,conditioning_index=None):
        before = rng()
        noise_index=index if conditioning_index is None else conditioning_index
        features,mapping = runtime.action_conditioning_pass(item['current'],100000+noise_index)
        assert not mapping['GT_future_in_condition'] and features[17].shape==(1,784,2048)
        assert mapping['camera_order']==['external','wrist']
        memories = runtime.memories(features,item['current'])
        if verify_hook:
            with action_seed(index): baseline = runtime.action_loss(memories,item)
        with action_seed(index), capture(runtime.model.action_model) as outputs:
            action = runtime.action_loss(memories,item)
        if verify_hook: assert torch.equal(action,baseline), 'Read-only hook changed action FM'
        assert set(outputs)=={(layer,kind) for layer in p['readers'] for kind in p['fields']}
        values = []
        for layer in p['readers']:
            kinds = []
            for kind in p['fields']:
                tensor = outputs[layer,kind]
                assert tensor.shape[:2]==(4,784)
                assert all(torch.equal(tensor[0],t) for t in tensor[1:])
                kinds.append(native_fields(tensor[:1])[:,0].mean(-2)[0].cpu().numpy())
            values.append(np.stack(kinds,axis=1))  # [view,kind,channel]
        value = np.stack(values)  # [reader,view,kind,channel]
        assert np.isfinite(value).all() and value.dtype==np.float32
        assert runtime.model.action_model._memories is None and same_values(before,rng())
        return value,float(action)

    with (out/'progress.jsonl').open('x', buffering=1) as progress:
        for ordinal,sample in enumerate(p['samples']):
            spec=sample['spec']; ds=datasets[spec['split']]; item=ds.at(spec)
            target=teacher.current(item,ds)
            assert not target.requires_grad and target.shape==(1,2,64,1024)
            x=target.mean(-2)[0].float().cpu().numpy()
            y,action=extract(item,sample['index'],verify_hook=ordinal in (0,924))
            if spec['split']=='validation':
                previous=old_rows[sample['index']]
                assert previous['key']==item['key'] and previous['episode']==spec['episode_index']
                assert action==previous['action_fm'], ('Original C0 validation changed',sample['index'],action,previous['action_fm'])
            xs.append(x); ys.append(y)
            if ordinal in p['noise_repeat_ordinals']:
                alternate,_=extract(item,sample['index'],conditioning_index=sample['index']+10_000_000)
                noise.append(dict(ordinal=ordinal,action_seed_fixed=True,
                    conditioning_noise_index=sample['index']+10_000_000,
                    mean_squared_difference=float(np.mean((alternate-y)**2))))
                # Only reduced readouts, never all spatial hidden states.
                noise[-1]['by_reader_view_kind']=np.mean((alternate-y)**2,axis=-1).tolist()
            record=dict(ordinal=ordinal,index=sample['index'],spec=spec,key=item['key'],
                        teacher_clip=list(teacher.original.timeline.causal_clip(spec['frame'],ds.episode(spec['episode_index'])[0].shape[0])),
                        action_fm=action,C0_old_validation_exact=spec['split']=='validation')
            records.append(record);progress.write(json.dumps(record)+'\n')
            if (ordinal+1)%50==0:print('ABSOLUTE_KV_CLEAN_MEANS',ordinal+1,len(p['samples']),flush=True)
    np.testing.assert_array_equal(physical_before,runtime.predict_action(fixture,81))
    assert digest_state(state(runtime,opt))==initial_state
    assert runtime.teacher is None and not any(v.requires_grad for v in teacher.original.model.parameters())
    x,y=np.stack(xs),np.stack(ys)
    assert x.shape==(1066,2,1024) and y.shape[:4]==(1066,4,2,2)
    local=Path(os.environ['DIT4DIT_ROBOT_DIR']).parent/'absolute_kv_means.npz'
    np.savez_compressed(local,teacher_mean=x,native_mean=y)
    assert local.stat().st_size <= RESERVATION
    with admission() as capacity:
        write(out/'capacity_before_asset.json',capacity)
        ASSETS.mkdir(parents=True,exist_ok=True)
        final=ASSETS/('GPU_'+job+'_means.npz');temp=final.with_suffix('.npz.partial')
        assert not final.exists() and not temp.exists()
        shutil.copyfile(local,temp);assert sha(temp)==sha(local);temp.replace(final)
        assert du(ASSETS)<=RESERVATION and du(SHARED)<=CAP
    result=dict(status='completed_frozen_clean_means_extraction',GPU_job=job,plan=p['identity_sha256'],
        feature_asset=dict(path=str(final),bytes=final.stat().st_size,sha256=sha(final)),
        teacher_shape=list(x.shape),native_shape=list(y.shape),windows=records,
        independent_train_episodes=308,independent_validation_episodes=71,
        noise_repeats=noise,noise_repeats_are_not_independent_examples=True,
        C0_all142_validation_action_FM_exact=True,read_only_hooks_exact=True,
        physical_action_before_after_bitwise_equal=True,
        full_trainable_optimizer_RNG_unchanged=True,teacher_in_actor=False,
        teacher_cost=teacher.cost(),retained_policy_updates=0,new_rollouts=0,Plus_inputs=0)
    write(out/'completed.json',result)
    write(BASE/'GPU_COMPLETED.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    print('ABSOLUTE_KV_CLEAN_EXTRACTION_COMPLETED',job,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    {'prepare':prepare,'run':run}[parser.parse_args().stage]()
