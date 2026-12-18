"""Qualify the existing lossless codec on a real, cold, full-head GPU resume.

No retained updates, new policy model, rollout, shared checkpoint or format
adoption. A node-local codec staging file is removed by the existing job trap.
"""
import argparse
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def admission():
    import torch
    from v6.checkpoint import source_identity
    from native_kv_alignment_followup.state_digest import digest_state
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    old=read(PARENT/'inputs.json');source=Path(old['checkpoint'])
    assert source.stat().st_size==old['checkpoint_bytes'] and sha(source)==old['checkpoint_sha256']
    saved=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
    assert saved['step']==5000 and saved['sources']==source_identity()
    init=saved['initialization']
    assert init['mode']=='multilayer_baseline' and init['seed']==0
    assert str(torch.__version__)==init['torch_version']
    assert all(sha(ROOT/name)==expected for name,expected in init['dependency_sha256'].items())
    assert sum(t.numel() for t in saved['parameters'].values())==170728200
    assert all(t.dtype==torch.float32 for t in saved['parameters'].values())
    previous=read(PARENT/'CPU_7278803/summary.json')
    assert previous['all_parameter_optimizer_RNG_values_and_dtypes_exact']
    assert previous['original_sha256']==old['checkpoint_sha256']
    assert digest_state(dict(parameters=saved['parameters'],optimizer=saved['optimizer'],rng=saved['rng']))==previous['full_training_state_sha256']
    core=[ROOT/'alignment/v6'/name for name in saved['sources']]
    dependencies=[ROOT/name for name in init['dependency_sha256']]
    files=core+dependencies+[Path(__file__),HERE/'CPU.sbatch',HERE/'GPU.sbatch',
        ROOT/'alignment/checkpoint_codec_feasibility/codec.py',ROOT/'alignment/checkpoint_codec_feasibility/benchmark.py',
        ROOT/'alignment/native_kv_alignment_followup/state_digest.py',ROOT/'alignment/v84_head_fit/checkpoint.py',
        ROOT/'alignment/v143_spatial_grasp_policy/GPU_ENV.sh',ROOT/'alignment/v6/stage.py',
        PARENT/'CPU_7278803/summary.json',ROOT/'dataset_split_v3.json']
    plan=dict(status='CPU_admitted_GPU_not_run',CPU_job=os.environ['SLURM_JOB_ID'],
        utc=datetime.now(timezone.utc).isoformat(),checkpoint=str(source),checkpoint_sha256=old['checkpoint_sha256'],
        checkpoint_bytes=old['checkpoint_bytes'],initialization=init,
        original_full_training_state_sha256=previous['full_training_state_sha256'],
        train_window_index=0,probe_update_index=5000,physical_action_seed=81,
        expected_trainable_elements=170728200,
        scope='Raw original versus byteplane-gzip cold runtime/AdamW/RNG next update and actual physical actions. Exactly two discarded update calls; zero retained updates/new rollouts/shared assets. Legacy v6 architecture and LR, not current warm-head method.',
        sources={str(f.relative_to(ROOT)):sha(f) for f in set(files)})
    assert not (HERE/'plan.json').exists();write(HERE/'plan.json',plan)
    print('FULL_HEAD_GPU_CODEC_CPU_ADMITTED',plan['original_full_training_state_sha256'],flush=True)
    command=['sbatch','--parsable','--dependency=afterok:'+os.environ['SLURM_JOB_ID'],str(HERE/'GPU.sbatch')]
    process=subprocess.run(command,text=True,capture_output=True)
    if process.returncode:
        write(HERE/'GPU_submit_error.json',dict(command=command,stderr=process.stderr));raise RuntimeError(process.stderr)
    job=process.stdout.strip().split(';')[0];assert job.isdecimal()
    write(HERE/'submission.json',dict(CPU_job=os.environ['SLURM_JOB_ID'],GPU_job=job,status='submitted_not_run',retained_updates=0,new_rollouts=0))


def qualify():
    import numpy as np
    import torch
    from unittest.mock import patch
    from v6 import checkpoint
    from v6.data import Windows
    from v6.runtime import Runtime
    from v6.train import optimizer_for,update
    from v84_head_fit.checkpoint import cpu_copy
    from v34.verify_training import same_values
    from native_kv_alignment_followup.state_digest import digest_state
    from checkpoint_codec_feasibility.codec import encode,decode
    from checkpoint_codec_feasibility.benchmark import pack
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from native_kv_alignment_followup.common import done
    allocation=live_allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    plan=read(HERE/'plan.json');done(plan['CPU_job'])
    assert all(sha(ROOT/name)==expected for name,expected in plan['sources'].items())
    assert sha(plan['checkpoint'])==plan['checkpoint_sha256']
    job=os.environ['SLURM_JOB_ID'];out=HERE/('GPU_'+job);out.mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    started=perf_counter()
    original=torch.load(plan['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    before_cpu=digest_state(dict(parameters=original['parameters'],optimizer=original['optimizer'],rng=original['rng']))
    assert before_cpu==plan['original_full_training_state_sha256']
    node=Path('/tmp')/f'researcher_cosmos_{job}'
    assert read(node/'robot/verified_C0.json')['job_id']==job
    staging=node/'codec_qualification';staging.mkdir()
    codec_path=staging/'fullhead.byteplane.pt.gz'
    assert not codec_path.exists()
    torch.set_num_threads(2);tick=perf_counter()
    raw_bytes,encoded=pack(encode(original));encoding_seconds=perf_counter()-tick
    with codec_path.open('xb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
    encoded_sha=hashlib.sha256(encoded).hexdigest();assert sha(codec_path)==encoded_sha
    encoded_bytes=len(encoded);del encoded;gc.collect();torch.set_num_threads(8)
    def full_state(runtime,opt):
        return dict(parameters={name:value.detach().cpu().clone() for name,value in runtime.model.named_parameters() if value.requires_grad},
                    optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(checkpoint.rng()))
    def loss_fields(record):return {key:record[key] for key in ('step','sample','task_index','episode_index','action_loss','alignment_loss','video_loss','alignment_weight','grad_norm')}
    train=Windows('train');item=train.get(plan['train_window_index']);assert item['split']=='train'
    # Raw and codec arms use independent, fresh full runtimes on the same GPU.
    rows=[];raw_action=None;raw_next=None;raw_record=None
    for condition in ('original','codec_cold'):
        gc.collect();torch.cuda.empty_cache();tick=perf_counter()
        runtime=Runtime(out/condition,'multilayer_baseline',seed=0);opt=optimizer_for(runtime)
        assert runtime.initialization==plan['initialization'] and runtime.teacher is None
        if condition=='original':checkpoint.load(plan['checkpoint'],runtime,opt)
        else:
            class CodecTorch:
                def __getattr__(self,name):return getattr(torch,name)
                def load(self,path,**kwargs):
                    assert Path(path)==codec_path and kwargs==dict(map_location='cpu',weights_only=False)
                    with gzip.open(path,'rb') as stream:return decode(torch.load(stream,map_location='cpu',weights_only=False))
            # Execute the legacy production loader unchanged, replacing only its
            # serialization reader for this narrow node-local qualification.
            with patch.object(checkpoint,'torch',CodecTorch()):checkpoint.load(codec_path,runtime,opt)
        assert digest_state(full_state(runtime,opt))==before_cpu
        rng_before=checkpoint.rng();action=runtime.predict_action(item['current'],plan['physical_action_seed'])
        assert action.shape==(8,7) and np.isfinite(action).all()
        assert same_values(rng_before,checkpoint.rng())
        assert digest_state(full_state(runtime,opt))==before_cpu
        record=update(runtime,train,item,plan['probe_update_index'],opt,weight=.1)
        after=digest_state(full_state(runtime,opt));assert after!=before_cpu
        after_action=runtime.predict_action(item['current'],plan['physical_action_seed'])
        if condition=='original':
            raw_action=action.copy();raw_next=after;raw_record=loss_fields(record);raw_after_action=after_action.copy()
        else:
            np.testing.assert_array_equal(action,raw_action)
            np.testing.assert_array_equal(after_action,raw_after_action)
            assert after==raw_next and loss_fields(record)==raw_record
        row=dict(condition=condition,restored_full_parameters_AdamW_RNG_sha256=before_cpu,
            next_full_parameters_AdamW_RNG_sha256=after,loss_record=loss_fields(record),
            before_physical_action_sha256=hashlib.sha256(action.tobytes()).hexdigest(),
            after_physical_action_sha256=hashlib.sha256(after_action.tobytes()).hexdigest(),
            actual_probe_peak_allocated_bytes=record['peak_allocated_bytes'],elapsed_seconds=perf_counter()-tick,
            actual_updates=1,retained_updates=0)
        rows.append(row);write(out/f'{condition}.json',row)
        # Discard the update and verify restoration to original5000 before GC.
        checkpoint.load(plan['checkpoint'],runtime,opt)
        assert digest_state(full_state(runtime,opt))==before_cpu
        del runtime,opt;gc.collect();torch.cuda.empty_cache()
    assert sha(plan['checkpoint'])==plan['checkpoint_sha256']
    result=dict(status='completed_actual_full_head_codec_GPU_cold_next_update_exact',GPU_job=job,
        completed_utc=datetime.now(timezone.utc).isoformat(),allocation=allocation,
        total_qualification_seconds=perf_counter()-started,original_checkpoint=plan['checkpoint'],
        original_checkpoint_sha256_unchanged=plan['checkpoint_sha256'],trainable_elements=170728200,
        node_local_codec_bytes=encoded_bytes,node_local_codec_sha256=encoded_sha,
        node_local_raw_serialized_bytes=raw_bytes,encoding_seconds=encoding_seconds,
        fresh_runtime_codec_cold_restore=True,full_parameters_AdamW_RNG_next_update_exact=True,
        native_8_by_7_physical_actions_before_after_update_exact=True,rows=rows,
        actual_discarded_update_calls=2,retained_updates=0,new_rollouts=0,new_Shared_asset_bytes=0,
        current_training_checkpoint_format_changed=False,adopted_in_current_training=False,
        scope=plan['scope'],limitations='One legacy full-head checkpoint and fixed train window on one H100. Does not prove OOD gains, new native-head initialization, all pickle storage aliases, or capacity for multiple future checkpoints.')
    write(out/'summary.json',result);write(HERE/'GPU_COMPLETED.json',dict(GPU_job=job,summary=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    print('FULL_HEAD_CODEC_GPU_COLD_NEXT_UPDATE_EXACT',encoded_bytes,raw_next,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('admit','qualify'));args=parser.parse_args()
    try:{'admit':admission,'qualify':qualify}[args.stage]()
    except BaseException as error:
        write(HERE/'failures'/f'{os.environ.get("SLURM_JOB_ID","no_job")}_{args.stage}.json',dict(
            status='failed',type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),
            retained_updates=0,new_rollouts=0,current_training_modified=False))
        raise
