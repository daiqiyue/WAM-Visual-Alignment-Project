"""Real GPU qualification and fixed-budget native K/V alignment continuation."""

import gc
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v83_policy_head_integration.checkpoint import named_trainables
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.runtime import optimizer
from v124_future_noise_medoid import screen
from v259_gallery_attention import probe as gallery

from .common import (ARMS, ASSETS, BASE, ROOT, START, QUALIFY, UPDATES,
                     checked, done, read, sha, snapshot, storage_room, write)
from .update import CurrentTeacher, action_seed, action_and_alignment, update


def state(runtime, opt):
    return dict(parameters={n:p.detach().cpu().clone() for n,p in named_trainables(runtime).items()},
                optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng()))


def restore(out, p):
    runtime = screen.restore(out, screen.checked())
    opt = optimizer(runtime)
    parent = p['initialization']
    assert load(parent['receipt'],runtime,read(p['parent_checkpoint_plan']),opt)['step'] == START
    assert runtime.teacher is None and runtime.video_offset == 0
    assert fingerprint(runtime.model) == parent['fingerprint']
    return runtime, opt


def save_checked(path, runtime, opt, step, coverage, p):
    with storage_room() as capacity:
        write(path.parent/('capacity_before_'+path.name+'.json'),capacity)
        receipt = save(path,runtime,opt,step,coverage,p,include_optimizer=True)
        assert receipt['bytes'] <= 120_000_000
    return receipt


def validation(runtime, teacher, p, indices=None):
    from v124_future_noise_medoid.consensus import normalized_actions
    ds = Windows('validation')
    runtime.model.eval()
    rows = []
    selected = p['validation_indices'] if indices is None else indices
    with torch.no_grad():
        for index in selected:
            item = ds.get(index)
            target = teacher.current(item,ds) if teacher is not None and index in p['auxiliary_validation_indices'] else None
            features, mapping = runtime.action_conditioning_pass(item['current'],100000+index)
            assert not mapping['GT_future_in_condition']
            memories = runtime.memories(features,item['current'])
            with action_seed(index):
                action, auxiliary = action_and_alignment(runtime,memories,item,target)
            del memories, features, target
            commands = normalized_actions(runtime.predict_action(item['current'],168000+index),runtime.adapter.stats)
            delta = np.abs(commands[:,:6]-item['actions'][:,:6])
            mask = item['action_mask'][:,:6].astype(bool)
            rows.append(dict(index=index,key=item['key'],episode=item['episode_index'],
                             action_fm=float(action),auxiliary=float(auxiliary) if auxiliary is not None else None,
                             mae=float(delta[mask].mean()),first_four=float(delta[:4][mask[:4]].mean())))
    aux = [r['auxiliary'] for r in rows if r['auxiliary'] is not None]
    assert runtime.model.action_model._memories is None
    return dict(windows=rows, action_fm=mean(r['action_fm'] for r in rows),
                action_mae=mean(r['mae'] for r in rows),first_four=mean(r['first_four'] for r in rows),
                auxiliary=mean(aux) if aux else None,episodes=len({r['episode'] for r in rows}),
                auxiliary_windows=len(aux))


def qualify():
    p = checked()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    job = os.environ['SLURM_JOB_ID']
    out = BASE/'qualification'/('GPU_'+job)
    out.mkdir(parents=True)
    snapshot(out,p)
    old_rows = [__import__('json').loads(line) for line in Path(p['baseline_updates']).read_text().splitlines()]
    results = {}
    common_start = None
    for arm in ARMS:
        log = out/arm
        log.mkdir()
        runtime, opt = restore(log/'runtime',p)
        initial = fingerprint(runtime.model)
        common_start = common_start or initial
        assert initial == common_start
        teacher = CurrentTeacher() if arm == ARMS[1] else None
        weight = p['alignment_weight'] if teacher is not None else 0.
        data = Windows('train')
        before = runtime.predict_action(Windows('validation').get(0)['current'],81)
        assert before.shape == (8,7) and np.isfinite(before).all()
        rows, seconds = [], []
        with (log/'updates.jsonl').open('x',buffering=1) as stream:
            for ordinal,row in enumerate(p['schedule'][:QUALIFY]):
                tick = perf_counter()
                record = update(runtime,opt,data,row,weight,teacher,diagnostic=ordinal==0)
                torch.cuda.synchronize()
                seconds.append(perf_counter()-tick)
                if arm == ARMS[0]:
                    assert {k:record[k] for k in ('step','key','action','video')} == {
                        k:old_rows[ordinal][k] for k in ('step','key','action','video')}, ordinal
                rows.append(record)
                stream.write(__import__('json').dumps(record)+'\n')
                write(BASE/'qualification_status.json',dict(job=job,arm=arm,step=record['step'],status='running'))
                print('QUALIFIED_UPDATE',arm,record['step'],record['action'],record['auxiliary'],flush=True)
        assert fingerprint(runtime.model) != initial
        retained_coverage = data.coverage_report()
        receipt = save_checked(ASSETS/'qualification'/arm/'checkpoint_10016.pt.gz',runtime,opt,
                               START+QUALIFY,retained_coverage,p)
        checkpoint_state = state(runtime,opt)
        checkpoint_fingerprint = fingerprint(runtime.model)
        probe = p['schedule'][QUALIFY]
        first = update(runtime,opt,data,probe,weight,teacher)
        expected = state(runtime,opt)
        load(receipt,runtime,p,opt)
        second = update(runtime,opt,data,probe,weight,teacher)
        assert first == second and same_values(expected,state(runtime,opt))
        if arm == ARMS[0]:
            assert {k:first[k] for k in ('step','key','action','video')} == {
                k:old_rows[QUALIFY][k] for k in ('step','key','action','video')}
        load(receipt,runtime,p,opt)
        current = Windows('validation').get(0)['current']
        action = runtime.predict_action(current,81)
        assert runtime.model.action_model.routing_trace == list(range(8))*4
        assert runtime.model.action_model._memories is None and runtime.teacher is None
        assert same_values(checkpoint_state,state(runtime,opt))
        del runtime,opt
        gc.collect()
        torch.cuda.empty_cache()
        cold, cold_opt = restore(log/'cold_runtime',p)
        assert load(receipt,cold,p,cold_opt)['step'] == START+QUALIFY
        assert same_values(checkpoint_state,state(cold,cold_opt))
        np.testing.assert_array_equal(action,cold.predict_action(current,81))
        third = update(cold,cold_opt,Windows('train'),probe,weight,teacher)
        assert first == third and same_values(expected,state(cold,cold_opt))
        load(receipt,cold,p,cold_opt)
        score = validation(cold,teacher,p,p['qualification_validation_indices'])
        write(log/'validation_10016.json',score)
        result = dict(job=job,arm=arm,plan=p['identity_sha256'],initial_fingerprint=initial,
                      retained_new_updates=QUALIFY,actual_update_calls=QUALIFY+3,step=START+QUALIFY,
                      checkpoint=receipt,checkpoint_fingerprint=checkpoint_fingerprint,
                      coverage=retained_coverage,optimizer_rng_parameters_next_update_exact=True,
                      cold_restore_and_next_update_exact=True,physical_action_cold_restore_exact=True,
                      original_8_readers_4_sampling_steps=True,teacher_not_in_policy=True,
                      old_native_prefix_exact=(arm==ARMS[0]),validation=score,
                      first_update=rows[0],last_update=rows[-1],retained_update_seconds=seconds,
                      teacher_cost=teacher.cost() if teacher else None,
                      updates_path=str(log/'updates.jsonl'),updates_sha256=sha(log/'updates.jsonl'))
        write(log/'completed.json',result)
        results[arm] = result
        del cold,cold_opt,teacher,checkpoint_state,expected,data
        gc.collect()
        torch.cuda.empty_cache()
    write(out/'completed.json',dict(job=job,plan=p['identity_sha256'],results=results,
                                  same_common_initialization=True,new_rollouts=0))
    write(BASE/'qualification_gpu_completed.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    write(BASE/'qualification_status.json',dict(job=job,status='gpu_completed_cpu_audit_pending',new_rollouts=0))


def main_training():
    p = checked()
    audited = read(BASE/'qualification_verified.json')
    done(audited['audit_job'])
    assert audited['plan'] == p['identity_sha256'] and audited['both_arms_passed']
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ['SLURM_JOB_ID']
    out = BASE/'training'/('GPU_'+job)
    out.mkdir(parents=True)
    snapshot(out,p)
    runtime,opt = restore(out/'runtime',p)
    teacher = CurrentTeacher()
    initial = validation(runtime,teacher,p)
    write(out/'validation_10000.json',initial)
    point = audited['results'][ARMS[1]]
    saved = load(point['checkpoint'],runtime,p,opt)
    assert saved['step'] == START+QUALIFY and fingerprint(runtime.model) == point['checkpoint_fingerprint']
    data = Windows('train')
    data.coverage = set(saved['coverage']['windows'])
    data.episodes_used = set(saved['coverage']['episodes'])
    write(out/'validation_10016.json',validation(runtime,teacher,p))
    times = []
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        for ordinal,row in enumerate(p['schedule'][QUALIFY:],QUALIFY):
            tick = perf_counter()
            record = update(runtime,opt,data,row,p['alignment_weight'],teacher,diagnostic=ordinal==QUALIFY)
            torch.cuda.synchronize()
            duration = perf_counter()-tick
            times.append(duration)
            record['update_seconds'] = duration
            stream.write(__import__('json').dumps(record)+'\n')
            step = record['step']
            if step % 50 == 0:
                write(BASE/'training_status.json',dict(job=job,status='running',step=step,
                      retained_new_updates=step-START,latest_update=record,teacher_cost=teacher.cost()))
                print('JOINT_KV_ACTUAL_UPDATE',step,record['action'],record['auxiliary'],flush=True)
            if step in (11000,12500,15000):
                write(out/f'validation_{step}.json',validation(runtime,teacher,p))
    assert len(times) == UPDATES-QUALIFY and data.coverage_report()['unique_episodes'] == 308
    assert all(not param.requires_grad for param in teacher.original.model.parameters())
    receipt = save_checked(ASSETS/'training'/'checkpoint_15000.pt.gz',runtime,opt,START+UPDATES,data.coverage_report(),p)
    saved_state = state(runtime,opt)
    before_fingerprint = fingerprint(runtime.model)
    current = Windows('validation').get(0)['current']
    before_action = runtime.predict_action(current,81)
    load(receipt,runtime,p,opt)
    assert same_values(saved_state,state(runtime,opt))
    np.testing.assert_array_equal(before_action,runtime.predict_action(current,81))
    final = dict(job=job,plan=p['identity_sha256'],arm=ARMS[1],step=START+UPDATES,
                 newly_retained_updates_including_qualification=UPDATES,
                 main_actual_update_calls=len(times),checkpoint=receipt,fingerprint=before_fingerprint,
                 full_optimizer_rng_parameter_restore=True,physical_action_restore_exact=True,
                 coverage=data.coverage_report(),teacher_cost=teacher.cost(),new_rollouts=0,
                 matched_native_reference=p['matched_native_endpoint'],
                 update_seconds=times,updates_sha256=sha(out/'updates.jsonl'),
                 validation=str(out/'validation_15000.json'))
    write(out/'completed.json',final)
    write(BASE/'training_gpu_completed.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    write(BASE/'training_status.json',dict(job=job,status='gpu_completed_cpu_audit_pending',step=START+UPDATES))
