"""Test a deployable sensor filter using only actual past policy observations."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import cv2
import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v395_causal_sensor_history import probe as history
from v396_structural_sensor_history.clean_action import REFERENCE as HELD
from v396_structural_sensor_history.study import FAMILIES

from . import filter as motion


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
CALIBRATION = ROOT / 'calibration.json'
SPLIT = history.ROOT / 'dataset_split_v3.json'
SENSOR = history.BASE / 'verified.json'
MONITOR = history.BASE / 'action_paired_verified_20261122.json'
STEPS = (16, 24, 32)
ARMS = ('native', 'unregistered', 'warped', 'clean_gated_warped')
CHOICE = ARMS[-1]
read = history.read


def split_case(archive):
    return archive['case']['spec']['policy_seed']


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1)
    motion.fixture()
    archived, receipt, held = history.checked(), read(SENSOR), read(HELD)
    assert receipt['plan'] == archived['identity_sha256'] and receipt['optimizer_updates'] == 0
    assert len(held['rows']) == 142 and held['no_plus_inputs'] and held['no_model_updates']
    split = read(SPLIT)
    train = [row for row in split['episodes'] if row['split'] == 'train']
    valid = [row for row in split['episodes'] if row['split'] == 'validation']
    assert len(train) == 308 and len(valid) == 71
    assert all(int((e['length']-1)*.25) >= 16 for e in train + valid)
    files = (Path(__file__), Path(motion.__file__), ROOT/'FIT.sbatch', ROOT/'GPU.sbatch', ROOT/'CPU.sbatch',
             history.PLAN, SENSOR, MONITOR, HELD, SPLIT, Path(history.__file__))
    snapshots = {}
    for row in receipt['rows']:
        original=archived['cases'][row['case']]
        start = Path(original['metadata']).with_name('first_current_before_guard.npz')
        assert sha(row['pixel_receipt']) == row['pixel_receipt_sha256']
        assert row['archive_actions_sha256'] == original['actions_sha256']
        snapshots[row['case']] = dict(step0=str(start),step0_sha256=sha(start),receipt=row)
    assert len(snapshots)==40
    keys=sorted(snapshots)
    plan=dict(sources={str(p):sha(p) for p in files}, data=split['repo_id'], fit_episodes=[e['episode_index'] for e in train],
              sensor_jobs={str(j):keys[j::2] for j in (0,1)}, captures=snapshots, steps=STEPS,
              lags=motion.FRAME_LAGS, candidate=CHOICE, arms=ARMS,
              calibration='For each original train task, 95th percentile (higher) of episode maximum robust correction magnitude plus 0.75 grayscale units, three fixed windows per episode.',
              gate='mean first-four sensor XYZ RMS improves >=5%; gripper disagreements do not grow; correction on >=8 sensor cases; held clean MAE grows <=3%.',
              interfaces='One external RGB and two preexisting earlier replanning observations, no change to wrist, state, action seed or environment wrapper.',
              no_policy_updates=True, no_plus_in_fit=True, scoring='Adjusted raw same-state RGB used only as diagnostic action and pixel reference.')
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print('COMPENSATED_SENSOR_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan=read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(p)==h for p,h in plan['sources'].items())
    return plan


def correct(frames, threshold):
    control, warped, score, coverage=motion.estimates(frames)
    raw=frames[-1]
    gated=warped if score > threshold else raw
    return dict(zip(ARMS,(raw,control,warped,gated),strict=True)), dict(score=score,threshold=threshold,supported_fraction=coverage)


def fit():
    import av

    assert not CALIBRATION.exists()
    cv2.setNumThreads(1)
    motion.fixture()
    plan=checked()
    entries={r['episode_index']:r for r in read(SPLIT)['episodes'] if r['split']=='train'}
    assert set(entries)==set(plan['fit_episodes']) and len(entries)==308

    def episode_work(episode):
        record=entries[episode]
        path=history.ROOT/'phase1/assets'/plan['data']/'videos/chunk-000/observation.images.image'/f'episode_{episode:06d}.mp4'
        windows=[int((record['length']-1)*f) for f in (.25,.5,.75)]
        needed={i-lag for i in windows for lag in motion.FRAME_LAGS}
        selected={}
        with av.open(str(path)) as stream:
            stream.streams.video[0].codec_context.thread_count=1
            for i, frame in enumerate(stream.decode(video=0)):
                if i in needed:
                    selected[i]=frame.to_ndarray(format='rgb24')
                if i==max(needed):
                    break
        assert set(selected)==needed
        examples=[]
        for frame in windows:
            _,_,magnitude,support=motion.estimates(tuple(selected[frame-lag] for lag in motion.FRAME_LAGS))
            examples.append(dict(frame=frame,score=magnitude,support=support))
        return dict(episode=episode,task=record['task_index'],video=str(path),sha256=sha(path),windows=examples,
                    instruction=record['instruction'])

    tasks=defaultdict(list)
    reports=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(episode_work,plan['fit_episodes']):
            reports.append(row)
            tasks[row['instruction']].append(max(w['score'] for w in row['windows']))
            if len(reports)%50==0:
                print('COMPENSATED_SENSOR_FIT_EPISODES',len(reports),flush=True)
    assert len(tasks)==10 and len(reports)==308
    thresholds={key:float(np.quantile(values,.95,method='higher')+.75) for key,values in tasks.items()}
    write(CALIBRATION,dict(plan=plan['identity_sha256'],thresholds=thresholds,episodes=reports,
                           plus_fit_inputs=0,optimizer_updates=0,calibration_job=os.environ['SLURM_JOB_ID']))
    print('COMPENSATED_SENSOR_CALIBRATED',len(reports),sum(len(x['windows']) for x in reports),flush=True)


def observation_frames(arrays, start, step):
    result=[]
    for lag in motion.FRAME_LAGS:
        j=step-lag
        assert j in (0,8,16,24,32) and j<=step
        result.append(start if j==0 else arrays[f'distorted_{j}'])
    return tuple(result)


def score_sensor(runtime, cohort, settings, thresholds):
    from v33.evaluate import array_hash
    from wrappers.models import CurrentObservation
    from v395_causal_sensor_history.action_readback import error

    archive=history.checked()
    records=[]
    for key in settings['sensor_jobs'][cohort]:
        record=archive['cases'][key]
        capture=settings['captures'][key]
        previous=capture['receipt']
        assert sha(previous['pixel_receipt'])==previous['pixel_receipt_sha256']
        assert sha(capture['step0'])==capture['step0_sha256']
        assert sha(record['actions'])==record['actions_sha256']==previous['archive_actions_sha256']
        proof=read(record['case']['canonical_start_reference'])
        ins=proof['instruction']
        commands=np.load(record['actions'],allow_pickle=False)
        rows=[]
        with (np.load(previous['pixel_receipt'],allow_pickle=False) as pack,
              np.load(capture['step0'],allow_pickle=False) as start):
            first=start['image']
            assert array_hash(first)==proof['image_sha256'] and str(start['instruction'].item())==ins
            for step in settings['steps']:
                seed=split_case(record)+step//8
                raw, noisy, wrist, pose=(pack[f'{name}_{step}'] for name in ('raw','distorted','wrist','proprio'))
                frames=observation_frames(pack,first,step)
                assert np.array_equal(frames[-1],noisy)
                choices, note=correct(frames,thresholds[ins])

                def action(image):
                    return runtime.predict_action(CurrentObservation(image,wrist,pose,ins),seed)

                base=action(noisy)
                expected=commands[step:step+8].copy()
                expected[:,6]=expected[:,6]<0
                np.testing.assert_array_equal(base,expected)
                matching=action(raw)
                results={}
                for arm in ARMS:
                    image=choices[arm]
                    active=not np.array_equal(image,noisy)
                    candidate=action(image) if active else base
                    results[arm]=dict(rgb_rmse=history.rmse(image,raw),error=error(candidate,matching),
                                      gripper_disagreement=int(np.count_nonzero(candidate[:4,6]!=matching[:4,6])),
                                      pixel_changed=active,action_changed=not np.array_equal(base,candidate))
                rows.append(dict(step=step,seed=seed,actions=results,diagnostic=note))
        records.append(dict(case=key,task=previous['task'],noise=previous['noise'],windows=rows))
        if len(records)%5==0:
            print('COMPENSATED_SENSOR_FIXED_CASES',cohort,len(records),flush=True)
    return records


def score_held(runtime, thresholds):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses

    data=Windows('validation')
    old=read(HELD)['rows']
    assert len(old)==142 and len(data.episodes)==71
    results=[]
    for row in old:
        item=data.get(row['index'])
        current=item['current']
        frame=item['current_index']
        _,frames=data.episode(item['episode_index'])
        window=tuple(frames['image'][frame-lag] for lag in motion.FRAME_LAGS)
        assert frame>=16 and np.array_equal(current.image,window[-1]) and row['episode']==item['episode_index']
        variants, diagnostic=correct(window,thresholds[current.instruction])
        seed=168000+row['index']
        reference=runtime.predict_action(current,seed)
        scores={}
        for arm in ARMS:
            image=variants[arm]
            changed=not np.array_equal(image,current.image)
            obs=type(current)(image,current.wrist_image,current.proprio,current.instruction)
            command=runtime.predict_action(obs,seed) if changed else reference
            scores[arm]=dict(error=losses(runtime,command,item),pixel_changed=changed,
                             action_changed=not np.array_equal(command,reference))
        np.testing.assert_array_equal(scores['native']['error'],row['base'])
        results.append(dict(index=row['index'],episode=row['episode'],frame=frame,diagnostic=diagnostic,actions=scores))
        if len(results)%30==0:
            print('COMPENSATED_SENSOR_CLEAN_WINDOWS',len(results),flush=True)
    return results


def gpu(cohort):
    import torch
    from v33.common import allocation
    from v390_directional_camera_attention import screen as base

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)
    plan=checked()
    fit_result=read(CALIBRATION)
    assert set(r['episode'] for r in fit_result['episodes'])==set(plan['fit_episodes'])
    assert fit_result['plan']==plan['identity_sha256'] and fit_result['plus_fit_inputs']==fit_result['optimizer_updates']==0
    out=ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    p,gallery=base.checked(),base.gallery.checked()
    runtime=base.native.restored(out,p,gallery['source_checkpoint'],gallery)
    stamp=base.FrozenCheckpointFingerprint()
    before=stamp(runtime.model)
    assert before==gallery['source_checkpoint']['fingerprint']
    runtime.model.eval().requires_grad_(False)
    with torch.no_grad():
        rows=score_held(runtime,fit_result['thresholds']) if cohort=='held' else score_sensor(runtime,cohort,plan,fit_result['thresholds'])
    assert stamp(runtime.model)==before
    write(out/'completed.json',dict(plan=plan['identity_sha256'],cohort=cohort,rows=rows,optimizer_updates=0,
                                    new_scored_rollouts=0,calibration_sha256=sha(CALIBRATION),fingerprint=before))


def summarize_sensor(rows):
    result={}
    for arm in ARMS:
        case_rows=[[r['actions'][arm] for r in case['windows']] for case in rows]
        flat=[w for case in case_rows for w in case]
        result[arm]=dict(xyz_rms=float(np.mean([np.mean([w['error'][0] for w in case]) for case in case_rows])),
                         rotation_rms=float(np.mean([np.mean([w['error'][1] for w in case]) for case in case_rows])),
                         gripper_disagreement=sum(w['gripper_disagreement'] for w in flat),
                         rgb_rmse=float(np.mean([w['rgb_rmse'] for w in flat])),
                         trigger_cases=sum(any(w['pixel_changed'] for w in case) for case in case_rows),
                         changed_action_windows=sum(w['action_changed'] for w in flat))
    return result


def audit(jobs):
    plan=checked()
    fit_result=read(CALIBRATION)
    slurm_done(fit_result['calibration_job'])
    counts=defaultdict(list)
    for episode in fit_result['episodes']:
        assert sha(episode['video'])==episode['sha256']
        counts[episode['instruction']].append(max(w['score'] for w in episode['windows']))
    assert set(r['episode'] for r in fit_result['episodes'])==set(plan['fit_episodes'])
    assert fit_result['thresholds']=={ins:float(np.quantile(x,.95,method='higher')+.75) for ins,x in counts.items()}
    results,sources={},{}
    for cohort,job in zip(('0','1','held'),jobs,strict=True):
        slurm_done(job)
        path=ROOT/f'GPU_{job}/completed.json'
        packet=read(path)
        assert packet['plan']==plan['identity_sha256'] and packet['cohort']==cohort and packet['calibration_sha256']==sha(CALIBRATION)
        assert packet['optimizer_updates']==packet['new_scored_rollouts']==0
        results[cohort]=packet['rows']
        sources[str(path)]=sha(path)
    rows=results['0']+results['1']
    actual=history.checked()['cases']
    assert len(rows)==len({r['case'] for r in rows})==40
    saved=read(MONITOR)
    earlier={r['case']:r for r in saved['rows']}
    for row in rows:
        assert [n['step'] for n in row['windows']]==plan['steps']
        for state in row['windows']:
            assert state['seed']==split_case(actual[row['case']])+state['step']//8
        assert earlier[row['case']]['task']==row['task']
    held=results['held']
    assert len(held)==142 and len({r['episode'] for r in held})==71
    reference=read(HELD)['rows']
    assert all(n['actions']['native']['error']==old['base'] for n,old in zip(held,reference,strict=True))
    held_error={arm:np.asarray([r['actions'][arm]['error'] for r in held]).mean(0).tolist() for arm in ARMS}
    metrics=summarize_sensor(rows)
    subgroups={name:summarize_sensor([r for r in rows if (r['noise']-1)//10==i]) for i,name in enumerate(FAMILIES)}
    base,candidate=metrics['native'],metrics[CHOICE]
    # The held error tuple is whole chunk and first four.
    gate=(candidate['xyz_rms']<=.95*base['xyz_rms'] and candidate['gripper_disagreement']<=base['gripper_disagreement']
          and candidate['trigger_cases']>=8 and held_error[CHOICE][1]<=1.03*held_error['native'][1])
    output=ROOT/'verified.json'
    assert not output.exists()
    write(output,dict(plan=plan['identity_sha256'],sources=sources,scored_sensor_windows=120,sensor=metrics,
                      sensor_by_family=subgroups,held_clean=held_error,held_windows=len(held),sensor_rows=rows,
                      eligible_for_clean_rollout=gate,optimizer_updates=0,scored_rollouts=0,plus_fit_inputs=0))
    print('COMPENSATED_SENSOR_VERIFIED',metrics,held_error,'eligible',gate,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest='stage',required=True)
    modes.add_parser('freeze')
    modes.add_parser('fit')
    modes.add_parser('gpu').add_argument('cohort',choices=('0','1','held'))
    modes.add_parser('audit').add_argument('jobs',nargs=3)
    args=vars(cli.parse_args())
    {'freeze':freeze,'fit':fit,'gpu':gpu,'audit':audit}[args.pop('stage')](**args)
