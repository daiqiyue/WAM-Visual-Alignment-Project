"""Measure the late-grasp threshold using only original clean episodes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..first_grasp_gate.fit import DETECTOR, FIT, POSES
from ..first_grasp_gate.monitor import PACKET, WAIT, prediction
from ..layout_support_diagnostic.closure_timing import read_bank
from ..residual_goal_readout import extract


HERE = Path(__file__).resolve().parent
CALIBRATION = HERE/'calibration.json'


def later_window(commands, labels):
    grip = np.asarray(commands) > 0
    cuts = np.flatnonzero(np.diff(np.r_[False,grip,False]))
    windows = []
    for close,stop in zip(cuts[::2],cuts[1::2],strict=True):
        tick = ((int(close)+WAIT+PACKET-1)//PACKET)*PACKET
        if tick < stop and tick < len(grip):
            windows.append((int(close),tick,int(stop)))
    contacts = sorted({(l['contact_step'],l['target']) for l in labels})
    if not windows or not contacts:
        return None
    first_close,_,first_stop = windows[0]
    original_targets = {role for i,role in contacts if first_close <= i < first_stop}
    if len(original_targets) != 1:
        return None
    later_stop = first_stop
    for begin,tick,stop in windows[1:]:
        if begin-later_stop < PACKET or grip[begin-PACKET:begin].any():
            later_stop = stop
            continue
        roles = {(i,role) for i,role in contacts if begin <= i < stop}
        if len({role for _,role in roles}) == 1:
            at,target = min(roles)
            if target not in original_targets:
                return dict(close=begin,tick=tick,release=stop,contact=at,target=target,earlier_contact=True)
        later_stop = stop
    return None


def feature(commands, labels, observation, detector):
    selected = later_window(commands,labels)
    if not selected:
        return None
    trace = observation[:selected['tick']//PACKET+1]
    if PACKET*(len(trace)-1) != selected['tick']:
        return None
    return dict(selected,**prediction(trace,selected['close'],selected['tick'],detector))


def train():
    banks,events,evidence = read_bank()
    first = read(FIT)
    assert first['plus_training_inputs'] == 0 and first['training_queries'] == 308
    assert all(sha(Path(p)) == h for p,h in first['sources'].items())
    detector = read(DETECTOR)
    sources = {str(p):h for p,h in evidence.items()}
    sources.update({str(p):sha(p) for p in (FIT,DETECTOR,Path(__file__),HERE/'protocol.md',extract.LOCK)})
    attempts,floors,support = [],{},{}
    for task in range(10):
        source = POSES/f'task_{task}.json'
        digest = read(POSES/f'receipt_{task}.json')['sha256']
        assert sha(source) == digest
        sources[str(source)] = digest
        observed = []
        for row in read(source):
            if row['split'] != 'train':
                continue
            episode = row['episode']
            truth = events[task][episode]
            assert truth['split'] == 'train'
            event = feature(banks[task][episode],truth['labels'],row['observations'],detector)
            if event:
                observed.append(dict(task=task,episode=episode,**event))
        assert len(observed) == len({r['episode'] for r in observed})
        attempts.extend(observed)
        support[task] = len(observed)
        if len(observed) >= 10:
            floors[task] = float(np.quantile([r['aperture_m'] for r in observed],.05,method='lower'))
    write(CALIBRATION,dict(sources=sources,support=support,floors=floors,attempts=attempts,
                           clean_training_episodes=308,plus_training_inputs=0,scored_rollouts=0))
    print('Later grasp support on original clean training',support,flush=True)


def validate(task,out):
    import h5py
    from ..residual_goal_readout import recover

    fit = read(CALIBRATION)
    assert fit['plus_training_inputs'] == fit['scored_rollouts'] == 0
    assert all(sha(Path(p)) == h for p,h in fit['sources'].items())
    _,events,_ = read_bank()
    clean = extract.locked()['tasks'][str(task)]
    detector = read(DETECTOR)
    snapshots = {r['episode']:r['observations'] for r in read(POSES/f'task_{task}.json') if r['split']=='validation'}
    rows = []
    floor = fit['floors'].get(str(task))
    recover.WIDTH = 512*1024
    with recover.RecoverableRange(clean['url'],byte_limit=512*1024**2) as stream, h5py.File(stream,'r') as data:
        cohort = [r for r in clean['records'] if r['split']=='validation']
        for row in cohort:
            episode = row['episode']
            truth = events[task][episode]
            assert truth['raw_demo'] == row['raw_demo'] and truth['split'] == 'validation'
            actions = data['data'][row['raw_demo']]['actions'][:]
            p = ALIGN.parent/row['source_input']
            assert sha(p) == row['source_input_sha256']
            with np.load(p,allow_pickle=False) as saved:
                np.testing.assert_array_equal(actions[saved['raw_frames']],saved['expert_actions'])
            event = feature(actions[1:,6],truth['labels'],snapshots[episode],detector)
            would_switch = bool(floor is not None and event is not None and event['aperture_m']<floor and not event['declared'])
            rows.append(dict(task=task,episode=episode,check=event,would_interrupt=would_switch))
    out.mkdir()
    write(out/'verified.json',dict(task=task,calibration=sha(CALIBRATION),rows=rows,plus_training_inputs=0))
    print('Later grasp clean checks',task,len(rows),sum(r['check'] is not None for r in rows),
          sum(r['would_interrupt'] for r in rows),flush=True)


def report():
    fit = read(CALIBRATION)
    all_rows, sources, contexts = [],{},{}
    for task in range(10):
        path, = HERE.glob(f'clean_{task}_CPU_*/verified.json')
        result = read(path)
        assert result['task'] == task and result['calibration'] == sha(CALIBRATION)
        assert result['plus_training_inputs'] == 0
        sources[str(path)] = sha(path)
        all_rows.extend(result['rows'])
        checked = sum(r['check'] is not None for r in result['rows'])
        interrupts = sum(r['would_interrupt'] for r in result['rows'])
        contexts[task] = dict(episodes=len(result['rows']),clean_opportunities=checked,
                              interruptions=interrupts,qualified=checked>=5 and interrupts==0 and str(task) in fit['floors'])
    assert len(all_rows) == len({r['episode'] for r in all_rows}) == 70
    write(HERE/'verified.json',dict(sources=sources,calibration=sha(CALIBRATION),contexts=contexts,rows=all_rows,
                                   plus_training_inputs=0,scored_rollouts=0))
    print('Later grasp clean gate',contexts,flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('train','validate','report'))
    p.add_argument('--task',type=int)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    if args.mode == 'train':
        train()
    elif args.mode == 'validate':
        validate(args.task,args.out)
    else:
        report()
