"""Screen original clean training tapes for possible natural first-grasp retries."""

from pathlib import Path

import numpy as np

from . import closure_timing as timing
from ..camera_geometry_gate.qualify import read, sha, write


def run():
    bank, events, sources = timing.read_bank()
    rows = []
    for task in sorted(bank):
        library = timing.BANK / f'task_{task}/library.npz'
        resource = read(library.with_name('verified.json'))
        with np.load(library, allow_pickle=False) as data:
            for e, schedule in bank[task].items():
                assert e in resource['train_ids']
                record = events[task][e]
                assert record['split'] == 'train'
                target = min(record['labels'], key=lambda row: (row['contact_step'], row['target'], -row['lead']))
                contact = target['contact_step']
                goal = np.asarray(target['world_point'])
                position = data[f'e{e}_pose'][:, :3]
                closed = schedule > 0
                start = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
                stop = np.flatnonzero(~closed & np.r_[False, closed[:-1]])
                candidates = []
                for left, right in zip(start, stop):
                    if right-left < 4 or right+4 > contact or contact-right > 96 or closed[right:right+4].any():
                        continue
                    distance = np.linalg.norm(position[left:right] - goal, axis=1).min()
                    candidates.append(dict(previous_close=int(left), previous_open=int(right),
                                           nearest_distance_cm=100*float(distance), within_7_5_cm=bool(distance <= .075)))
                rows.append(dict(task=task, episode=e, intended_object=target['target'],
                                 subsequent_registered_contact=contact, candidates=candidates))
    assert len(rows) == len({r['episode'] for r in rows}) == 308
    possible = [r for r in rows if r['candidates']]
    near = [r for r in rows if any(c['within_7_5_cm'] for c in r['candidates'])]
    sources[Path(__file__)] = sha(Path(__file__))
    write(timing.HERE / 'clean_retry_screen.json',
          dict(sources={str(p): h for p,h in sources.items()}, train_demonstrations=len(rows),
               closed_then_opened_early_enough=len(possible), nearby_candidate_demonstrations=len(near),
               nearby_tasks=len({r['task'] for r in near}), rows=rows, plus_training_inputs=0,
               scope='Command and proximity screen only. It does not prove previous contact or demonstrator intent.'))
    print(len(rows), 'original training demos, command candidates', len(possible), 'nearby candidates', len(near), flush=True)


if __name__ == '__main__':
    run()
