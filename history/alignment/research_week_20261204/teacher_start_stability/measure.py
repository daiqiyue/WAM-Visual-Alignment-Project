"""Compare perturbation and physical-start separation of the exact clean-fitted teacher targets."""
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from native_kv_weight_followup.update import CurrentTeacher
from teacher_mean_alignment.objective import FrozenMeanReadout
from research_week_20261204.first_action_sensitivity.analyze import ALIGN, STUDY, csv_out, load, sha
from research_week_20261204.verified_development import verified
from v499_authorized_ice_evaluation.dispatch import live_allocation

HERE = Path(__file__).resolve().parent
DRIFT = HERE.parent / 'endpoint_visual_drift/mean_none_GPU_7546507'
VIEWS = ('external', 'wrist')


class ArchivedStart:
    split = 'exposed_development_start_diagnostic'

    def __init__(self, index, obs):
        self.index = index
        self.frames = {k: getattr(obs, k)[None] for k in ('image', 'wrist_image')}

    def episode(self, index):
        assert index == self.index
        return range(1), self.frames


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def distance(a, b):
    return float(np.sqrt(np.square(a.astype(np.float64) - b).mean()))


@torch.no_grad()
def main():
    job = live_allocation()['JobId']
    assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = load(HERE / 'plan.json')
    assert all(sha(path) == h for path, h in plan['sources'].items())
    earlier = load(DRIFT / 'completed.json')
    assert earlier['matched_physical_pairs'] == 120 and earlier['exact_first_action_hashes'] == 140
    for name, h in earlier['output_sha256'].items():
        assert sha(DRIFT / name) == h
    archive = {r['case']: r for r in rows(DRIFT / 'archived_inputs.csv')}
    plan = load(HERE.parent / 'research_manifest.json')['existing_fixed_experiment']
    ids = load(STUDY / 'training_plans/mean_none.json')['development']['cases']
    refs = {}
    records = verified('mean_none', plan, ids, refs)
    assert len(ids) == len(archive) == 140 and list(records) == ids and set(archive) == set(ids)
    teacher = CurrentTeacher()
    assert teacher.original.timeline.causal_clip(0, 1) == (0, 0, 0, 0)
    readout = FrozenMeanReadout(load(STUDY / 'calibration_plan.json')['readout'], 'cuda')
    values, image_hashes = {}, {}
    for index, cid in enumerate(ids):
        path = Path(records[cid]['metadata']).parent / 'first_current_before_guard.npz'
        assert sha(path) == archive[cid]['observation_sha256']
        with np.load(path, allow_pickle=False) as data:
            obs = SimpleNamespace(image=data['image'], wrist_image=data['wrist_image'])
        image_hashes[cid] = [hashlib.sha256(a.tobytes()).hexdigest() for a in (obs.image,obs.wrist_image)]
        item = dict(episode_index=index, current_index=0, current=obs)
        raw = teacher.current(item, ArchivedStart(index,obs)).mean(-2)
        expected = readout.target(raw, [records[cid]['task_index']])
        assert expected.shape == (1,2,4,2,readout.channels) and torch.isfinite(expected).all()
        values[cid] = expected[0].cpu().numpy()
    assert teacher.clips == 280 and teacher.hits == 0
    scales = {(int(s['task']),s['view']): float(s['between_clean_starts_RMS'])
              for s in rows(DRIFT / 'clean_separation.csv')}
    cases = []
    for row in rows(DRIFT / 'cases.csv'):
        cid, clean, view = row['case'], row['clean'], row['view']
        task, v = int(row['task']), VIEWS.index(view)
        others = [k for k in ids if k != clean and records[k]['suite']=='clean' and records[k]['task_index']==task]
        assert len(others) == 1
        other = others[0]
        same_image = image_hashes[cid][v] == image_hashes[clean][v]
        assert same_image == (row['pixels_different'] == 'False')
        delta = distance(values[cid][v], values[clean][v])
        separation = distance(values[other][v], values[clean][v])
        alternative = distance(values[cid][v], values[other][v])
        assert separation > 0 and scales[task,view] > 0
        if same_image:
            assert delta == 0
        cases.append(dict(case=cid, clean=clean, other_clean=other, task=task, category=row['category'], view=view,
                          same_camera_pixels=same_image, target_shift=delta, target_clean_separation=separation,
                          target_shift_ratio=delta/separation, baseline_shift=float(row['KV_RMS']),
                          baseline_clean_separation=scales[task,view],
                          baseline_shift_ratio=float(row['KV_RMS'])/scales[task,view],
                          other_start_distance=alternative, correct_start_closer=delta<alternative, tie=delta==alternative))
    assert len(cases)==240 and len({(r['case'],r['view']) for r in cases})==240
    grouped = defaultdict(list)
    for r in cases:
        grouped[r['category'],r['view']].append(r)
    summary = []
    for (category,view), group in grouped.items():
        assert len(group) == 40
        summary.append(dict(category=category,view=view,n=len(group),identical=sum(r['same_camera_pixels'] for r in group),
                            target_shift=median(r['target_shift'] for r in group),
                            baseline_shift=median(r['baseline_shift'] for r in group),
                            target_ratio=median(r['target_shift_ratio'] for r in group),
                            baseline_ratio=median(r['baseline_shift_ratio'] for r in group),
                            target_ratio_smaller=sum(r['target_shift_ratio']<r['baseline_shift_ratio'] for r in group),
                            correct=sum(r['correct_start_closer'] for r in group), ties=sum(r['tie'] for r in group)))
    out = HERE / ('GPU_'+job)
    out.mkdir()
    csv_out(out/'cases.csv',cases)
    csv_out(out/'summary.csv',summary)
    (out/'completed.json').write_text(json.dumps(dict(job=job,plan_sha256=sha(HERE/'plan.json'),
        cases=len(records), encoded_camera_clips=teacher.clips, teacher_encoding_seconds=teacher.seconds,
        distinct_clean_initializations_per_task=2, new_rollouts=0, policy_updates=0, offline_only=True,
        output_sha256={p.name:sha(p) for p in out.glob('*.csv')}), indent=2))
    print(summary,flush=True)


if __name__ == '__main__':
    main()
