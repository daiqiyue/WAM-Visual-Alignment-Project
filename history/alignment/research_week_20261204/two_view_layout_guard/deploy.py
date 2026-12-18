"""Direct closed loop for the two-view geometry guard with fixed paired actors."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.static_context_routing import live
from research_week_20261204.static_context_routing.report import paired as compare
from research_week_20261204.grasp_handoff.archive import publish
from v315_raw_camera_probe_recovery.extract import teacher_grid
from wrappers.models import CurrentObservation

from . import calibrate, score


HERE = Path(__file__).resolve().parent
LOCK = HERE/'development_execution.json'
RUNS = HERE/'live'
RENDERER = live.renderer
BASELINE = live.baseline
LEGACY_COLUMNS = {'static':'two_view','uniform':'external'}


def freeze():
    original = read(calibrate.context.LIVE)
    plan = read(calibrate.PLAN)
    assert plan['development']==sha(calibrate.context.LIVE) and original['order']==original['plus_training_inputs']==0
    sources = [Path(__file__),calibrate.PLAN,Path(live.__file__),HERE/'LIVE.sbatch',
               calibrate.context.LIVE,Path(calibrate.__file__),Path(score.__file__)]
    write(LOCK,dict(parent=original['parent'],cases=original['cases'],order=0,plus_training_inputs=0,
                    sources={**original['sources'],**{str(p):sha(p) for p in sources}},
                    receipt_column_names=LEGACY_COLUMNS,geometry_calibration=sha(calibrate.PLAN)))
    print('Frozen direct geometry comparison',sha(LOCK),flush=True)


class GeometryPolicy(live.TransportPolicy):
    def reset(self):
        self.context_trace = None
        return super().reset()

    def action(self, current, seed):
        if self.calls:
            return super().action(current,seed)
        task = str(self.names[current.instruction])
        value = live.evaluate((current.image,current.wrist_image),self.params[task])
        original = 'retrieval' if value>self.threshold else 'native'
        proposal = {m:None for m in score.METHODS}
        extra_ms = 0.
        if original=='retrieval':
            begin = perf_counter()
            pair = [np.asarray(Image.fromarray(img).resize((128,128),Image.Resampling.BOX))
                    for img in (current.image,current.wrist_image)]
            observation = CurrentObservation(*pair,current.proprio,current.instruction)
            patches = teacher_grid(self.ext.teacher,observation,self.ext.dino_proj)@self.ext.dino_out
            grid = patches.reshape(2,14,14,32).cpu().numpy()
            proposal = score.score(grid,current.proprio,self.cal[current.instruction]['geometry'],self.coeff[task])
            extra_ms = (perf_counter()-begin)*1000
        choices, values = {}, {}
        for legacy, method in LEGACY_COLUMNS.items():
            entry, threshold = proposal[method],self.geometry_thresholds[method]
            values[legacy] = entry['score'] if entry is not None else None
            choices[legacy] = 'native' if entry is not None and threshold is not None and entry['score']>threshold else original
        self.context_trace = dict(original=original,original_score=value,scores=values,choices=choices,
                                  geometry=proposal,guard_ms=extra_ms)
        self.arm_under_test = choices['static']
        try:
            return super().action(current,seed)
        finally:
            self.arm_under_test = 'router'


def read_fit(job):
    folder = HERE/f'GPU_{job}'
    proof = read(folder/'verified.json')
    path = folder/'thresholds.json'
    thresholds = read(path)
    assert thresholds['models']==sha(calibrate.MODELS) and proof['thresholds']==sha(path)
    assert proof['lock']==thresholds['lock']==sha(calibrate.PLAN)
    assert proof['plus_training_inputs']==thresholds['plus_training_inputs']==0
    assert proof['clean_counts']==calibrate.context.COUNTS
    assert proof['observations']==sha(folder/'observations.json')
    return thresholds


@torch.no_grad()
def run(job):
    thresholds = read_fit(job)
    lock = read(LOCK)
    identity = sha(LOCK)
    assert all(sha(Path(p))==h for p,h in lock['sources'].items())
    original, old_identity = BASELINE.inputs()
    assert lock['parent']==old_identity and lock['geometry_calibration']==sha(calibrate.PLAN)
    point = original['checkpoints']['0']
    method_plan = RENDERER.checked_lock()
    assert sha(calibrate.MODELS)==sha(Path(method_plan['ranking_models']))
    allocation = RENDERER.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    certificate = live.certified.CERTIFICATE
    worker = partial(live.certified.worker,certificate=str(certificate),digest=original['sources'][str(certificate)])
    output = RUNS/f"GPU_{allocation['JobId']}"
    output.mkdir(parents=True)
    with patch.multiple(live,LOCK=LOCK,RUNS=RUNS), patch.object(RENDERER,'render_worker',worker):
        with BASELINE.live_policy(point,method_plan) as base:
            policy = GeometryPolicy(base.ext,base.coeff,base.cal,base.bank,base.names)
            policy.arm = 'base'
            policy.params,policy.threshold = base.params,base.threshold
            policy.geometry_thresholds = thresholds['thresholds']
            with RENDERER.renderer(output/'renderer',policy.ext.rt.mode) as (process,pipe):
                for cid in lock['cases']:
                    meta = original['records'][cid]
                    case = meta['case']
                    found = live.existing(case,identity)
                    if found is not None:
                        assert found['fit_job']==job
                        continue
                    prior = BASELINE.checked_group(BASELINE.RUNS/'order_0',case,old_identity,0,point['digest'])
                    assert set(prior)==set(original['arms'])
                    row = live.trial_group(case,meta,prior,policy,process,pipe,output,job)
                    print('verified live',cid,row['decision']['original'],row['choice'],row['success'],flush=True)
    archive(job)


def archive(job):
    read_fit(job)
    identity = sha(LOCK)
    lock = read(LOCK)
    original, old_identity = BASELINE.inputs()
    assert lock['parent']==old_identity and len(lock['cases'])==140
    output = HERE/f'development_{job}'
    output.mkdir()
    rows = []
    with patch.multiple(live,LOCK=LOCK,RUNS=RUNS):
        for cid in lock['cases']:
            case = original['records'][cid]['case']
            verified = live.existing(case,identity)
            assert verified['fit_job']==job
            trace = verified['decision']
            rows.append(dict(case=cid,task=case['task_index'],category=case['category'],
                             native=int(verified['native_success']),original=int(verified['original_success']),
                             two_view=int(verified['success']),external_counterfactual=int(verified['uniform_success']),
                             original_actor=trace['original'],two_view_actor=trace['choices']['static'],
                             external_actor=trace['choices']['uniform'],guard_ms=trace['guard_ms'],
                             geometric_evidence=trace['geometry'],actual_receipt=verified['receipt']))
    summaries = {}
    for category in sorted({r['category'] for r in rows}|{'OOD'}):
        subset = [r for r in rows if r['category']==category or category=='OOD' and r['category']!='Clean']
        summaries[category] = dict(cases=len(subset),
            successes={m:sum(r[m] for r in subset) for m in ('native','original','two_view','external_counterfactual')},
            reroutes=sum(r['two_view_actor']!=r['original_actor'] for r in subset),
            paired=compare(subset,'two_view','original'))
    timed = [r['guard_ms'] for r in rows if r['original_actor']=='retrieval']
    proof = output/'verified.json'
    write(proof,dict(lock=identity,calibration=job,live_rollouts=140,external_counterfactual_rollouts=0,
                     plus_training_inputs=0,summaries=summaries,rows=rows,
                     median_guard_ms=float(np.median(timed)) if timed else None))
    fit = HERE/f'GPU_{job}'
    numerics = [proof, fit/'thresholds.json',fit/'verified.json',fit/'observations.json']
    publish(HERE,{str(p):sha(p) for p in numerics},f'two_view_layout_guard_{job}','shared_receipt.json',
            reserved_bytes=512_000_000)
    print(summaries,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('fit_job',nargs='?',type=int)
    args = cli.parse_args()
    if args.mode=='freeze':
        freeze()
    else:
        assert args.fit_job
        (run if args.mode=='run' else archive)(args.fit_job)
