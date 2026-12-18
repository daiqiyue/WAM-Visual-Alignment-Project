"""Direct development comparison of wrist correspondence with fixed noise consensus."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget, used_bytes
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid import development as medoid
from v124_future_noise_medoid.consensus import DRAW_OFFSETS, self_test
from v125_plus_glass_replay import production_renderer as renderer
from v129_motion_correspondence import development as aligned
from v154_wrist_metric_correspondence import compact_video, storage
from v159_carried_region_alignment.capacity import measure


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v163_correspondence_consensus'
ARM = 'correspondence_consensus'
LIMIT = 125_000_000
EVAL = BASE / 'evaluation'


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    old, protocol = aligned.checked()
    single_summary = aligned.OUT / 'summary.json'
    original_medoid = medoid.EVAL / 'summary.json'
    assert len(read(single_summary)['rows']) == len(read(original_medoid)['rows']) == 280
    manifest, _ = reference.checked()
    point = old['models']['correspondence']
    assert old['steps'] == 10000 and aligned.training_plan()['clean_train_only']
    assert sha(point['receipt']['path']) == point['receipt']['sha256']
    sources = (Path(__file__), BASE/'EVALUATE_GPU.sbatch', aligned.PLAN, single_summary, original_medoid,
               reference.MANIFEST, renderer.CONTRACT, ROOT/'alignment/cosmos_eval_shard.py',
               Path(medoid.__file__), Path(compact_video.__file__),
               ROOT/'alignment/v124_future_noise_medoid/screen.py', ROOT/'alignment/v124_future_noise_medoid/consensus.py')
    with storage_snapshot_lock():
        capacity = measure()
        remaining = max(0, LIMIT - used_bytes(ASSETS))
        projected = capacity['projected_bytes'] + remaining
        write(BASE/'capacity.json', dict(utc=now(), previous=capacity, extra_reserved_bytes=remaining,
                                        projected_bytes=projected, cap=capacity['cap'], admitted=projected <= capacity['cap']))
        assert projected <= capacity['cap']
        plan = dict(utc=now(), point=point, protocol=protocol['identity_sha256'], cases=manifest['case_ids'],
                    fixture=manifest['fixtures']['clean_t00_i07'], offsets=list(DRAW_OFFSETS), tests=self_test(),
                    renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'], sources={str(p):sha(p) for p in sources})
        plan['identity_sha256'] = digest(plan)
        write(PLAN, plan)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert plan['offsets'] == list(DRAW_OFFSETS) and all(sha(k) == v for k,v in plan['sources'].items())
    _, protocol = reference.checked()
    assert protocol['identity_sha256'] == plan['protocol'] and plan['cases'] == [r['case_id'] for r in protocol['cases']]
    return plan, protocol


def proof(shard):
    return EVAL / f'verified_shard{shard}.json'


def location(shard, job):
    return EVAL / f'shard{shard}' / f'GPU_{job}'


def run(shard):
    import traceback

    import numpy as np
    import torch

    from v33.common import allocation
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.screen import action_sha, checked as base_plan, restore

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, protocol = checked()
    if shard:
        assert read(proof(0))['eval_plan_sha256'] == plan['identity_sha256']
    job = os.environ['SLURM_JOB_ID']
    out = location(shard, job)
    model = dict(arm=ARM, step=10000, sha256=plan['point']['receipt']['sha256'])
    with claim(EVAL, ARM, shard):
        out.mkdir(parents=True)
        status = dict(job=job, model=model, node=device['NodeList'], eval_plan_sha256=plan['identity_sha256'], status='running', results=[])
        write(out/'status.json',status)
        try:
            status['reset'] = reset_probe(out/'reset', protocol)
            base = restore(out/'runtime', base_plan())
            fixture = plan['fixture']
            current, seed = fixture_current(fixture), fixture['video_seed']
            assert action_sha(base.predict_action(current, seed)) == fixture['expected_action_sha256']
            payload = load(plan['point']['receipt'], base, aligned.training_plan())
            assert payload['step'] == 10000 and fingerprint(base.model) == plan['point']['fingerprint']
            del payload
            base.model.eval()
            assert base.teacher is None
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            native = base.predict_action(current, seed)
            assert base.model.action_model.routing_trace == list(range(8))*4
            draws, _ = base.draws(current, seed)
            assert np.array_equal(native, draws[0]) and base.video_offset == 0
            assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
            assert fingerprint(base.model) == plan['point']['fingerprint']
            base.model.requires_grad_(False)
            status['qualification'] = dict(draw_zero_matches_native=True, rng_exact=True, frozen_teacher_absent=True,
                                           fingerprint=plan['point']['fingerprint'])
            runtime = medoid.ConsensusRuntime(base)
            policy = Policy(runtime, ARM)
            install()
            from isolated_render import test_ipc_equivalence

            (out/'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy, out/'IPC')
            runtime.events.clear()
            policy.latencies.clear()
            policy.reset()
            assert not base.reference_cache and not policy.calls

            def save_draws(destination, result):
                assert len(runtime.events) == (result['steps']+7)//8
                write(destination/'video_draws.json', runtime.events)
                runtime.events.clear()

            ASSETS.mkdir(parents=True, exist_ok=True)
            budget = Budget(EVAL, ASSETS, limit=LIMIT, per_case=storage.CASE_LIMIT, max_active=1)
            compact_video.score_cases(policy, reference.cases_for_shard(protocol, shard), model, protocol, out,
                                      ASSETS, budget, status, save_draws, contract=renderer.CONTRACT)
            status['status'] = 'completed'
        except BaseException:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json', status)


def audit(shard, job, plan, protocol):
    result = read(location(shard,job)/'status.json')
    assert result['status']=='completed' and result['job']==job and result['eval_plan_sha256']==plan['identity_sha256']
    assert result['reset']['all_four_exact'] and result['IPC']['bitwise_equal_physical_actions']
    assert all(result['qualification'].values()) and result['qualification']['fingerprint']==plan['point']['fingerprint']
    origins = read(aligned.proof('correspondence',shard))['rows']
    rows = []
    for case, reported, old in zip(reference.cases_for_shard(protocol,shard),result['results'],origins,strict=True):
        folder = ASSETS/'rollouts'/case['suite']/case['case_id']
        trial = check_trial(folder,case,result['model'],plan['protocol'],require_v94_observer=False)
        assert (trial['case_id'],trial['success'],trial['steps']) == (reported['case_id'],reported['success'],reported['steps'])
        assert read(folder/'metadata.json')['eval_plan_sha256']==plan['identity_sha256']
        assert all(trial[k]==old[k] for k in ('case_id','protocol_sha256','checkpoint_sha256','init_state_id','policy_seed'))
        original = Path(old['metadata'])
        assert sha(original)==old['metadata_sha256']
        start, paired_start = (read(directory/'canonical_start_guard.json') for directory in (folder,original.parent))
        assert start['passed'] and paired_start['passed'] and start['actual']==paired_start['actual']
        draws = read(folder/'video_draws.json')
        trace = [json.loads(s) for s in (folder/'action_trace.jsonl').read_text().splitlines()]
        for d,t in zip(draws,trace,strict=True):
            assert d['action_seed']==t['action_seed'] and d['seeds']==[t['action_seed']-1+k for k in DRAW_OFFSETS]
            assert d['chosen']==min(range(3),key=d['costs'].__getitem__) and d['action_hashes'][d['chosen']]==t['action_sha256']
        rows.extend((old,dict(trial,selected_alternate_draws=sum(d['chosen']>0 for d in draws))))
    assert len(rows)==40
    write(proof(shard),dict(job=job,eval_plan_sha256=plan['identity_sha256'],rows=rows))


def summarize(plan):
    rows=[r for shard in range(7) for r in read(proof(shard))['rows']]
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    results={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        values=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        results[group]=dict(**paired(values,'correspondence',ARM),
                            successes={arm:sum(r['success'] for r in values if r['arm']==arm) for arm in ('correspondence',ARM)},
                            task_cluster_95pp=cluster_interval(values,'correspondence',ARM))
    write(EVAL/'summary.json',dict(utc=now(),eval_plan_sha256=plan['identity_sha256'],metrics=results,rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    EVAL.mkdir(exist_ok=True)
    path = EVAL/'dispatch.json'
    with (EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():
            freeze()
        plan,protocol = checked()
        state = read(path) if path.exists() else dict(jobs={})
        for shard in range(7):
            key=str(shard)
            if proof(shard).exists():
                assert read(proof(shard))['eval_plan_sha256']==plan['identity_sha256']
                continue
            while key not in state['jobs']:
                job=submit([str(BASE/'EVALUATE_GPU.sbatch'), key])
                if job is None:
                    time.sleep(30)
                    continue
                state['jobs'][key]=job
                write(path,dict(state,utc=now(),status='shard_submitted'))
            job=state['jobs'][key]
            while True:
                slurm, code=observe(job)
                if (slurm,code)==('COMPLETED','0:0'):
                    audit(shard,job,plan,protocol)
                    break
                if slurm not in {'PENDING','RUNNING','CONFIGURING','COMPLETING','not_yet_visible','RESIZING'}:
                    write(path,dict(state,utc=now(),status='terminal_shard_requires_inspection',shard=shard,job=job,slurm=slurm,exit=code))
                    raise RuntimeError((shard,job,slurm,code))
                time.sleep(25)
        summarize(plan)
        write(path,dict(state,utc=now(),status='completed'))


if __name__ == '__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('--shard',type=int,choices=range(7))
    arg=args.parse_args()
    dispatch() if arg.shard is None else run(arg.shard)
