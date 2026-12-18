"""Resample only future memory after a clean-calibrated sustained closed stall."""

from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v110_key_selected_evaluation import policy as native_policy
from v126_future_noise_consistency import qualify
from v166_clean_object_motion_readout.probe import slurm_done
from v487_grasp_transition_refresh import evaluate as prior

from . import calibration


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
ARM = 'closed_stall_future_noise'
SPAN = 8
OFFSET = 1_000_000
base, read = prior.base, prior.READ
validate_native = base.validate
render_native = base.render_server
NativePolicy = native_policy.Policy


def freeze():
    calibration.fixture()
    audit = read(calibration.OUTPUT)
    assert audit['dataset_sha256'] == sha(calibration.dataset.SPLIT)
    assert audit['threshold_sha256'] == sha(calibration.__file__)
    assert audit['counts'] == {'train': 308, 'validation': 71}
    assert audit['validation_gate'] and len(audit['validation_trigger_episodes']) <= 4
    old, protocol = prior.checked()
    paths = (Path(__file__), Path(calibration.__file__), Path(qualify.__file__), calibration.OUTPUT, prior.PLAN,
             Path(base.__file__), ROOT / 'CPU.sbatch', ROOT / 'GPU.sbatch', prior.NATIVE)
    plan = {key: old[key] for key in ('checkpoint', 'cases', 'protocol', 'renderer', 'budget_bytes', 'horizon')}
    assert len(plan['cases']) == len(protocol['cases']) == 140
    plan.update(arm=ARM, stride=SPAN, future_offset=OFFSET, thresholds=audit['rules'],
                sources={str(path): sha(path) for path in paths},
                case_limit_per_arm=140, optimizer_updates=0, plus_fit_inputs=0, shared_writes=0,
                formal_holdout_accessed=False, first_pass_clean_gate='All fixed 20 clean cases must complete.')
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('HELD_STALL_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    assert all(sha(path) == value for path, value in plan['sources'].items())
    _, protocol = base.reference.checked()
    assert plan['protocol'] == protocol['identity_sha256'] and plan['cases'] == [r['case_id'] for r in protocol['cases']]
    return plan, protocol


def render_eight(pipe, suite, destination, mode, *, contract):
    # The renderer is a spawned process. It needs to bind the stride itself.
    with patch.object(base, 'SPAN', SPAN):
        return render_native(pipe, suite, destination, mode, contract=contract)


class Policy(NativePolicy):
    def action(self, current, seed):
        if getattr(self, 'ipc_preflight_active', False):
            return super().action(current, seed)
        import torch

        index = self.calls
        if not index:
            rule = self.thresholds[calibration.dataset.label(current.instruction)]
            self.detector = calibration.Detector(rule)
            self.last_closed = False
        event = self.detector.observe(current.proprio[:3], self.last_closed)
        original_prepare = self.runtime.prepare_current
        reads = []

        def intervention(observation, request_seed, count):
            assert observation is current and request_seed == seed + index and count == 1
            # v420 already wraps the native preparation to record this base seed.
            original, changed = qualify.paired_latents(self.runtime, observation, request_seed, OFFSET)
            fixed = original['mask'].bool().expand_as(original['z'])
            assert fixed.any() and (~fixed).any()
            assert torch.equal(original['z'][fixed], changed['z'][fixed])
            assert not torch.equal(original['z'][~fixed], changed['z'][~fixed])
            reads.append(request_seed)
            return changed

        if event['active']:
            cpu, gpu = torch.random.get_rng_state(), torch.cuda.get_rng_state()
            # Bind the original method for paired_latents while it builds the native preparation.
            def prepare(observation, request_seed, steps=1):
                with patch.object(self.runtime, 'prepare_current', original_prepare):
                    return intervention(observation, request_seed, steps)

            with patch.object(self.runtime, 'prepare_current', prepare):
                result = super().action(current, seed)
            assert reads == [seed + index] and torch.equal(cpu, torch.random.get_rng_state())
            assert torch.equal(gpu, torch.cuda.get_rng_state())
        else:
            result = super().action(current, seed)
        self.last_closed = bool((result[:, 6] < .5).all())
        event.update(step=SPAN * index, native_video_seed=seed + index, action_seed=seed + index + 1,
                     future_draw_seed=seed + index + OFFSET if event['active'] else None,
                     local_generator_only=True, observed_latent_verified=bool(reads))
        with (self.dest / 'closed_stall_trace.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')
        return result


def validate(folder, result, case, model, protocol):
    validate_native(folder, result, case, model, protocol)
    notes = [json.loads(line) for line in (folder / 'closed_stall_trace.jsonl').read_text().splitlines()]
    planned = np.load(folder / 'planned.npy', allow_pickle=False)
    assert len(notes) == len(planned)
    task = calibration.dataset.label(read(case['canonical_start_reference'])['instruction'])
    monitor = calibration.Detector(read(PLAN)['thresholds'][task])
    before = False
    active = []
    for index, (note, block) in enumerate(zip(notes, planned, strict=True)):
        event = monitor.observe(note['xyz'], before)
        before = bool((block[:, 6] < .5).all())
        seed = case['spec']['policy_seed'] + index
        expected = dict(**event, step=SPAN * index, native_video_seed=seed, action_seed=seed + 1,
                        future_draw_seed=seed + OFFSET if event['active'] else None,
                        local_generator_only=True, observed_latent_verified=event['active'])
        assert note == expected
        if event['active']:
            active.append(note['step'])
    original = np.load(Path(prior.raw_roster()[case['case_id']]['metadata']).with_name('actions.npy'), allow_pickle=False)
    actuated = np.load(folder / 'actions.npy', allow_pickle=False)
    limit = active[0] if active else len(actuated)
    np.testing.assert_array_equal(actuated[:limit], original[:limit])
    if not active:
        np.testing.assert_array_equal(actuated, original)
    return active


def score(shard):
    plan, _ = checked()
    if shard:
        assert read(ROOT / 'verified_clean.json')['success'] == 20
    Policy.thresholds = plan['thresholds']
    with patch.multiple(base, BASE=ROOT, ARM=ARM, SPAN=SPAN, seed_for=lambda index: 7 + index,
                        checked=checked, validate=validate, render_server=render_eight), patch.object(native_policy, 'Policy', Policy):
        base.score(shard)


def audit(jobs):
    plan, protocol = checked()
    assert len(jobs) in (1, 6)
    start = 0 if len(jobs) == 1 else 1
    rows = []
    roster = prior.raw_roster()
    sources = {}
    for shard, job in enumerate(jobs, start):
        slurm_done(job)
        path = ROOT / f'GPU_{job}' / 'status.json'
        packet = read(path)
        assert packet['status'] == 'completed' and packet['model']['arm'] == ARM and packet['shard'] == shard
        assert packet['eval_plan_sha256'] == plan['identity_sha256'] and len(packet['results']) == 20
        sources[str(path)] = sha(path)
        for case, row in zip(protocol['cases'][shard*20:(shard+1)*20], packet['results'], strict=True):
            cid = case['case_id']
            folder = ROOT / 'rollout_storage' / 'rollouts' / case['suite'] / cid
            scored = read(folder / 'metadata.json')
            assert row == {k: scored[k] for k in row}
            with patch.multiple(base, SPAN=SPAN, seed_for=lambda index: 7 + index):
                active = validate(folder, scored, case, packet['model'], protocol)
            rows.append(dict(case=cid, category=case['category'], native=roster[cid]['success'],
                             success=scored['success'], active=active, metadata=str(folder/'metadata.json')))
    output = ROOT / ('verified_clean.json' if not start else 'verified_plus.json')
    assert not output.exists()
    report = dict(plan=plan['identity_sha256'], sources=sources, rows=rows, success=sum(row['success'] for row in rows))
    write(output, report)
    print('HELD_STALL_VERIFIED', report['success'], len(rows), 'active', sum(bool(r['active']) for r in rows), flush=True)
    return report


def request(arguments):
    result = subprocess.run(['sbatch', '--parsable', *arguments], text=True, capture_output=True)
    if 'QOSMaxSubmitJobPerUserLimit' in result.stderr:
        print('HELD_STALL_DISPATCH_WAITING_FOR_EXISTING_JOBS', flush=True)
        return None
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout.strip()


def launch(job):
    plan, _ = checked()
    verified = ROOT / 'verified_clean.json'
    manifest = ROOT / 'plus_jobs.json'
    with (ROOT / 'plus_submission.tsv').open('a+') as journal:
        fcntl.flock(journal, fcntl.LOCK_EX)
        report = read(verified) if verified.exists() else audit([job])
        assert report['plan'] == plan['identity_sha256']
        source = ROOT / f'GPU_{job}' / 'status.json'
        assert report['sources'] == {str(source): sha(source)}
        if report['success'] != 20 or manifest.exists():
            return
        journal.seek(0)
        submitted = dict(line.split() for line in journal if line.strip())
        for shard in range(1, 7):
            key = str(shard)
            if key not in submitted:
                node = prior.NODES[(shard-1) % len(prior.NODES)]
                result = request([f'--nodelist={node}', str(ROOT/'GPU.sbatch'), key])
                if result is None:
                    return
                journal.write(f'{key}\t{result}\n')
                journal.flush()
                submitted[key] = result
        jobs = [submitted[str(shard)] for shard in range(1, 7)]
        cpu = request(['--dependency=afterok:'+':'.join(jobs), str(ROOT/'CPU.sbatch'), 'evaluate', 'audit', *jobs])
        if cpu is not None:
            write(manifest, dict(gpu=jobs, audit=cpu))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score', 'audit', 'launch'))
    cli.add_argument('values', nargs='*')
    args = cli.parse_args()
    {'freeze': freeze, 'score': lambda: score(int(args.values[0])), 'audit': lambda: audit(args.values),
     'launch': lambda: launch(args.values[0])}[args.stage]()
