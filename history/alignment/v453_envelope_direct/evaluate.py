"""Score the frozen envelope policy directly in LIBERO-10 and LIBERO-Plus."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v363_shared_noise_flow import development as prior
from v426_periodic_context_guard.screen import array_hash
from v449_state_matched_visual_retrieval import qualify as index
from v451_clean_memory_envelope import qualify as qualified
from v452_envelope_ood_transfer import conditioner


ROOT = Path(__file__).resolve().parent
OUT = ROOT/'development'
ARM = 'memory_envelope'
BRANCH = OUT/ARM
PLAN = BRANCH/'plan.json'
BASE_POLICY = prior.locked.Policy
ANCHOR = index.prior.ROOT.parent/'v184_query_free_wrist_policy/development/summary.json'
V398 = index.prior.ROOT.parent/'v398_texture_rank_routing/verified_actual_prefix_140.json'
IDENTITY = ROOT.parent/'v454_task_identity_audit/task_identity.json'
read = index.read


def freeze():
    report = qualified.ROOT/'verified.json'
    receipt = read(report)
    p = qualified.checked()
    assert receipt['plan'] == p['identity_sha256'] and receipt['independent_clean_episodes'] == 71
    assert receipt['updated'] == receipt['new_rollouts'] == 0
    point_plan = read(index.prior.ROOT.parent/'v398_texture_rank_routing/development/texture_rank_router/plan.json')
    base = [r for r in read(ANCHOR)['rows'] if r['arm'] == 'query_free_wrist_alignment']
    assert len(base) == 140 and point_plan['cases'] == [r['case_id'] for r in base]
    assert all(r['checkpoint_sha256'] == p['checkpoint'] and r['protocol_sha256'] == point_plan['protocol'] for r in base)
    identity = read(IDENTITY)
    assert set(identity['cases']) == set(point_plan['cases'])
    sources = [Path(__file__), Path(conditioner.__file__), Path(conditioner.geometry.__file__), report,
        qualified.PLAN, index.PLAN, ANCHOR, V398, IDENTITY, ROOT/'GPU.sbatch', ROOT/'CPU.sbatch']
    plan = {key: point_plan[key] for key in ('point','cases','protocol','replan_steps','renderer','clean_fixture')}
    plan.update(arm=ARM, qualification=p['identity_sha256'], conditioner='fixed local affine support excess residual shrink',
                state_index=read(index.PLAN)['identity_sha256'], training_updates=0, plus_fit_inputs=0, shared_writes=0,
                task_identity=identity['benchmark_to_training'],
                direct_policy=True, development_only=True, sources={str(f):sha(f) for f in sources})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('ENVELOPE_DIRECT_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert digest({k:v for k,v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def serve(shard, job=None):
    import torch

    plan = checked()
    support = index.checked()
    assert support['identity_sha256'] == plan['state_index']

    class Policy(BASE_POLICY):
        def __init__(self, runtime, arm):
            super().__init__(runtime, arm)
            self.teacher = conditioner.Conditioner(runtime, support)

        @torch.no_grad()
        def action(self, current, seed):
            if getattr(self, 'ipc_preflight_active', False):
                return super().action(current, seed)
            call = self.calls
            original = self.runtime.predict_action
            used = []

            def corrected(obs, actual_seed):
                assert obs is current and actual_seed == seed + call
                cpu, gpu = torch.random.get_rng_state(), torch.cuda.get_rng_state()
                memory, stats = self.teacher.memories(obs, actual_seed)
                with (patch.object(self.runtime, 'action_conditioning_pass', return_value=(None, None)),
                      patch.object(self.runtime, 'memories', return_value=memory['envelope'])):
                    action = original(obs, actual_seed)
                assert torch.equal(cpu, torch.random.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
                assert action.shape == (8,7) and np.isfinite(action).all()
                used.append(actual_seed)
                note = dict(call=call, seed=actual_seed, sent_sha256=array_hash(action), issued=action.tolist(), diagnostics=stats)
                assert self.dest is not None
                with (self.dest/'envelope_trace.jsonl').open('a') as fd:
                    fd.write(json.dumps(note) + '\n')
                return action

            with patch.object(self.runtime, 'predict_action', corrected):
                result = super().action(current, seed)
            assert self.calls == call + 1 and used == [seed+call]
            return result

    with patch.multiple(prior, BASE=ROOT, OUT=OUT, ARMS=(ARM,), Policy=Policy):
        if job is None:
            prior.score(ARM, shard)
        else:
            slurm_done(job)
            with prior.evaluator(ARM):
                runner = prior.endpoint.RUNNER
                active, protocol = runner.checked()
                runner.audit(shard,job,active,protocol)


def compare(clean_only):
    p = checked()
    k = 1 if clean_only else 7
    index_plan = read(index.PLAN)
    training = {r['episode']: r['task'] for r in index_plan['index']}
    old = {r['case_id']:r for r in read(ANCHOR)['rows'] if r['arm']=='query_free_wrist_alignment'}
    best = {r['case']:r for r in read(V398)['rows']}
    counts = defaultdict(list)
    rows, hashes, checked_blocks = [], {}, 0
    for shard in range(k):
        path = BRANCH/f'verified_shard{shard}.json'
        report = read(path)
        assert report['eval_plan_sha256'] == p['identity_sha256']
        assert [r['case_id'] for r in report['rows']] == p['cases'][20*shard:20*(shard+1)]
        hashes[str(path)] = sha(path)
        for row in report['rows']:
            case = row['case_id']
            previous = old[case]
            assert all(row[f]==previous[f] for f in ('checkpoint_sha256','protocol_sha256','task_index','category','policy_seed','init_state_id'))
            cur, before = (Path(r['metadata']).parent for r in (row,previous))
            starts = [read(f/'canonical_start_guard.json') for f in (cur,before)]
            assert all(s['passed'] for s in starts) and starts[0]['actual']==starts[1]['actual']
            identity = p['task_identity'][str(row['task_index'])]
            assert starts[0]['actual']['instruction'] == identity['instruction']
            actions_path = cur/'actions.npy'
            assert sha(actions_path)==row['executed_action_array_sha256']
            applied = np.load(actions_path,allow_pickle=False)
            notes, plans = ([json.loads(line) for line in (cur/name).read_text().splitlines()]
                            for name in ('envelope_trace.jsonl','action_trace.jsonl'))
            assert len(notes)==len(plans)==(len(applied)+7)//8
            active = 0
            for i,(note,plan) in enumerate(zip(notes,plans,strict=True)):
                assert i==note['call']==plan['chunk'] and note['seed']==plan['video_seed']==row['policy_seed']+i
                commands = np.asarray(note['issued'])
                assert note['sent_sha256']==array_hash(commands)==plan['action_sha256']
                sent = applied[8*i:8*(i+1)].copy()
                sent[:,6]=sent[:,6]<0
                np.testing.assert_array_equal(sent,commands[:len(sent)])
                d = note['diagnostics']
                assert d['reference_task'] == identity['train_task'] and len(set(d['donor_episodes'])) == 6
                assert all(training[x] == d['reference_task'] for x in d['donor_episodes'])
                active += any(d['edited_elements'])
                checked_blocks += (len(sent)==8)
            record=dict(case=case,task=row['task_index'],category=row['category'],success=bool(row['success']),
                        native=bool(previous['success']),v398=bool(best[case]['success']),edited_blocks=active,metadata=row['metadata'])
            rows.append(record)
            counts[row['category']].append(record)
            if row['suite']=='plus':
                counts['Plus'].append(record)
    assert len(rows)==20*k
    summary={name:dict(n=len(c),new=sum(r['success'] for r in c),native=sum(r['native'] for r in c),
             v398=sum(r['v398'] for r in c),gains_vs_v398=[r['case'] for r in c if r['success'] and not r['v398']],
             losses_vs_v398=[r['case'] for r in c if r['v398'] and not r['success']]) for name,c in counts.items()}
    path=ROOT/f'verified_{len(rows):03}.json'
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],sources=hashes,checked_full_blocks=checked_blocks,
                    summary=summary,rows=rows,optimizer_updates=0,actual_direct_scored_rollouts=len(rows)))
    print('ENVELOPE_DIRECT_VERIFIED',summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='command',required=True)
    sub.add_parser('freeze')
    sub.add_parser('compare').add_argument('--clean-only', action='store_true')
    for action in ('score','audit'):
        parser=sub.add_parser(action)
        parser.add_argument('shard',type=int,choices=range(7))
        if action=='audit':
            parser.add_argument('job')
    a=vars(cli.parse_args())
    {'freeze':freeze,'score':serve,'audit':serve,'compare':compare}[a.pop('command')](**a)
