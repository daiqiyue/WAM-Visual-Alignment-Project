"""Run the verified joint camera cue with frozen native weights in the real simulator."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v426_periodic_context_guard.screen import array_hash
from v466_projected_grasp_closedloop import evaluate as previous
from v467_projected_grasp_background import evaluate as background
from v472_joint_geometric_readout import probe as dual


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'development'
PLAN = ROOT / 'plan.json'
ARMS = previous.ARMS
SHARDS = (0, *background.SHARDS)
RUNNER, prior, read = background.RUNNER, previous.prior, previous.read


def freeze():
    assert not PLAN.exists()
    joint, single = dual.checked(), previous.checked()
    results = dual.ROOT / 'matched_reader_comparison.json'
    packet = read(results)
    assert packet['fixed_state_only'] and packet['optimizer_updates'] == packet['background_fit_inputs'] == 0
    assert len(packet['rows']) == 80 and len(packet['held']) == 20
    assert all(sha(f) == h for f,h in packet['sources'].items())
    assert joint['checkpoint'] == single['point']['receipt']['sha256']
    cohort = {'0':single['cases'][:20], **background.cohort(single,previous.baseline.anchor())}
    assert len(set(sum(cohort.values(),[]))) == 60
    protocol = {k:single[k] for k in ('point','cases','protocol','replan_steps','renderer','clean_fixture')}
    files = (Path(__file__), Path(dual.__file__), dual.PLAN, results, Path(previous.__file__), previous.PLAN,
             Path(background.__file__), Path(RUNNER.__file__), Path(RUNNER.reference.__file__),
             previous.baseline.ANCHOR, previous.baseline.V398, ROOT/'fixture.py', ROOT/'GPU.sbatch', ROOT/'CPU.sbatch')
    p = dict(cohorts=cohort, arms=ARMS, fit_inputs_from_plus=0, optimizer_updates=0, shared_writes=0,
             formal_holdout_accessed=False, direct_policy=True, development_only=True,
             clean_qualification='Both clean arms independently audited and task-region must preserve 20/20.',
             selection='Canonical 20 clean and all canonical 40 background episodes, in original order.',
             sources={str(f):sha(f) for f in files}, **protocol)
    p['identity_sha256'] = digest(p)
    write(PLAN,p)
    for arm in ARMS:
        entry = dict(**protocol, arm=arm, direct_policy=True, development_only=True, sources={str(PLAN):sha(PLAN)})
        entry['identity_sha256'] = digest(entry)
        folder = OUT/arm
        folder.mkdir(parents=True,exist_ok=True)
        assert not (folder/'plan.json').exists()
        write(folder/'plan.json',entry)
    print('JOINT_DIRECT_PROTOCOL_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f,h in p['sources'].items())
    return p


def qualify(p):
    path = ROOT/'verified_clean.json'
    record = read(path)
    assert record['plan'] == p['identity_sha256'] and record['optimizer_updates'] == 0
    assert record['totals']['task_region'] == 20 and len(record['rows']) == 20
    assert all(r['native'] and r['task_region']['success'] and 'shifted_region' in r for r in record['rows'].values())
    assert all(sha(f) == h for f,h in record['sources'].items())


def action(runtime, field, observation, seed, predict, shifted, device):
    import torch

    regions = field.weights(observation.instruction, observation.proprio, shifted)
    tensors = [torch.from_numpy(a.ravel()).to(device) for a in regions]
    with dual.apply(runtime,*tensors) as hooks:
        result = predict(observation,seed)
    areas = [int(np.count_nonzero(a)) for a in regions]
    assert all(len(h) == (32 if n else 0) for h,n in zip(hooks,areas,strict=True))
    return result, dict(view_areas=areas, proprio=observation.proprio.tolist(), regions=[array_hash(a) for a in regions])


def serve(arm, shard, job=None):
    import torch

    p = checked()
    assert arm in ARMS and shard in SHARDS
    if shard:
        qualify(p)

    class Policy(previous.BASE_POLICY):
        def __init__(self, runtime, name):
            super().__init__(runtime,name)
            self.field = dual.TwoViewCue()

        @torch.no_grad()
        def action(self, current, seed):
            if getattr(self,'ipc_preflight_active',False):
                return super().action(current,seed)
            chunk, predict = self.calls,self.runtime.predict_action
            seen = []

            def corrected(obs,key):
                assert obs is current and key == seed + chunk
                cpu,gpu = torch.random.get_rng_state(),torch.cuda.get_rng_state()
                device = torch.device('cuda',torch.cuda.current_device())
                output, receipt = action(self.runtime,self.field,obs,key,predict,arm=='shifted_region',device)
                assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
                seen.append(key)
                trace = dict(chunk=chunk,seed=key, action_sha256=array_hash(output),issued=output.tolist(), **receipt)
                with (self.dest/'joint_region_trace.jsonl').open('a') as f:
                    f.write(json.dumps(trace)+'\n')
                return output

            with patch.object(self.runtime,'predict_action',corrected):
                result = super().action(current,seed)
            assert self.calls == chunk+1 and seen == [seed+chunk]
            return result

    def select(protocol, index):
        assert index == shard and protocol['identity_sha256'] == p['protocol']
        return background.select(protocol, index, p['cohorts'])

    with (patch.multiple(prior,BASE=ROOT,OUT=OUT,ARMS=ARMS,Policy=Policy),
          patch.object(RUNNER.reference,'cases_for_shard',select)):
        if job is None:
            prior.score(arm,shard)
        else:
            slurm_done(job)
            with prior.evaluator(arm):
                contract,protocol = RUNNER.checked()
                RUNNER.audit(shard,job,contract,protocol)


def witness(arm,row,reference,field):
    keys = ('checkpoint_sha256','protocol_sha256','task_index','category','policy_seed','init_state_id')
    assert all(row[k] == reference[k] for k in keys)
    loc,anchor = (Path(x['metadata']).parent for x in (row,reference))
    guard,old = (read(f/'canonical_start_guard.json') for f in (loc,anchor))
    assert guard['passed'] and old['passed'] and guard['actual'] == old['actual']
    file = loc/'actions.npy'
    assert sha(file) == row['executed_action_array_sha256']
    actions = np.load(file,allow_pickle=False)
    trace = loc/'joint_region_trace.jsonl'
    rows,service = ([json.loads(x) for x in f.read_text().splitlines()] for f in (trace,loc/'action_trace.jsonl'))
    assert len(rows) == len(service) == (len(actions)+7)//8
    for idx,(stored,actual) in enumerate(zip(rows,service,strict=True)):
        key = row['policy_seed']+idx
        assert idx == stored['chunk'] == actual['chunk'] and key == stored['seed'] == actual['video_seed']
        observed = np.asarray(stored['proprio'],dtype=np.float32)
        if idx == 0:
            assert array_hash(observed) == guard['actual']['proprio_sha256']
        maps = field.weights(guard['actual']['instruction'],observed,arm=='shifted_region')
        assert stored['regions'] == [array_hash(m) for m in maps]
        assert stored['view_areas'] == [int(np.count_nonzero(m)) for m in maps]
        issued = np.asarray(stored['issued'],dtype=actions.dtype)
        assert array_hash(issued) == stored['action_sha256'] == actual['action_sha256']
        sent = actions[8*idx:8*(idx+1)].copy()
        sent[:,6] = sent[:,6]<0
        np.testing.assert_array_equal(sent,issued[:len(sent)])
    return dict(success=bool(row['success']),steps=len(actions),metadata=row['metadata'],trace_sha256=sha(trace),
                planned_blocks=len(rows), first_view_areas=rows[0]['view_areas'])


def compare(scope):
    p = checked()
    if scope == 'background':
        qualify(p)
    shards = (0,) if scope == 'clean' else background.SHARDS
    reference = previous.baseline.anchor()
    best = {r['case']:r['success'] for r in read(previous.baseline.V398)['rows']}
    field = dual.TwoViewCue()
    records,sources = {},{}
    for arm in ARMS:
        branch = OUT/arm
        for shard in shards:
            proof = branch/f'verified_shard{shard}.json'
            doc = read(proof)
            slurm_done(doc['job'])
            assert doc['eval_plan_sha256'] == read(branch/'plan.json')['identity_sha256']
            assert [r['case_id'] for r in doc['rows']] == p['cohorts'][str(shard)]
            sources[str(proof)] = sha(proof)
            for r in doc['rows']:
                key = r['case_id']
                native = reference[key]
                value = records.setdefault(key,dict(native=bool(native['success']), v398=bool(best[key]), task=r['task_index']))
                value[arm] = witness(arm,r,native,field)
    assert len(records) == len(shards)*20
    sums = {arm:sum(r[arm]['success'] for r in records.values()) for arm in ARMS}
    sums.update({k:sum(r[k] for r in records.values()) for k in ('native','v398')})
    paired = {}
    for arm,ref in (('task_region','native'),('shifted_region','native'),('task_region','shifted_region')):
        values = [(case,r[arm]['success'],r[ref] if ref=='native' else r[ref]['success']) for case,r in records.items()]
        paired[f'{arm}_vs_{ref}'] = dict(gains=[k for k,a,b in values if a and not b],losses=[k for k,a,b in values if b and not a])
    dest = ROOT/f'verified_{scope}.json'
    assert not dest.exists()
    write(dest,dict(plan=p['identity_sha256'],rows=records,totals=sums,paired=paired,sources=sources,optimizer_updates=0))
    print('JOINT_DIRECT_VERIFIED',scope,sums,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze')
    stages.add_parser('qualify')
    stages.add_parser('compare').add_argument('scope',choices=('clean','background'))
    for name in ('score','audit'):
        route=stages.add_parser(name)
        route.add_argument('arm',choices=ARMS)
        route.add_argument('shard',type=int,choices=SHARDS)
        if name=='audit':
            route.add_argument('job')
    args=vars(cli.parse_args())
    {'freeze':freeze,'qualify':lambda:qualify(checked()),'score':serve,'audit':serve,'compare':compare}[args.pop('stage')](**args)
