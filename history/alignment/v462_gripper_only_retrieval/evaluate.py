"""Qualify and score the frozen gripper-only intervention in the original simulator."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v363_shared_noise_flow import development as prior
from v426_periodic_context_guard.screen import array_hash
from v440_clean_patch_memory_retrieval import probe as retrieval

from . import commands


ROOT = Path(__file__).resolve().parent
OUT = ROOT/'development'
PLAN = ROOT/'plan.json'
ARMS = ('matched_gripper','shifted_gripper')
ANCHOR = ROOT.parent/'v184_query_free_wrist_policy/development/summary.json'
V398 = ROOT.parent/'v398_texture_rank_routing/verified_actual_prefix_140.json'
POINT = ROOT.parent/'v398_texture_rank_routing/development/texture_rank_router/plan.json'
FAMILIARITY = ROOT.parent/'v455_instruction_matched_familiarity'
PATCH_AUDIT = ROOT.parent/'v459_instruction_matched_patch_retrieval/verified.json'
GRIP_AUDIT = ROOT.parent/'v461_retrieval_gripper_signal/dino_gated_gripper_check.json'
BASE_POLICY = prior.locked.Policy
read = retrieval.read


def anchor():
    entries = [row for row in read(ANCHOR)['rows'] if row['arm']=='query_free_wrist_alignment']
    assert len(entries)==140 and len({r['case_id'] for r in entries})==140
    return {r['case_id']:r for r in entries}


def freeze():
    assert not PLAN.exists()
    old, point, baseline = read(retrieval.PLAN), read(POINT), anchor()
    assert point['cases']==list(baseline) and point['replan_steps']==8
    assert all(r['checkpoint_sha256']==point['point']['receipt']['sha256']==old['checkpoint']
               and r['protocol_sha256']==point['protocol'] for r in baseline.values())
    familiarity, source = read(FAMILIARITY/'verified.json'), FAMILIARITY/'GPU_7250499.json'
    assert familiarity['raw_sha256']==sha(source)
    cases = read(source)['rows']
    assert {r['case'] for r in cases}==set(baseline)
    originals = read(ROOT.parent/'v459_instruction_matched_patch_retrieval/plan.json')
    evidence = read(PATCH_AUDIT)
    assert evidence['held_clean_rows_exact']==20 and evidence['bank_sha256']==originals['expected_bank']
    assert read(FAMILIARITY/'plan.json')['train']==old['roster']['train']
    cutoff = familiarity['scores']['later_bank']['cutoff']
    assert read(GRIP_AUDIT)['threshold']==cutoff
    fixtures = []
    for group,active in (('Clean',False),('Clean',True),('Background Textures',True)):
        sample = next(r for r in cases if r['category']==group and (r['scores']['later_bank']<cutoff)==active)
        actions = Path(baseline[sample['case']]['metadata']).with_name('actions.npy')
        fixtures.append(dict(case=sample['case'],active=active,source=str(actions),sha256=sha(actions)))
    assets = (Path(__file__),Path(commands.__file__),ROOT/'GPU.sbatch',ROOT/'CPU.sbatch',ROOT/'runtime_cpu_check.json',
              ROOT/'splice_cpu_check.json',POINT,ANCHOR,V398,retrieval.PLAN,PATCH_AUDIT,GRIP_AUDIT,
              FAMILIARITY/'plan.json',FAMILIARITY/'verified.json',source,
              ROOT.parent/'v459_instruction_matched_patch_retrieval/plan.json')
    plan = dict(arms=ARMS, cases=point['cases'], expected_bank=evidence['bank_sha256'], threshold=cutoff,
                instruction_tasks=originals['instruction_to_train_task'], checkpoint=old['checkpoint'],
                locked_observations=sha(source), fixtures=fixtures, protocol=point['protocol'],
                weight_updates=0, plus_fit_inputs=0, team_storage_writes=0, formal_holdout=False,
                sources={str(f):sha(f) for f in assets}, replan_steps=8)
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    common = {k:point[k] for k in ('point','cases','protocol','replan_steps','renderer','clean_fixture')}
    for arm in ARMS:
        p = dict(**common,arm=arm,qualification=plan['identity_sha256'],direct_policy=True,development_only=True,
                 sources={str(PLAN):sha(PLAN)})
        p['identity_sha256']=digest(p)
        write(OUT/arm/'plan.json',p)
    print('GRIPPER_ONLY_DIRECT_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def controller(runtime, plan, arm):
    assert arm in ARMS
    return commands.PatchGripper(runtime,read(retrieval.PLAN),plan['instruction_tasks'],plan['threshold'],
                                 plan['expected_bank'],shifted=(arm=='shifted_gripper'))


def qualify():
    import torch
    from wrappers.models import CurrentObservation
    from v259_gallery_attention import probe as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, archive, native_plan = checked(), retrieval.slots.checked(), native.checked()
    assert native_plan['source_checkpoint']['receipt']['sha256']==p['checkpoint']
    dst = ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    dst.mkdir()
    rt = retrieval.slots.regional.restored(dst,archive,native_plan['source_checkpoint'],native_plan)
    fingerprint = FrozenCheckpointFingerprint()
    initial = fingerprint(rt.model)
    assert initial==native_plan['source_checkpoint']['fingerprint'] and len(fingerprint.parameters)==336
    rt.model.requires_grad_(False)
    reader = controller(rt,p,'matched_gripper')
    source = FAMILIARITY/'GPU_7250499.json'
    assert sha(source)==p['locked_observations']
    specs = read(source)['rows']
    old_observation_hash = read(ROOT.parent/'v442_clean_familiarity_transfer/plan.json')['sources']
    fixtures = {row['case']:row for row in p['fixtures']}
    baseline = anchor()
    scores, probes = {}, {}
    for row in specs:
        path = row['observation']
        assert sha(path)==old_observation_hash[path]
        with np.load(path,allow_pickle=False) as packet:
            current = CurrentObservation(packet['image'],packet['wrist_image'],packet['proprio'],str(packet['instruction'].item()))
        task = p['instruction_tasks'][current.instruction]
        assert task==row['reference_task'] and current.instruction==row['instruction']
        query = reader.encode(current)
        _, similarities = retrieval.retrieval.select(query,reader.bank[task][0])
        score = float(similarities.median())
        assert abs(score-row['scores']['later_bank']) < 1e-6
        scores[row['case']] = score
        if row['case'] not in fixtures:
            continue
        f = fixtures[row['case']]
        assert sha(f['source'])==f['sha256']
        expected = np.load(f['source'],allow_pickle=False)[:8].copy()
        expected[:,6] = expected[:,6]<0
        seed = baseline[row['case']]['policy_seed']
        for arm in ARMS:
            reader.shifted = arm=='shifted_gripper'
            chosen, note = reader.commands(current,seed,rt.predict_action,first=True)
            assert note['decision']['active']==f['active'] and note['decision']['similarity']==score
            np.testing.assert_array_equal(chosen[:,:6],expected[:,:6])
            np.testing.assert_array_equal(note['native_gripper'],expected[:,6])
            np.testing.assert_array_equal(chosen[:,6],note['candidate_gripper'])
            probes[f"{row['case']}:{arm}"] = dict(note,policy_seed=seed,action_sha256=array_hash(chosen))
    assert len(probes)==6 and len(scores)==140 and initial==fingerprint(rt.model)
    write(dst/'qualified.json',dict(plan=p['identity_sha256'],scores=scores,fixtures=probes,optimizer_updates=0,new_rollouts=0))
    print('GRIPPER_GPU_QUALIFIED',len(scores),len(probes),flush=True)


def audit_commands(arm, shard, plan, q):
    branch = OUT/arm
    proof_path = branch/f'verified_shard{shard}.json'
    proof = read(proof_path)
    assert [r['case_id'] for r in proof['rows']]==plan['cases'][20*shard:20*(shard+1)]
    old = anchor()
    best = {r['case']:r for r in read(V398)['rows']}
    rows = []
    for row in proof['rows']:
        case = row['case_id']
        baseline = old[case]
        assert all(row[k]==baseline[k] for k in ('checkpoint_sha256','protocol_sha256','task_index','category','policy_seed','init_state_id'))
        target, ref = (Path(r['metadata']).parent for r in (row,baseline))
        t_start, n_start = (read(d/'canonical_start_guard.json') for d in (target,ref))
        assert t_start['passed'] and n_start['passed'] and t_start['actual']==n_start['actual']
        action_file = target/'actions.npy'
        assert sha(action_file)==row['executed_action_array_sha256']
        actually_sent = np.load(action_file,allow_pickle=False)
        notes, traces = ([json.loads(line) for line in (target/f).read_text().splitlines()]
                         for f in ('gripper_trace.jsonl','action_trace.jsonl'))
        assert len(notes)==len(traces)==(len(actually_sent)+7)//8 and len(notes)>0
        picked = notes[0]['decision']
        assert abs(q['scores'][case]-picked['similarity']) < 1e-6
        assert picked['active']==(picked['similarity']<plan['threshold'])
        assert picked['instruction']==t_start['actual']['instruction']
        assert picked['task']==plan['instruction_tasks'][picked['instruction']]
        changed = 0
        for i,(note,trace) in enumerate(zip(notes,traces,strict=True)):
            assert note['decision']==picked and i==note['chunk']==trace['chunk']
            assert note['seed']==trace['video_seed']==row['policy_seed']+i
            commands = np.asarray(note['sent'],dtype=actually_sent.dtype)
            assert note['action_sha256']==array_hash(commands)==trace['action_sha256']
            sent = actually_sent[8*i:8*(i+1)].copy()
            sent[:,6] = sent[:,6]<0
            np.testing.assert_array_equal(sent,commands[:len(sent)])
            np.testing.assert_array_equal(commands[:,6],note['candidate_gripper'])
            changed += np.count_nonzero(commands[:len(sent),6]!=note['native_gripper'][:len(sent)])
        if not picked['active']:
            assert changed==0 and row['success']==baseline['success']
            np.testing.assert_array_equal(actually_sent,np.load(ref/'actions.npy',allow_pickle=False))
        rows.append(dict(case=case,category=row['category'],task=row['task_index'],gated=picked['active'],
                         success=row['success'],native=baseline['success'],v398=best[case]['success'],
                         examined_blocks=len(notes),gripper_commands_changed=int(changed),metadata=row['metadata']))
    assert len(rows)==20
    target = branch/f'verified_commands_shard{shard}.json'
    assert not target.exists()
    write(target,dict(plan=plan['identity_sha256'],proof=sha(proof_path),rows=rows,optimizer_updates=0))
    print('GRIPPER_DIRECT_COMMANDS_VERIFIED',arm,shard,sum(r['success'] for r in rows),
          sum(r['gated'] for r in rows),sum(r['gripper_commands_changed'] for r in rows),flush=True)


def serve(arm, shard, qualified, job=None):
    p = checked()
    assert arm in ARMS
    slurm_done(qualified)
    q = read(ROOT/f'GPU_{qualified}/qualified.json')
    assert q['plan']==p['identity_sha256'] and len(q['scores'])==140 and len(q['fixtures'])==6

    class Policy(BASE_POLICY):
        def __init__(self, runtime, name):
            super().__init__(runtime,name)
            self.gripper = controller(runtime,p,name)

        def action(self, current, seed):
            if getattr(self,'ipc_preflight_active',False):
                return super().action(current,seed)
            chunk = self.calls
            original = self.runtime.predict_action
            used = []

            def controlled(obs, actual_seed):
                assert obs is current and actual_seed==seed+chunk
                sent, note = self.gripper.commands(obs,actual_seed,original,first=(chunk==0))
                if chunk==0:
                    assert self.case_id in q['scores'] and abs(note['decision']['similarity']-q['scores'][self.case_id]) < 1e-6
                trace=dict(**note,chunk=chunk,seed=actual_seed,action_sha256=array_hash(sent),sent=sent.tolist())
                with (self.dest/'gripper_trace.jsonl').open('a') as stream:
                    stream.write(json.dumps(trace)+'\n')
                used.append(actual_seed)
                return sent

            with patch.object(self.runtime,'predict_action',controlled):
                result = super().action(current,seed)
            assert self.calls==chunk+1 and used==[seed+chunk]
            return result

    with patch.multiple(prior,BASE=ROOT,OUT=OUT,ARMS=ARMS,Policy=Policy):
        if job is None:
            prior.score(arm,shard)
        else:
            slurm_done(job)
            with prior.evaluator(arm):
                runner = prior.endpoint.RUNNER
                contract, protocol = runner.checked()
                runner.audit(shard,job,contract,protocol)
            audit_commands(arm,shard,p,q)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze')
    stages.add_parser('qualify')
    for mode in ('score','audit'):
        entry = stages.add_parser(mode)
        entry.add_argument('arm',choices=ARMS)
        entry.add_argument('shard',type=int,choices=range(7))
        entry.add_argument('qualified')
        if mode=='audit':
            entry.add_argument('job')
    args = vars(cli.parse_args())
    {'freeze':freeze,'qualify':qualify,'score':serve,'audit':serve}[args.pop('stage')](**args)
