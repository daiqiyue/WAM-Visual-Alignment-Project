"""Exercise the command auditor with real archive traces and a corrupted seed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import sha, write

from . import evaluate


def run():
    root = Path(__file__).resolve().parent
    plan = evaluate.checked()
    qpath = root/'GPU_7251007/qualified.json'
    qualification = evaluate.read(qpath)
    assert qualification['plan']==plan['identity_sha256']
    arm = evaluate.ARMS[0]
    old = evaluate.anchor()
    paths, proof, command_count = [], [], 0
    with TemporaryDirectory() as directory:
        output = Path(directory)
        branch = output/arm
        for case in plan['cases'][:20]:
            baseline = old[case]
            original = Path(baseline['metadata']).parent
            target = branch/'cases'/case
            target.mkdir(parents=True)
            for name in ('actions.npy','canonical_start_guard.json','action_trace.jsonl'):
                (target/name).symlink_to(original/name)
            observed = evaluate.read(original/'canonical_start_guard.json')['actual']
            similarity = qualification['scores'][case]
            decision = dict(instruction=observed['instruction'],task=plan['instruction_tasks'][observed['instruction']],
                            similarity=similarity,active=similarity<plan['threshold'])
            applied = np.load(original/'actions.npy',allow_pickle=False)
            action_rows = [json.loads(line) for line in (original/'action_trace.jsonl').read_text().splitlines()]
            with (target/'gripper_trace.jsonl').open('x') as stream:
                for i,src in enumerate(action_rows):
                    issued = applied[8*i:8*(i+1)].copy()
                    issued[:,6] = issued[:,6]<0
                    # The simulator may end mid-chunk. Pad the unavailable
                    # suffix in this fixture while retaining the executed prefix.
                    if len(issued)<8:
                        full = np.zeros((8,7),dtype=issued.dtype)
                        full[:len(issued)] = issued
                        issued = full
                    sent = evaluate.array_hash(issued)
                    assert sent==src['action_sha256'] or len(applied[8*i:8*(i+1)])<8
                    record = dict(decision=decision,chunk=i,seed=src['video_seed'],action_sha256=sent,
                                  native_gripper=issued[:,6].tolist(),candidate_gripper=issued[:,6].tolist(),sent=issued.tolist())
                    stream.write(json.dumps(record)+'\n')
                    if sent!=src['action_sha256']:
                        # No historic planner output is retained after early
                        # termination. Use a local trace with the same prefix.
                        src['action_sha256'] = sent
            if len(applied)%8:
                (target/'action_trace.jsonl').unlink()
                (target/'action_trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in action_rows))
            row = dict(baseline,metadata=str(target/'metadata.json'))
            proof.append(row)
            paths.append(target/'gripper_trace.jsonl')
            command_count+=len(applied)
        write(branch/'verified_shard0.json',dict(rows=proof))
        first = paths[0]
        records = [json.loads(line) for line in first.read_text().splitlines()]
        records[0]['seed']+=1
        first.write_text(''.join(json.dumps(r)+'\n' for r in records))
        with patch.object(evaluate,'OUT',output):
            try:
                evaluate.audit_commands(arm,0,plan,qualification)
            except AssertionError:
                pass
            else:
                raise AssertionError('the command auditor accepted a wrong seed')
            records[0]['seed']-=1
            first.write_text(''.join(json.dumps(r)+'\n' for r in records))
            evaluate.audit_commands(arm,0,plan,qualification)
        comparison = evaluate.read(branch/'verified_commands_shard0.json')
        assert len(comparison['rows'])==20 and sum(r['gated'] for r in comparison['rows'])==2
        assert all(r['success']==r['native'] and r['gripper_commands_changed']==0 for r in comparison['rows'])
    receipt = root/'audit_cpu_check.json'
    assert not receipt.exists()
    write(receipt,dict(plan=plan['identity_sha256'],qualification=sha(qpath),fixture=sha(Path(__file__)),
                       archived_cases=20,real_executed_commands=command_count,terminal_suffixes_are_fixture_only=True,
                       strict_seed_rejection=True,synthetic_intervention=True,optimizer_updates=0,new_rollouts=0))
    print('GRIPPER_COMMAND_AUDITOR_FIXTURE_VERIFIED',20,command_count,flush=True)


if __name__=='__main__':
    run()
