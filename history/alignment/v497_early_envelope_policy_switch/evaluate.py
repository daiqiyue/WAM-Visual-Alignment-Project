"""Direct comparison of a frozen policy handoff at an earlier causal alarm."""

from argparse import ArgumentParser
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v494_pregrasp_policy_switch import evaluate as prior

from . import gate


ROOT=Path(__file__).resolve().parent
ARM='early_envelope_policy_switch'
OUT=ROOT/'development'
BRANCH=OUT/ARM
PLAN=BRANCH/'plan.json'
READOUT=ROOT.parent/'v496_early_approach_envelope/verified.json'
read=prior.read


def verify_gate(summary,protocol):
    native=prior.reference.raw_roster()
    cases={case['case_id']:case for case in protocol['cases']}
    warnings={}
    for row in read(prior.ARCHIVE)['rows']:
        cid=row['case']
        trace=Path(row['metadata']).with_name('trajectory_route.jsonl')
        assert sha(trace)==row['trace_sha256']==summary['sources'][str(trace)]
        path=Path(native[cid]['metadata']).with_name('actions.npy')
        assert sha(path)==native[cid]['executed_action_array_sha256']==summary['sources'][str(path)]
        actions=np.load(path,allow_pickle=False)
        detector=gate.Gate(summary['bands'])
        instruction=read(cases[cid]['canonical_start_reference'])['instruction']
        first=None
        limit=row['switch_step']
        for raw in trace.read_text().splitlines():
            sample=json.loads(raw)
            step=sample['step']
            if (limit is not None and step>limit) or step>128:
                break
            assert step==8*detector.calls
            if detector.observe(instruction,sample['proprio'])['trigger']:
                first=step
                break
            detector.record(actions[step:step+8,6]>0)
        assert first==summary['rows'][cid]['first_warning'],(cid,first)
        warnings[cid]=first
    assert len(warnings)==140 and sum(step is not None for step in warnings.values())==28
    return warnings


def freeze():
    gate.fixture()
    parent,protocol=prior.checked()
    data=read(READOUT)
    assert data['new_optimizer_updates']==data['new_scored_rollouts']==0 and not data['future_policy_observations']
    assert data['report']['Clean']['hit']==0 and data['report']['Plus']['hit']==28
    assert data['report']['Plus']['at_or_before_64']==23
    assert len(data['validated_demonstrations'])==71
    assert sum(row['first_warning'] is not None for row in data['validated_demonstrations'])==4
    warnings=verify_gate(data,protocol)
    plan={key:parent[key] for key in ('point','cases','protocol','replan_steps','clean_fixture','renderer',
                                    'original_clean_only','score_all_cases','development_only','optimizer_updates','shared_writes')}
    recipe=dict(parent['recipe'],rules=data['bands'],switch_rule='two consecutive clean-relative position departures before sustained closure, through step 128')
    sources=dict(parent['sources'])
    for path in (prior.PLAN,Path(__file__),Path(gate.__file__),READOUT,ROOT/'GPU.sbatch',ROOT/'CPU.sbatch'):
        sources[str(path)]=sha(path)
    plan.update(arm=ARM,recipe=recipe,recipe_sha256=digest(recipe),sources=sources,archived_first_triggers=warnings)
    plan['identity_sha256']=digest(plan)
    BRANCH.mkdir(parents=True,exist_ok=True)
    assert not PLAN.exists()
    write(PLAN,plan)
    print('EARLY_ENVELOPE_SWITCH_LOCKED',plan['identity_sha256'],flush=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score','audit','launch'))
    cli.add_argument('args',nargs='*')
    options=cli.parse_args()
    if options.stage=='freeze':
        freeze()
        return
    with patch.multiple(prior,ROOT=ROOT,ARM=ARM,OUT=OUT,BRANCH=BRANCH,PLAN=PLAN,gate=gate):
        {'score':lambda:prior.score(int(options.args[0])),'audit':lambda:prior.audit(options.args),
         'launch':lambda:prior.launch(options.args[0])}[options.stage]()


if __name__=='__main__':
    main()
