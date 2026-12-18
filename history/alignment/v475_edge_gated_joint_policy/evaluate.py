"""Deploy joint geometric readout behind the pre-existing clean-only first-frame gate."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v457_edge_gate_runtime import gate
from v473_joint_geometric_closedloop import evaluate as direct


ROOT = Path(__file__).resolve().parent
OUT = ROOT/'development'
PLAN = ROOT/'plan.json'
RECEIPT = Path(gate.__file__).parent/'verified.json'
ARMS, SHARDS, read = direct.ARMS, direct.SHARDS, direct.read
BASE_POLICY, ACTIVE_ACTION, WITNESS = direct.previous.BASE_POLICY,direct.action,direct.witness
PARENT_CHECKED = direct.checked
ZERO = np.zeros((14,14),dtype=np.float32)


def freeze():
    assert not PLAN.exists()
    base = direct.checked()
    witness = read(RECEIPT)
    assert witness['reset_checked'] and witness['rng_unchanged'] and witness['optimizer_updates'] == witness['new_rollouts'] == 0
    assert len(witness['rows'])==140 and witness['counts']['Clean']==0
    assert all(sha(f)==h for f,h in witness['sources'].items())
    calibration = read(gate.reference.CAL)
    assert calibration['only_original_clean'] and calibration['plan']==sha(gate.reference.PLAN)
    fields = ('point','cases','protocol','replan_steps','renderer','clean_fixture')
    common = {name:base[name] for name in fields}
    files = (Path(__file__), ROOT/'GPU.sbatch', ROOT/'CPU.sbatch', ROOT/'fixture.py', Path(gate.__file__), RECEIPT,
             gate.reference.PLAN, gate.reference.CAL, Path(gate.reference.__file__), direct.PLAN, Path(direct.__file__))
    p = dict(**common, cohorts=base['cohorts'], arms=ARMS, direct_policy=True, development_only=True,
             sources={str(f):sha(f) for f in files}, parent=base['identity_sha256'], optimizer_updates=0,
             fit_inputs_from_plus=0, shared_writes=0, formal_holdout_accessed=False,
             gate='Fixed v457. Observe both unedited first images once per episode; inactive uses native exactly.',
             selection='Same 20 clean and 40 original background cases as v473; no gate threshold changes.',
             clean_qualification='Both clean arms independently audited, task-region must match the 20/20 native outcome.')
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    for arm in ARMS:
        entry=dict(**common,arm=arm,direct_policy=True,development_only=True,sources={str(PLAN):sha(PLAN)})
        entry['identity_sha256']=digest(entry)
        folder=OUT/arm
        folder.mkdir(parents=True,exist_ok=True)
        assert not (folder/'plan.json').exists()
        write(folder/'plan.json',entry)
    print('EDGE_GATED_JOINT_PROTOCOL_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    # Verify the transitive encoder/geometry and data identities of the always-on source.
    assert PARENT_CHECKED()['identity_sha256']==p['parent']
    return p


class GatedPolicy(BASE_POLICY):
    def __init__(self,runtime,name):
        super().__init__(runtime,name)
        self.first = gate.FirstObservationGate()

    def reset(self):
        if hasattr(self,'first'):
            self.first.reset()
        return super().reset()

    def action(self,current,seed):
        if not getattr(self,'ipc_preflight_active',False):
            initial=self.calls==0
            assert (self.first.decision is None)==initial
            if initial:
                decision=self.first.evaluate(current)
                self.field.joint_enabled=bool(decision['active'])
                write(self.dest/'joint_gate.json',decision)
            else:
                assert self.field.joint_enabled==bool(self.first.decision['active'])
                assert self.first.decision['instruction']==current.instruction
        return super().action(current,seed)


def action(runtime,field,observation,seed,predict,shifted,device):
    if field.joint_enabled:
        return ACTIVE_ACTION(runtime,field,observation,seed,predict,shifted,device)
    output=predict(observation,seed)
    return output,dict(view_areas=[0,0],proprio=observation.proprio.tolist(),regions=[direct.array_hash(ZERO)]*2)


class IdentityCue:
    def weights(self,instruction,proprio,shifted=False):
        assert np.asarray(proprio).shape==(8,)
        return ZERO,ZERO


def witness(arm,row,reference,field):
    folder,old=(Path(r['metadata']).parent for r in (row,reference))
    receipt=folder/'joint_gate.json'
    observed=read(receipt)
    historic=next(r for r in read(RECEIPT)['rows'] if r['case']==row['case_id'])
    assert observed=={k:v for k,v in historic.items() if k not in ('case','category')}
    result=WITNESS(arm,row,reference,field if observed['active'] else IdentityCue())
    if not observed['active']:
        np.testing.assert_array_equal(np.load(folder/'actions.npy',allow_pickle=False),np.load(old/'actions.npy',allow_pickle=False))
        assert result['success']==bool(reference['success'])
    return dict(**result,gate_active=bool(observed['active']),gate_sha256=sha(receipt))


def run(stage,arm=None,shard=None,job=None,scope=None):
    if stage=='score' or stage=='audit':
        with (patch.multiple(direct,ROOT=ROOT,OUT=OUT,checked=checked,action=action),
              patch.object(direct.previous,'BASE_POLICY',GatedPolicy)):
            return direct.serve(arm,shard,job)
    if stage=='compare':
        with patch.multiple(direct,ROOT=ROOT,OUT=OUT,checked=checked,witness=witness):
            return direct.compare(scope)
    with patch.object(direct,'ROOT',ROOT):
        return direct.qualify(checked())


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze')
    sub.add_parser('qualify')
    sub.add_parser('compare').add_argument('scope',choices=('clean','background'))
    for n in ('score','audit'):
        command=sub.add_parser(n)
        command.add_argument('arm',choices=ARMS)
        command.add_argument('shard',type=int,choices=SHARDS)
        if n=='audit':
            command.add_argument('job')
    a=vars(cli.parse_args())
    if a['stage']=='freeze':
        freeze()
    else:
        run(**a)
