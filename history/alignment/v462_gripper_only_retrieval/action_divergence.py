"""Locate the first change in the executed clean or LIBERO-Plus paired actions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v433_motion_readout_development.trace_contrast import commands, first_change, read


ROOT = Path(__file__).resolve().parent
ANCHOR = ROOT.parent/'v184_query_free_wrist_policy/development/summary.json'
ARMS = ('matched_gripper', 'shifted_gripper')


def contrast(a, b):
    first = first_change(a,b)
    result = dict(first_execution_difference=first,first_translation_difference=first_change(a,b,slice(0,3)),
                  first_rotation_difference=first_change(a,b,slice(3,6)),first_gripper_difference=first_change(a,b,slice(6,7)),
                  same_command_prefix=min(len(a),len(b)) if first is None else first,
                  step_counts=[len(a),len(b)],first_difference_only_gripper=False,first_different_chunk_pose_exact=None)
    if first is not None:
        result['first_difference_only_gripper'] = bool(a[first,6]!=b[first,6] and np.array_equal(a[first,:6],b[first,:6]))
        start = first//8*8
        end = min(start+8,len(a),len(b))
        result['first_different_chunk_pose_exact'] = bool(np.array_equal(a[start:end,:6],b[start:end,:6]))
    return result


def run(scope):
    contrast_file = ROOT/f'paired_{scope}.json'
    source = read(contrast_file)
    assert source['direct_rollouts']==2*len(source['rows']) and source['optimizer_updates']==0
    assert all(sha(f)==h for f,h in source['sources'].items())
    roster = {r['case_id']:r for r in read(ANCHOR)['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert len(roster)==140
    archived = {}
    for arm in ARMS:
        rows = [r for shard in range(1 if scope=='clean' else 7)
                for r in read(ROOT/'development'/arm/f'verified_shard{shard}.json')['rows']]
        archived[arm] = {r['case_id']:r for r in rows}
        assert len(rows)==len(archived[arm])==len(source['rows'])
    rows, input_hashes = [], {}
    for r in source['rows']:
        case = r['case']
        references = {'native':roster[case],**{arm:archived[arm][case] for arm in ARMS}}
        assert all(references[arm]['metadata']==r[f'{arm.split("_")[0]}_metadata'] for arm in ARMS)
        traces, guards = {}, []
        for arm,reference in references.items():
            directory = Path(reference['metadata']).parent
            action, guard = directory/'actions.npy',directory/'canonical_start_guard.json'
            h = sha(action)
            assert h==reference['executed_action_array_sha256']
            input_hashes[str(action)] = h
            input_hashes[str(guard)] = sha(guard)
            traces[arm] = commands(directory)
            pose = read(guard)
            assert pose['passed']
            guards.append(pose['actual'])
        assert guards[0]==guards[1]==guards[2]
        outcomes = {arm:contrast(traces[arm],traces['native']) for arm in ARMS}
        outcomes['matched_vs_shifted']=contrast(*(traces[arm] for arm in ARMS))
        if not r['gated']:
            assert all(c['first_execution_difference'] is None and len(set(c['step_counts']))==1 for c in outcomes.values())
        rows.append(dict(case=case,category=r['category'],gated=r['gated'],comparisons=outcomes))
    result = {}
    for label in (*ARMS,'matched_vs_shifted'):
        changes = [r['comparisons'][label] for r in rows if r['comparisons'][label]['first_execution_difference'] is not None]
        result[label]=dict(cases=len(rows),execution_differed=len(changes),
                           first_difference_only_gripper=sum(c['first_difference_only_gripper'] for c in changes),
                           first_different_chunk_pose_exact=sum(c['first_different_chunk_pose_exact'] for c in changes))
    out = ROOT/f'action_divergence_{scope}.json'
    assert not out.exists()
    write(out,dict(paired_source=sha(contrast_file),readback_source=sha(Path(__file__)),
                   archived_inputs=input_hashes,step_index='zero-based actual execution',summary=result,rows=rows,
                   scope='Exact canonical starts and executed command prefixes. Intermediate rendered frame equality was not measured.',
                   new_rollouts=0,optimizer_updates=0))
    print('GRIPPER_EXECUTED_DIVERGENCE',result,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scope',choices=('clean','development'))
    run(parser.parse_args().scope)
