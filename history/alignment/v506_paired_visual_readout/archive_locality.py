"""Check one- and two-patch pair errors without a wraparound boundary."""

from pathlib import Path

import numpy as np

from v33.common import now, sha, write

from .archive_readout import ARCHIVE, BASE, PLAN, loss, read, relation


def order(axis, distance):
    rows, cols = np.indices((8,8))
    if axis=='horizontal':
        cols ^= distance
    else:
        rows ^= distance
    return (rows*8+cols).ravel()


def main():
    previous = BASE/'archived_clean_readout.json'
    old, plan = read(previous), read(PLAN)
    assert all(sha(path)==value for path,value in old['sources'].items())
    by_slice = {(r['window'],r['reader'],r['view']):r for r in old['rows']}
    proof = read(ARCHIVE)
    sources = read(proof['GPU_result'])
    active = {r['index']:r for r in sources['samples'] if r['split']=='validation'}
    operators = {(axis,dist):order(axis,dist) for axis in ('horizontal','vertical') for dist in (1,2,4)}
    for (axis,dist), index in operators.items():
        np.testing.assert_array_equal(np.sort(index),np.arange(64))
        r,c = np.divmod(index,8)
        step = abs(c-np.tile(np.arange(8),8)) + abs(r-np.repeat(np.arange(8),8))
        assert (step==dist).all(), (axis,dist)
    rows = []
    for item in plan['samples']:
        key = item['index']
        row = active[key]
        with np.load(row['relation_file'],allow_pickle=False) as saved:
            tensors = [np.asarray(saved[x],dtype=np.float64) for x in ('k_repeat','v_repeat','teacher_repeat')]
        for layer in plan['readers']:
            for cam,view in enumerate(('external','wrist')):
                keys, values, teacher = tensors[0][layer,0,cam],tensors[1][layer,0,cam],tensors[2][0,cam]
                ref = relation(teacher,teacher)
                aligned = by_slice[key,layer,view]['aligned']
                values_altered = {f'{axis}_{distance}':loss(relation(keys,values[np.ix_(index,index)]),ref)
                                  for (axis,distance),index in operators.items()}
                assert abs(values_altered['horizontal_4']-by_slice[key,layer,view]['values_only_shift'])<1e-9
                rows.append(dict(window=key,episode=row['episode_index'],reader=layer,view=view,aligned=aligned,
                                 delta={kind:value-aligned for kind,value in values_altered.items()}))
    assert len(rows)==160
    summary = {}
    for view in ('external','wrist'):
        group = [r for r in rows if r['view']==view]
        summary[view] = {name:dict(n=len(group),increased=sum(r['delta'][name]>0 for r in group),
                             mean_delta=float(np.mean([r['delta'][name] for r in group]))) for name in group[0]['delta']}
    out = BASE/'archived_locality_readout.json'
    assert not out.exists()
    write(out,dict(utc=now(),source=str(previous),source_sha256=sha(previous),rows=rows,summary=summary,
                   positions='Every patch moves exactly by the specified distance inside its view, keys and teacher held fixed.',
                   optimizer_updates=0,new_rollouts=0))
    print(summary,flush=True)


if __name__=='__main__':
    main()
