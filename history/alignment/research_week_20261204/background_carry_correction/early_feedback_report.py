"""Verify the complete paired early feedback development experiment."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.heldout_reporting.confirm_execution import checked
from research_week_20261204.static_context_routing.report import paired
from .early_feedback import ARMS, HERE, LOCK, OUT, confirmation, read, sha, write


def report():
    lock = checked(LOCK)
    identity = sha(LOCK)
    checkpoint = lock['checkpoint']['digest']
    out = HERE/'early_feedback_results'
    assert not out.exists()
    sources, cases = {}, defaultdict(dict)
    for job_proof in sorted(OUT.glob('GPU_*/verified.json')):
        completed = read(job_proof)
        assert completed['lock']==identity and completed['plus_training_inputs']==0
        for row in completed['rows']:
            cid,arm = row['case'],row['arm']
            assert arm in ARMS and arm not in cases[cid]
            case = lock['cases'][cid]
            path = Path(row['receipt'])
            result = confirmation.renderer.checked_arm(path,case,identity)
            assert result['condition']==arm and result['checkpoint']==checkpoint and row['success']==result['success']
            assert row==read(path.with_name('feedback.json'))
            sources.update({path:sha(path),path.with_name('feedback.json'):sha(path.with_name('feedback.json'))})
            sources.update({path.with_name(k):v for k,v in result['assets'].items()})
            cases[cid][arm] = row
        sources[job_proof]=sha(job_proof)
    assert set(cases)==set(lock['cases']) and all(set(setup)==set(ARMS) for setup in cases.values())
    rows = []
    for cid,setup in sorted(cases.items()):
        left,right = (setup[m] for m in ARMS)
        assert all(left[k]==right[k] for k in ('task','category','original'))
        original = confirmation.original.checked_group(confirmation.original.RUNS/'order_0',lock['cases'][cid],
                                                       lock['parent'],0,checkpoint)['router']
        original_file = Path(original['receipt'])
        target = np.load(original_file.with_name('actions.npy'),allow_pickle=False)
        assert left['original']==original['success']
        for row in (left,right):
            dest = Path(row['receipt'])
            expected = row['changes'][0]['first'] if row['changes'] else len(target)
            actual = np.load(dest.with_name('actions.npy'),allow_pickle=False)
            np.testing.assert_array_equal(target[:expected],actual[:expected])
            if not row['changes']:
                np.testing.assert_array_equal(target,actual)
            else:
                assert not np.array_equal(target[expected],actual[expected])
        rows.append(dict(case=cid,task=left['task'],category=left['category'],original=int(left['original']),
                         **{a:int(r['success']) for a,r in setup.items()},
                         **{a+'_changed':bool(r['changes']) for a,r in setup.items()},
                         **{a+'_changed_packets':len(r['changes']) for a,r in setup.items()},
                         **{a+'_receipt':r['receipt'] for a,r in setup.items()}, original_receipt=original['receipt']))
    groups = {}
    for category in ('Clean','Background Textures'):
        slice_rows = [r for r in rows if r['category']==category]
        assert len(slice_rows)==20
        groups[category] = dict(cases=len(slice_rows),
                                successes={k:sum(r[k] for r in slice_rows) for k in ('original',*ARMS)},
                                modified={a:sum(r[a+'_changed'] for r in slice_rows) for a in ARMS},
                                visual_vs_proprio=paired(slice_rows,'visual','proprio'),
                                visual_vs_original=paired(slice_rows,'visual','original'),
                                proprio_vs_original=paired(slice_rows,'proprio','original'))
    out.mkdir()
    csv_path = out/'paired.csv'
    with csv_path.open('x',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    proof = out/'verified.json'
    write(proof,dict(lock=identity,scope='exposed order-zero development subset',groups=groups,rows=rows,
                     actual_rollouts=len(rows)*len(ARMS),original_archived_pairs=len(rows),plus_training_inputs=0))
    sources.update({path:sha(path) for path in (proof,csv_path,LOCK)})
    bundle = out/'evidence.zip'
    manifest = {str(path.relative_to(HERE)):v for path,v in sources.items()}
    with ZipFile(bundle,'x',ZIP_DEFLATED) as archive:
        for path,key in sorted(sources.items()):
            assert sha(path)==key
            archive.write(path,path.relative_to(HERE))
        archive.writestr('SHA256.json',json.dumps(manifest,indent=2))
    with ZipFile(bundle) as archive:
        assert json.loads(archive.read('SHA256.json'))==manifest
        assert all(sha256(archive.read(name)).hexdigest()==key for name,key in manifest.items())
    publish(out,{str(p):sha(p) for p in (bundle,proof,csv_path)},'early_carry_feedback_development','shared_receipt.json',
            reserved_bytes=512_000_000)
    print(groups,flush=True)


if __name__=='__main__':
    report()
