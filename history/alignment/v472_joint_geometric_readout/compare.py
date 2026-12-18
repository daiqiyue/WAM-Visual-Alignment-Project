"""Compare actual joint and single-camera action readouts on identical observations."""

from pathlib import Path

import numpy as np

from v33.common import sha, write
from v470_geometric_action_correction import analyze

from . import probe


ROOT = probe.ROOT
SINGLES = {'external':analyze.exterior, 'wrist':analyze.wrist}
METHODS = {'joint':probe, **SINGLES}
FIELDS = ('xyz', 'rotation', 'grip_disagree')


def block(rec, name):
    value = np.asarray(rec['blocks'][name], dtype=np.float64)
    assert value.shape == (8,7) and np.isfinite(value).all()
    return value


def measures(rec):
    return {arm:{k:rec['metrics'][arm][k] for k in FIELDS} for arm in probe.ARMS}


def arm_data():
    docs, paths = {}, {}
    for name, method in METHODS.items():
        p = method.checked()
        path = method.ROOT / 'verified.json'
        output = probe.read(path)
        assert output['plan'] == p['identity_sha256']
        assert output['optimizer_updates'] == output['new_rollouts'] == output['plus_fit_inputs'] == 0
        assert all(sha(f) == h for f,h in output['sources'].items())
        docs[name], paths[str(path)] = output, sha(path)
    assert set(docs['joint']['rows']) == set(docs['external']['rows']) == set(docs['wrist']['rows'])
    return docs, paths


def compare_group(rows):
    metric = {name: float(np.mean([r['rms'][name] for r in rows])) for name in rows[0]['rms']}
    contrasts = []
    for reference in ('native', 'external', 'wrist', 'joint_shifted'):
        pairs = np.asarray([r['rms']['joint'] - r['rms'][reference] for r in rows])
        by_task = np.asarray([np.mean([d for r,d in zip(rows,pairs,strict=True) if r['task'] == task])
                             for task in sorted({r['task'] for r in rows})])
        rng = np.random.default_rng(472)
        samples = by_task[rng.integers(0,len(by_task),(10000,len(by_task)))].mean(axis=1)
        contrasts.append(dict(reference=reference, wins=int((pairs < 0).sum()), losses=int((pairs > 0).sum()),
                              task_mean=float(by_task.mean()), task_bootstrap_descriptive=np.quantile(samples,[.025,.975]).tolist()))
    return dict(n=len(rows), mean_xyz_rms=metric, comparisons=contrasts,
                gripper_disagreement_total={name:sum(r['gripper'][name] for r in rows) for name in metric})


def entry(joint, ext, wrist):
    assert joint['blocks']['native'] == ext['blocks']['native'] == wrist['blocks']['native']
    assert all(joint['metrics']['native'][k] == ext['metrics']['native'][k] == wrist['metrics']['native'][k] for k in FIELDS)
    jm, em, wm = map(measures,(joint,ext,wrist))
    values = dict(native=jm['native'], external=em['task_region'], wrist=wm['task_region'],
                  joint=jm['task_region'], joint_shifted=jm['shifted_region'])
    return dict(rms={name:x['xyz'] for name,x in values.items()}, gripper={name:x['grip_disagree'] for name,x in values.items()})


def run():
    archive, sources = arm_data()
    previous = probe.read(analyze.HISTORY)
    hard = set(previous['synopsis']['Background Textures']['failed_all'])
    actual = probe.read(analyze.ARCHIVE)['rows']
    sources.update({str(f):sha(f) for f in (Path(__file__),analyze.HISTORY,analyze.ARCHIVE)})
    assert len(hard) == 23 and set(actual) == set(archive['joint']['rows'])
    rows = []
    for item, old in actual.items():
        j, x, y = (archive[name]['rows'][item] for name in ('joint','external','wrist'))
        assert all(j[k] == x[k] == y[k] for k in ('task','seed','physics','lead','instruction'))
        assert j['blocks']['native'] == old['blocks']['ood'] and j['physics'] == old['exact_physics']
        a, b, c, native = (block(rec, arm)[:4,:3] for rec,arm in
                            ((j,'task_region'),(x,'task_region'),(y,'task_region'),(j,'native')))
        arithmetic = b + c - native
        wanted = np.asarray(old['blocks']['clean'], dtype=np.float64)[:4,:3]
        case = item.rsplit(':',1)[0]
        rows.append(dict(case=case, task=j['task'], lead=j['lead'], hard=case in hard, **entry(j,x,y),
                         arithmetic_sum_rms=float(np.sqrt(np.mean((wanted-arithmetic)**2))),
                         joint_minus_sum_rms=float(np.sqrt(np.mean((a-arithmetic)**2)))))
    held = {}
    for name, out in archive.items():
        held[name] = {r['episode']:r for r in out['held']}
    assert set(held['joint']) == set(held['external']) == set(held['wrist']) and len(held['joint']) == 20
    held_rows = []
    for key, j in held['joint'].items():
        x,y = (held[name][key] for name in ('external','wrist'))
        assert all(j[k] == x[k] == y[k] for k in ('task','frame','demonstrated','seed'))
        held_rows.append(dict(episode=key, task=j['task'], **entry(j,x,y)))
    summary = {}
    for lead in (32,16):
        cohort = [r for r in rows if r['lead'] == lead]
        assert len(cohort) == 40
        summary[lead] = {group:compare_group(values) for group,values in
                         (('all',cohort),('shared_failures',[r for r in cohort if r['hard']]))}
    summary['held_clean'] = compare_group(held_rows)
    dest = ROOT / 'matched_reader_comparison.json'
    assert not dest.exists()
    write(dest, dict(sources=sources, rows=rows, held=held_rows, summary=summary, optimizer_updates=0,
                     fixed_state_only=True, arithmetic_sum_is_policy=False, background_fit_inputs=0))
    for lead,group in summary.items():
        if lead == 'held_clean':
            print(lead, group['mean_xyz_rms'], flush=True)
        else:
            for scope, arm in group.items():
                print(lead,scope,arm['mean_xyz_rms'],arm['gripper_disagreement_total'], flush=True)


if __name__ == '__main__':
    run()
