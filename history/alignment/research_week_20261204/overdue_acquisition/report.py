"""Audit late switching and compare its sensitivity to alternative timings."""
import json
from pathlib import Path
import numpy as np

from research_week_20261204.acquisition_release.detector import sha,dump_rows,rows

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'acquisition_release'
def read(path):return json.loads(Path(path).read_bytes())

def main():
    study=read(HERE/'direct_lock.json')
    assert all(sha(k)==v for k,v in study['sources'].items())
    previous={r['case']:r for r in rows(BASE/'results/cases.csv')}
    ref={r['case_id']:r for r in read(HERE.parents[1]/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    donor={r['case']:r for r in rows(BASE/'historical_donor.csv')}
    old_receipt,=(f for f in BASE.glob('phys_*/physical.json') if read(f)['stage']=='old')
    old=old_receipt.parent
    assert sha(old/'deadline_cases.csv') and read(old/'deadline_result.json')['source']==sha(old/'cases.csv')
    mask={r['case']:r for r in rows(old/'deadline_cases.csv') if r['arm']=='native'}
    assert len(mask)==40
    rr=[];files={}
    for f in sorted(HERE.glob('direct_*/completed.json')):
        manifest=read(f);assert manifest['lock']==sha(HERE/'direct_lock.json')
        for v in manifest['rows']:
            cid=v['case'];c=previous[cid];native=ref[cid];p=f.parent/'observed'/cid
            assert v==read(p/'verified.json') and v['native']==int(c['native'])==int(native['success'])
            assert v['reference']==native['metadata_sha256']
            for filename,field in [('actions.npy','actions'),('metadata.json','metadata'),('initial_sim_state.npy','initial'),('decisions.json','decisions')]:
                assert sha(p/filename)==v[field]
                if filename.endswith('.npy'):files[str(p/filename)]=v[field]
            logs=read(p/'decisions.json');commands=np.load(p/'actions.npy')
            o=Path(native['metadata']).parent
            np.testing.assert_array_equal(np.load(p/'initial_sim_state.npy'),np.load(o/'initial_sim_state.npy'))
            cutoff=next((e['step'] for e in logs if e['mode']=='donor'),None)
            expected=mask[cid]['warning']
            assert cutoff==(int(expected) if expected else None)
            native_commands=np.load(o/'actions.npy')
            n=len(commands) if cutoff is None else cutoff
            np.testing.assert_array_equal(commands[:n],native_commands[:n])
            if cutoff is None:assert len(commands)==len(native_commands) and v['success']==int(native['success'])
            assert sum(min(8,len(commands)-e['step']) for e in logs if e['mode']=='donor')==v['donor_steps']
            rr.append(dict(case=cid,category=c['category'],task=int(c['task']),native=int(c['native']),whole_donor=int(donor[cid]['donor']),
                        fixed24=int(c['fixed24']),early_release=int(c['observed']),until_end=int(c['until_end']),overdue=v['success'],
                        warning=cutoff,donor_steps=v['donor_steps'],steps=len(commands)))
    assert len(rr)==len({r['case'] for r in rr})==40
    rr.sort(key=lambda r:r['case'])
    out=HERE/'results';out.mkdir(exist_ok=True)
    dump_rows(out/'cases.csv',rr)
    stats={};pairs={};methods=('native','whole_donor','fixed24','early_release','until_end','overdue')
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        part=[r for r in rr if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        stats[cat]=dict(n=len(part),**{a:sum(r[a] for r in part) for a in methods})
        pairs[cat]={}
        for a in methods[:-1]:
            d=np.asarray([np.mean([r['overdue']-r[a] for r in part if r['task']==t]) for t in range(10)])
            rng=np.random.default_rng(7)
            interval=np.quantile(d[rng.integers(0,10,(10000,10))].mean(axis=1),[.025,.975])*100
            pairs[cat][a]=dict(wins=[r['case'] for r in part if r['overdue']>r[a]],losses=[r['case'] for r in part if r['overdue']<r[a]],
                            task_bootstrap_95pp=interval.tolist())
    (out/'verified.json').write_text(json.dumps(dict(totals=stats,pairs=pairs,assets=files,cases=sha(out/'cases.csv'),
                                     jobs=[read(f)['job'] for f in HERE.glob('direct_*/completed.json')]),indent=2))
    lines=['# Clean-trained acquisition recognition and direct LIBERO-Plus control','',
     'The original and donor policies are two existing clean-trained visual policies. Fixed24, early release and until-end begin using the donor at the clean pregrasp onset. Overdue keeps the original policy until no grasp has been recognized by the clean task deadline (64–80 simulator steps from onset). All deployment decisions use robot observations and instructions.','',
     '| Development category | Original | Donor alone | Fixed 24 | Early learned release | Until end | Overdue |',
     '|---|---:|---:|---:|---:|---:|---:|']
    for cat,s in stats.items():lines.append('| '+' | '.join([cat]+[f"{s[a]}/{s['n']}" for a in methods])+' |')
    pair=pairs['OOD']['native'];ci=pair['task_bootstrap_95pp']
    lines+=['',f"Overdue versus original, 30 paired OOD starts: {len(pair['wins'])} gained, {len(pair['losses'])} lost. The descriptive task-resampled 95% interval for the difference is {ci[0]:.1f} to {ci[1]:.1f} percentage points. These are ten tasks and one training seed. The old development data were used to motivate the comparison.",
            '', 'A no-warning case reproduced every executed native motor command. For each other case the entire prefix through the decision point reproduced exactly. The onset of an acquisition warning in simulation also matched the independent CPU replay of the original trajectory.',
            '', '[Per-case paired outcomes](cases.csv) · [Per-condition verification](verified.json) · [Acquisition and early release](../../acquisition_release/results/findings.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(stats,pair)

if __name__=='__main__':main()
