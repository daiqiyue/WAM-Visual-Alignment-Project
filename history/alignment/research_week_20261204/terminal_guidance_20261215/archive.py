from joint import *
import re,tempfile,subprocess
def main():
    check()
    for n in ['previous','pilot_gate','frozen','all_checks','physics_complete','results','mechanism','sites','roles','timing','results_figure','gate','shadow','explorer','revised_layout','decomposition','cases_check','recovery']:
        confirm(n+'.json')
    for name in ['findings.md','verification.md']:
        for s in re.findall(r'\]\(([^()]+)\)',(F/name).read_text()):
            if s.startswith('https://'):continue
            assert s in ['evidence.zip','receipt.json','compute.json'] or (F/s).is_file(),s
    jobs=list(csv.DictReader(io.StringIO((F/'jobs.psv').read_text()),delimiter='|'))
    assert len({r['JobIDRaw']for r in jobs})==len(jobs)
    assert all(r['JobName']=='ol-timing'and r['State'].split()[0]in ('COMPLETED','CANCELLED','FAILED','TIMEOUT')for r in jobs)
    ids={r['JobIDRaw']for r in jobs if int(r['AllocCPUS'])}
    assert all((F/f'log-{i}.txt').is_file()for i in ids),[i for i in ids if not (F/f'log-{i}.txt').exists()]
    receipts={str(load0(f'done_{tag}.json')['job'])for tag in ['pilot',*map(str,range(71))]}
    trials=data('all_trials.csv')
    assert receipts.issubset(ids)and all(r['job']in ids for r in trials if r['arm']!='N')
    gpu=[r for r in jobs if 'gres/gpu='in r['AllocTRES']]
    assert all('gres/gpu:h100=1'in r['AllocTRES']for r in gpu)
    count=lambda rs:sum(int(r['ElapsedRaw'])for r in rs)
    act=[v for v in trials if v['arm']!='N']
    assert len(act)==288 and len({(v['case'],v['arm'])for v in act})==288
    types=Counter(r['State'].split()[0]for r in jobs if r['JobIDRaw']in ids)
    sec=count(gpu)
    failed=[r for r in gpu if r['State']!='COMPLETED']
    assert [r['JobIDRaw']for r in failed]==['7767775','7767877','7767880']
    assert (F/'log-7767775.txt').read_text().count('RECORDED ')==4
    assert len(gpu)==11 and all((F/('log-'+r['JobIDRaw']+'.txt')).read_text().count('RECORDED ')==sum(t['job']==r['JobIDRaw']for t in act)for r in gpu)
    assert len({(p['case'],p['arm'])for p in act})==288
    charged=[r for r in jobs if r['JobIDRaw']in ids]
    cpu=sum(int(r['AllocCPUS'])*int(r['ElapsedRaw'])for r in charged)
    records=load0('all_checks.json')
    assert records['executions']==288
    compute=dict(peak_scope='Peak among 69 groups. Pilot and last two missing.',through='Through numerical and rendering checks, excluding this final documentation and packaging. The archived control and previous work are excluded. Host core hours include GPU allocations.',charged_jobs=len(ids),allocation_states=dict(types),cpu_core_seconds=cpu,cpu_core_hours=cpu/3600,accelerator='H100',gpu_seconds=sec,gpu_hours=sec/3600,gpu_failed_seconds=count(failed),gpu_verified_rollout_seconds=count([r for r in gpu if r['JobIDRaw']in receipts]),records_in_failed_allocations=12,peak_allocated_GiB=max(load0(f'done_{tag}.json')['peak']for tag in list(map(str,range(69))))/2**30,policy_wall_seconds=sum(float(r['seconds'])for r in act),mean_initial_readout_seconds=np.mean([float(v['vision'])for v in act]),physical_replays=288,reused_native=72,scored=288,policy_updates=0,shared_storage_writes=0)
    put('compute.json',compute)
    def include(p):
        if not p.is_file() or p.is_symlink():return False
        if p.name.startswith('log-'):return p.stem[4:]in ids
        if p.name in ('overview.png','overview.svg','overview.json','paper.pdf','paper.html','paper.txt','layout.json','README.md','GUIDE.md','receipt.json','probe_input.npz','SHA256SUMS','evidence.zip')or p.name.startswith('review'):return False
        return p.suffix in ('.md','.sbatch','.py','.png','.svg','.html','.pdf','.txt','.json','.csv','.psv','.bin','.npz')
    paths=sorted(n for n in F.iterdir()if include(n))
    for p in paths:
        if p.suffix in ('.txt','.sbatch','.py','.json','.md','.psv'):
            assert not re.search(rb'hf_[a-zA-Z0-9]{20,}|Bearer [a-zA-Z0-9]{12,}',p.read_bytes()),p.name
    with zipfile.ZipFile(F/'replay_store.zip')as z:
        replay={k:z.read(k)for k in z.namelist()}
    assert len(replay)==123
    with zipfile.ZipFile(F/'replay_completion.zip')as z:
        replay.update({k:z.read(k)for k in z.namelist()})
    assert len(replay)==145 and not set(replay)&{p.name for p in paths}
    put('SHA256SUMS',''.join(hh(p)+'  '+p.name+'\n'for p in paths)+''.join(bt(b)+'  '+k+'\n'for k,b in replay.items()))
    tmp=io.BytesIO()
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4)as z:
        for p in [*paths,F/'SHA256SUMS']:z.write(p,p.name)
        for k,b in replay.items():z.writestr(k,b)
    with zipfile.ZipFile(tmp)as z,tempfile.TemporaryDirectory()as td:
        assert z.testzip()is None and len(z.namelist())==len(paths)+len(replay)+1
        assert all(Path(n).name==n for n in z.namelist())
        z.extractall(td)
        assert sha(Path(td)/'SHA256SUMS')==hh('SHA256SUMS')
        env=os.environ.copy();env.pop('PYTHONPATH',None)
        run=subprocess.run([sys.executable,'-B','verify_evidence.py'],env=env,cwd=td,capture_output=True,text=True)
        print(run.stdout,run.stderr)
        assert run.returncode==0
    put('evidence.zip',tmp.getvalue())
    r=dict(job=job(),files=len(paths)+len(replay),manifest=hh('SHA256SUMS'),archive=hh('evidence.zip'),size=(F/'evidence.zip').stat().st_size,paper=hh('object_supervision.pdf'),cases=records['cases'],executions=records['executions'],steps=records['steps'],blocks=records['blocks'],portable_verification=True,resource_summary=hh('compute.json'))
    put('receipt.json',r)
    print('PASS',compute,r)
if __name__=='__main__':main()