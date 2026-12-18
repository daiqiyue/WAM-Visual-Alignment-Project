"""Recover metadata, read lossless ZIP members and finish missing CPU replays only."""
from joint import *
sys.path.insert(0,str(F))
from core import linesof
import transfer,physics,analyze,estimates,anchors,site_errors,effects_timing
assert Path(analyze.__file__).resolve()==F/"analyze.py"
from rebuild import verify_trial
zfile=F/'replay_store.zip'
def install():
    assert hh(zfile)=='acb9e76b9c929756f28dbab44b727b62ec4a5d0a9c08be57073032463525b389'
    with zipfile.ZipFile(zfile)as z:
        assert z.testzip()is None
        mem={F/k:z.read(k)for k in z.namelist()if k.startswith('physics_')}
    assert len(mem)==122
    original_hash=transfer.sha
    def lookup(n):
        if G/n in mem:
            assert not(G/n).exists()
            return hashlib.sha256(mem[G/n]).hexdigest()
        return original_hash(n)
    def csvdata(n):
        if F/n in mem:return tab(mem[F/n])
        return data(n)
    transfer.sha=lookup
    analyze.data=csvdata
def repair():
    check()
    plan=confirm('frozen.json')
    old=[]
    with np.load(F/'reference.npz',allow_pickle=False)as src:
        for tag,jid in [(69,'7767877'),(70,'7767880')]:
            c,=plan['groups'][tag];name=f'actions_{tag}.bin'
            log=F/f'log-{jid}.txt'
            msg=log.read_text()
            assert f"Disk quota exceeded: '{F}/done_{tag}.json'"in msg
            assert 'put(done,dict(job=job()'in msg
            assert 'assert fp(policy.runtime.model)' in (F/'actor_flow.py').read_text()
            seen=set()
            for v,x in linesof(F/name):
                assert v['arm']not in seen and v['job']==jid and c==v['case']
                a=v['arm'];seen.add(a)
                assert msg.count(f'RECORDED {c} {a} ')==1
                assert v['lock']==hh('frozen.json') and v['executed']==digest(x)
                verify_trial(load0('calibration.json'),v,x,src[c+'_commands'])
            assert seen==set('ALCB')
            n=f'done_{tag}.json'
            put(n,dict(job=jid,case=c,plan=hh('frozen.json'),files=keys([name]),completed=4,peak=None,device='H100',note='Recovered from four saved records. Exception at receipt creation after model fingerprint assertion. Peak unavailable.',log=hh(log)))
            old.extend([n,log,name])
    print('PASS metadata for 69 and 70, no action reruns')
    for i in ['pilot',*map(str,range(71))]:confirm(f'done_{i}.json')
    count=0
    for r in F.glob('physics_*.json'):
        if r.name=='physics_complete.json':continue
        if confirm(r)['job']=='7767901':count+=1
    assert count==61
    if not (F/'recovery.json').exists():put('recovery.json',dict(job=job(),files=keys(old+[zfile,'recovery.py','pack_replay.py','log-7767901.txt']),initial_replay_groups=count))
def main():
    check();install()
    if sys.argv[1]=='physics':
        repair();physics.main();return
    assert sys.argv[1]=='analysis'
    confirm('physics_complete.json')
    sys.argv[1]='all'
    if not (F/'all_checks.json').exists():analyze.main()
    if not (F/'results.json').exists():estimates.main()
    if not (F/'timing.json').exists():effects_timing.main()
    import runpy
    for script,mark in [('anchors','mechanism'),('site_errors','sites'),('failure_cases','cases_check'),('vectors','decomposition')]:
        if not (F/(mark+'.json')).exists():runpy.run_path(str(F/(script+'.py')),run_name='__main__')
        confirm(mark+'.json')
    print('PASS analysis pipeline')
if __name__=='__main__':main()
