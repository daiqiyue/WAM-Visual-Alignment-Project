"""Seal only the explicitly named material and original input grids in personal scratch."""
from support import *
import tempfile,subprocess,shutil,re
def assemble():
    cpu();r=read('replay.json')
    for section in ('inputs','results'):
        for n,h in r[section].items():assert sha(n)==h,n
    entries=set(r['inputs'])|set(r['results'])
    later='validation_continuous.json.gz dev_continuous.json.gz validation_controls.csv.gz dev_controls.csv.gz controls.json'.split()
    entries.update(later)
    entries.update('sanity.py plots.py assemble.py typeset.py stage_archive_attempt.py replay.json motions.png contrasts.png geometry.png study.md study.pdf study.html REPLAY.md README.md charges.psv'.split())
    ledger=[s.split('|')for s in (D/'charges.psv').read_text().splitlines()]
    assert len(ledger)==len(set(x[0]for x in ledger))==13
    for j,state,t,e,c,alloc,node in ledger:
        assert state==('FAILED'if j=='7758965'else 'COMPLETED')
        assert 'gpu'not in alloc.lower()
        entries.add('check-'+j+'.log')
    for name in re.findall(r'\]\(([^)]+)\)',(D/'README.md').read_text()):assert name in entries,name
    features=D.parent/'personal_archives_20261214'/'weight_features.zip'
    assert sha(features)==r['features']
    entries={n:D/n for n in sorted(entries)}
    entries[features.name]=features
    digest={k:sha(p)for k,p in entries.items()}
    manifest=''.join(f'{v}  {k}\n'for k,v in digest.items()).encode()
    name=D/'site_value.zip'
    print('PASS inputs and exact outputs',len(digest))
    with tempfile.TemporaryDirectory(prefix='sv-archive-')as temp:
        root=Path(temp);local=root/name.name
        with zipfile.ZipFile(local,'x')as z:
            for k,f in entries.items():
                assert f.is_file() and not f.is_symlink() and f.name==k
                z.write(f,'site_value/'+k,compress_type=zipfile.ZIP_STORED if f.suffix in ('.zip','.gz','.npz')else zipfile.ZIP_DEFLATED)
            z.writestr('site_value/SHA256SUMS',manifest)
        with zipfile.ZipFile(local)as z:
            assert len(z.namelist())==len(entries)+1
            assert z.read('site_value/SHA256SUMS')==manifest
            z.extractall(root)
        base=root/'site_value'
        assert all(sha(base/k)==h for k,h in digest.items())
        clean=root/'fresh';clean.mkdir()
        for k in set(r['inputs'])|{'sanity.py','kernel.npz','coefficients.json','training_scores.json.gz','trained.json','weight_features.zip','dev_geometry.csv.gz','validation_geometry.csv.gz'}:
            shutil.copyfile(base/k,clean/k)
        reply=subprocess.run([sys.executable,'-B','sanity.py'],cwd=clean,check=True,capture_output=True,text=True)
        print(reply.stdout[-130:])
        assert all(sha(clean/k)==digest[k]for k in later)
        print('PASS independent supplemental controls',len(later))
        store('SHA256SUMS',manifest)
        if not name.exists():
            with name.open('xb')as out,local.open('rb')as f:shutil.copyfileobj(f,out)
        h=sha(name)
        assert h==sha(local)
        receipt=f"""PASS private archive {name.name}
SHA256 {h}
Bytes {name.stat().st_size}
Verified files {len(entries)}
Main CPU replay 7759120 matches all {len(r['results'])} core outputs.
Supplemental replay {os.environ['SLURM_JOB_ID']} matches all {len(later)} control outputs.
Charges before packaging {sum(int(x[2])*int(x[4])for x in ledger)} allocated CPU seconds. No GPU.
No new simulator run, no public upload, no course share writes.
"""
        store('archive_receipt.txt',receipt.encode());print(receipt)
if __name__=='__main__':assemble()
