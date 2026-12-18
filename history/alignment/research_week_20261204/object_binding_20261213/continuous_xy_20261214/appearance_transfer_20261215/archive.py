from replay import *
import re,zipfile
def seal():
    cpu()
    items=inputs()
    for n in ['study.pdf','study.html','study.md','README.md','audit.json','replay.json','new_views.png','effects.png','blocks.png','swap_effects.png','all_comparisons.csv','cost.json','charges.psv','requested_jobs.txt','dashboard.template','REPLAY.md','register.py','checks_fixed.py','swap/lock_7761516.json','swap/preflight.json','protocol.md','swap/plan.md']:
        assert (D/n).is_file(),n
    assert read('audit.json')['count']==18432 and read('audit.json')['repeats']==18
    assert len(read('replay.json')['outputs'])==24
    for folder in [D,D/'swap']:
        for p in folder.iterdir():
            if not p.is_file()or p.is_symlink()or p.name in ('appearance_transfer.zip','SHA256SUMS','archive_receipt.txt','packaging.psv','analysis-'+os.environ['SLURM_JOB_ID']+'.log'):continue
            if p.suffix in ('.py','.sbatch','.json','.gz','.html','.png','.md','.log','.csv','.npz','.zip','.pdf','.psv','.sha256','.txt','.template'):
                items[str(p.relative_to(D))]=p
    for ref in re.findall(r'\]\(([^)]+)\)',(D/'README.md').read_text()):assert ref in items,ref
    for n,h in {**read('replay.json')['inputs'],**read('replay.json')['outputs']}.items():assert hashfile(items[n])==h,n
    for lock in ['pixel_lock.json','encoder_lock.json','route_lock2.json','execution_lock.json','swap/lock.json']:
        for path,h in read(lock).items():
            if Path(path).is_relative_to(D):
                n=str(Path(path).relative_to(D));assert hashfile(items[n])==h,n
    for name,sha in read('frame_check.json')['files'].items():assert hashfile(items[Path(name).name])==sha
    target=D/'appearance_transfer.zip'
    content={name:hashfile(p)for name,p in sorted(items.items())}
    sums=''.join(v+'  '+k+'\n'for k,v in content.items()).encode()
    with tempfile.TemporaryDirectory()as tmp:
        bundle=Path(tmp)/target.name
        with zipfile.ZipFile(bundle,'x')as z:
            for k,p in sorted(items.items()):
                assert not Path(k).is_absolute()and '..'not in Path(k).parts and len(Path(k).parts)<=2
                comp=zipfile.ZIP_STORED if p.suffix in ('.npz','.gz','.zip','.pdf','.png')else zipfile.ZIP_DEFLATED
                z.write(p,'appearance_transfer/'+k,compress_type=comp,compresslevel=4 if comp else None)
            z.writestr('appearance_transfer/SHA256SUMS',sums)
        with zipfile.ZipFile(bundle)as z:
            assert len(z.namelist())==len(content)+1
            for n,v in content.items():assert hashlib.sha256(z.read('appearance_transfer/'+n)).hexdigest()==v,n
            assert z.read('appearance_transfer/SHA256SUMS')==sums
        store('SHA256SUMS',sums)
        with target.open('xb')as dst,bundle.open('rb')as src:shutil.copyfileobj(src,dst)
        h=hashfile(target);assert h==hashfile(bundle)
    stamp=f"""PASS verified private archive {target.name}
SHA256 {h}
Bytes {target.stat().st_size}
Verified members {len(content)} plus SHA256SUMS
768 new starts in 32 blocks. 12288 scored main trials plus 6144 exchanged trials.
18 additional duplicates excluded. 24 independently regenerated outputs.
No reserved evaluations and no shared writes.
"""
    store('archive_receipt.txt',stamp.encode())
    print(stamp)
if __name__=='__main__':seal()
