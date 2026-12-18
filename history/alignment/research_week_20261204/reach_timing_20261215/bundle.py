from tools0 import *
import portable
def main():
    check();guard()
    for k in ['layout','exchange','audit','route_result','second_receipt','motion_receipt']:verify(k+'.json')
    assert key('response.zip')==out('receipt.json')['archive']
    jobs=list(csv.DictReader((F/'jobs.psv').read_text().splitlines(),delimiter='|'))
    assert len(jobs)==30 and sum(int(r['ElapsedRaw'])for r in jobs if 'gres/gpu='in r['AllocTRES'])==187
    assert sum(int(r['ElapsedRaw'])*int(r['AllocCPUS'])for r in jobs if 'gres/gpu='not in r['AllocTRES'])==1665
    omit=['receipt.json','register.py','cohort.npz','clean.npz','grid.npz','archive.txt','log-'+job()+'.txt']
    paths={p.name:p for p in F.iterdir()if p.is_file()and p.suffix in ['.md','.csv','.json','.txt','.psv','.npz','.sbatch','.py','.pdf','.svg','.png','.html']and p.name not in omit}
    paths['response.zip']=R/'response.zip'
    for k in ['mapping.csv','README.md','GUIDE.md','paper.pdf','brief.pdf','timing.png','exchange.csv','evidence.npz','log-7765106.txt','log-7765118.txt','log-7765226.txt']:assert k in paths
    manifest=''.join(f'{sha(v)}  {k}\n'for k,v in sorted(paths.items()))
    archive=F/'timing.zip'
    if not archive.exists():
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4)as z:
            for k,v in sorted(paths.items()):z.write(v,k)
            z.writestr('SHA256SUMS',manifest)
    proof=portable.verify(archive)
    assert proof['manifest']==hashlib.sha256(manifest.encode()).hexdigest()
    put('SHA256SUMS',manifest)
    put('receipt.json',dict(job=job(),archive=sha(archive),bytes=archive.stat().st_size,study=code('paper.pdf'),gpu_seconds=187,**proof))
    print('PASS archive',proof)
if __name__=='__main__':main()