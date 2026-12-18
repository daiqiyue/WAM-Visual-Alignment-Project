from mbase import *
import base64,shutil,subprocess,tempfile
def main():
    check()
    items=[]
    for part in ('custom','plus','combo'):
        verify(part+'_audit.json')
        dest={}
        for row in data(part+'_paired.csv'):
            tag=row.get('panel',row.get('fit'))
            view=dict(zip([*CATS,'Sensor Noise'],['clean','texture','light','sensor'])).get(row['view'],row['view'])
            r=dict(t=row['t'],v=view,h=row['initial'],id=row['case'],s=tag)
            dest[r['id']]=r
            items.append(r)
        files=defaultdict(list)
        for q in data(part+'_tapes.csv'):files[q['file']].append(q)
        for name,rows0 in files.items():
            all0=ar(name)
            for q,cert in zip(rows0,json.loads(all0['meta'].tobytes())['rows']):
                a=q['arm'];i=int(q['offset']);n=int(q['n']);xyz=all0['p'][i:i+n,:3]
                assert cert['id']==q['case']and cert['arm']==a and cert['n']==n and n>4
                r=dest[q['case']];idx=np.unique(np.r_[np.arange(0,n,4),n-1])
                short=np.rint(1000*xyz[idx]).astype('<i2')
                assert abs(xyz[idx]*1000-short).max()<=.5000001
                assert a not in r
                r[a]=[cert['hit'],n,base64.b64encode(short.tobytes()).decode()]
    assert len(items)==5532 and all(all(k in r for k in 'ALCB')for r in items)
    page=(F/'explorer_template.html').read_text().replace('__ROWS__',json.dumps(items,separators=(',',':')))
    root=Path(os.environ['HOME']);p=root/'cases.html';p.write_text(page)
    chrome=shutil.which('google-chrome')or shutil.which('chromium')
    with tempfile.TemporaryDirectory(dir=root)as td:
        z=subprocess.run([chrome,'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--user-data-dir='+td,'--dump-dom',p.as_uri()+'#test'],timeout=100,capture_output=True,check=True)
    if b'<title>EXPLORER_PASS</title>'not in z.stdout:
        print(z.stderr.decode(errors='replace')[-800:]);raise RuntimeError('page check')
    put('cases.html',page);put('explorer.json',dict(job=job(),cases=len(items),files=local('cases.html','explorer_template.html',Path(__file__).name)))
    print('PASS six interactive panels',len(page))
if __name__=='__main__':main()