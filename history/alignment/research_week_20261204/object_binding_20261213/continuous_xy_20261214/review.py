"""Interactive private trial viewer, using first camera observations and measured wrist telemetry."""
from verify import *
import tempfile,shutil,subprocess,re,base64
from PIL import Image
def start():
    cpu()
    assert read("audit.json")["count"]==18432
    tracks={};pics={};cases=[]
    for path in ['accept.npz']+[f'batch{i:03d}.npz'for i in range(N)]:
        data,_,p=loadblock(path)
        j=0
        for q in data['rows']:
            one=[]
            for rec in q['runs']:
                m=(rec['steps']+7)//8
                one.append(dict(ok=rec['hit'],steps=rec['steps'],bits=rec['goals'],n=rec['cap'],end=rec['done'],
                    z=np.round(p[j:j+m,2]*1000,2).tolist()))
                j+=m
            tracks[q['seed'],q['index']]=one
        assert j==len(p)
    assert len(tracks)==6144
    import zipfile
    def encode(im):
        buf=io.BytesIO();Image.fromarray(im).save(buf,format='JPEG',quality=92)
        raw=base64.b64encode(buf.getvalue()).decode()
        return 'data:image/jpeg;base64,'+raw
    for t in T:
        with zipfile.ZipFile(D/f'xy_frames{t}.zip')as f:
            for k in f.namelist():
                with np.load(io.BytesIO(f.read(k)))as x:
                    seed=int(x['seed'])
                    for j,img in enumerate(x['rgb']):
                        assert digest(img)==str(x['image'][j])
                        pics[f'{seed}.{j}']=[encode(im)for im in img]
    geo={(int(d['seed']),int(d['fold']),d['view'],d['arm']):d for d in rows('localization.csv.gz')}
    target=read('library.json')
    for r in read('routes.json.gz'):
        t=r['t'];seed=r['seed']
        for i in range(8):
            x=r['routes'][3*i]
            v=tracks.pop((seed,i))
            for h,a in enumerate(A):
                u=geo[seed,i//4,V[i%4],a]
                v[h]['mm']=round(float(u['path_mm']),2)
                v[h]['site']=round(float(u['site_mm']),2)
                assert int(u['donor'])==x['donor']
            cases.append(dict(t=t,seed=seed,fold=i//4,view=i%4,donor=x['donor'],m=v))
    assert not tracks and len(pics)==3072
    template=(D/'explore.template').read_text()
    js=lambda a:json.dumps(a,allow_nan=False,separators=(',',':'))
    body=template.replace('@@DATA@@',js(cases)).replace('@@CAMERAS@@',js(pics))
    with tempfile.TemporaryDirectory()as t:
        base=Path(t)
        page=base/'local.html';page.write_text(body)
        output=base/'check.png'
        command=[shutil.which('google-chrome')or shutil.which('chromium'),'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--window-size=1250,950','--hide-scrollbars','--user-data-dir='+str(base/'profile')]
        env={**os.environ,'XDG_CONFIG_HOME':str(base/'config'),'XDG_CACHE_HOME':str(base/'cache')}
        page2=base/'check.html'
        page2.write_text(body.replace('</body>',"""<script>
let proof=''; const check=(ok)=>{if(!ok)throw Error('failed interface check')};
check(shown.length===4608);
for(let k of ['gain','loss','both','neither']){
 by('result').value=k; filterRows(); proof+=k+'='+shown.length+' '; check(shown.length>0);
}
by('result').value='any'; by('v').value='all';filterRows();check(shown.length===6144);
by('query').value=String(shown[13].seed);filterRows();check(shown.length===8);
by('query').value='';by('v').value='ed';by('result').value='gain';filterRows();
by('status').textContent='verified '+proof;document.querySelectorAll('script').forEach(el=>el.remove());
</script></body>"""))
        info=subprocess.run(command+['--dump-dom',page2.as_uri()],capture_output=True,check=True,timeout=100,env=env)
        dom=info.stdout.decode();rec=read('main.json')['primary']
        assert f"verified gain={rec['gains']} loss={rec['losses']} both={rec['both']} neither={rec['neither']}"in dom
        subprocess.run(command+['--virtual-time-budget=1800','--screenshot='+str(output),page.as_uri()],capture_output=True,check=True,timeout=100,env=env)
        store('explorer_preview.png',output.read_bytes())
    store('explorer.html',body.encode())
    print('PASS viewer with 6144 outcome triplets, 3072 camera pairs and all counts')
if __name__=='__main__':start()
