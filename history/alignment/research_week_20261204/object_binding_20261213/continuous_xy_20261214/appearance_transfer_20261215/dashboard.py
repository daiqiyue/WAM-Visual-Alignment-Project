from estimand import *
import tempfile,subprocess,shutil,zipfile,base64
from PIL import Image
def main():
    cpu()
    assert read('audit.json')['count']==18432
    a=np.full((768,8,4),-1,dtype=int)
    for x in rows('rollouts.csv.gz')+rows('swap/trials.csv.gz'):
        k=128*T.index(int(x['task']))+int(x['seed'])%1000
        j=int(x['fold'])*4+V.index(x['view'])
        q=['continuous','kernel','exchanged'].index(x['arm'])
        assert a[k,j,q]==-1 and a[k,j,3]in (-1,int(x['donor']))
        a[k,j,q]=int(x['success']);a[k,j,3]=int(x['donor'])
    assert (a>=0).all()
    pics=[]
    for t in T:
        with zipfile.ZipFile(D/f'xy_frames{t}.zip')as z:
            for j in range(128):
                with np.load(io.BytesIO(z.read(f'{1215040000+t*1000+j}.npz')))as h:
                    row=[]
                    for rgb in h['rgb'][:,0]:
                        f=io.BytesIO();Image.fromarray(rgb).save(f,format='JPEG',quality=82)
                        row.append(base64.b64encode(f.getvalue()).decode())
                    pics.append(row)
    assert len(pics)==768
    code=(D/'dashboard.template').read_text().replace('@@PICS@@',json.dumps(pics,separators=(',',':'))).replace('@@ROWS@@',json.dumps(a.tolist(),separators=(',',':')))
    checks=[]
    for i,j in [(0,1),(0,2),(2,1)]:
        for t,v in [(-1,0),(0,1),(4,2),(5,3)]:
            g=a if t==-1 else a[128*t:128*t+128]
            b=g.reshape(-1,4,4)
            e=b[:,1:]if not v else b[:,v]
            checks.append([str(i)+str(j),t,v,'/'.join(map(str,[b[:,0,i].sum(),b[:,0,j].sum(),e[...,i].sum(),e[...,j].sum()]))])
    test="""
<script>
for (const [x,q,v,w] of """+json.dumps(checks)+""") {
 $('pair').value=x; $('filter').value=q; $('family').value=v; b=31; update();
 if(document.body.dataset.value!==w)throw Error('totals '+w)
}
$('task').value=5;$('slot').value=3;$('fold').value=1;update()
if(!$('detail').textContent.includes('1215047127')||document.querySelectorAll('#cells button').length!==32)throw Error('drilldown')
$('reset').click();document.body.dataset.complete="verified"
</script>"""
    with tempfile.TemporaryDirectory()as tmp:
        base=Path(tmp);page=base/'viewer.html'
        page.write_text(code.replace('</html>',test+'</html>'))
        args=[shutil.which('google-chrome')or shutil.which('chromium'),'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-sync','--no-first-run','--user-data-dir='+str(base/'profile'),'--window-size=1310,990','--virtual-time-budget=2000']
        check=subprocess.run([*args,'--dump-dom',page.as_uri()],capture_output=True,timeout=65)
        assert check.returncode==0 and b'data-complete="verified"'in check.stdout,check.stderr[-500:]
        page.write_text(code)
        subprocess.run([*args,'--screenshot='+str(base/'preview.png'),page.as_uri()],capture_output=True,timeout=65,check=True)
        (D/'preview.png').write_bytes((base/'preview.png').read_bytes())
    (D/'dashboard.html').write_text(code)
    print('PASS 12 filters, final start, reset, 3072 previews and complete totals')
if __name__=='__main__':main()
