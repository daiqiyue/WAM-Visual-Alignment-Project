from study import *
import numpy as np
def check():
    verify(read('pixel_lock.json'));verify(read('cases.json')['files'])
    expected={r['seed']:r['t']for r in read('cases.json')['cases']};states=set();images=set()
    rows={};max_repeat=0;files={};keys=sha(D/'pixel_lock.json')
    for ix,t in enumerate(T):
        p=frames(t)
        receipt=next(D.glob(f'soft-7759256_{ix}-*.log')).read_text()
        digest=sha(p);assert f'complete {t} {digest}'in receipt
        files[str(p)]=digest
        with zipfile.ZipFile(p)as z:
            assert not z.testzip() and len(z.namelist())==N==len(set(z.namelist()))
            for name in z.namelist():
                raw=z.read(name)
                with np.load(io.BytesIO(raw))as u:
                    s=int(u['seed']);assert name==f'{s}.npz'and int(u['t'])==expected.pop(s)==t
                    assert str(u['contract'])==keys
                    im=u['rgb'];initial=u['initial'].tolist()
                    assert im.dtype==np.uint8 and im.shape==(4,2,128,128,3)and len(initial)==6
                    assert initial[0]not in states;states.add(initial[0])
                    assert np.array_equal(im[0,1],im[3,1])and min(im.reshape(8,-1).std(1))>3
                    mae=np.abs(im[1:].astype(float)-im[0]).mean(axis=(2,3,4))
                    np.testing.assert_array_equal(mae,u['delta']);assert min(mae[:,0])>0
                    img=[hashlib.sha256(k.tobytes()).hexdigest()for k in im]
                    assert img==u['image'].tolist()and len(set(img))==4 and images.isdisjoint(img)
                    images.update(img);max_repeat=max(max_repeat,float(u['repeat'].max()))
                    rows[name]=hashlib.sha256(raw).hexdigest()
        print('Verified',t,len(z.namelist()),digest)
    assert not expected and len(states)==768 and len(images)==3072 and max_repeat<1.5
    print('verified',len(states),len(images),max_repeat)
    save('frame_check.json',dict(files=files,cases=rows,states=len(states),images=len(images),repeat=max_repeat))
if __name__=='__main__':check()
