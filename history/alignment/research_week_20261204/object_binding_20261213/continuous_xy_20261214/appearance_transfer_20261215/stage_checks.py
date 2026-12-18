from pathlib import Path
X=Path.cwd().parent
s=(X/'checks.py').read_text()
s=s[:s.index('        receipt=')]+'''        logs=list(D.glob(f'soft-*_{ix}-*.log'))
        receipt='\\n'.join(x.read_text()for x in logs)
'''+s[s.index('        digest='):]
s=s.replace('def check():','''from draw import sensor,texture,make
def check():
    cpu()
    configs=read('cases.json')['configs']
    expected_pixels=[hashlib.sha256(texture(m).tobytes()).hexdigest()for m in configs]
    assert len(set(expected_pixels))==32
    packs={}
    changes=[]
''')
s=s.replace("assert img==u['image']",'''g=(s%1000)//4;assert int(u['block'])==g and str(u['texture_sha'])==expected_pixels[g]
                    np.testing.assert_array_equal(sensor(im[0,:,::-1,::-1],s,configs[g]['camera'])[:,::-1,::-1],im[3])
                    changes.append([t,s,g]+mae.ravel().tolist());packs[t,g]=packs.get((t,g),0)+1
                    assert img==u['image']''')
s=s.replace('    assert not expected','''    assert len(packs)==192 and set(packs.values())=={4}
    save('changes.json',sorted(changes))
    assert not expected''')
Path('checks.py').write_text(s)

