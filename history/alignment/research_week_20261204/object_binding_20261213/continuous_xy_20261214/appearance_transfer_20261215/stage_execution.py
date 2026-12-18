from pathlib import Path
D=Path.cwd();X=D.parent
def fetch(n):
    return (X/n).read_text().replace('1201521000','1215040000')
def persist(n,s):
    p=D/n
    if p.exists():assert p.read_text()==s,n
    else:p.write_text(s)
s=fetch('routes.py').replace('for old in [IR,WR]:','for old in [IR,WR,D.parent]:')
s=s.replace("    known=[len(seen),len(images)]","""    known=[len(seen),len(images)]
    fc=read('frame_check.json')
    assert fc['files']==read('feature_map.json')['files'] and fc['states']==768 and fc['images']==3072""")
s=s.replace("assert hashlib.sha256(feat).hexdigest()==keys.pop(key)","assert hashlib.sha256(feat).hexdigest()==keys.pop(key) and hashlib.sha256(raw).hexdigest()==fc['cases'][name]")
s=s.replace("    return hashes([SV/","    return hashes([D/n for n in ('checks.py','reproduce.py','geometry.py','estimand.py')]+[SV/")
persist('routes.py',s)
s=fetch('estimand.py').replace('PAIRS=((1,0),(1,2),(2,0))','PAIRS=((1,2),)')
s=s[:s.index('    rng=np.random')] + '''    rng=np.random.default_rng(15122695)
    draw=rng.integers(32,size=(20000,32))
    counts=np.zeros((20000,32))
    np.add.at(counts,(np.arange(20000)[:,None],draw),1.)
    assert np.all(counts.sum(1)==32)
    return np.tile(np.repeat(counts,4,axis=1),(1,6))/768
''' +s[s.index('@lru_cache\ndef tasks()'):]
persist('estimand.py',s)
persist('geometry.py',fetch('geometry.py'))
persist('reproduce.py',fetch('reproduce.py').replace("else D.parent/'site_value_20261214'","else D.parents[1]/'site_value_20261214'"))
s=fetch('control.py').replace('Three frozen coordinate assignments','Two frozen coordinate assignments').replace("ARMS=('equal','continuous','kernel')","ARMS=('continuous','kernel')")
s=s.replace("    x=read('ready.json')","""    assert read('reconstruction.json')['decisions']==6144 and read('reconstruction.json')['max_m']<1e-9
    verify(read('route_lock2.json'))
    x=read('ready.json')""")
s=s.replace("'routes.py','reproduced.json'","'routes.py','reproduced.json','verify_pair.py','statistics_new.py','control_checks.py'")
s=s.replace("item['routes'][3*idx:3*idx+3]","item['routes'][3*idx+1:3*idx+3]").replace("len(q['runs'])==3","len(q['runs'])==2").replace('18 technical checks and 18 exact','12 technical checks and 12 exact')
s=s.replace('    return pilot,work','    return pilot,{j:sum([work[k]for k in range(j*4,j*4+4)],[]) for j in range(32)}')
s=s.replace('for j in range(ix,N,total):','for j in range(ix,32,total):')
persist("control.py",s)
s=fetch('verify.py')
s=s.replace("42 if k==0 else 48","186 if k==0 else 192").replace("s-1215040000-t*1000==max(k,0)","(s-1215040000-t*1000)//4==max(k,0) and (k!=-1 or s%1000==0)").replace("nrep+=3","nrep+=2")
s=s.replace("q['routes'][3*j:3*j+3]","q['routes'][3*j+1:3*j+3]").replace("len(routes)==3","len(routes)==2").replace('zip(A,row','zip(A[1:],row').replace("for a,b in PAIRS:","for a,b in [(0,1)]:").replace("first=A[a],second=A[b]","first=A[a+1],second=A[b+1]").replace('nrep==18 and len(log)==18432 and len(dig)==129','nrep==12 and len(log)==12288 and len(dig)==33').replace('decode([-1]+list(range(N)))','decode([-1]+list(range(32)))')
persist('verify_pair.py',s)
for n in ['library.json','library.npz']:
    import hashlib
    raw=(X/n).read_bytes()
    assert hashlib.sha256(raw).hexdigest()+'  '+n+'\n' in (X/'SHA256SUMS').read_text()
    if not (D/n).exists():(D/n).write_bytes(raw)
print('PASS staged')

