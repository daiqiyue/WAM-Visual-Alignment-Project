from pathlib import Path
src=Path('review.py').read_text()
src=src.replace("    import zipfile",'''    bank,meta=sources()
    gt={q['seed']:np.array(q['truth']) for q in read('labels.json.gz')}
    for prefix in ['transfer','projection']:
        receipt=read(prefix+'/audit.json')
        assert receipt['trials']==6144
        choices={c['seed']:c for c in read(prefix+'/proposals.json.gz')}
        for i in range(32):
            key=f'{prefix}/record{i:02d}.npz'
            assert receipt['sources'][key]==hashfile(key)
            record,_,xyz=loadblock(key);start=0
            for item in record['rows']:
                s=item['seed'];j=item['index'];r=item['run'];m=(r['steps']+7)//8
                choice=choices[s]['routes'][j]
                sites=meta[str(item['t'])]['sites']
                u=(np.array(choice['xyz'])-gt[s])[:,:2]*1000
                w,_,cap=weights(r['donor'])
                feat=np.linalg.norm(u,axis=1)
                tracks[s,j].append(dict(ok=r['hit'],steps=r['steps'],bits=r['goals'],n=r['cap'],end=r['done'],
                        z=np.round(xyz[start:start+m,2]*1000,2).tolist(),mm=round(float(rms(w[:cap:8,1:]@u)),2),
                        site=round(float(np.mean([feat[g].mean()for g in sites])),2)))
                start+=m
            assert start==len(xyz)
    assert all(len(a)==5 for a in tracks.values())
    import zipfile''')
src=src.replace("explore.template","extended.template").replace('explorer_preview.png','viewer_preview.png').replace("'explorer.html'","'viewer.html'").replace('6144 outcome triplets','6144 five-way outcomes').replace('1250,950','1250,1100')
src=src.replace('check(shown.length===4608);',"""check(shown.length===4608);
for(let op of by('compare').options){
 by('compare').value=op.value; filterRows(); check(shown.length===4608);
 let [i,j]=[...op.value].map(Number);
 let gains=shown.filter(x=>x.m[i].ok&&!x.m[j].ok).length;
 by('result').value='gain'; filterRows();check(gains===shown.length);
 check(by('measures').children.length===5 && by('plot').querySelectorAll('polyline').length===2);
 by('result').value='any';
}
by('compare').value='10';filterRows();""")
Path('inspect_extra.py').write_text(src)
template=Path('explore.template').read_text().replace('three estimators.','five estimators. The final two are exploratory controls.')
template=template.replace('1.28fr','1.55fr').replace('<option value="10">','<option value="14">Continuous vs Projected</option><option value="32">Leave-out vs Kernel</option><option value="13">Continuous vs Leave-out</option><option value="42">Projected vs Kernel</option><option value="10">')
template=template.replace("'Continuous','Kernel']","'Continuous','Kernel','Leave-out','Projected']").replace("'#405cb1']","'#405cb1','#9c5080','#c26b21']")
template=template.replace('Measured wrist height','Wrist height of the selected pair').replace('let u=a.m.flatMap(x=>x.z)','let pair=[...by("compare").value].map(Number),u=pair.flatMap(k=>a.m[k].z)').replace('for(let k of [0,2,1])','for(let k of pair.slice().reverse())')
template=template.replace("Location is mean","Leave-out uses the shared calibration fitted without the target task. Projected restricts the Continuous plan to per-site mixtures of Original, Equal and Kernel. Both controls use the same motion. Location is mean")
Path('extended.template').write_text(template)
driver=Path('processor.sbatch').read_text().replace('cx-cpu','cx-append').replace('coc-ice','coe-ice').replace('score|audit|','recheck|inspect_extra|finish|score|audit|')
Path('supplement.sbatch').write_text(driver)
