from study import *
import re,xml.etree.ElementTree as ET
vendor=W/'alignment/vendor/LIBERO-plus/libero/libero'
panel=J/'scene_retrieval_alignment/full_panel_lock.json'
wrap=vendor/'envs/env_wrapper.py'
families=['clean','light','texture','sensor']
def roster():
    cases=load(panel)['cases'];src=load(orig)['tasks']
    files=[IR/'split.json',D/'templates.py',D/'protocol.md',IR/'observation.md',IR/'cases.json',panel,wrap];groups={};seeds=[]
    for i in T:
        t=str(i);path=Path(src[t]['bddl']);base=path.stem
        sub=[q for q in cases if q['spec']['base_task_name']==base and q['suite']=='plus'and q['case_id'].endswith('v1_i07')]
        assert len(sub)==3
        files.append(path)
        r=dict(bddl=str(path),bddl_hash=sha(path),name=base)
        assert r['bddl_hash']==load(NR/'inputs.json')['hashes'][str(path)]
        for k,category in zip(families[1:],['Light Conditions','Background Textures','Sensor Noise']):
            q,=[c for c in sub if c['spec']['category']==category];s=q['spec']
            a=dict(template=s['id'],name=s['name'],exposure=q['case_id'])
            if k=='sensor':
                assert s['name'].startswith(base+'_view_0_0_100_0_0_initstate_0_noise_')
                a['noise']=int(s['name'].split('_')[-1])
            else:
                b=vendor/'bddl_files/libero_10'/(s['name']+'.bddl');files.append(b)
                cls=re.search(r'problem\s+([^\s)]+)',b.read_text())[1]
                code=vendor/'envs/problems'/('libero_'+('living_room'if base.startswith('LIVING')else 'kitchen')+'_tabletop_manipulation.py');files.append(code)
                text=code.read_text().split('class '+cls+'(')[1].split('class ')[0]
                p=vendor/'assets'/re.search(r'"scene_xml":\s*"([^"]+)"',text)[1]
                files.append(p);xml=ET.parse(p);a['xml']=str(p)
                goal=lambda b:re.findall(r'\w+',b.read_text().lower().split('(:goal')[-1])
                assert goal(b)==goal(path)
                if k=='light':
                    a['lights']={v.attrib['name']:v.attrib for v in xml.findall('./worldbody/light')}
                    assert a['lights']
                else:
                    a['textures']={v.attrib['name']:str(p.parent/v.attrib['file'])for v in xml.findall('./asset/texture')if '/ph'in v.attrib.get('file','')}
                    assert a['textures'],p
                    files.extend(a['textures'].values())
            r[k]=a
        groups[t]=r
        seeds.extend(dict(t=i,seed=1201521000+1000*i+j)for j in range(N))
    hist=load(Q/'previous.json')+load(Q/'cases.json')['trials']+load(A/'second_grasp/cases.json')['rows']+load(NR/'fresh_lock.json')['cases']
    last=read(IR/'cases.json')
    seen={x['seed']for x in hist+last['cases']+load(WR/'cases.json')['cases']}
    for t,r in groups.items():
        assert all(r[k]['template']!=last['templates'][t][k]['template']for k in families[1:])
        assert r['bddl_hash']==last['templates'][t]['bddl_hash']
    assert len({x['seed']for x in seeds}-seen)==6*N
    return dict(templates=groups,files=hashes(set(files)),cases=seeds,previous_seeds=len(seen))
if __name__=='__main__':
    r=roster()
    for t,a in r['templates'].items():print(t,a['light']['template'],a['texture']['template'],a['sensor']['noise'],list(a['texture']['textures']),list(a['light']['lights']))
    save('cases.json',r)
