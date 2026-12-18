from joint import *
from figures import export
from article_v2 import txt,dot,stroke,bar,sea,ink,slate,fade,sun,line,svg
def main():
    check();confirm('v184_verified.json')
    c=data('v184_counts.csv');r=data('v184_updates.csv')
    assert len(r)==5000 and all((v['base_video']=='')==(v['candidate_video']=='')for v in r)
    pairs=data('v184_pairs.csv')
    def score(k):return [int(z[k])for z in c]
    nums=[sum(v['base_video']!=''for v in r),sum(v['candidate_video']!=''for v in r)]
    assert nums==[4834,4834]
    p=bar(0,0,1800,930,'white')
    p+=txt(56,64,'Does aligning current visual keys and values help?',700,ink,39)
    p+=txt(56,112,'Common v184 checkpoint   /   5,000 matched updates   /   308 clean training demonstrations   /   One seed',400,slate,23)
    p+=stroke(56,144,1742,144,line,2)
    p+=txt(56,191,'Task completion on seen development cases',700,sea,24)
    p+=bar(1178,173,19,19,ink)+txt(1208,190,'No extra alignment',400,ink,22)+bar(1466,173,19,19,sea)+txt(1496,190,'V-JEPA 2 alignment',400,sea,22)
    for i,(r0,label)in enumerate(zip(c,['Clean','Lighting','Texture','Sensor noise','All OOD'])):
        n=int(r0['n']);x=195+344*i
        for j,(k,hue)in enumerate(zip(['base','aligned'],[ink,sea])):
            v=int(r0[k]);length=150*v/n;xx=x+(-54 if j==0 else 54)
            p+=bar(xx-40,410-length,80,length,hue)+txt(xx,397-length,f'{100*v/n:.1f}%',700,hue,22,'middle')
        p+=stroke(x-127,410,x+127,410,slate,1)+txt(x,447,label,700,ink,23,'middle')+txt(x,479,'n = '+str(n),400,slate,19,'middle')
    p+=stroke(56,512,1742,512,line,2)
    out=[]
    for start in range(0,5000,100):
        m=r[start:start+100]
        z=dict(first=int(m[0]['step']),last=int(m[-1]['step']),video_windows=sum(q['base_video']!=''for q in m))
        for k in ['base_action','candidate_action','base_video','candidate_video','alignment']:
            z[k]=np.mean([float(q[k])for q in m if q[k]!=''])
        out.append(z)
    for i,(title,fields,fmt)in enumerate([('Action flow loss',['base_action','candidate_action'],'.4f'),('Video loss',['base_video','candidate_video'],'.3f'),('Alignment KL · before weighting',[None,'alignment'],'.2f')]):
        x=57+577*i
        p+=txt(x,567,title,700,ink,23)
        values=np.array([[z[k]for z in out]for k in fields if k])
        lo=values.min();hi=values.max();a=max(0.,lo-(hi-lo)*.12);b=hi+(hi-lo)*.12
        for n in range(4):
            y=610+53*n
            p+=txt(x+83,y+7,format(b-n*(b-a)/3,fmt),400,slate,18,'end')+stroke(x+95,y,x+526,y,line,1.5)
        for sub,(k,hue) in enumerate(zip(fields,[ink,sea])):
            if k is None:continue
            coords=' '.join(str(x+95+431*n/49)+','+str(610+159*(b-z[k])/(b-a))for n,z in enumerate(out))
            style='stroke-width="4" opacity="0.8"'if not sub else 'stroke-width="2.5"'
            p+='<polyline fill="none" stroke="'+hue+'" '+style+' points="'+coords+'"/>'
        for n,v in enumerate([10100,12500,15000]):p+=txt(x+95+431*(v-10100)/4900,804,f'{v:,}',400,slate,18,'middle')
    p+=txt(56,862,'Non-overlapping means of 100 updates, shown at each block end. Video loss uses 4,834 eligible windows per arm.',400,slate,21)
    p+=txt(56,897,'The archived control passed the fixed prefix check. OOD pools the same 120 LIBERO-Plus development cases in both arms.',400,slate,21)
    export('v184',svg(1800,930,p),1800,930)
    table('v184_trends.csv',out)
    put('v184_plot.json',dict(job=job(),files=keys(['v184.png','v184.svg','v184_trends.csv','v184_verified.json',Path(__file__).name])))
    print('PASS archived comparison and training curves')
if __name__=='__main__':main()