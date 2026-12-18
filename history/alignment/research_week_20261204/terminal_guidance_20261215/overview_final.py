from pathlib import Path
import os,struct,subprocess
import numpy as np
import joint as j
from article_v2 import txt,dot,bar,stroke,svg,browser,sea,ink,slate,sun,line,fade
def export(filename,img,width,height):
    home=Path(os.environ['HOME']);png=home/(filename+'.png')
    browser(home,filename,'<meta charset="utf-8"><style>body{margin:0;background:white}svg{display:block}</style>'+img,[f'--window-size={width},{height}','--screenshot='+str(png)])
    b=png.read_bytes()
    assert struct.unpack('>II',b[16:24])==(width,height)
    j.put(filename+'.png',b);j.put(filename+'.svg',img)
from article_v2 import ci,sign,raw
def setup():
    global E,Y,R,W,X,S,A,D,T,O,P
    for name in ['mechanism','sites','timing','results']:j.confirm(name+'.json')
    E={(r['view'],r['contrast']):r for r in j.data('effects.csv')if r['task']=='all'}
    Y={(r['view'],r['contrast']):r for r in j.data('timing.csv')}
    R={r['view']:r for r in j.data('counts.csv')if r['task']=='all'}
    O={r['view']:r for r in j.data('third_counts.csv')if r['task']=='all'}
    W={(r['view'],r['contrast'],r['stage']):r for r in j.data('transmission.csv')}
    S={(r['view'],r['stage'],r['arm']):r for r in j.data('distances.csv')}
    P={(r['view'],r['arm']):r for r in j.data('process.csv')}
    D={(r['stage'],r['view'],r['arm']):r for r in j.data('events_summary.csv')}
    A=j.data('paired.csv');X=j.data('deletions.csv');T=['clean','light','texture','edited']
    assert len(A)==72 and len({r['state']for r in A})==24
    for v in [*T,'extra']:
        for a in 'LCAN':
            for key in ['pp','lo','hi']:
                np.testing.assert_allclose(float(E[v,'B-'+a][key]),float(Y[v,'new_B-'+a][key]),atol=1e-8)
def fmt(x,k='realized_mm',d=3):return f"{float(x[k]):.{d}f}".replace('-','−')
def edges(x):return f"{fmt(x,'projection')} [{fmt(x,'projection_lo')}, {fmt(x,'projection_hi')}]"
def figure(view='edited'):
    p=txt(1,23,'First active block',700,ink,20)+txt(797,23,'Mean XY length in mm',400,slate,17,'end')
    for i,(tag,label,col)in enumerate([('B-N','B vs native',ink),('B-L','B vs projection',ink)]):
        b=W[view,tag,'fourth_wrist']
        u=float(b['requested_mm'])
        assert u>0
        values=[(label+'  /  request',u,ink),('Step 3  /  wrist',float(W[view,tag,'third_wrist']['realized_mm']),sun),('Step 4  /  wrist',float(b['realized_mm']),sea)]
        lim=max(z for _,z,c in values)
        for k,(name,v,c)in enumerate(values):
            y=57+104*i+k*26
            p+=txt(1,y,name,600 if k==0 else 400,c,16)+bar(226,y-14,482*v/lim,15,c)+txt(797,y,f'{v:.3f}',700,c,16,'end')
    return svg(800,226,p)
def chart():
    p=txt(1,23,'Completed tasks',700,ink,20)+txt(794,23,'Count out of 48',400,slate,17,'end')
    x=216;scale=10.4
    for v in range(0,49,12):p+=stroke(x+v*scale,37,x+v*scale,195,line)+txt(x+v*scale,217,str(v),400,slate,15,'middle')
    for i,(title,group,k,c)in enumerate([('Native',R,'N',ink),('Step 3  /  projected',O,'L',slate),('Step 3  /  object',O,'B',sun),('Step 4  /  projected',R,'L',slate),('Step 4  /  object',R,'B',sea)]):
        y=56+i*31;v=int(group['edited'][k])
        p+=txt(1,y,title,600 if k=='B'else 400,c,16)+bar(x,y-14,scale*v,16,c)+txt(794,y,str(v),700,c,17,'end')
    return svg(800,226,p)
def main():
    j.check();setup()
    p=bar(0,0,1800,986,'white')+txt(58,66,'Does moving the same correction one step later help?',700,ink,42)
    p+=txt(58,112,'Frozen Cosmos   /   24 physical starts in six tasks   /   Each start tested with lighting and background changes',400,slate,25)
    p+=stroke(58,143,1742,143,line,2)
    p+='<g transform="translate(58 179)">'+figure()+'</g>'+stroke(900,173,900,460,line,2)
    p+='<g transform="translate(940 179)">'+chart()+'</g>'
    p+=txt(58,452,'The two groups use independent scales. Inactive cases count as zero.',400,slate,21)
    p+=txt(940,452,'Step 3 uses archived trials. Step 4 uses new closed-loop trials.',400,slate,21)
    p+=bar(58,494,1684,306,fade)
    for x,s in zip([88,668,909,1132,1710],['Object guidance at step 4 vs','Wins','Losses','Net','Paired difference in points  [95% CI]']):p+=txt(x,538,s,700,slate,21,'end'if x!=88 else 'start')
    for i,(k,desc)in enumerate([('L','Projection onto wrist direction'),('N','Original policy'),('C','Length-matched direction'),('A','Wrist supervision'),('H','Object guidance at step 3')]):
        r=E['edited','B-'+k]if k!='H'else Y['edited','change_B']
        win=int(r.get('wins',r.get('count_1')));loss=int(r.get('losses',r.get('count_-1')))
        for x,s in zip([88,668,909,1132,1710],[desc,str(win),str(loss),sign(win-loss,0),ci(r)]):
            p+=txt(x,588+i*45,s,700 if i<2 else 400,ink,24,'end'if x!=88 else 'start')
    p+=txt(58,852,'B uses object predictions. L projects the prediction onto the line defined by wrist supervision. Guidance applies to pickups only.',400,ink,23)
    p+=txt(58,903,'The primary comparisons are B vs L and B vs native. Intervals resample physical starts within each task and preserve both edits.',400,slate,22)
    p+=txt(58,948,'Previously viewed LIBERO-Plus development subset. These estimates do not describe the full benchmark.',400,slate,22)
    export('overview',svg(1800,986,p),1800,986)
    j.put('overview.json',dict(job=j.job(),files=j.keys(['overview_final.py','overview.svg','overview.png','results.json','mechanism.json','timing.json','sites.json'])))
    print('PASS overview')
if __name__=='__main__':main()
