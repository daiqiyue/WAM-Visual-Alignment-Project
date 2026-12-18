from pathlib import Path
import os,struct,subprocess
import numpy as np
import joint as j
from article_v2 import txt,dot,bar,stroke,svg,browser,sea,ink,slate,sun,line,fade
def sign(n,d=3):return f'{float(n):.{d}f}'.replace('-','−')
def response():
    obs={(r['route'],r['stratum']):r for r in j.data('response.csv')}
    scale=104
    p=''
    for i in range(6):
        x=209+scale*i
        p+=stroke(x,39,x,196,line if i else slate)+txt(x,218,str(i),400,slate,15,'middle')
    p+=txt(1,20,'Command-equivalent shift in XY',700,ink,19)+txt(798,20,'Mean length in mm',400,slate,16,'end')
    for i,(label,k,color)in enumerate([('Input to final step','entered',ink),('Final update term','last_velocity','#70869a'),('After final step','third_clipped',sun),('Edit at final step','fourth_clipped',sea)]):
        y=49+39*i
        mm=float(obs[k,'both']['mm'])
        p+=txt(1,y+15,label,700 if i>=2 else 400,color,17)+bar(209,y,scale*mm,19,color)+txt(798,y+15,sign(mm),700,color,17,'end')
    return p
def scatter():
    r=[x for x in j.data('response_detail.csv')if x['route']=='third']
    p=txt(1,20,'Signed gain by observation',700,ink,19)+txt(798,20,'Half the trace of the planar response',400,slate,16,'end')
    height=max(abs(float(x['gain']))for x in r)
    unit=np.ceil(height*100)/100
    pos=lambda g:465+286*g/unit
    for x in (-unit,-unit/2,0,unit/2,unit):
        u=pos(x)
        p+=stroke(u,40,u,164,slate if x==0 else line,1.5)+txt(u,189,sign(100*x,1)+'%',400,slate,15,'middle')
    for a,s in enumerate(['Initial','Approach']):
        sub=r[a::2];assert len(sub)==42
        y=72+61*a
        p+=txt(1,y+6,s,700,ink,17)
        used=[];points=sorted(float(v['gain'])for v in sub)
        for g in points:
            u=pos(g)
            for off in [0,9,-9,18,-18,27,-27]:
                if all(abs(u-b)>8 or off!=v for b,v in used):break
            used.append((u,off))
            p+=dot(u,y+off,3.8,sea if a==0 else sun)
        avg=np.mean(points);u=pos(avg)
        p+=stroke(u,y-23,u,y+23,ink,2.5)
    return p
def export(filename,img,width,height):
    home=Path(os.environ['HOME']);png=home/(filename+'.png')
    browser(home,filename,'<meta charset="utf-8"><style>body{margin:0;background:white}svg{display:block}</style>'+img,[f'--window-size={width},{height}','--screenshot='+str(png)])
    b=png.read_bytes()
    assert struct.unpack('>II',b[16:24])==(width,height)
    j.put(filename+'.png',b);j.put(filename+'.svg',img)
def main():
    j.check();j.confirm('response.json')
    p=bar(0,0,1800,741,'white')
    p+=txt(55,61,'What survives the last denoising step?',700,ink,40)
    p+=txt(55,104,'Frozen Cosmos policy   /   Four requests of 5 mm per observation   /   42 clean validation episodes, two observations each',400,slate,23)
    p+=stroke(55,136,1745,136,line,2)
    p+='<g transform="translate(55 177)">'+response()+'</g>'+stroke(900,171,900,411,line,2)
    p+='<g transform="translate(944 177)">'+scatter()+'</g>'
    p+=txt(55,445,'The last update subtracts almost the entire incoming displacement.',400,ink,21)
    p+=txt(944,445,'One dot per observation. Dark lines show group means.',400,ink,21)
    p+=bar(55,488,1690,143,fade)
    p+=txt(84,538,'1.33% of the requested length remains on average',700,sea,29)
    p+=txt(84,586,'Applying the edit one step later leaves 5.001 mm. No planar coordinate clips in either intervention.',400,ink,24)
    p+=txt(55,690,'The scale comes from a wrist response fitted on 186 training demonstrations. These are decoded commands, before simulation.',400,slate,21)
    export('response',svg(1800,741,p),1800,741)
    j.put('response_figure.json',dict(job=j.job(),files=j.keys(['figures.py','response.json','response.svg','response.png',j.P0/'article_v2.py'])))
    print('PASS response figure')
if __name__=='__main__':main()