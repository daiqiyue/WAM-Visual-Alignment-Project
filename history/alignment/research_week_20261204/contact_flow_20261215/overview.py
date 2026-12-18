import joint as j
import paper_full as m
from figures import export,response
from article_v2 import txt,stroke,bar,sea,ink,slate,fade,sun,line,svg
def main():
    j.check()
    for name in ['results','systems','transmission','response','within_check']:j.confirm(name+'.json')
    m.setup()
    p=bar(0,0,1800,934,'white')
    p+=txt(55,63,'Does the extra direction reach the robot?',700,ink,41)
    p+=txt(55,107,'Object supervision (B) compared with its projection onto the wrist prediction (L)',400,slate,24)
    p+=stroke(55,143,1745,143,line,2)
    p+=txt(55,192,'1   |   Last denoising step',700,sea,25)
    p+=txt(55,228,'Four 5 mm directions, two frames per validation demonstration',400,slate,21)
    p+='<g transform="translate(55 267)">'+response()+'</g>'
    p+=stroke(900,171,900,617,line,2)
    p+=txt(940,192,'2   |   Which tasks change outcome?',700,sea,25)
    p+=txt(940,228,'24 physical starts under both edits, paired within each column',400,slate,21)
    p+='<g transform="translate(940 259)">'+m.matrix().split('>',1)[1].split('</svg>')[0]+'</g>'
    p+=txt(55,541,'Mean shift left in decoded commands',400,ink,21)
    p+=txt(55,594,'0.066 mm',700,sun,36)+txt(258,590,'from a 5 mm request',400,slate,23)
    p+=txt(940,595,'N is the frozen policy without any added guidance.',400,slate,20)
    p+=bar(55,648,1690,153,fade)
    p+=txt(84,690,'Policy',700,slate,20)+txt(414,690,'B successes',700,slate,20)+txt(660,690,'L successes',700,slate,20)+txt(923,690,'B wins / losses',700,slate,20)+txt(1256,690,'B − L in points [95%]',700,slate,20)
    for i,(name,k)in enumerate([('Phase controller','phase'),('Frozen Cosmos','sampler')]):
        r=next(r for r in j.data('systems.csv')if r['policy']==k and r['contrast']=='B-L'and r['view']=='edited')
        cases=[x for x in j.data('paired_systems.csv')if x['view']!='Clean']
        ds=[int(x[k+'_B'])-int(x[k+'_L'])for x in cases]
        results=[str(sum(int(x[k+'_'+a])for x in cases))+'/48' for a in 'BL']
        for x,s in zip([84,414,660,923,1256],[name,*results,str(ds.count(1))+' / '+str(ds.count(-1)),m.ci(r)]):p+=txt(x,738+i*41,s,700,ink,23)
    p+=txt(55,855,'Lighting and texture from an exposed LIBERO-Plus development subset. Intervals resample starts within task.',400,slate,22)
    p+=txt(55,895,'The phase controller guides pickup and placement. Cosmos receives pickup guidance only. Their difference has multiple possible causes.',400,slate,21)
    export('overview',svg(1800,934,p),1800,934)
    j.put('overview.json',dict(job=j.job(),files=j.keys(['overview.py','overview.svg','overview.png','results.json','systems.json','response.json','paper_full.py'])))
    print('PASS overview')
if __name__=='__main__':main()