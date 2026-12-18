from tools0 import *
import tempfile,shutil,subprocess,math
def tab(header,data):
    def line(v,t):return '<tr>'+''.join(f'<{t}>{x}</{t}>'for x in v)+'</tr>'
    return '<table><thead>'+line(header,'th')+'</thead><tbody>'+''.join(line(x,'td')for x in data)+'</tbody></table>'
def num(v):return ('%+.2f'%float(v)).replace('-','−')
def ci(row):return f"[{num(row['lo'])}, {num(row['hi'])}]"
def rate(r,k):return f"{r[k]}/{r['n']}"
def txt(x,y,t,size=15,color='#234153',bold=400,anc='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anc}">{t}</text>'
def stroke(a,b,c,d,h,w=1):
    return f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{h}" stroke-width="{w}"/>'
def browser(home,name,content,option):
    path=home/(name+'.html');path.write_text(content)
    chrome=shutil.which('google-chrome')or shutil.which('chromium');assert chrome
    with tempfile.TemporaryDirectory(dir=home)as td:
        subprocess.run([chrome,'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--no-pdf-header-footer','--user-data-dir='+td,*option,path.as_uri()],check=True,capture_output=True,timeout=120)

ink='#183549';teal='#00766a';ochre='#ab4f21';muted='#536b7a';line='#d2dfdf'
def svg(w,h,b):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" style="font-family:Liberation Sans, sans-serif"><rect width="{w}" height="{h}" fill="white"/>{b}</svg>'
def gain():
    g={r['stat']:r for r in csv0('effects.csv')if r['group']=='All'and r['denominator']=='closes'}
    z=txt(0,21,'Earlier minus delayed correction',19,ink,700)+txt(795,21,'Mean [95% interval], mm',16,muted,400,'end')
    def x(a):return 295+a*148
    for k in [-.25,0,.5,1,1.5]:
        z+=stroke(x(k),35,x(k),187,line if k else muted,1 if k else 1.6)+txt(x(k),207,str(k).replace('-','−'),14,muted,400,'middle')
    for j,(name,lab)in enumerate([('B_shift','Wrist shift, object target'),('B_gain','Gap reduction, object'),('A_gain','Gap reduction, wrist'),('interaction','Object − wrist, gap')]):
        row=g[name];val,lo,hi=[float(row[k])for k in ('mean','lo','hi')]
        y=55+j*38;h=teal if j<2 else ink
        z+=txt(0,y+6,lab,17,ink,400)+stroke(x(lo),y,x(hi),y,h,3)+stroke(x(lo),y-6,x(lo),y+6,h,2)+stroke(x(hi),y-6,x(hi),y+6,h,2)
        z+=f'<circle cx="{x(val)}" cy="{y}" r="5.5" fill="{h}"/>'+txt(795,y+6,f'{val:+.3f} [{lo:+.3f}, {hi:+.3f}]'.replace('-','−'),16,h,700,'end')
    return z
def swaps():
    z=txt(0,21,'Which replacement changes the warning?',19,ink,700)+txt(795,21,'Cases with a flip',16,muted,400,'end')
    for x,s,c in [(0,'Replace the object prediction',ochre),(365,'Replace the wrist path',teal)]:
        z+=f'<rect x="{x}" y="35" width="17" height="11" fill="{c}"/>'+txt(x+26,46,s,16,ink,400)
    for i,r in enumerate(a for a in csv0('exchange_means.csv')if a['scope']=='natural'and a['arm']=='B'):
        y=74+55*i
        z+=txt(0,y+13,['Panel 1 · texture + light','Panel 2 · texture + light','Panel 2 · sensor noise'][i],16,ink,400)
        for h,k,c in [(y,'swap_site',ochre),(y+20,'swap_path',teal)]:
            n=int(r[k]);m=int(r['n']);v=245+1190*n/m
            z+=stroke(245,h,v,h,c,12)+txt(v+11,h+5,f'{n}/{m}',15,c,700)
    z+=stroke(245,61,245,215,line,1.4)
    return z
def picture():
    body=txt(60,54,'Acting earlier moves the wrist. Does the object target help?',34,ink,700)
    body+=txt(60,94,'Six LIBERO tasks   /   Frozen video policy   /   Archived development cases and fixed-command physical replays',21,muted)
    body+=stroke(60,124,1740,124,line,2)+stroke(894,156,894,592,line,2)
    for x,v in [(60,gain()),(937,swaps())]:body+=f'<g transform="translate({x} 161)">{v}</g>'
    for j,s in enumerate(['69 appearances with a close, including 37 with no alarm.','Both arms receive the same requested length. The extra','gap reduction for object over wrist is only 0.024 mm.']):
        body+=txt(60,441+34*j,s,21,ink)
    for j,s in enumerate(['One factor at a time is replaced with its same-start clean value.','The detector changes more often when the path is replaced.','Only archived measurements enter this diagnostic.']):
        body+=txt(937,441+34*j,s,21,ink)
    body+=txt(60,573,'20,000 resamples of physical starts within task.',18,muted)+txt(937,573,'Panel 1 has 24 starts. Panel 2 has 12 different starts.',18,muted)
    body+=f'<rect x="60" y="623" width="1680" height="72" fill="#e9f4f2"/>'+txt(89,669,'Neither distance reduction nor a warning measures a successful grasp. No new policy rollout was scored.',24,teal,700)
    return svg(1800,740,body)
def pg19():
    a=tab(['First warning','Exact','Too early','No alarm','Clock exact','Exact / issued'],[
        ['Clean demonstrations','17/42','5','20','16/42','17/22'],['Native clean','9/24','0','15','7/24','9/9'],
        ['Native texture','6/24','2','16','5/24','6/8'],['Native light','15/24','0','9','10/24','15/15']])
    return f"""
<h1>Can the controller act one packet sooner?</h1>
<p class="standfirst">An earlier intervention has more time to move the wrist. It still needs a useful direction and a reason to intervene.</p>
<p><strong>Predict the first closure.</strong> At step k, read only the last eight executed commands and the next eight already proposed by the policy. Veto the alarm if any proposal closes the gripper. An exact alarm means the first close is at k + 8 through k + 15. Only the first alarm counts. The detector has no clock, task ID, image or future packet. A separate task clock uses the training mode of the first closure packet.</p>
<p>On 186 clean episodes we obtain 1,299 open packets. A ridge logistic model uses motion averages, magnitudes, changes and their squares. Six training folds set a global threshold of 0.58213 by maximizing exact minus early alarms. We then freeze the fit. The validation episodes have been used in earlier studies.</p>
{a}
<p class="caption">Three texture trials never close. A speed-only rule never fires. Its precision is undefined. An exhaustive threshold diagnostic on texture can reach only 7 exact cases using this fixed score. We retain the original threshold.</p>
<p>The clean demonstration gate required 21 exact warnings and a four-case gain over the clock. We obtain 17 and a gain of one. Native clean required 12 exact warnings. Both precision checks pass the two-thirds floor. In 48 edited trials, the detector would intervene in 4 of 22 failures and 19 of 26 successes. We therefore run no live intervention.</p>
<h2>Matched physical replays</h2>
<p>At each of 32 alarms, forecast wrist XY after the open packet using the clean response model. Select the closest wrist-predicted pickup slot for both arms. Request 15 mm toward its wrist (A) or object-plus-offset (B) prediction, immediately or eight steps later. Keep all other commands fixed. Five replays per warning, including native, give 160 simulations. No edit clips. We evaluate just before the native closing command.</p>
{svg(800,214,gain())}
<p class="caption">Paired means across 69 closing appearances, including 37 zero changes. Intervals use 20,000 within-task resamples of the 24 physical starts. Shift is the distance from native wrist XY. Gap reduction is progress toward the scoring proxy on p. 18. The last row subtracts A’s timing effect from B’s. A changed scene cannot alter the recorded later commands in this diagnostic.</p>"""
def pg20():
    a=tab(['Path registration','Panel 1 · hit','False alarm','Balanced','Panel 2 · hit','False alarm','Balanced'],[
        ['Start alone','10/22','0/26','72.7%','3/14','0/34','60.7%'],
        ['Mean pickup','11/22','1/26','73.1%','2/14','1/34','55.7%'],
        ['A · wrist','10/22','0/26','72.7%','2/14','1/34','55.7%'],
        ['B · object','11/22','0/26','75.0%','3/14','1/34','59.2%'],
        ['Reflected B','11/22','0/26','75.0%','2/14','2/34','54.2%']])
    b=tab(['B minus alternative','Panel 1 · points [95%]','Panel 2 · points [95%]'],[
        ['A · wrist','+2.27 [0.00, +6.82]','+3.57 [0.00, +7.14]'],
        ['Start alone','+2.27 [0.00, +6.82]','−1.47 [−2.94, 0.00]'],
        ['Reflected B','0.00 [0.00, 0.00]','+5.04 [−1.47, +11.55]']])
    return f"""
<h1>Does object position help flag a failed approach?</h1>
<p class="standfirst">The motor detector anticipates closing. We separately ask whether a hand path has already departed from demonstrated motion.</p>
<p><strong>Reference paths.</strong> For each training demonstration, retain wrist XYZ through its first close and identify its nearer pickup slot. Translate every path to the observed wrist start. At fractional distance s along the original path, add s times the XY displacement from the translated endpoint to the predicted pickup. This preserves the initial position and relative height. Start-only registration makes no endpoint adjustment. The reflected control replaces each B endpoint by twice the training mean minus B, matching displacement magnitude about that mean.</p>
<p><strong>Warning.</strong> Every eight steps, find the closest sampled position on each reference path and take the third-smallest of those distances. Warn on the first value above a task-specific limit. The observation must precede the first close and the current packet must be open. Stop at the training median close rounded down to a packet boundary. Within six training folds, refit both visual readouts and rebuild the path library. Set each limit at the higher empirical 90th percentile of the held-out maxima for its task and arm. On 42 validation demonstrations, Raw, Mean, A, B and reflected B give 5, 4, 2, 2 and 5 alerts.</p>
<h2>Two exposed development panels, same frozen limits</h2>
<p>Panel 1 has one texture and one light condition on each of 24 starts. Panel 2 has two of each on 12 other starts. The six tasks and native v184 checkpoint are shared. Both panels were available before this analysis. We count an alarm on a native failure as a hit and on a native success as a false alarm.</p>
{a}
<p class="caption">Balanced accuracy averages the fraction of failures flagged and the fraction of successes left alone. A hit does not imply that any action would have rescued the episode.</p>
{b}
<p class="caption">Paired percentile intervals from 20,000 resamples of starts within the six fixed tasks. Each panel contains one additional failure flagged by B versus A. An endpoint at zero can result from a single discordant pair and gives weak evidence for generalization.</p>
<p>All eleven B hits in panel 1 are texture cases. Nine fall outside the motor warnings. Reflection selects exactly the same eleven cases. In panel 2, all 14 failures are under texture and B flags precisely the same three failures as start-only registration, plus one success. The older v496 monitor flags 9/14 with no false alarm, but uses a different timing rule. We do not treat it as a matched control.</p>"""
def pg21():
    a=tab(['B · edited group','Clean path, clean site','Clean path, edit site','Edit path, clean site','Both edited'],[
        ['Panel 1 · n = 48','0','0','11','11'],
        ['Panel 2 · n = 48','0','0','4','4'],
        ['Sensor · n = 24','0','0','8','8']])
    return f"""
<h1>Which input changes the warning?</h1>
<p class="standfirst">Paired images and trajectories let us exchange one input at a time. Equal counts can conceal changes in individual cases.</p>
<p>After reading the detector comparisons, we cross the two predicted pickup locations from each edited start with the path of its clean counterpart, and vice versa. Each pair shares the task and hash of the initial simulator state. The path factor includes its own packet eligibility. The site factor contains the frozen first-frame estimate. This diagnostic requires a clean twin and is available only offline.</p>
{a}
<p class="caption">Counts of warnings. Rows 1 and 2 use the same texture and light cases as p. 20. Sensor noise is a separate exploratory group on panel 2. In that group B flags 8/9 failures and 0/15 successes. Start-only registration flags 7/9 and 0/15.</p>
{svg(800,224,swaps())}
<p class="caption">Compare each crossed input to the original edited case. In panel 1, replacing the site loses one alarm and adds another. The total stays at eleven. Restricting each pair to its common open decision times preserves every flip count in the figure.</p>
<h2>Continuous evidence</h2>
<p>Let S be the maximum deviation divided by the frozen limit. Attribute the change in S to the path by averaging the effect of changing paths under both site estimates. Do the same for the site, splitting their interaction equally. The mean path and site terms sum to the edited minus clean score. They are +0.841 and +0.003 on panel 1, +0.127 and −0.002 on panel 2. Even before averaging out signs, the respective mean absolute terms are 0.910 versus 0.025 and 0.202 versus 0.026.</p>
<p><strong>Interpretation.</strong> The detector mostly reacts to realized motion. Images can still influence that motion through the video policy. The exchange isolates the monitor inputs and cannot identify the cause of a policy failure. Nor does it test whether a different controller would benefit from better spatial targets.</p>
<p><strong>Decision.</strong> Keep the positive directional result scoped to the demonstration controller. The timing gate failed, and endpoint registration contributes little to these alerts. The evidence does not support deploying either warning as a new correction trigger.</p>"""
def brief():
    return """<!doctype html><html lang="en"><meta charset="utf-8"><style>
    @page{size:Letter;margin:.58in .65in}body{font:11.6pt/1.4 Liberation Sans,sans-serif;color:#183549;margin:0}h1{font-size:22pt;line-height:1.12;color:#124644;margin:13pt 0}
    h2{font-size:13pt;color:#00766a;margin:14pt 0 4pt}p{margin:3pt 0 8pt}
    header{color:#536b7a;font-size:9.2pt;letter-spacing:.65pt;border-bottom:1px solid #96b2b8;padding-bottom:8pt}
    footer{border-top:1px solid #96b2b8;margin-top:13pt;padding-top:9pt;font-size:10pt;color:#536b7a}
    </style><header>OBJECT LOCATION SUPERVISION &nbsp; / &nbsp; RESEARCH NOTE &nbsp; / &nbsp; 15 DEC 2026</header>
    <h1>More time to move the wrist, little evidence of an object-specific advantage</h1>
    <p>On a demonstration controller, adding the sideways component of an object correction improved completion by 7.42 points under custom edits. Transferring this idea to a video policy presents a different problem. When does it have enough time to act?</p>
    <h2>1 &nbsp; The advance warning missed most opportunities.</h2>
    <p>A detector trained on 186 clean demonstrations anticipated first closure by one packet in 17/42 validation episodes. A task clock got 16/42. In native clean trials it got 9/24. Both deployment gates failed. On the edited cases it warned on 4/22 failures and 19/26 successes.</p>
    <h2>2 &nbsp; Giving the same correction eight extra steps moved the hand farther.</h2>
    """+svg(800,217,gain())+"""
    <p>Across 69 cases with a closure, the extra shift was 1.17 mm. The additional gap reduction relative to a wrist target was 0.024 mm. The recorded commands after the edit were fixed, so these 160 short simulations cannot measure completion.</p>
    <h2>3 &nbsp; A trajectory warning mostly followed the wrist itself.</h2>
    <p>Using predicted object sites to register reference paths flagged 11/22 failures in one archive and 3/14 in another. The start-only control flagged 10/22 and 3/14. Holding motion fixed and swapping in the clean prediction changed just 2/48 and 0/48 warnings.</p>
    <footer>Two exposed LIBERO-Plus development panels from six tasks. No new policy evaluation. Keep the stronger directional claim specific to the demonstration controller. Do not deploy the warning.</footer></html>"""
def doc():
    check();guard();verify('exchange.json')
    assert key('paper.pdf')==out('receipt.json')['study']
    src=(R/'paper.html').read_text()
    assert src.count('<section')==src.count('&nbsp; / &nbsp; 18</span>')==18
    base=src.split('</body>')[0].replace('&nbsp; / &nbsp; 18</span>','&nbsp; / &nbsp; 21</span>')
    base=base.replace('Testing earlier corrections requires another comparison.','Pages 19–21 test earlier corrections and approach warnings.')
    assert 'test earlier corrections' in base
    extra=''.join(f'<section class="warn p{i}"><header>Object position supervision &nbsp; / &nbsp; Approach study <span>{i} &nbsp; / &nbsp; 21</span></header>{page()}</section>'for i,page in enumerate([pg19,pg20,pg21],19))
    root=Path(os.environ['HOME']);pdf=root/'out.pdf';png=root/'timing.png';single=root/'brief.pdf'
    def parse(p):return subprocess.run(['pdftotext','-layout',str(p),'-'],check=True,capture_output=True).stdout.decode()
    shrink={i:0 for i in range(19,22)}
    for _ in range(12):
        style='.warn p{font-size:10.4pt;line-height:1.26;margin-bottom:7.1pt}.warn p.caption{font-size:9.35pt}.warn table{font-size:8.6pt}.warn td,.warn th{padding:3.6pt 3pt}.warn svg{display:block;margin:7pt auto}.warn h2{margin:8pt auto 6pt}.warn p.standfirst{font-size:11.7pt;margin-bottom:10pt}'
        style+=''.join(f'.p{i}{{zoom:{1-.022*j}}}'for i,j in shrink.items()if j)
        html=base+'<style>'+style+'</style>'+extra+'</body></html>'
        browser(root,'full',html,['--print-to-pdf='+str(pdf)])
        text=parse(pdf);pages=text.split(chr(12))[:-1];print('layout',len(pages),shrink)
        if len(pages)==21:break
        page=18
        for p in pages[18:]:
            if 'APPROACH STUDY'in p:page+=1
            else:shrink[page]+=1
    assert max(shrink.values())<=8 and len(pages)==21 and all('APPROACH STUDY'in p for p in pages[18:])
    for n,v in [(1,'12,288'),(18,'earlier corrections'),(19,'0.024'),(20,'3/14'),(21,'0.841')]:assert v in pages[n-1],(n,v)
    assert 'None'not in text
    img=picture()
    browser(root,'chart','<meta charset="utf-8"><style>body{margin:0;background:white}svg{display:block}</style>'+img,['--window-size=1800,740','--screenshot='+str(png)])
    assert struct.unpack('>II',png.read_bytes()[16:24])==(1800,740)
    for n in range(9):
        s=brief().replace('</style>','body{zoom:'+str(1-n*.02)+'}</style>')
        browser(root,'onepage',s,['--print-to-pdf='+str(single)])
        excerpt=parse(single)
        if excerpt.count(chr(12))==1:break
    assert excerpt.count(chr(12))==1 and 'Do not deploy'in excerpt
    parts={'paper.html':html,'paper.pdf':pdf.read_bytes(),'paper.txt':text,'timing.svg':img,'timing.png':png.read_bytes(),'brief.pdf':single.read_bytes(),'brief.html':s}
    for f,v in parts.items():put(f,v)
    put('layout.json',dict(pages=len(pages),chars=list(map(len,pages)),shrink=shrink,brief=n,job=job(),files=take([F/k for k in [Path(__file__).name,*parts]])))
    print('PASS 21 pages and one-page brief')
if __name__=='__main__':doc()