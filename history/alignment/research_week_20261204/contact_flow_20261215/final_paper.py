"""Manuscript extension. All earlier results are read-only."""
from pathlib import Path
import os,subprocess,sys
import article_v2 as a
import joint as j
from article_v2 import svg,tab,sign,ci,raw,source,txt,bar,stroke,ink,line,sun,sea,slate,fade,dot
from figures import response,export,scatter
def p8():
    return f"""<h1>7 &nbsp; Where a video policy can lose the signal</h1>
<p class="sub">A frozen video controller lets us measure each link from an image prediction to task completion.</p>
<p>We keep the project’s v184 checkpoint, trained for 10,000 updates with a wrist objective, and its original {source('2603.10448','DiT4DiT')} action expert. At every replan, the expert uses eight video memories with 784 tokens each, including noisy future positions. The checkpoint descends from a release trained on libero_all. Project adaptation used clean LIBERO-10. All policy weights remain fixed. The extra estimator from Section 2 runs once on the two initial images. Only the two pickup predictions are used here.</p>
<h2>An intervention in the action sampler</h2>
<p>The action expert produces eight commands in four Euler evaluations at times 1, 0.75, 0.50 and 0.25. At the third evaluation, decode the provisional clean actions x − 0.5v. Predict the wrist endpoint by convolving proposed and past commands with an eight-tap response w fitted on the 186 clean demonstrations. Use the horizontal filter in height only to select and gate the nearest training-mean pickup in 3D, independent of the label. Let r be the distance in metres.</p>
<p>For an open previous command or a reset, multiply the XY error from this forecast to the chosen image target by 0.5 max(0, 1 − (r / 0.10)²)². Otherwise request zero. For displacement d and zero-based action row i, the least squared-norm solution to hᵀΔu = dᵀ is</p>
<div class="eq">hᵢ = w₀ + … + w₇₋ᵢ &nbsp; &nbsp; &nbsp; Δu = h dᵀ / (hᵀh).</div>
<p>Rescale the full correction if any row exceeds norm 0.12 in command units. Subtract four times the normalized change from velocity three. The fourth input now contains the change, subject to rounding. The final native step can change every command component. The actual policy never overwrites final commands.</p>
<h2>What should the last step do?</h2>
<p>At fixed visual memory and proprioception, the final update is F(x) = x − ¼v(x). For an incoming change δ, exact arithmetic before clipping gives</p>
<div class="eq">F(x + δ) − F(x) = δ − ¼ [v(x + δ) − v(x)].</div>
<p>Consider the ideal squared-error velocity for Xₜ = (1 − t)A + tε with independent standard Gaussian noise and target ε − A. Since Xₜ − t(ε − A) = A, the last Euler map with step t is the conditional mean of the clean normalized action A. Differentiating its Gaussian likelihood and subtracting the mean score gives the {source('2104.01883','conditional mean identity')}</p>
<div class="eq">∂ E[A | x,c] / ∂x = (1 − t) Cov(A | x,c) / t².</div>
<p>At t = 0.25, this is 12 times the conditional covariance. Concentration along a direction could attenuate it. There is no general contraction theorem here. The learned decoder, time buckets, finite precision and finite changes need an empirical test. We do not estimate covariance from this network.</p>"""
def p9():
    records={(r['route'],r['stratum']):r for r in j.data('response.csv')}
    def val(r,f):return f"{float(r[f]):.5f}".replace('-','−')
    def fmt(r,n,l,h):return val(r,n)+' ['+val(r,l)+', '+val(r,h)+']'
    def row(label,k,s):
        v=records[k,s]
        return [label,fmt(v,'gain','lo','hi'),fmt(v,'op','op_lo','op_hi')]
    table=tab(['Measured response','Mean signed gain [95%]','Mean operator norm [95%]'],[row('Input to last step','entered','both'),row('Output · initial','third','initial'),row('Output · approach','third','approach'),row('Output · pooled','third','both'),row('Final edit · pooled','fourth','both')])
    return f"""<h1>8 &nbsp; A controlled test of the last update</h1>
<p class="sub">The same perturbation survives if inserted one step later.</p>
<p>We probe 42 clean validation demonstrations at reset and eight recorded actions before the first close. The latter uses annotations only to choose diagnostic frames. For each of 84 observations, fix both images, proprioception, memory and the initial random sample. Ask for +5 or −5 mm along each planar axis through h. Intervene at velocity three, then independently insert the same change at velocity four. This last operation equals an additive output change in real arithmetic. It is a positive control. No simulator moves in this test.</p>
{svg(800,223,response())}
<p class="cap">Figure 4. The fitted command response maps each change to an equivalent planar distance. The third intervention reaches the last input almost intact. The final velocity term is subtracted from it. The bars average vector lengths, so the two upper values cannot be subtracted to obtain the third.</p>
<h2>Is a near-zero mean hiding large changes?</h2>
<p>Form each column of a two-dimensional response matrix from opposite endpoint changes divided by 10 mm. Half its trace gives mean signed gain. Its largest singular value captures the largest response in this finite linear approximation. We compute both per frame before averaging. The initial and approach gains differ in sign, but both operator norms remain small.</p>
{table}
<p class="cap">Table 9. Paired percentile intervals from 20,000 task-stratified draws of demonstrations. Keep both frames and all directions together. This restricted matrix is neither the full Jacobian nor a bound at other request sizes.</p>
<p>Only <b>0.066 mm</b> remains on average, 1.33% of the request length. No planar output clips among the 10,752 perturbed coordinates or their controls. Mean absolute error in the finite matrix identity is 0.00079, including rounding. A small negative gain is possible in this implemented model. Its sign need not agree with an ideal covariance.</p>
<h2>Location errors can matter too</h2>
<p>Before using the video policy we checked the forecast at both pickups of each validation episode. It chose the expected site in 84/84 windows. With a synthetic 20 mm shift in each cardinal direction, B reduced predicted endpoint error from 21.20 to 15.99 mm. Without a drift it increased error from 6.82 to 7.34 mm. These numbers use expert commands in the response model. The 336 shifted windows come from the same 42 demonstrations.</p>"""
def setup():
    global E,N,R,Q,T,S
    a.results()
    E={(r['view'],r['contrast']):r for r in j.data('effects.csv')if r['task']=='all'}
    N={r['view']:r for r in j.data('counts.csv')if r['task']=='all'}
    R={(r['view'],r['arm']):r for r in j.data('process.csv')}
    Q={(r['scope'],r['arm'],r['view']):r for r in j.data('local_summary.csv')}
    T={(r['contrast'],r['stage'],r['view']):r for r in j.data('transmission.csv')}
    S={r['view']:r for r in j.data('separation.csv')}
def f(r,n,d=2):return f"{float(r[n]):.{d}f}".replace('-','−')
def gain(r,d=3):return f(r,'projection',d)+' ['+f(r,'projection_lo',d)+', '+f(r,'projection_hi',d)+']'
def status(e):
    if float(e['lo'])>0:return 'The interval is positive on this development panel.'
    if float(e['hi'])<0:return 'The interval favors the comparator on this development panel.'
    return 'A gain is unresolved on this small development panel.'
def p10():
    q=Q['approach','B','all'];z=T['B-raw','wrist','all']
    def make(arm,label):
        r=T[arm,'wrist','all'];d=T[arm,'direct','all']
        return [label,r['available'],f(r,'requested_mm',3)]+[f(T[arm,s,'all'],'realized_mm',3)for s in ('entered','command','wrist','direct')]
    def sl(arm,label):
        return [label]+[gain(T[arm,s,'all'])for s in ('command','wrist','direct')]
    arms=[('B-L','B − L'),('B-C','B − C'),('B-A','B − A'),('B-raw','B − raw')]
    t1=tab(['Contrast','Active','Request','Entered','Command','Wrist','Direct'],[make(*r)for r in arms])
    t2=tab(['Contrast','Command','Wrist','Direct wrist'],[sl(*r)for r in arms])
    return f"""<h1>9 &nbsp; Do the commands move the wrist?</h1>
<p class="sub">Replaying the same history lets us compare four continuations from the same physical state.</p>
<p>We find a first block with nonzero gain on 69 of the 72 panel 1 inputs. We require the four policies to share earlier commands, wrist poses, simulator state, provisional sample and unmodified commands. The B − L comparison asks how much of the difference in target direction survives at this shared state. Very early proposals may be small. As a separate diagnostic we find B’s largest-gain full block ending no later than its first closure, or before termination if no closure occurs. This latter comparison against B’s own unmodified commands uses hindsight.</p>
<p>Replay the same prefix and branch for up to eight commands. <b>Raw</b> is the unmodified head at that state. <b>Guided</b> is the policy’s actual command. <b>Direct</b> adds the requested XY change to raw and clips to legal bounds. <b>XY</b> uses guided planar commands with all other axes from raw. These are short local comparisons. Each uses the same initial physical state and common endpoint time.</p>
{t1}
<p class="cap">Table 10. Mean lengths in mm. Request, entry and command use the training filter. Wrist and direct use simulated motion. Rows 1–3 average all 72 inputs, counting missing triggers as zero. Row 4 uses {q['n']} eligible B approaches. The direct result describes a local intervention only.</p>
<h2>Length can hide a wrong direction</h2>
<p>For requested difference d and realized difference e, report Σ dᵀe / Σ ‖d‖². This signed slope measures progress along the requested direction. A large sideways change can have zero slope. In the first three rows d compares arms after command caps. Although B − L changes the target transversely, the capped correction need not be perpendicular.</p>
{t2}
<p class="cap">Table 11. Exploratory slopes with 95% intervals from 20,000 draws of starts within task. All appearances of a start stay together. We specified this summary during execution after seeing the pilot and validation diagnostic. Small requests can make ratios unstable.</p>
<p>For the selected B approaches, retaining only guided XY produces a mean wrist change of {f(q,'xy_distance',3)} mm. The difference between this and the full guided path averages {f(q,'extra_axes',3)} mm in length. All 67 comparisons last eight actions. No direct correction requires clipping. Moving nearer to the predicted site does not ensure that a grasp is possible.</p>""".replace('The direct command reaches a bound in','The direct change requires clipping in')
def p11():
    rows=[(v,n)for v,n in [('clean','Clean'),('light','Light'),('texture','Texture'),('edited','Pooled edits')]]
    t1=tab(['View','N','A','L','C','B','B − L [95%]'],[[name]+[raw(N[v],k)for k in 'NALCB']+[ci(E[v,'B-L'])]for v,name in rows])
    def discord(r):return f"{r['wins']} / {r['losses']}"
    t2=tab(['Comparison','Won / lost','Edited [95%]','Edited − clean [95%]'],[[s,discord(E['edited','B-'+k]),ci(E['edited','B-'+k]),ci(E['extra','B-'+k])]for k,s in [('L','B − L · direction'),('C','B − C · matched length'),('A','B − A · label'),('N','B − N · vs. native')]])
    z=R['all','B'];s=S['edited'];n=E['edited','B-N']
    stats=j.load0('all_checks.json')
    return f"""<h1>10 &nbsp; Complete episodes with the frozen policy</h1>
<p class="sub">The main development comparison is B versus L on the 48 edited inputs from panel 1.</p>
<p>We keep the original image and state checksums, ten warmup steps, eight-action replans, policy seeds and 520-command limit. We reset counters and caches for every trial. Unmodified commands must match the archived v184 policy N until the first changed block. From then on, later states can differ. We verified all {stats['executions']} new trials by independently executing their {stats['steps']:,} commands to match the wrist trajectory, terminal state and success predicates. We reuse 72 archived N trajectories.</p>
{t1}
<p class="cap">Table 12. Simulator completions. Both edits pools lighting and texture trials. No combined perturbation is applied here. Twenty-four physical starts appear under all three conditions. The starting views have already been used in development.</p>
{t2}
<p class="cap">Table 13. Percentage points and paired intervals. Wins and losses count disagreements on the edited inputs. We sample four physical starts with replacement per fixed task, keeping the variants and all arms together for 20,000 resamples. Intervals are descriptive for this panel.</p>
<p><b>Direction and utility.</b> B loses two edited cases against L and recovers none. Relative to N, B changes 45 of 48 command sequences but exchanges one success for one failure. Both flips occur under background texture changes. Neither comparison shows a net advantage for B. Zero observed differences cannot establish equivalence.</p>
<h2>What the wrist trace can tell us</h2>
<p>B applies nonzero gain in {int(z['guided']):,} of {int(z['blocks']):,} proposed blocks across all views. {int(z['entered']):,} have a representable change entering the last step. Mean requested and delivered lengths in those active blocks are {f(z,'requested_mm',3)} and {f(z,'output_mm',3)} mm in command-equivalent units. No executed binary gripper decision differs from the unmodified head at the same state. Later states can still diverge. Block statistics are descriptive because the trajectories depend on prior choices.</p>
<p>At the native clock just before first closure, the mean XY separation of B and A changes from {f(s,'one_block',3)} mm in the earlier single-block experiment to {f(s,'sampler',3)} mm here on {s['clock']} comparable edited inputs. This difference can reflect feedback and divergent histories. It does not identify which intervention is more accurate.</p>""".replace('archived N rolls','archived N trajectories').replace('Both edits pools','The pooled row combines')
def matrix():
    rows=j.data('paired_systems.csv')
    order=sorted({(int(r['task']),r['state'])for r in rows})
    idx={(int(r['task']),r['state'],r['view']):r for r in rows}
    n={(int(r['task']),r['state'],r['view']):r for r in j.data('all_pairs.csv')}
    x0=175
    def xpos(i):return x0+i*24.3+6*(i//4)
    shade={(1,1):'#b1c4cd',(0,0):'#f2f5f7',(1,0):sea,(0,1):sun}
    p=''
    for h,(label,y)in enumerate([('Mugs',0),('Pudding',1),('Soup + cheese',4),('Soup + sauce',5),('Moka',6),('Butter',7)]):
        assert order[4*h][0]==y
        p+=txt(xpos(4*h)+46,20,label,700,ink,12.7,'middle')
    for u,(view,heading)in enumerate([('Light Conditions','LIGHTING'),('Background Textures','BACKGROUND TEXTURE')]):
        y=48+129*u
        p+=txt(0,y,heading,700,slate,13)
        for q,(label,m,b)in enumerate([('Phase   B vs. L','phase','L'),('Cosmos   B vs. L','sampler','L'),('Cosmos   B vs. N','sampler','N')]):
            y0=y+9+27*q
            p+=txt(0,y0+16,label,400,ink,16)
            for i,(t,s)in enumerate(order):
                r=idx[t,s,view];left=int(r[m+'_B']);right=int(n[t,s,view]['N'])if b=='N'else int(r[m+'_'+b])
                x=xpos(i)
                p+='<rect x="'+str(x)+'" y="'+str(y0)+'" width="21.7" height="21" rx="2" stroke="#ccdade" stroke-width="0.6" fill="'+shade[left,right]+'"/>'
                if left!=right:p+=txt(x+10.85,y0+16,'+'if left else '−',700,'white',16,'middle')
    for i,(v,label)in enumerate([((1,0),'B alone succeeds'),((0,1),'B alone fails'),((1,1),'Both succeed'),((0,0),'Both fail')]):
        x=32+199*i
        p+=bar(x,286,17,17,shade[v])+txt(x+25,300,label,400,ink,15)
    return svg(800,310,p)
def p12():
    d={(r['contrast'],r['view'],r['policy']):r for r in j.data('systems.csv')}
    helper=tab(['Contrast','Phase [95%]','Cosmos [95%]','Phase − Cosmos [95%]'],[[k.replace('-',' − ')]+[ci(d[k,'edited',s])for s in ['phase','sampler','difference']]for k in ('B-L','B-C','B-A')])
    records=[x for x in j.data('within_block.csv')if x['arm']=='guided']
    peak=sum(float(x['peak'])for x in records)/len(records)
    end=sum(float(x['endpoint'])for x in records)/len(records)
    seq=j.data('sequence.csv')[0]
    assert seq['task']=='all'and round(float(seq['xy_ratio'])*100,2)==3.55
    return f"""<h1>11 &nbsp; A comparison on the same physical starts</h1>
<p class="sub">The controllers see the same initial scene. Their access to later observations and their control laws differ.</p>
{matrix()}
<p class="cap">Figure 5. Each column holds a single physical start across both appearances. There are four starts per task. A plus means that B alone succeeds in its pair. A minus means that B alone fails. Colors and symbols refer to the indicated comparison within each policy.</p>
{helper}
<p class="cap">Table 14. Post hoc paired contrasts on the same 48 edited cases. The final column subtracts contrasts inside each bootstrap sample. Resampling all views of a start together preserves shared difficulty across controllers. Values are percentage points.</p>
<h2>What this comparison cannot separate</h2>
<p>In the phase policy, all four target offsets act throughout the trajectory. In Cosmos the image guide addresses pickups, may be inactive and must pass through another denoising step. Each policy has different feedback and failure modes. Even a large difference between these rows cannot attribute the gap to one of those design choices. The timing intervention in Section 8 isolates a narrower mechanism at identical inputs.</p>
<h2>Does a small endpoint hide motion within a block?</h2>
<p>In a secondary check on the 42 validation demonstrations, the RMS change of the full eight-command XY sequence is 3.55% of the requested RMS [3.42%, 3.68%]. The response model estimates a mean peak difference of 0.070 mm across the eight steps. The actual wrist in the {len(records)} selected policy approaches differs from the unguided continuation by {peak:.3f} mm at peak and {end:.3f} mm at the endpoint, on average. The latter experiment uses the policy’s varying requests. These amplitudes are not directly comparable across experiments.</p>"""
def intro():
    s=a.pg1().replace('Figure 1. Extra direction at fixed projection along the wrist line.', 'Figure 1. Phase controller only. B adds the component perpendicular to the wrist prediction.')
    s=s.replace('A robot demonstration tells us where the hand went. A separate position label tells us where the object was.', 'Demonstrations record hand motion. Additional labels locate objects.').replace('The controller uses one phase-aligned motion per task and no demonstration lookup.', 'A phase controller uses one learned motion per task without demonstration lookup.')
    s=s.replace('Matched directional interventions in visual manipulation','A matched test of direction and its transmission through a video policy')
    s=s.replace('Two regressions share','In six two-transport tasks, two regressions share')
    s=s.replace('Across 2,304 paired inputs with single appearance edits in six LIBERO tasks','Across 2,304 paired inputs with single appearance edits')
    s=s.replace('Small exposed LIBERO-Plus subsets give less precise estimates. We find no clear matched advantage for a separate one-packet intervention in a frozen video policy.',f"""A frozen video policy reveals a second constraint. An intervention requesting 5 mm of motion at the penultimate sampling step leaves <b>0.066 mm</b> in decoded command equivalents after the final step. Editing at the final step preserves 5.001 mm. The directional comparison inside the sampler gives {ci(E['edited','B-L'])} points on a small, exposed LIBERO-Plus development subset.""")
    return s
def scope():
    s=a.pg8().replace('7 &nbsp;', '11 &nbsp;')
    addition=f"""<p>{source('2506.13922','DynaGuide')} uses dynamics predictions during denoising. {source('2510.02614','UMI-on-Air')} uses a tracking cost, and {source('2607.02092','Guided Action Flow')} steers a frozen policy with a learned value model. We compare one predicted direction across two controllers and measure its fate within the last update. Policy steering and the Gaussian derivative identity are established ideas.</p>"""
    s=s.replace('<h2>What the comparison can establish</h2>',addition+'<h2>What the comparison can establish</h2>')
    s=s.replace('All event sites move together','In the phase controller all event sites move together').replace('We separate the new joint test from development analyses and report physical starts alongside the larger execution counts.', 'The video policy controls only pickups, uses new visual observations throughout and conditions on instructions. The two controllers differ in many ways. The timing control isolates the last update for the tested actions, but cannot explain the entire gap in task success.')
    s=s.replace('Code, split lists, hashes, initial inputs, commands and terminal receipts are stored locally.', 'The video experiment followed inspection of both panels. It adds no independent test cases. Code, split lists, hashes, commands and terminal receipts are stored locally.')
    return s.replace('The video policy controls only pickups, uses new visual observations throughout and conditions on instructions.', 'The video policy sees fresh images and instructions. Its added guidance applies only to pickups.').replace('The companion verifier reproduces the tables without simulation.', 'Two companion archives support numerical verification offline.')
def build(preview=False):
    j.check()
    j.confirm('response_figure.json')
    if preview:
        sections=[p8(),p9()]
        tests=['last step','0.066']
    else:
        for n in ['results','transmission','local_check','all_checks','systems','sequence_check','within_check']:j.confirm(n+'.json')
        assert j.hh(j.P0/'object_locations.pdf')==j.load0(j.P0/'receipt.json')['study']
        a.verify('layout_v2.json')
        setup()
        assert int(Q['approach','B','all']['n'])==67 and int(Q['approach','B','all']['clip'])==int(Q['approach','B','all']['short'])==0
        assert int(T['B-L','wrist','all']['available'])==69 and int(R['all','B']['grip_flips'])==0
        assert E['edited','B-L']['wins']=='0' and E['edited','B-L']['losses']=='2' and E['edited','B-N']['wins']==E['edited','B-N']['losses']=='1'
        assert sum(int(u['identical'])for u in j.data('first_change.csv')if u['contrast']=='B-N'and u['view']!='Clean')==3
        assert all(w['view']=='Background Textures' for w in j.data('discordant.csv')if w['contrast']=='B-N')
        sections=[intro(),a.pg2().replace('A policy at test time','The phase controller at test time').replace('Every episode uses all four event targets.','The phase controller uses all four event targets.'),a.pg3(),a.pg4(),a.pg5(),a.pg6(),a.pg7(),p8(),p9(),p10(),p11(),p12(),scope().replace('11 &nbsp;','12 &nbsp;')]
        tests=['6.73','counterfactuals','5,184','90.86','12,288','9,216','28/48','last step','0.066','Table 11','Table 13','Table 14','multiple comparisons']
    n=len(sections);home=Path(os.environ['HOME']);pdf=home/'manuscript.pdf'
    body=''.join(f'<section class="page{i}"><header>OBJECT LOCATION SUPERVISION &nbsp; / &nbsp; RESEARCH DRAFT <b>{i:02d} &nbsp; / &nbsp; {n:02d}</b></header>{s}</section>'for i,s in enumerate(sections,1))
    adjust={i:0 for i in range(1,n+1)}
    for trial in range(15):
        extra=''.join(f'.page{i}{{zoom:{1-.018*k}}}'for i,k in adjust.items()if k)
        html='<!doctype html><html lang="en"><meta charset="utf-8"><title>What object locations teach beyond a robot’s wrist trajectory</title><style>'+a.css+extra+'</style><body>'+body+'</body></html>'
        a.browser(home,'book',html,['--print-to-pdf='+str(pdf)])
        text=subprocess.run(['pdftotext','-layout',str(pdf),'-'],check=True,capture_output=True).stdout.decode()
        pages=text.split(chr(12))[:-1];print('pages',len(pages),adjust)
        if len(pages)==n:break
        curr=0
        for r in pages:
            if 'RESEARCH DRAFT'in r:curr+=1
            else:adjust[curr]+=1
    assert len(pages)==n and all('RESEARCH DRAFT'in t for t in pages)and 'None'not in text and max(adjust.values())<12
    for i,t in enumerate(tests):assert t in pages[i],(i,t)
    if preview:print('PASS extension layout proof');return
    product={'object_supervision.pdf':pdf.read_bytes(),'object_supervision.html':html,'object_supervision.txt':text}
    for i in [1,10,11,13]:
        stem=home/f'review_final{i}'
        subprocess.run(['pdftoppm','-singlefile','-f',str(i),'-l',str(i),'-scale-to','960','-png',str(pdf),str(stem)],check=True,capture_output=True)
        product[f'review_final{i}.png']=stem.with_suffix('.png').read_bytes()
    for file,b in product.items():j.put(file,b)
    j.put('revised_layout.json',dict(job=j.job(),pages=len(pages),zoom=adjust,chars=list(map(len,pages)),files=j.keys([Path(__file__).name,j.P0/'article_v2.py',j.P0/'object_locations.pdf','response_figure.json','results.json','transmission.json','systems.json','within_check.json','sequence_check.json','actor_readback.json',*product])))
    print('PASS paper',j.hh('object_supervision.pdf'))
if __name__=='__main__':build(sys.argv[1:]==['preview'])
