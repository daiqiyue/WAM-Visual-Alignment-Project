"""Extend the prior archived manuscript. All new estimates are computed from sealed tables."""
import overview_final as g
from overview_final import fmt,edges,ci,raw,sign
import joint as j,article_v2 as a
from article_v2 import tab
import numpy as np,re,os,subprocess,sys
from pathlib import Path
def timing():
    u=g.W
    data=[]
    for c in ['B-N','B-L']:
        for k,name in [('third_command','Step 3 command'),('fourth_command','Step 4 command'),('third_wrist','Step 3 wrist'),('fourth_wrist','Step 4 wrist'),('change_wrist','Wrist difference')]:
            s=u['edited',c,k]
            data.append([c.replace('-',' − '),name,fmt(s,'requested_mm'),fmt(s),edges(s)])
    b=u['edited','B-N','fourth_wrist']
    return f"""<h1>12 &nbsp; One intervention, two application times</h1>
<p class="sub">Does the lost displacement explain the absence of a task gain? We vary the sampling step while keeping the guidance rule fixed.</p>
<p>The preceding results motivated a second full experiment on the same inputs. At the third velocity evaluation we compute the same request Δu. In the new condition we save it, complete the third update normally and subtract 4Δu in normalized units from velocity four. For fixed state, seed and observations, the ideal change before decoding is</p>
<div class="eq">[x₄ − ¼ (v₄ − 4Δu)] − [x₄ − ¼ v₄] = Δu.</div>
<p>No later velocity evaluation can cancel this term. Finite precision and clipping still matter. We save the actual last input, velocity and output, then independently reconstruct the BF16 update, clip and physical decode. Height, rotation and gripper output agree exactly with the unedited proposal on each individual block. Across replans the history can diverge.</p>
<h2>Within-state measurement</h2>
<p>We take the first nonzero guidance block. At this point all eight guided trajectories and the native action history share their prefix. We check the raw action, provisional forecast, seed and requested adjustment for each matched pair. We measure the Euclidean length of a contrast and its signed transmission along the requested contrast. For request dᵢ and response rᵢ, the slope is Σ dᵢᵀrᵢ / Σ ‖dᵢ‖². For commands we first apply the eight-step response kernel. For wrists we use the simulated XY position after eight actions.</p>
{tab(['Contrast','Readout','Request','Length','Slope [95% interval]'],data)}
<p class="cap">Table 15. Lengths in mm on 48 edited inputs. {b['available']} activate. Zeros for inactive cases enter the means. The last row of each block uses the vector at step 4 minus the vector at step 3. Its length can differ from the difference of mean lengths. Uncertainty resamples four starts per task and keeps both edits together. The two contrasts test total guidance and the specific change in direction.</p>
<h2>Checks and exceptions</h2>
<p>We replay all 288 new executions, including timeouts, against the original initial states. An array comparison failed in the pilot integrity check after its four records were saved. We checked these records after serialization without rerunning a trial. The checkpoint fingerprint was verified at load. Only the pilot lacks a fingerprint after execution. The 71 later groups passed both checks. Two could not save the completion receipt due to file quota. We reconstructed the receipts from the saved records and resumed the CPU replay. No trial was replaced.</p>"""
def outcomes():
    def line(k):
        v=g.E['edited','B-'+k]
        return ['B − '+k,v['wins'],v['losses'],ci(v),ci(g.E['extra','B-'+k])]
    y=g.Y['edited','change_B']
    x=g.Y['edited','change_B-L']
    u=g.Y['extra','change_B-L']
    tests=[g.E['edited',k]for k in ['B-L','B-N']]
    good=all(float(w['lo'])>0 for w in tests)
    cap='Both lower bounds exceed zero on this development panel.' if good else 'The two lower bounds do not both exceed zero. This panel leaves the joint claim unsupported.'
    loo=[float(r['pp'])for r in g.X if r['view']=='edited'and r['contrast']=='new_B-L']
    return f"""<h1>13 &nbsp; Complete tasks after the final update</h1>
<p class="sub">We require evidence that B beats both its directional control and the unmodified policy on the same edited inputs.</p>
{tab(['View','Native N','Wrist A','Projected L','Equal norm C','Object B','Earlier B'],[[title,*[raw(g.R[k],a)for a in 'NALCB'],raw(g.O[k],'B')]for k,title in zip(g.T,['Clean','Lighting','Texture','Pooled edits'])])}
<p class="cap">Table 16. N and earlier B use archived executions. Each of A, L, C and B uses the terminal intervention in this table. No further policy training or gain adjustment was performed. All 72 cases were retained.</p>
{tab(['Contrast','Wins','Losses','Edits, pp [95%]','Edits − clean, pp [95%]'],[line(k)for k in 'LNCA'])}
<p class="cap">Table 17. Positive values favor the object prediction. Counts of discordant cases apply to the edited trials. Effects subtract each matched control on the same case, then average within physical start. The last column subtracts the clean effect on that start. Intervals are percentile estimates from 20,000 paired draws within six tasks. A tied estimate does not establish equivalence.</p>
<h2>Decision recorded before the new runs</h2>
<p>Both edited comparisons B − L and B − N need positive lower 95% limits. A claim about robustness beyond clean requires a positive lower limit on the corresponding last-column contrast. {cap} Dropping one task at a time puts B − L between {sign(min(loo))} and {sign(max(loo))} points. These checks describe sensitivity within the six tasks.</p>
<h2>Paired change in timing</h2>
<p>Moving B to the last evaluation gains {y['count_1']} successes and loses {y['count_-1']} on edited trials, for {ci(y)} points. L can also change when moved. Subtracting its timing effect gives the interaction</p>
<div class="eq">[(B₄ − L₄) − (B₃ − L₃)] × 100 = {ci(x)} points.</div>
<p>Subtracting the same interaction on clean gives {ci(u)} points. All four policies share the same reset and the first requested change matches across timing conditions within each arm. Later requests may differ because earlier actions change the observations.</p>
<p>The timing study followed inspection of the earlier scores and the controlled sampler measurements. It is a paired mechanism check on exposed development data. It does not supply an independent test of a new policy or an estimate for the full LIBERO-Plus benchmark.</p>"""
def geometry():
    s=g.S
    d={(r['stage'],r['contrast']):r for r in j.data('decomposition.csv')if r['view']=='edited'}
    def dist(v,k,r):return fmt(s[v,k,r],'dist_mm',2)
    rr=[]
    for m,descr,arms in [('site','Both sites','MALCB'),('selected','Selected site','ALCB'),('third','Step 3 wrist','NALCB'),('fourth','Step 4 wrist','NALCB')]:
        e=s['edited',m,'L']
        rr.append([descr,e['n'],*[dist('edited',m,k)if k in arms else '–'for k in 'MNALCB'],f"{fmt(e,'less_by_B_mm',2)} [{fmt(e,'delta_lo',2)}, {fmt(e,'delta_hi',2)}]"])
    def decomp(q):
        return [q['stage'].title(),q['contrast'].replace('-',' − '),q['improved']+' / '+q['worse'],fmt(q,'alignment',2),fmt(q,'size',2),f"{fmt(q,'reduction',2)} [{fmt(q,'reduction_lo',2)}, {fmt(q,'reduction_hi',2)}]"]
    def evt(stage,a):
        r=g.D[stage,'edited',a]
        return [stage.title() if a!='N'else 'Native',a,r['closed'],fmt(r,'median_close',1),r['touch'],r['lift'],r['one'],r['both'],r['success']]
    return f"""<h1>14 &nbsp; Movement relative to the pickup site</h1>
<p class="sub">A larger movement can miss the object. Even a closer approach need not complete the task.</p>
<p>For each pickup we add the mean training offset between the wrist and object to the initial simulator body position. We bind role slots to task predicates by body name and the training order. We read this proxy only offline. It fixes a point on the table plane and ignores rotation, obstacles, height and permissible grasp variation.</p>
{tab(['Error, mm','n','Mean','N','A','L','C','B','L minus B [95%]'],rr)}
<p class="cap">Table 18. Edited inputs. The first row averages both pickup target errors per input. The second selects the slot of the first active block. The last two rows measure actual wrist error eight actions later against the same fixed site. The last three rows use active cases only. Mean uses a training wrist location independent of the image.</p>
<h2>Where can a movement help?</h2>
<p>Let h be the wrist change from a control to B after this block and u the vector from the control wrist to the reference site. The exact reduction in squared distance is 2hᵀu − ‖h‖². Movement helps when the first term exceeds the second. This is a geometric accounting identity. It does not score grasp success.</p>
{tab(['Step','Contrast','Closer / farther','2hᵀu','‖h‖²','Reduction [95%]'],[decomp(d[t,k])for k in ['B-N','B-L']for t in ['third','fourth']])}
<p class="cap">Table 19. Paired means in mm² at the shared intervention on edited inputs. This exploratory decomposition was added during collection. Both geometry tables resample physical starts within task. The intervals quantify variation across those starts only.</p>
<h2>From first closure to the two transports</h2>
{tab(['Timing','Arm','Close','Median','Touch','Lift','One','Both','Task'],[evt('fourth','N'),evt('third','B'),*[evt('fourth',a)for a in 'ALCB']])}
<p class="cap">Table 20. Counts among 48 edited inputs. Median is the first closing command index among closers. Touch requires contact with both fingers in the next eight steps. Lift requires any tracked subject above its starting height by 25 mm within 32 steps. One and Both count the first two predicates true at termination. One task also requires turning on a stove. These events can refer to different objects and do not form a funnel.</p>"""
def discussion():
    j.confirm('shadow.json');j.confirm('gate.json')
    gate={r['contrast']:r for r in j.data('gate_summary.csv')if r['view']=='edited'}
    later={r['group']:r for r in j.data('shadow_summary.csv')}['subsequent']
    def row(k):
        r=gate[k]
        low,high=[float(r[p])*100 for p in ('lo','hi')]
        return [k.replace('-',' − '),*[fmt(r,h)for h in ('site_mm','gate_mm','request_mm','command_mm','wrist_mm')],f"{100*float(r['retention']):.1f}% [{low:.1f}, {high:.1f}]"]
    assert later['n']=='570'and g.R['edited']['B']=='27'and g.O['edited']['L']=='28'and g.R['edited']['L']=='25'
    return f"""<h1>15 &nbsp; How much of the direction is requested?</h1>
<p class="sub">Applying a correction later restores its transmission. The controller can still ask for a very small change.</p>
<p>We added this analysis after seeing the scores. For a common observation history let p be a target, f the planar wrist forecast, s the shared distance weight, and h the eight-step response vector from Section 7. Before decoding, row i receives hᵢ s(p − f) / ‖h‖². The largest row norm determines whether uniform rescaling is needed. The resulting displacement request is exactly</p>
<div class="eq">d(p) = Πᵣ[s(p − f)], &nbsp; R = 0.12 ‖h‖² / maxᵢ |hᵢ| = 8.134 mm.</div>
<p>Here Πᵣ projects onto the closed disk of radius R. Projection cannot increase a distance. If both predictions choose the same slot and share the forecast,</p>
<div class="eq">‖d(B) − d(L)‖ ≤ s ‖B − L‖ ≤ ½ ‖B − L‖.</div>
<p>The bound holds for requests before velocity rounding. It does not constrain physical disturbances or comparisons after states diverge. We verify both projections and the inequality from the saved packets.</p>
{tab(['Pair','Site','Weighted','Request','Command','Wrist','Retained [95%]'],[row(k)for k in ['B-L','B-C','B-A']])}
<p class="cap">Table 21. Mean separation in mm on the 45 edited inputs with a common trigger. Weighted is s times the target gap. Retention divides summed request lengths by summed site gaps. The intervals use 20,000 stratified draws of starts. Table 15 also includes three inactive inputs. Command denotes the equivalent displacement after decoding. Wrist uses actual motion after eight actions.</p>
<h2>Early activation is a special case</h2>
<p>At the first active block the mean weight is only 0.085. On each later active history visited by B, we kept the forecast fixed and recalculated the request for L. Across {later['n']} blocks the ratio of summed lengths is {100*float(later['fraction']):.1f}%. Long executions contribute more blocks. This is an offline comparison of requests. L visits its own states in the scored trials.</p>
<h2>What changed in the scores?</h2>
<p>Moving the intervention to step four changed B from 26 to 27 successes and L from 28 to 25. Three of the four net cases in the interaction reflect lost L successes. On texture edits B and the native policy both complete 5/24, trading one win each. The joint criterion remains unmet. More accurate initial sites and reliable transmission of requested motion can coexist with uncertain control gains.</p>
<p>One focused follow-up would measure whether a directional change helps when the same controller is already near contact. A positive test would require more completed placements under both matched controls on independent starts. Simply increasing the gain could disrupt good native reaches.</p>""".replace('Πᵣ','Π<sub>R</sub>').replace('under both matched controls','than with both matched controls')
def build():
    j.check()
    j.confirm('decomposition.json');g.setup()
    assert j.hh(j.PRE/'object_supervision.pdf')=='5c82243ea0c764932b3e6f8236dbf542fe5fe29ea760a437eb70e981792ac49c'
    source=j.PRE/'object_supervision.html'
    assert j.hh(source)==j.load0(j.PRE/'revised_layout.json')['files'][str(source)]
    sections=re.findall('<section .*?</header>(.*?)</section>',source.read_text(),re.S)
    assert len(sections)==13
    old,cur=[g.W['edited','B-N',k]for k in ('third_wrist','fourth_wrist')]
    b=g.E['edited','B-L'];u=g.E['edited','B-N']
    new=f"""In a frozen video policy, we move the same correction from the third to the fourth and final sampling step. Mean wrist displacement relative to the native action changes from {fmt(old)} to {fmt(cur)} mm at the first intervention, counting inactive trials as zero, on 48 previously viewed LIBERO-Plus development inputs. At the final step the object policy scores {raw(g.R['edited'],'B')}, a difference of {ci(b)} points from the projected policy and {ci(u)} from the native policy."""
    sections[0]=re.sub('A frozen video policy reveals.*?development subset[.]',new,sections[0])
    assert new in sections[0]
    sections[7]=sections[7].replace('The actual policy never overwrites final commands.', 'This first experiment intervenes inside the sampler. Section 12 tests applying the change one step later.')
    sections[10]=sections[10].replace('Complete episodes with the frozen policy','Full executions with guidance at step three')
    sections[11]=sections[11].replace('A comparison on the same physical starts','Comparing the phase and step-three policies')
    last=sections[-1].replace('12 &nbsp;','16 &nbsp;').replace('Two companion archives','Three companion archives')
    last=last.replace('The timing control isolates the last update for the tested actions, but cannot explain the entire gap in task success.', 'The paired timing test isolates the last update locally. It leaves the broader controller comparison confounded by placement, feedback and planning differences.')
    sections=sections[:-1]+[timing(),outcomes(),geometry(),discussion(),last]
    tests=['6.73','counterfactuals','5,184','90.86','12,288','9,216','28/48','last step','0.066','Table 11','Table 13','Table 14','Table 15','Table 17','Table 20','Table 21','multiple comparisons']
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
    product={'object_supervision.pdf':pdf.read_bytes(),'object_supervision.html':html,'object_supervision.txt':text}
    for i in [1,13,14,15,16,17]:
        stem=home/f'review_final{i}'
        subprocess.run(['pdftoppm','-singlefile','-f',str(i),'-l',str(i),'-scale-to','960','-png',str(pdf),str(stem)],check=True,capture_output=True)
        product[f'review_final{i}.png']=stem.with_suffix('.png').read_bytes()
    for file,b in product.items():j.put(file,b)
    j.put('revised_layout.json',dict(job=j.job(),pages=len(pages),zoom=adjust,chars=list(map(len,pages)),files=j.keys([Path(__file__).name,j.P0/'article_v2.py',j.P0/'object_locations.pdf',j.PRE/'object_supervision.html','results.json','mechanism.json','sites.json','timing.json','decomposition.json','overview_final.py','shadow.json','gate.json',*product])))
    print('PASS paper',j.hh('object_supervision.pdf'))
if __name__=='__main__':build()
