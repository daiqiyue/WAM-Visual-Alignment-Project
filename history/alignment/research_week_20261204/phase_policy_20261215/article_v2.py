from mbase import *
import math,shutil,subprocess,tempfile,struct,base64,zlib,re
def tab(header,rows):
    def line(r,h):return '<tr>'+''.join(f'<{h}>{v}</{h}>'for v in r)+'</tr>'
    return '<table><thead>'+line(header,'th')+'</thead><tbody>'+''.join(line(r,'td')for r in rows)+'</tbody></table>'
def sign(a,d=2):
    value=float(a)
    return (f'{value:+.{d}f}'if abs(value)>.0000001 else f'{0:.{d}f}').replace('-','−')
def ci(d):return f"{sign(d['pp'])} [{sign(d['lo'])}, {sign(d['hi'])}]"
def pp(d):return sign(d['pp'])
def raw(v,k):return f"{int(v[k]):,}/{int(v['n']):,}"
def rate(v,k):return f"{100*float(v[k])/int(v['n']):.1f}%"
def full(v,k):return f"{rate(v,k)} ({raw(v,k)})"
def results():
    global N,E,Z0,RK
    N={};E={}
    for n in ('custom','plus','combo'):
        verify(n+'_statistics.json')
        for r in data(n+'_counts.csv'):
            k=r.get('panel',r.get('fit'));h=r.get('scope',r.get('group'))
            N[k,h,r['task']]=r
        for r in data(n+'_contrasts.csv'):
            k=r.get('panel',r.get('fit'));h=r.get('scope',r.get('group'))
            E[k,h,r.get('pair',r.get('contrast'))]=r
    RK={(r['role'],r['target']):r for r in data('geometry_summary.csv')if r['fit']=='f'}
    Z0='0'
def show(k,g):return N[k,g,'all']
ink='#162f43';sea='#006f66';slate='#4a6274';sun='#ab4523';line='#d4dfe3';fade='#f0f6f6'
def txt(x,y,s,w=400,c=ink,size=16,align='start'):
    return f'<text x="{x}" y="{y}" font-weight="{w}" fill="{c}" font-size="{size}" text-anchor="{align}">{s}</text>'
def bar(x,y,r,h,c):return f'<rect x="{x}" y="{y}" width="{r}" height="{h}" fill="{c}"/>'
def stroke(x,y,u,v,c,width=1):return f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{width}"/>'
def dot(x,y,r,c):return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
def svg(w,h,v):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" style="font-family:Liberation Sans, sans-serif">'+v+'</svg>'
def chart(direction=False):
    panel=[('0','edited','Single edits, all data'),('halves','joint','Joint edits, two halves'),('full','joint','Joint edits, all data'),('1','edited','Plus development 1'),('2','edited','Plus development 2')]
    z=txt(1,18,'B − L   /   transverse direction' if direction else 'B − A   /   object vs. wrist',700,sea,20)+txt(799,18,'Percentage points [95% interval]',400,slate,16,'end')
    scale=lambda k:308+10.1*float(k)
    for tick in [-5,0,5,10,15,20,25]:
        x=scale(tick)
        z+=stroke(x,34,x,207,line if tick else slate,1 if tick else 1.6)+txt(x,226,str(tick).replace('-','−'),400,slate,14,'middle')
    for j,(k,g,s)in enumerate(panel):
        r=E[k,g,'B-L'if direction else 'B-A'];y=52+34*j
        mu,lo,hi=[scale(r[v])for v in ['pp','lo','hi']]
        color=sea if k=='halves'else ink
        z+=txt(1,y+5,s,700 if k=='halves'else 400,color,17)
        z+=stroke(lo,y,hi,y,color,3)+dot(mu,y,5.4,color)+stroke(lo,y-5,lo,y+5,color,2)+stroke(hi,y-5,hi,y+5,color,2)
        z+=txt(799,y+5,ci(r),700,color,16,'end')
    return z
def scheme():
    p=bar(0,0,800,189,fade)
    def vec(x,y,a,b,c):
        angle=math.atan2(b-y,a-x)
        s=stroke(x,y,a,b,c,3)
        for d in [-.45,.45]:s+=stroke(a,b,a-11*math.cos(angle+d),b-11*math.sin(angle+d),c,3)
        return s
    p+=stroke(21,151,369,151,'#9daeb8',1.5)+vec(52,151,203,151,ink)+vec(52,151,277,45,sea)+vec(277,151,277,45,sun)
    p+=dot(52,151,4,ink)+dot(277,151,6,sun)+dot(302,151,6,sea)
    for x,y,s,c in [(45,176,'μ',ink),(195,174,'A',ink),(270,174,'L',sun),(297,174,'C',sea),(271,31,'B',sea),(291,99,'b⊥',sun)]:p+=txt(x,y,s,700,c,17)
    for i,(key,c,label) in enumerate([('A',ink,'Wrist prediction'),('L',sun,'Closest point to B on the wrist line'),('C',sea,'Same length as B, on the wrist line'),('B',sea,'Object prediction plus mean offset')]):
        p+=txt(402,38+i*38,key,700,c,19)+txt(437,38+i*38,label,400,ink,17)
    return svg(800,189,p)
def pixels(a):
    a=np.ascontiguousarray(a);h,w,c=a.shape
    assert c==3 and a.dtype==np.uint8
    def chunk(k,x):return struct.pack('>I',len(x))+k+x+struct.pack('>I',zlib.crc32(k+x))
    hdr=struct.pack('>IIBBBBB',w,h,8,2,0,0,0)
    scan=b''.join(bytes(1)+r.tobytes()for r in a)
    b=bytes.fromhex('89504e470d0a1a0a')+chunk(b'IHDR',hdr)+chunk(b'IDAT',zlib.compress(scan))+chunk(b'IEND',b'')
    return 'data:image/png;base64,'+base64.b64encode(b).decode()
def example():
    x=ar('view_pilot.npz')['rgb'][0]
    r=info('frame_pilot.json')['rows'][0]
    assert r['t']==0 and r['block']==0 and r['images']==list(map(digest,x))
    tags=['Clean · external','Clean · wrist','Joint · external','Joint · wrist']
    return '<div class="strip">'+''.join(f'<div><img src="{pixels(p)}"><br>{s}</div>'for p,s in zip(x.reshape(4,128,128,3),tags))+'</div>'
def source(n,s):return f'<a href="https://arxiv.org/abs/{n}">{s}</a>'
def pg1():
    h=E['halves','joint','B-L'];d=E['halves','extra','B-L']
    return f"""<h1>What object locations teach<br>beyond a robot’s wrist trajectory</h1>
<p class="sub">Matched directional interventions in visual manipulation</p>
<h2>Abstract</h2>
<p>A robot demonstration tells us where the hand went. A separate position label tells us where the object was. We ask whether the second label changes the direction a controller needs to move, given the first. Two regressions share the images, features, regularization and output coordinates. We replace the centered wrist label with an initial object or destination position, keeping the mean grip location. We then project the resulting displacement onto the wrist prediction and run both plans to completion.</p>
<p>Across 2,304 paired inputs with single appearance edits in six LIBERO tasks, the extra direction improves task completion by <b>6.73 percentage points</b> [5.08, 8.46]. Matching the full displacement length on the wrist line leaves a 6.08 point advantage. The controller uses one phase-aligned motion per task and no demonstration lookup. On 384 new starts with three simultaneous edits, two disjoint training fits yield a mean directional effect of <b>{ci(h)} points</b>. Its difference from clean is {ci(d)} and is sensitive to task composition. Small exposed LIBERO-Plus subsets give less precise estimates. We find no clear matched advantage for a separate one-packet intervention in a frozen video policy.</p>
{svg(800,236,chart(True))}
<p class="cap">Figure 1. Extra direction at fixed projection along the wrist line. Intervals resample entire appearance blocks or physical starts. The two training halves use the same evaluation inputs. The development subsets cover lighting and texture only here.</p>
<h2>Why direction matters</h2>
<p>Consider a cup that moves sideways across a table. The demonstrator may also vary which side of its handle to approach. A model trained on the wrist sees both changes in a single target. If an object label merely rescales this target, a one-dimensional correction should suffice. If it restores a missing component, a controller allowed to move off that line should finish more tasks. These alternatives make distinct predictions for the same physical start.</p>"""
def pg2():
    return f"""<h1>1 &nbsp; A matched change to the training label</h1>
<p class="sub">The task, two camera views, parameter count and motion policy stay fixed within a comparison.</p>
<p>Each episode has two transports. From positive gripper runs we choose the two largest XY movements from closure to opening, or the last frame if the recording ends closed. Ordering by pickup Y gives four wrist events in a consistent temporal order in these data. The two pickup locations are matched to training objects by minimum total XY distance. The task defines the paired destinations. These extra annotations are privileged during training. A policy at test time gets only the task index, the two RGB views at reset, a clock and live proprioception.</p>
<h2>Where supervision enters</h2>
<p>For one task and one event let W be the matrix of demonstrated wrist XY and G the corresponding initial object or destination XY. Both have n rows. Let μ be the training mean wrist position and h the centered ridge weights of a query. The two predicted targets are</p>
<div class="eq">A = μ + a, &nbsp; a = hᵀW &nbsp;&nbsp;&nbsp;&nbsp; B = μ + b, &nbsp; b = hᵀG &nbsp;&nbsp;&nbsp;&nbsp; hᵀ1 = 0.</div>
<p>B is the predicted site plus the mean training offset between wrist and site. A and B use the same feature matrix. No new branch or simulator label is needed to evaluate B. The controls L and C deliberately use information from both estimators.</p>
{scheme()}
<p class="cap">Figure 2. Schematic at one event, with μ as the origin. Every episode uses all four event targets. Each arm specifies a complete set of target positions for the same controller.</p>
<h2>Two counterfactuals</h2>
<p>With u = a / ‖a‖, define ℓ = (uᵀb)u and c = sign(uᵀb)‖b‖u. L uses μ + ℓ and C uses μ + c. For ‖a‖ ≤ 10⁻¹² m use positive X, and choose the positive sign on ties. B − L adds the perpendicular component while preserving the projection. B − C tests direction with the same displacement length. Neither matches actual motor effort after feedback, contact and saturation.</p>
<p><b>Estimands.</b> B − A measures the total label substitution. We evaluate each contrast on edited and clean inputs separately. Subtracting the clean difference estimates whether the advantage increases under the specified edits. This last distinction matters when B helps even in clean scenes.</p>"""
def pg3():
    return f"""<h1>2 &nbsp; From landmarks to closed-loop actions</h1>
<p class="sub">A single phase-aligned motion replaces nearest-demonstration retrieval. The wrist is observed at every step.</p>
<h2>Vision and estimation</h2>
<p>We use clean demonstrations from six two-transport tasks in {source('2306.03310','LIBERO-10')}. External and wrist RGB are resized to 448 × 448. We extract frozen {source('2304.07193','DINOv2')} base features with {source('2309.16588','registers')}, remove special tokens, pool the 32 × 32 grid to 14 × 14 and layer-normalize. A fixed Gaussian projection maps 768 channels to 64. Subtract each view’s spatial mean and normalize each token before a second fixed projection to 32 dimensions. Projection seeds are 24601 and 26502.</p>
<p>Per event, we place a 9 × 9 lattice around the mean training wrist XY at 25 mm spacing. Height is the task median pickup wrist height minus 60 mm. A calibrated projection, with initial hand pose for the wrist camera, maps each lattice point into both views. Bilinear sampling and concatenation yield 5,184 features. Invisible points are zero. Input resolution before resizing is 128² for the custom panels and 256² for the Plus replay inputs.</p>
<p>With centered training features X and centered query x, the smoother is h = (XXᵀ + λI)⁻¹Xx, with λ = 0.1 tr(XXᵀ)/n. The same weights act on both outputs. Each fit recomputes its own sites, means and motion model. No evaluation image enters the fit.</p>
<h2>Learning one motion per task</h2>
<p>We align each training trace at the two major closures and their endpoints. Set each of the five segment durations to its rounded training median. Resample position linearly and rotation by spherical interpolation. Integrate the six continuous actions across each new time interval. Average positions and resampled actions. The orientation is the leading eigenvector of the quaternion second moment, and the gripper follows the majority at each step. The resulting full-data clocks last 236 to 399 commands.</p>
<p>Translate the first point to the observed initial wrist pose. Between successive events, blend the two endpoint offsets linearly by cumulative XY path length along the mean curve. Only the start has a vertical adjustment. After the final event retain its XY shift. At each time k, use desired position p*, measured position p, and rotation error r = log(R*Rᵀ) in rotation-vector form.</p>
<div class="eq">uₖ = clip(ūₖ + 0.25 [(p* − p) / 0.05, &nbsp; r / 0.5], &nbsp; −1, 1)</div>
<p>Apply the scheduled binary grip command separately. Stop on task completion, environment termination or the end of the learned clock. Object positions never enter the feedback loop. This policy can respond to wrist drift but cannot visually recover a dropped object.</p>
<h2>What changes across controllers</h2>
<p>The earlier system selected a demonstration by matching A to stored wrist sites. It computed displacements relative to that example’s predictions, then corrected its actions every eight steps. The new controller changes the center, clock, feedforward motion and feedback frequency together. The within-controller contrasts isolate a label or direction change. A cross-controller difference cannot attribute a gain to retrieval alone.</p>"""
def pg4():
    a=tab(['Scoring target','A','L','C','B','Oracle line'],[[s]+[f"{float(RK[r,t][q]):.2f}"for q in ['A','L','C','B','line']]for s,r,t in [
      ('Pickup · actual wrist','grasp','wrist'),('Pickup · site + mean offset','grasp','site'),('Placement · actual wrist','place','wrist'),('Placement · site + mean offset','place','site')]])
    return f"""<h1>3 &nbsp; What the label removes</h1>
<p class="sub">The difference of two fitted predictors is exactly a prediction of the training wrist-to-site offset.</p>
<p>Write D = W − G and let y be an evaluation target relative to μ. Because the linear smoother is shared, a − b = hᵀD. Consequently the difference between the squared errors is</p>
<div class="eq">‖a − y‖² − ‖b − y‖² = ‖hᵀD‖² + 2 (hᵀD)ᵀ(b − y).</div>
<p>The first term measures how much variation the wrist target adds. The second can be negative. A repeatable grasp offset related to the image could help the wrist estimator. This is why a smaller object localization error alone cannot justify changing the action target.</p>
<h2>A reference for the first term</h2>
<p>Hold h and centered offsets D₀ fixed and randomly permute the rows of D₀. The expected squared norm of a sampled row is ‖D₀‖²<sub>F</sub> / n. Two distinct sampled rows have expected dot product −‖D₀‖²<sub>F</sub> / [n(n−1)]. Using ∑hᵢ = 0 gives</p>
<div class="eq">E<sub>π</sub> ‖hᵀD₀,π‖² = ‖h‖² ‖D₀‖²<sub>F</sub> / (n − 1).</div>
<p>On 42 held-out clean episodes, the full fit gives mean pickup energy of 90.86 mm², near the permutation reference of 89.57 mm². For actual pickup wrist positions the cross term is −4.25 mm², leaving a mean squared-error improvement of 86.61 [26.20, 152.30] mm². Similar energy does not establish exchangeability. The identity held within 1.1 × 10⁻¹⁶ m across all three fits.</p>
<h2>Can any scalar on the wrist line close the gap?</h2>
{a}
<p class="cap">Table 1. Planar root mean squared error in mm. Each row covers both events per role on all 42 episodes. The oracle projects the true scoring target onto the wrist line separately for every event. It cannot run without privileged information. The error interval above resamples episodes within each task and preserves the two events.</p>
<p>For object position plus mean offset, even this oracle has 8.10 mm pickup error against 4.33 mm for B. For the demonstrated wrist, the oracle does better than B. Thus the off-line component recovers spatial information about the site. It need not predict the exact grip chosen by a person.</p>
<p class="cap">These validation diagnostics were added after seeing development results. The 42 episodes never enter the fits. The analysis does not establish that an offset is harmful under every task, observation or controller.</p>"""
def pg5():
    a=tab(['Appearance','A · wrist','L · line','C · equal length','B · object'],[[s]+[raw(show('0',g),k)for k in 'ALCB']for g,s in [('clean','Clean'),('texture','Table material'),('light','Lighting'),('sensor','Sensor noise'),('edited','All edits')]])
    rows=[]
    for k in ['B-L','B-C','B-A']:
        e=E['0','edited',k];d=E['0','extra',k]
        rows.append([k.replace('-',' − '),e['wins'],e['losses'],ci(e),ci(d)])
    b=tab(['Contrast','Won','Lost','Edited [95%]','Edited − clean [95%]'],rows)
    d=tab(['Task','A','L','C','B','B − L','B − A'],[[s]+[N['0','edited',str(t)][k]for k in 'ALCB']+[sign((int(N['0','edited',str(t)]['B'])-int(N['0','edited',str(t)][k]))*100/384)for k in 'LA']for t,s in zip(T,['Two mugs','Mug and pudding','Soup and cream cheese','Soup and tomato sauce','Two moka pots','Cream cheese and butter'])])
    return f"""<h1>4 &nbsp; Transfer beyond a retrieved demonstration</h1>
<p class="sub">The main intervention retains the projection on the wrist line. The object estimate adds only the transverse direction.</p>
<p>After fitting on 186 clean episodes, we evaluate on the same 768 starts used to test a previous retrieval policy. Each of 64 appearance settings has two starts per task. We separately render lighting changes, tabletop material changes and external camera noise. Each edit shares the clean simulator reset. The previous results on these inputs were known.</p>
{a}
<p class="cap">Table 2. Completed tasks. The four policies share a clock, feedback gains and initial feature maps. Together they yield 12,288 new scored executions on this panel.</p>
{b}
<p class="cap">Table 3. Differences in percentage points. Wins and losses refer to the edited cases, left arm versus right. Two-sided percentile intervals use 20,000 paired resamples of the 64 blocks, including all tasks, starts, variants and arms in each sampled block.</p>
<h2>Where the difference comes from</h2>
{d}
<p class="cap">Table 4. Each task has 384 edited inputs. The last two columns are percentage points. Dropping any one task leaves B − L between +4.69 and +8.13 points. Cream cheese and butter has a small negative directional effect.</p>
<p>In the earlier retrieval policy the directional advantage on these same edits was +7.42 points. The paired difference in that advantage between the current and previous controller is {ci(E['0','edited','change_BL'])} points. The comparison measures whether the result survives a different execution rule. It cannot establish equivalence.</p>
<p>In the current controller B − A is positive for all six tasks on edited inputs. Its advantage is 7.68 points even on clean observations. The additional 5.82 points under edits describe a difference in success rates, conditional on these tasks and their baseline difficulty.</p>"""
def pg6():
    names=[('half1','Half 1 · 95 demos'),('half2','Half 2 · 91 demos'),('halves','Paired mean'),('full','Full · 186 demos')]
    a=tab(['Training set','View','A','L','C','B'],[[s,'Clean'if g=='clean'else 'Joint']+[raw(show(k,g),h)for h in 'ALCB']for k,s in names if k!='halves'for g in ['clean','joint']])
    b=tab(['Training set','Contrast','Joint [95%]','Joint − clean [95%]'],[[s,p.replace('-',' − '),ci(E[k,'joint',p]),ci(E[k,'extra',p])]for k,s in names for p in (['B-L','B-C','B-A']if k=='halves'else['B-L'])])
    pos=[float(E['halves',q,'B-L']['lo'])>0 for q in ['joint','extra']]
    msg=['The joint directional interval includes zero or extends below it. The prespecified criterion for an added robustness benefit is unmet.','The joint directional interval is positive. Its difference from clean does not clear zero, so these data do not establish a larger benefit under joint changes.','Both planned intervals exclude zero.'][0 if not pos[0]else 2 if pos[1]else 1]
    r=E['halves','joint','B-L']
    return f"""<h1>5 &nbsp; New starts and separate training sets</h1>
<p class="sub">Does the effect survive a different set of demonstrations and simultaneous appearance changes?</p>
<p>We split the sorted training episode IDs within each task by alternating rank. Each half gets its own predictions, sampling lattice and phase controller. The halves share camera calibration and the frozen encoder. We generate 64 new appearance blocks with one new physical start per task. Hash checks exclude overlap of states and images with the two earlier custom panels.</p>
{example()}
<p class="cap">Figure 3. The first task of the first new block. The combined edit changes both lights and tabletop material, then adds shot, read and row noise to the external camera. These images are evaluation inputs only.</p>
{a}
<p class="cap">Table 5. Raw completions. Each row uses the same 384 starts. The full-data fit overlaps both halves in training and is reported separately. All 9,216 executions use frozen inputs and live wrist feedback.</p>
{b}
<p class="cap">Table 6. Paired percentage points. The primary estimate averages the two training halves within each block. The 95% intervals resample all 64 blocks 20,000 times. The two halves do not double the physical sample size.</p>
<p>{msg} Omitting one task at a time leaves a joint effect of {sign(r['leave_min'])} to {sign(r['leave_max'])} points. In a post hoc check we convolved the empirical block counts to compute exact bootstrap percentiles. All six omissions retained positive lower bounds for the joint effect. Only three did so for its increment over clean.</p>"""
def pg7():
    groups=[('1','clean'),('1','texture'),('1','light'),('1','edited'),('2','clean'),('2','texture'),('2','light'),('2','edited'),('2','sensor')]
    name={'clean':'Clean','light':'Light','texture':'Texture','sensor':'Sensor noise','edited':'Light + texture'}
    a=tab(['Panel and view','A','L','C','B','B − A [95%]'],[[k+' · '+name[g]]+[raw(show(k,g),a)for a in 'ALCB']+[ci(E[k,g,'B-A'])]for k,g in groups])
    b=tab(['Panel','Won / lost','B − L [95%]','B − C [95%]','B − L beyond clean'],[[k,E[k,'edited','B-L']['wins']+' / '+E[k,'edited','B-L']['losses'],ci(E[k,'edited','B-L']),ci(E[k,'edited','B-C']),ci(E[k,'extra','B-L'])]for k in ['1','2']])
    return f"""<h1>6 &nbsp; Transfer to LIBERO-Plus development cases</h1>
<p class="sub">The same full-data controller gets archived initial images and generates new closed-loop motions in the simulator.</p>
<p>We use two previously exposed {source('2510.13626','LIBERO-Plus')} Long development panels, restricted to six tasks matched by full name. Panel 1 has four physical starts per task, each with one lighting and one texture variant. Panel 2 has two other starts per task and two variants of each kind plus two sensor variants. The two panels do not share starts. Their scores are separate from the custom simulations and do not estimate the full benchmark.</p>
{a}
<p class="cap">Table 7. Actual completions. Pooled rows use only the two preceding appearance categories. Panel 2 sensor trials are separate. The B − A columns are percentage points. All four arms see the same archived initial images per trial.</p>
{b}
<p class="cap">Table 8. Lighting and texture pooled. Wins and losses compare B against L. Intervals use 20,000 resamples of physical starts within each task. The final column subtracts clean B − L from edited B − L. Only two anchors per task support panel 2.</p>
<h2>Improving success and improving robustness</h2>
<p>On the common edit categories B solves 42/48 in both panels. The respective wrist baselines solve 34 and 37. Yet B also improves clean performance, and both directional differences relative to clean include zero. In the second panel, C solves three more texture cases than B. The method does not dominate at each perturbation.</p>
<h2>A boundary on transfer to a video policy</h2>
<p>An earlier experiment used these same 48 edited inputs from panel 1 with the project’s v184 video policy. A single eight-action correction at the first proposed closure, with matched direction calibration, solved 28/48 for object supervision and 27/48 for wrist supervision. The difference was +2.08 [−4.17, +8.33] points. That policy already used wrist supervision, and its released initialization had seen libero_all. Its correction affected one packet. Here the targets guide the entire motion. The current evidence does not establish a gain for Cosmos.</p>"""
def pg8():
    return f"""<h1>7 &nbsp; Scope and prior work</h1>
<h2>How this question differs</h2>
<p>{source('2210.11339','Zhu et al. (VIOLA)')} use object proposals in an imitation policy. {source('2505.11563','Chapin et al.')} compare object-centric, dense and global visual representations under visual shifts. We hold the visual representation fixed and change which coordinates a linear estimator predicts. The directional controls ask what information the extra label provides after an estimator already has wrist supervision.</p>
<p>{source('2010.14406','Zeng et al. (Transporter Networks)')} predict spatial displacements for manipulation. {source('2310.17596','Mandlekar et al. (MimicGen)')} adapt demonstrations to new contexts for data generation. {source('2407.13432','von Hartz et al.')} factor velocity magnitude and direction for task-parameterized skill learning. Here the decomposition acts on a predicted landmark relative to a training mean. We evaluate the resulting full policies from identical resets. The division into direction and magnitude itself is established.</p>
<h2>What the comparison can establish</h2>
<p>A supervisory label can improve task completion even when a wrist-derived direction, a correction magnitude and the rest of the action policy are already available. B − C gives a length-matched check on this interpretation. All event sites move together, so this comparison cannot identify a single grasp as the cause of a success. The realized action amplitude can also differ.</p>
<p>In the original retrieval controller, which donor is selected depends on the wrist readout. The phase controller removes that lookup. Both controlled comparisons show a directional contribution on the single-edit cases. The evidence for additional robustness is specific to a controller and an appearance distribution. We separate the new joint test from development analyses and report physical starts alongside the larger execution counts.</p>
<h2>Limits and reproducibility</h2>
<p>All six tasks use the same robot family and require two transports. Camera geometry, task identity, gripper phase boundaries during training and initial role coordinates are available. We do not test language grounding, unseen tasks, changed dynamics or real hardware. The 186 demonstrations form a small, structured library. Both training halves use the same source and frozen visual encoder. Bootstrap intervals condition on those training sets and six fixed tasks. Secondary contrasts are descriptive, with no correction for multiple comparisons.</p>
<p>The joint protocol was recorded after inspecting the two Plus development summaries, before viewing the new controller’s aggregate single-edit table and before generating the joint cases. This sequence limits claims of independent confirmation. Code, split lists, hashes, initial inputs, commands and terminal receipts are stored locally. The companion verifier reproduces the tables without simulation. No human ratings enter any outcome.</p>
<p class="cap">Data and software. We use {source('2306.03310','LIBERO')} for the training task family and custom simulations, {source('2510.13626','LIBERO-Plus')} for the two development subsets, and frozen {source('2304.07193','DINOv2')} with {source('2309.16588','registers')}. Links throughout point to the original studies.</p>"""
def browser(home,name,content,option):
    path=home/(name+'.html');path.write_text(content)
    chrome=shutil.which('google-chrome')or shutil.which('chromium');assert chrome
    with tempfile.TemporaryDirectory(dir=home)as td:
        subprocess.run([chrome,'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--no-pdf-header-footer','--user-data-dir='+td,*option,path.as_uri()],check=True,capture_output=True,timeout=120)
def picture():
    h=txt(55,55,'Does object supervision change the direction of a reach?',700,ink,36)
    h+=txt(56,98,'Task success differences   /   Six two-transport LIBERO tasks   /   Paired 95% intervals',400,slate,22)
    h+=stroke(55,126,1738,126,line,2)
    h+='<g transform="translate(55 164)">'+chart(True)+'</g><g transform="translate(939 164)">'+chart(False)+'</g>'
    h+=stroke(898,158,898,415,line,2)
    h+=txt(55,454,'B adds the component perpendicular to the wrist prediction.',400,ink,21)
    h+=txt(940,454,'B changes the training label while keeping the motion policy fixed.',400,ink,21)
    h+=bar(55,495,1685,127,fade)
    h+=txt(79,537,'On new physical starts, how much of the directional effect remains after subtracting the clean gain?',700,sea,23)
    h+=txt(79,584,ci(E['halves','extra','B-L'])+' percentage points',700,ink,26)
    h+=txt(668,584,'The two independent fits share the same 384 starts and 64 appearance settings.',400,slate,19)
    h+=txt(55,675,'Single edits and joint edits are custom simulations. The LIBERO-Plus panels are exposed development subsets. No video policy is evaluated here.',400,slate,19)
    return svg(1800,714,bar(0,0,1800,714,'white')+h)
css="""
@page{size:Letter;margin:.62in .76in .63in}
*{box-sizing:border-box}
body{font:11.05pt/1.36 "Liberation Serif",serif;color:#152b3a;margin:0}
section{break-before:page}
section:first-child{break-before:auto}
header,.cap,.sub,table,h1,h2,.eq,.strip{font-family:"Liberation Sans",sans-serif}
header{font-size:8.4pt;letter-spacing:.55pt;color:#536979;padding:0 0 7pt;border-bottom:.8pt solid #aec4c7;margin:0 0 15pt}
header b{float:right;font-weight:400}
h1{margin:0 0 13pt;color:#133e49;font-size:19pt;line-height:1.12;letter-spacing:-.5pt}
.page1 h1{font-size:24pt;letter-spacing:-.8pt}
h2{font-size:13.1pt;letter-spacing:-.25pt;color:#00695e;margin:11pt 0 5pt}
p{margin:0 0 8pt} .sub{font-size:11.8pt;line-height:1.3;color:#536979;margin-bottom:12pt}
p.cap{font-size:9pt;line-height:1.31;color:#496275;margin:5pt 0 10pt}
a{color:#00695e;text-decoration:underline;text-underline-offset:1.3pt}
table{border-collapse:collapse;width:100%;font-size:9.1pt;line-height:1.23;margin:9pt auto}
th,td{text-align:right;border-bottom:.6pt solid #ccd9dc;padding:4pt 4.5pt}
td:first-child,th:first-child{text-align:left}
th,.eq{color:#144e4a;background:#e8f3f2}
.eq{text-align:center;font-size:10.7pt;padding:8pt 4pt;margin:6pt auto 10pt}
.strip{display:flex;justify-content:space-between;text-align:center;color:#476678;font-size:8.6pt;margin:10pt auto}
.strip div{width:24%}.strip img{display:block;width:100%;margin-bottom:4pt}
svg{display:block;margin:8pt auto}
"""
def build():
    check()
    for n in ['risk','combo_audit','plus_audit','custom_audit']:verify(n+'.json')
    results()
    sens=[r for r in data('sensitivity.csv') if r['contrast']=='B-L' and r['omit']=='task']
    assert [sum(float(r['lo'])>0 for r in sens if r['scope']==s) for s in ('joint','extra')]==[6,3]
    home=Path(os.environ['HOME']);pdf=home/'article.pdf';png=home/'summary.png'
    v=[pg1(),pg2(),pg3(),pg4(),pg5(),pg6(),pg7(),pg8()]
    sections=''.join(f'<section class="page{i}"><header>OBJECT LOCATION SUPERVISION &nbsp; / &nbsp; RESEARCH DRAFT <b>{i:02d} &nbsp; / &nbsp; 08</b></header>{s}</section>'for i,s in enumerate(v,1))
    adj={i:0 for i in range(1,9)}
    for j in range(14):
        pack0=''.join(f'.page{i}{{zoom:{1-.019*n}}}'for i,n in adj.items()if n)
        html='<!doctype html><html lang="en"><meta charset="utf-8"><title>What object locations teach beyond a robot’s wrist trajectory</title><style>'+css+pack0+'</style><body>'+sections+'</body></html>'
        browser(home,'proof',html,['--print-to-pdf='+str(pdf)])
        text=subprocess.run(['pdftotext','-layout',str(pdf),'-'],check=True,capture_output=True).stdout.decode()
        pages=text.split(chr(12))[:-1];print('page count',len(pages),adj)
        if len(pages)==8:break
        num=0
        for page in pages:
            if 'RESEARCH DRAFT' in page:num+=1
            else:adj[num]+=1
    assert len(pages)==8 and all('RESEARCH DRAFT'in t for t in pages)and 'None'not in text and max(adj.values())<11
    for i,token in enumerate(['6.73','counterfactuals','5,184','90.86','12,288','9,216','28/48','multiple comparisons']):assert token in pages[i],(i,token)
    img=picture()
    browser(home,'chart','<meta charset="utf-8"><style>body{margin:0;background:white}svg{display:block}</style>'+img,['--window-size=1800,714','--screenshot='+str(png)])
    assert struct.unpack('>II',png.read_bytes()[16:24])==(1800,714)
    products={'object_locations.pdf':pdf.read_bytes(),'object_locations.html':html,'object_locations.txt':text,'summary.png':png.read_bytes(),'summary.svg':img}
    for k,a in products.items():put(k,a)
    put('layout_v2.json',dict(job=job(),pages=len(pages),zoom=adj,chars=list(map(len,pages)),files=local(Path(__file__).name,'sensitivity.csv',*products)))
    print('PASS article',code('object_locations.pdf'))
if __name__=='__main__':build()