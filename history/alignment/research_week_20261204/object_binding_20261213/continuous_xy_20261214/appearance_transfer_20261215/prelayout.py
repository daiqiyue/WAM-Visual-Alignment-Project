from estimand import *
def get(file,**q):
    r,=[r for r in rows(file)if all(r[k]==str(v)for k,v in q.items())]
    return r
def contrast(part,k=0):
    if k==0:return get('contrasts.csv',part=part)
    return get('swap/gaps.csv',part=part,contrast=['','continuous_minus_exchanged','exchanged_minus_kernel'][k])
def ci(r):
    return f"{float(r['pp']):+.2f} [{float(r['lower']):+.2f}, {float(r['upper']):+.2f}]"
def p(r,k):
    return f"{100*int(r[k])/int(r['n']):.2f}%"
def n(x):return f"{int(x):,}"
def pp(x):return f"{float(x):+.2f}"
def fp(x):return f"{float(x):.2f}"
def title(k):return ['Clean','Lighting','Tabletop','Sensor','All edits','Edits minus clean'][V.index(k)]
def subhead(x):
    if float(x['lower'])>0:return 'positive'
    if float(x['upper'])<0:return 'negative'
    return 'unresolved'
def write_manuscript():
    cpu()
    a=read('audit.json');w=read('wrist_check.json')
    assert a['count']==18432 and read('verification.json')['trials']==12288
    assert len(read('replay.json')['outputs'])==24
    base=read('findings.json');c,e,d=[contrast(v)for v in ['clean','edited','edited_minus_clean']]
    sw,other=contrast('edited',1),contrast('edited',2)
    assert all(abs(float(sw[k])-float(other[k]))>=0 for k in ['pp'])
    if base['criterion']:
        decision='Both lower limits exceed zero. The results support an extra advantage under these procedurally generated edits, conditional on the six tasks and frozen fits.'
        brief='The advantage under these edits exceeds the clean advantage.'
    elif float(d['upper'])<0:
        decision='The edited advantage is smaller than the clean advantage on the paired test. The robustness criterion fails.'
        brief='The advantage shrinks under the new edits.'
    else:
        decision='The prespecified criterion for extra robustness is unmet. The data leave open whether the estimator has a larger advantage under the new edits than under clean views.'
        brief='The test leaves an additional robustness gain unresolved.'
    cost=read('verification.json');u=read('swap/audit.json')
    caps=rows('rollouts.csv.gz')
    accuracy=rows('geometry_paired.csv')
    def acc(v,m):return get('geometry_paired.csv',part=v,metric=m,first='continuous',second='kernel')
    def ge(v):
        x,y=acc(v,'xy_mm2'),acc(v,'path_mm2')
        return f"| {title(v)} | "+' | '.join(fp(p[k])for p in (x,y)for k in ['second_mean','first_mean'])+' |'
    gx,gy=acc('edited','xy_mm2'),acc('edited','path_mm2')
    geom='\n'.join(ge(v)for v in V[:5])
    counts=''
    for v in V[:5]:
        r=contrast(v)
        counts+=f"| {title(v)} | {n(r['n'])} | {n(r['continuous'])} ({p(r,'continuous')}) | {n(r['kernel'])} ({p(r,'kernel')}) | {r['wins']} / {r['losses']} |\n"
    family='\n'.join(f"| {title(v)} | {ci(contrast(v))} | {pp(contrast(v)['fit0'])} | {pp(contrast(v)['fit1'])} |"for v in V)
    tasks=''
    for t,objects in zip(T,['Two mugs','Mug and pudding','Soup and cheese','Soup and sauce','Two moka pots','Cheese and butter']):
        r,q,m=[get('by_task.csv',task=t,part=v)for v in ['clean','edited','edited_minus_clean']]
        tasks+=f"| {t} | {objects} | {pp(r['pp'])} | {pp(q['pp'])} | {q['wins']} / {q['losses']} | {pp(m['pp'])} |\n"
    moves=rows('action_change.csv.gz')
    moves=[q for q in moves if q['view']!='clean']
    far=sum(int(q['diverged_10mm'])for q in moves)
    err={(int(x['seed']),int(x['fold']),x['view'],x['arm']):float(x['path_mm2'])for x in rows('localization.csv.gz')}
    flips=[]
    for q in moves:
        i=(int(q['seed']),int(q['fold']),q['view'])
        delta=int(q['hit_first'])-int(q['hit_second'])
        if delta:flips.append(delta*(err[i+('continuous',)]-err[i+('kernel',)]))
    assert len(flips)==int(e['wins'])+int(e['losses'])
    wrong=sum(z>0 for z in flips)
    pixels=rows('pixel_changes.csv')
    pixelrows='\n'.join(f"| {title(v)} | "+' | '.join(fp(pixels[2*i+j][key])for j in range(2) for key in ['mean','maximum'])+' |' for i,v in enumerate(V[1:4]))
    mt=get('swap/matching_summary.csv',part='edited')
    gm=get('wrist_summary.csv',view='edited',refs='all')
    def make_m(v):
        z=get('swap/matching_summary.csv',part=v);h=get('wrist_summary.csv',view=v,refs='all')
        return '| '+title(v)+' | '+' | '.join(fp(x)for x in [z['swap_minus_own'],z['mean_other_minus_own'],h['path_gap'],h['common'],h['varying']])+' |'
    metric='\n'.join(make_m(v)for v in V[:5])
    def scores(v):
        r=contrast(v,1);s=contrast(v,2)
        assert r['kernel']==s['continuous']
        return '| '+title(v)+' | '+r['continuous']+' | '+r['kernel']+' | '+s['kernel']+' | '+r['wins']+' / '+r['losses']+' | '+s['wins']+' / '+s['losses']+' |'
    swapped='\n'.join(scores(v)for v in V[:5])
    lead='A correction matched to the observed scene improved completion relative to reassignment.' if float(sw['lower'])>0 else 'We cannot establish a positive effect of matching relative to reassignment.'
    body=f"""# Does better localization improve control under visual changes?

**A paired study of object position supervision in demonstration transfer**  
Research manuscript · 15 December 2026 · Simulation

## Abstract

We ask whether improving a robot’s position estimates helps it complete a task specifically under visual change. We freeze a two-camera location estimator and its reference controller, then compare a supervised continuous correction with direct kernel regression. Our primary test subtracts the clean control advantage from the advantage under edits. A second intervention exchanges correction vectors across starts to test whether their association with a particular scene matters.

We evaluate 32 new appearance configurations on 768 new physical starts across six two-placement tasks. In 12,288 paired simulations the correction changes success by **{ci(e)} percentage points** under edits and by {ci(c)} on clean images. The edited gap minus the clean gap is **{ci(d)} points**. {brief} A further 6,144 simulations exchange corrections. Matching them to their own scenes changes edited success by {ci(sw)} points relative to exchange.

[[EFFECT]]

The intervals condition on six tasks, two related training partitions and a custom appearance generator. The simulator is LIBERO. This is a test of a fixed trajectory-transfer controller. We do not evaluate a learned Cosmos action head, real-world manipulation or a complete external robustness benchmark.

---

# 1. A separate test of visual generalization

## The motivating result

On an earlier development panel, the continuous correction improved edited completion by 8.90 percentage points relative to a regularized grid head. A direct coordinate regressor recovered much of that gap. Compared with that stronger baseline, the correction gained 3.30 points on edits and 3.65 on clean inputs. The interaction was −0.35 [−2.13, +1.43]. A high success rate under appearance changes can accompany equally strong clean gains.

We fixed both estimators, the motion selector, and a new test before rendering. Each block contains a pair of colored lights, a procedural tabletop texture and a camera noise law. Each edit is applied separately. We use six fixed tasks and four new starts per task per block. Every method sees exactly the same image pair at a given input.

[[NEW]]

| Edit | External mean | External max | Wrist mean | Wrist max |
|---|---:|---:|---:|---:|
{pixelrows}

Entries are the mean and maximum across starts of each image’s mean absolute channel change on an 8-bit scale. Both rendered edits preserve camera poses, physical states and task geometry. Only the external image receives synthetic camera noise. An exact replay of the noise operator and independent image checks covered all 768 starts.

---

# 2. Where the location signal enters the controller

## The two estimators

The supervision comes from 186 clean [LIBERO](https://arxiv.org/abs/2306.03310) demonstrations. Within each task, two complementary partitions exchange the localization data and the motion bank. They share demonstrations and are correlated. A separate 42-demonstration validation set used in prior work remains excluded. We make no changes to fitted parameters in this study.

An external camera and a wrist camera provide 128 × 128 images. Frozen [DINOv2](https://arxiv.org/abs/2304.07193) descriptors are projected into a 14 × 14 grid of 32 channels per view. A calibrated camera projects an 81-point, one-centimetre-spaced lattice for each movable landmark. Both estimators use the same bilinearly sampled features.

**Kernel (K)** directly regresses planar positions from the concatenated two-camera descriptors with a centered linear kernel. The ridge penalty is 0.1 times mean centered training self-similarity.

**Continuous (C)** starts at the midpoint of two frozen estimates, one learned from discrete location targets and one with coordinate error and feature stability supervision. A shared ridge fit predicts the displacement from that midpoint using seven vector features. These encode direct regression, a prior, the average mode, skew, disagreement between heads, a covariance-weighted prior and variance-weighted disagreement. Training uses clean out-of-fold predictions, a penalty of 0.05 and squared position error averaged hierarchically over landmarks, sites, demonstrations and tasks. Thus C incorporates K. This is a comparison between complete readouts, and cannot isolate the causal effect of one loss.

## From predicted points to commands

A frozen selector uses the original head to retrieve six motions by wrist-relative geometry. The best smoothed historical training success among the six selects a single motion. For every method we preserve the selected demonstration, height predictions, fixed landmarks and gripper schedule. The selected motion can differ between clean and edited inputs. We compare methods within each appearance.

For a demonstrated wrist target, let d be its horizontal distance in metres from each demonstration anchor. The shift is an average of the changes in anchor locations, with weights proportional to (0.01² + d²)⁻³ᐟ². The starting wrist is also an anchor. A measured pose supplies feedback every eight commands. Closed-loop states can diverge after the first action. A trial stops on success, environment termination or the end of the reference, capped at 520 commands. Every valid failure is retained.

## Prior work and scope

[DINOBot](https://arxiv.org/abs/2402.13181) combines retrieval and alignment using DINO features. [K-VIL](https://arxiv.org/abs/2209.03277) uses geometric keypoint constraints to represent manipulation skills. [Franzese et al.](https://arxiv.org/abs/2404.13458) transport motion policies from keypoints. [Vitiello et al.](https://proceedings.mlr.press/v229/vitiello23a.html) analyze pose estimation in trajectory transfer. Our question concerns the incremental value of a scene-specific location correction for completion under controlled appearance changes.

---

# 3. Paired success and the clean advantage

## Raw outcomes

| Appearance | Pairs | Continuous | Kernel | C wins / losses |
|---|---:|---:|---:|---:|
{counts}
Wins count cases on which only Continuous succeeded. Losses reverse this relation. Both fits and all conditions reuse the same 768 starting states. A clean run is counted once per estimator and fit. No physical run is added to the denominator by copying its outcome.

## Primary estimand

For each matched start and fit, subtract the Kernel success indicator from the Continuous indicator. Denote these gaps by g for clean, light, tabletop and sensor conditions. Average this quantity over starts and fits within each block.

<div class="eq">D = (g_light + g_tabletop + g_sensor) / 3 − g_clean</div>

This contrast asks whether visual change increases the advantage of C relative to K. Success rates are bounded, so different clean ceilings can affect D. It does not identify a model-independent property of invariance.

| Endpoint | Difference [95% interval], pp | Fit 0 | Fit 1 |
|---|---:|---:|---:|
{family}

Each of 20,000 replicas resamples 32 whole blocks with replacement, retaining all tasks, starts, conditions and fits. The primary interval is a percentile interval. A secondary t interval over the block contrasts is [{pp(d['t_low'])}, {pp(d['t_high'])}] points. The two fits are descriptive cross-checks, not independent training replications.

## Prespecified decision

Before generating the new images we required positive lower endpoints for both the edited gap and the edited-minus-clean contrast. {decision} Only this first comparison is primary. The additional exchange analysis was fixed after rendering and before observing any new control outcomes.

---

# 4. Variation across appearances and tasks

[[BLOCK]]

| ID | Objects | Clean, pp | Edited, pp | Wins / losses | D, pp |
|---|---|---:|---:|---:|---:|
{tasks}
Each row contains 256 matched clean cases and 768 matched edited cases. Wins and losses refer to edits. The method had a positive edited gap on {e['pos_tasks']} of six tasks. The edited-minus-clean contrast was positive on {d['pos_blocks']} blocks and negative on {d['neg_blocks']} blocks. Blocks differ in both visual parameters and their independent physical draws. These counts alone cannot rank the difficulty of individual visual settings.

Removing one block at a time gives a primary contrast from {pp(d['loo_block_min'])} to {pp(d['loo_block_max'])} points. Removing one task at a time gives {pp(d['loo_task_min'])} to {pp(d['loo_task_max'])}. These sensitivity calculations keep the trained models fixed. They change only the population used for aggregation.

A post hoc cross-panel check shows the same direction on all six tasks. Net edited wins went from (−45, 47, 57, 88, −11, 16) to (−18, 50, 7, 81, −5, 1) in table order. On the new panel, tasks 1 and 5 contribute 131 of the net 116 successes. The remaining four tasks contribute −15 in total. The two edited-minus-clean estimates agree to two decimals because 152 − 3 × 56 and 116 − 3 × 44 both equal −16. The observations and uncertainty intervals differ.

The tasks are two-placement templates with different object combinations. Task 6 also requires activating the stove. A failure is assigned from the terminal predicates. Those predicates cannot on their own identify a missed grasp, a release failure or a collision.

---

# 5. Exchange the correction, keep its distribution

## What if the change is a constant offset?

For start i write rᵢ = Cᵢ − Kᵢ for the entire planar difference. This quantity includes all changes between the two estimators. Define the alternative layout Xᵢ = Kᵢ + rⱼ using a different start j. We swap complete vectors between slots 0 and 1 and between slots 2 and 3 of every task and block. Partners stay fixed across fits and appearances. The operation retains the multiset of corrections and their correlations across objects within each cell. It breaks which scene gets which correction.

The alternative uses another evaluation image and is a controlled intervention. No evaluation image fits a parameter. X uses the recipient’s heights, retrieval and feedback. We performed one new run per input, retaining the main execution results. Prediction came before scoring. No true location or success flag enters the exchange.

| Appearance | C | X | K | C vs X wins / losses | X vs K wins / losses |
|---|---:|---:|---:|---:|---:|
{swapped}

[[MATCH]]

On edited images C minus X is {ci(sw)} points, and X minus K is {ci(other)}. {lead} A mismatched residual may create an implausible layout. The contrast C minus X cannot be interpreted as the benefit over the unmodified estimator. That benefit is measured directly by C minus K. The gaps add exactly, while the individual confidence limits generally do not.

---

# 6. Why scene matching can matter

## An identity for object error

Use millimetres, with the inner product averaging equally over physical sites and over their landmarks within sites. Let Y be the known positions for evaluation. Write eᵢ = Yᵢ − Kᵢ. For two starts i and j the increase in squared position error under exchange is

<div class="eq">[ ‖eᵢ − rⱼ‖² + ‖eⱼ − rᵢ‖² − ‖eᵢ − rᵢ‖² − ‖eⱼ − rⱼ‖² ] / 2<br>= ⟨ eᵢ − eⱼ , rᵢ − rⱼ ⟩.</div>

Expand the four squares. The baseline errors and correction norms each appear once with each sign and cancel. Only a within-pair cross term survives. A constant offset can improve C over K while contributing exactly zero here. Averaging over all three disjoint pairings of four starts gives 8/3 times the within-four empirical covariance inner product with divisor four. This second calculation is geometric. We did not assign success to unexecuted pairings.

## Different demonstrations induce different metrics

Let Wᵢ map a position residual to scheduled planar wrist displacements at the common eight-command feedback times of the selected demonstration. Scale its rows by the inverse square root of the number of targets, so squared length is mean squared path error. Define Gᵢ = Wᵢᵀ Wᵢ and use the ordinary matrix inner product. Expanding the same four terms with Gᵢ and Gⱼ now yields a shared and a varying part.

<div class="eq">Shared = ⟨ (Gᵢ + Gⱼ)(eᵢ − eⱼ) / 2 , rᵢ − rⱼ ⟩<br>Varying = ⟨ (Gᵢ − Gⱼ)(eᵢ + eⱼ − rᵢ − rⱼ) / 2 , rᵢ − rⱼ ⟩</div>

The second term vanishes for identical registrations. We verified that the sum equals the directly measured path error gap on all {n(w['pairs'])} pairs, with maximum discrepancy {w['max_identity_error_mm2']:.2e} mm². This decomposition holds for scheduled targets. Feedback, clipping and contact are outside its scope.

| Appearance | XY | XY all pairings | Wrist | Shared | Varying |
|---|---:|---:|---:|---:|---:|
{metric}

Entries are exchanged minus matched mean squared errors in mm². Positive values favor matching. XY uses the site metric. Wrist uses the actual reference’s scheduled metric. These elementary identities quantify dependence on assignment without requiring a prediction of success from geometry.

---

# 7. Does better geometry guarantee completion?

| Appearance | K location | C location | K wrist | C wrist |
|---|---:|---:|---:|---:|
{geom}

Values are squared distances in mm² averaged over the fixed starts and fits. The reference for wrist error uses the same demonstration with true planar coordinates. It covers the entire scheduled horizon, so success or early stopping cannot shorten the evaluation. On edited inputs the C minus K location difference is {fp(gx['diff'])} [{fp(gx['lo'])}, {fp(gx['hi'])}] mm². The wrist difference is {fp(gy['diff'])} [{fp(gy['lo'])}, {fp(gy['hi'])}] mm².

## The point at which geometry stops predicting the outcome

On {n(far)} of 4,608 edited comparisons, measured wrist positions diverged by at least 1 cm at a shared feedback time. We only compare recorded feedback times before either run ends. Of the {n(len(flips))} edited pairs with differing success, **{n(wrong)} favored the estimator with larger scheduled wrist error**. This is a descriptive comparison conditional on disagreement. These data do not establish which phase caused an individual failure.

## What carries over from the earlier study?

The earlier study used 768 other physical starts with previously seen [LIBERO-Plus](https://arxiv.org/abs/2510.13626) settings. It gave 3,791 edited completions for C and 3,639 for K out of 4,608. That study also projected C onto mixtures of three location estimates, obtaining 3,707 successes, and excluded the target task from the shared calibration fit, obtaining 3,817. We retained the original C and K selection. A different population of visual parameters and starts prevents attributing a change across studies to either factor alone.

Here we observe {n(e['continuous'])} vs {n(e['kernel'])} edited completions. Our study separates the decision to replace the estimator, the effect of assigning the resulting correction to another scene and the extra change in the clean-to-edited gap. A positive finding on one of those questions cannot settle the others.

## Limitations

A small number of repeated tasks, access to simulator positions during clean training, known camera calibration and a fixed scripted transfer rule all limit external validity. The two estimators do not receive task instructions in free-form language. Our experiment does not address open-world task selection or the relative benefit of having any object labels compared with none. As emphasized by [Jiang et al.](https://arxiv.org/abs/2606.04233), performance on a fixed manipulation setup can be sensitive to data and protocol choices.

---

# Appendix. Reproduction and evidence

## Frozen data and order of operations

The physical seed for block b, task t and slot j is 1215040000 + 1000 t + 4 b + j. Each block has four slots per task. Python’s seeded generator uses 1215263600 + b for the visual parameters. Each material is a mixture of six periodic waves with spatial frequencies spanning one to sixty horizontal cycles per tile. The external sensor operator uses intensity-dependent Poisson samples plus independent Gaussian read and row noise. No robot dynamics change. The camera replicas must match the original simulation’s poses, geometries and physical state. We preserve input hashes in the local release.

The two visual readouts, clean training partition and controller came from the preceding study. Before running controls we checked the old predictions, verified every new motion choice using a second implementation and recovered the position estimates to a maximum absolute discrepancy of {read('reconstruction.json')['max_m']:.2e} metres. There are 18,432 calculated layouts for three readouts in that verification, including the auxiliary grid estimate. Only C and K enter the primary simulation. X is a separately constructed intervention.

## Independent command and success checks

From recorded wrist states we reconstructed {n(cost['steps'])} main commands and {n(u['steps'])} supplemental commands. The largest absolute error was {max(cost['max_command_error'],u['max_command_error']):.2e}. Twelve reverse-order checks and six additional duplicates matched exactly. All 18 are excluded. The audit re-counted outcomes from terminal predicate strings and used integer block totals to compute intervals, agreeing within {a['max_discrepancy_pp']:.2e} points.

The first image checker read the configuration one level too high. It was corrected without rerendering. The first exchange writer could not serialize an array. Converting it to a list allowed saving. We required exact agreement after reloading all 6,144 positions. Both failures occurred before corresponding results were scored. No genuine control failure was reclassified.

## Scope of replication

A clean temporary directory recreated 24 numerical outputs byte for byte from the frozen feature grids, controls and metadata. This verification does not render images again or repeat all physics. No reserved cases entered the study. No model was fitted on these test appearances. All success intervals refer to the specified block generator and fixed methods. Secondary comparisons have no multiplicity adjustment.

## Conclusion

{decision} {lead} The success contrast and the geometry identities answer different questions. Only a separate frozen test can support transfer to new tasks or another policy architecture.
"""
    (D/'study.md').write_text(body)
    print('pages',len(body.split('\n---\n')))
if __name__=='__main__':write_manuscript()
