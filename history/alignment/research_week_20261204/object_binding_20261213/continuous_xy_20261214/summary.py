"""Prepare a locked numerical sheet from the fully reconciled dataset."""
from estimand import *
def report():
    cpu()
    assert read('audit.json')['count']==18432 and read('verification.json')['trials']==18432
    res=read('main.json');check=read('reconstruction.json');evidence=read('verification.json')
    def obtain(file,**kwargs):
        r,=[r for r in rows(file+'.csv')if all(r[k]==str(v)for k,v in kwargs.items())]
        return r
    def compare(part='edited',first='continuous',second='equal'):return obtain('success',part=part,first=first,second=second)
    def interval(q,scale=100,plus=True,fmt=2,keys=('diff','lo','hi')):
        a,b,c=[float(q[k])*scale for k in keys]
        if plus:return f'{a:+.{fmt}f} [{b:+.{fmt}f}, {c:+.{fmt}f}]'
        return f'{a:.{fmt}f} [{b:.{fmt}f}, {c:.{fmt}f}]'
    def geom(part,m,k):return float(obtain('geometry_arm',part=part,model=m,metric=k)['mean'])
    def geochange(part,k,b='equal'):return obtain('geometry_paired',part=part,metric=k,first='continuous',second=b)
    def ratio(v,whole):return f"{100*int(v)/int(whole):.1f}%"
    def one(q):return f"{float(q):.2f}"
    def rate(d):return f"{int(d['ok1']):,}/{int(d['n']):,}"
    def robust(x):
        if float(x['lo'])>0:return 'higher'
        if float(x['hi'])<0:return 'lower'
        return 'unresolved'
    x=compare();y=compare(second='kernel');c=compare('clean');gap=compare('edited_minus_clean');direct=compare(first='kernel')
    headline={'higher':'improves completion on these edits','lower':'reduces completion on these edits','unresolved':'leaves the change in completion on these edits uncertain'}[robust(x)]
    attribution={'higher':'The comparison with direct regression favors the full readout.','lower':'The simpler regression has a higher success rate than the full readout.','unresolved':'The comparison with direct regression does not resolve an extra benefit from the full readout.'}[robust(y)]
    specific='Both planned lower bounds are positive. The gain is larger on edited images than on clean images within this panel.' if res['specific_supported']else 'The two planned lower bounds do not both exceed zero. The evidence does not establish a gain specific to visual perturbations.'
    ts={'clean':'Clean','light':'Lighting','texture':'Texture','sensor':'Sensor','edited':'All edits'}
    sr=[];xy=[];gg=[]
    for part,title in ts.items():
        a=compare(part);b=compare(part,first='kernel')
        sr.append(f"| {title} | {int(a['ok2']):,} | {int(b['ok1']):,} | {int(a['ok1']):,} | {a['gains']} / {a['losses']} | {interval(a)} |")
        xy.append('| '+title+' | '+' | '.join(one(geom(part,n,k))for k in ('xy_mm2','path_mm2')for n in ('equal','kernel','continuous'))+' |')
        gg.append('| '+title+' | '+' | '.join(one(geom(part,n,k))for k in ('relative_mm','drift_mm')for n in ('equal','kernel','continuous'))+' |')
    success='\n'.join(sr);xy='\n'.join(xy);gg='\n'.join(gg)
    taskrows=[]
    for t,n in zip(T,['Two mugs','Mug and pudding','Soup and cheese','Soup and sauce','Two moka pots','Cheese and butter']):
        r=obtain('control_task',t=t,part='edited',metric='success')
        taskrows.append(f"| T{t} | {n} | "+' | '.join(str(round(float(r[m])*768))for m in ('equal','kernel','continuous'))+f" | {100*(float(r['continuous'])-float(r['equal'])):+.2f} |")
    tasksheet='\n'.join(taskrows)
    def strat(k):return obtain('joint_strata',first='continuous',second='equal',group=k)
    def sub(k):return obtain('conditional_counts',part='edited',first='continuous',second='equal',criterion=k)
    def diag(k):return obtain('changes',part=k,first='continuous',second='equal')
    byclean=[]
    for label,name in [('clean_11','Both succeed'),('clean_00','Neither succeeds'),('clean_10','Continuous only'),('clean_01','Equal only')]:
        a=strat(label)
        byclean.append(f"| {name} | {int(a['n']):,} | {a['gains']} | {a['losses']} | {int(a['net']):+d} |")
    byclean='\n'.join(byclean)
    m=read('clean_to_edited.json')
    def strip(q):return f"{int(q['n']):,} inputs, {q['gain']} gains and {q['lost']} losses"
    def secondrow(k):
        y=m[k]
        return '| '+k.capitalize()+' | '+' | '.join(f"{int(y[r]):,}"for r in ('clean_repeated','breaks','recoveries','edited_ok','ok_all_views'))+' |'
    breakdown='\n'.join(secondrow(k)for k in ('equal','kernel','continuous'))
    state=diag('edited');same=strat('same_motion');other=strat('different_motion')
    partrows=[]
    for a,b in [('continuous','equal'),('continuous','kernel'),('kernel','equal')]:
        q=compare(first=a,second=b)
        partrows.append(f"| {a.capitalize()} vs {b.capitalize()} | {interval(q)} | {100*float(q['fold0']):+.2f} | {100*float(q['fold1']):+.2f} | [{100*float(q['omit_min']):+.2f}, {100*float(q['omit_max']):+.2f}] |")
    pr='\n'.join(partrows)
    se=obtain('geometry_sensitivity',panel='old',part='edited',arm='equal');sf=obtain('geometry_sensitivity',panel='fresh',part='edited',arm='equal')
    a=geochange('edited','xy_mm2');b=geochange('edited','path_mm2')
    signals=read('illustrations.json')
    def case(which):
        row=signals[which]
        return f"start {row['seed']}, fit {row['fold']}, {row['view']}, motion {row['donor']}"
    paper=f"""# Do more accurate object locations improve robot control?

**A paired test of continuous coordinates in demonstration transfer**  
Research draft · 15 December 2026 · Six LIBERO tasks

## Abstract

When two localization systems disagree, choosing one estimate at a time can discard useful information. We evaluate a different interface. A frozen visual representation produces continuous horizontal coordinates that directly adjust a demonstrated wrist trajectory. We hold the initial state, selected motion, vertical coordinates, feedback law and gripper schedule fixed between estimators.

Across 768 new simulated starts we compare an existing regularized location head, a direct kernel regressor and a residual estimator trained only on clean demonstrations. Over three previously studied appearance changes, the residual method reduces mean planar squared error from {one(geom('edited','equal','xy_mm2'))} to {one(geom('edited','continuous','xy_mm2'))} mm². It {headline}. The paired change is **{interval(x)} percentage points** relative to the regularized head, with {x['gains']} gains and {x['losses']} losses. {attribution}

[[PRIMARY]]

Each point compares three estimators on a shared motion. The 18,432 executions reuse 768 physical starts. Intervals resample those starts within tasks. These are custom development resets using known appearance settings. This study addresses a fixed demonstration controller and makes no claim about new task families or a full benchmark.

---

# 1. Separate a better estimate from a better choice

## Why revisit the interface?

Suppose each of three objects has two candidate positions. A selector can offer at most eight layouts. An estimate halfway between two plausible positions may be closer to the actual object than either option. The same restriction arises when adapting a wrist trajectory. Moreover, reaching a wrist target more accurately may still be insufficient to secure a grasp or complete both placements.

An earlier local study measured every layout of two frozen heads on 168 combinations of image, visual fit and reference motion from 42 demonstrations. A continuous estimate had lower planned wrist error than all available layouts on 128 of these trials. Selecting a coordinate from the old heads separately at each site completed 131 trials against 133 for a fixed baseline. That rule failed its evaluation criterion. We keep this result separate. The earlier study used privileged motion selection and heights. It motivated a new experiment in which continuous coordinates reach the controller directly.

## Related work and the question tested here

[DINOBot](https://arxiv.org/abs/2402.13181) uses visual transformer features for demonstration retrieval and spatial alignment. [Vitiello and colleagues](https://proceedings.mlr.press/v229/vitiello23a.html) studied the interaction between pose estimation and trajectory transfer for one-shot imitation. [K-VIL](https://arxiv.org/abs/2209.03277) uses keypoints to represent geometric task constraints. These works establish a strong precedent for using geometric estimates to transfer actions. We make no priority claim for that idea.

Our comparison conditions on the same retrieval decision, including on images where retrieval is wrong. We measure how much a supervised continuous readout changes the robot’s actions, whether this change helps both placements and whether a simpler continuous regressor achieves similar results. This design isolates replacing the XY readout within one system. It cannot identify a single loss term as the cause of a difference.

## Three comparisons, one primary endpoint

1. **Continuous vs Equal.** Does direct use of the residual estimator improve completion under the three edits?
2. **Continuous vs Kernel.** Is there evidence of added value beyond simple regression?
3. **Relative to clean.** Is the change under the edits larger than the change on the unmodified cameras?

We fixed these comparisons and the new reset seeds before rendering. All previous pilot and development findings were known. No parameter changed after the protocol was fixed.

---

# 2. From two images to one executed motion

## Visual supervision

The training data consist of 186 clean LIBERO-10 demonstrations across six tasks. Two complementary fits exchange the visual training half and motion library within each task. We reuse the same partitions and a held-out set of 42 demonstrations. Each out-of-fold location prediction excludes the training query itself. The residual model combines those out-of-fold predictions and clean coordinate labels for training. Both fits share the training set and do not provide independent training seeds.

The initial external and wrist cameras each produce a 128 × 128 RGB image. Frozen [DINOv2](https://arxiv.org/abs/2304.07193) features are projected to a 14 × 14 grid with 32 channels per camera. Each movable landmark has 81 fixed candidate locations at 1 cm spacing. Camera geometry maps those points to the feature grids. The same grid serves all three readouts.

**Equal.** A linear score plus a learned prior defines a distribution on the lattice. Its mean supplies a position. Training also penalizes coordinate error and sensitivity to grid perturbations equally across movable landmarks.

**Kernel.** Concatenate bilinear descriptors from both views at all 81 positions. Regress landmark XY directly using a centered linear kernel. Ridge strength equals one tenth of the mean centered training self-similarity. There are 40 landmark regressions over the two fits and six tasks.

**Continuous.** Take the midpoint of Equal and the original discrete-target head. Predict the vector from that midpoint to the true position with a shared seven-coefficient regression. Inputs encode the kernel estimate, prior, average mode, skew, head disagreement, projection of the prior direction onto the normalized covariance and variance-weighted disagreement. Divide millimetres by five and clip components to ±4. Use a ridge penalty of 0.05 and average squared two-dimensional error over landmarks within site, sites, demonstrations and tasks. At inference the residual shifts the midpoint directly. There is no binary source decision or outcome predictor.

## Transfer rule

For each fit and image condition, the original head picks six nearest training motions in wrist-relative geometry. The motion with the highest smoothed training success frequency supplies the common reference. At each demonstrated wrist position, an anchor at distance d metres receives weight proportional to (0.01² + d²)⁻³ᐟ², normalized jointly with the start wrist. The weighted shift translates the demonstrated target. Every eight commands a feedback correction uses the measured wrist pose. All estimators retain Equal heights and fixed landmarks. Feedback can diverge after the first action.

---

# 3. A paired simulation experiment

Within the six [LIBERO](https://arxiv.org/abs/2306.03310) tasks each start has two placement goals. Task 6 additionally requires a powered stove. The six templates per visual family use previously exposed [LIBERO-Plus](https://arxiv.org/abs/2510.13626) settings. Light and texture are applied to render replicas with the same physical state. Sensor noise affects the external image. These are project-generated starts with a restricted subset of visual perturbations. The original task logic and object dynamics remain fixed.

We evaluate 128 new starts per task, two visual fits and four appearances. Each of the resulting 6,144 inputs defines a triplet. We rerun from a cold initial state for each method, stop at success, termination or the original demonstration horizon capped at 520 commands, and count every valid failure. The 18 reverse-order technical repeats are outside all denominators.

## Completion counts

| Appearance | Equal | Kernel | Continuous | Gains / losses | Paired change, pp |
|---|---:|---:|---:|---:|---:|
{success}

Each appearance has 1,536 trials per arm. Edited views pool 4,608. Positive differences favor Continuous over Equal. A physical start contributes six edited contrasts and two clean contrasts. The reported edited rates are **{ratio(x['ok2'],x['n'])} Equal, {ratio(direct['ok1'],direct['n'])} Kernel and {ratio(x['ok1'],x['n'])} Continuous**.

## What changes at the start level?

After averaging the six edited decisions per start, Continuous improves {x['starts_up']} starts, worsens {x['starts_down']} and ties {x['starts_tied']} relative to Equal. The clean contrast is {interval(c)} points. The difference between edited and clean contrasts is **{interval(gap)} points**. {specific}

## Uncertainty and scope

Each of 20,000 paired bootstrap replicates resamples 128 starts within each task, preserving all fits, appearances and methods at once. We use PCG64 seed 15122673 and two-sided percentile intervals. The primary analysis weights tasks equally. Secondary intervals are descriptive and unadjusted. The estimates condition on six tasks, their motion libraries, the fitted models and the fixed visual settings.
---

# 4. Does the accuracy gain survive visual changes?

[[GEO]]

| Condition | E location | K location | C location | E path | K path | C path |
|---|---:|---:|---:|---:|---:|---:|
{xy}

The table uses squared distances in mm². E, K and C denote Equal, Kernel and Continuous. Location is the mean squared planar error, averaging landmarks within physical sites. Path is the mean squared deviation of scheduled planar wrist targets from the registration that uses true XY. Every arm uses the same demonstration per input. The calculation covers the scheduled horizon, independent of early success. Ground truth enters this evaluation after the predicted coordinates were frozen.

On edited images the change against Equal is {interval(a,1)} mm² for location and {interval(b,1)} mm² for path. Against Kernel the location difference is {interval(geochange('edited','xy_mm2','kernel'),1)} mm². On clean views the corresponding mean distances to the object sites are {one(geom('clean','equal','site_mm'))} mm for Equal and {one(geom('clean','continuous','site_mm'))} mm for Continuous. The development sample includes all starts, even resets with large errors.

## Limits of discrete assignment

For each input we computed the planned errors for all 8 or 16 ways of choosing Original or Equal at each site. A shared stove has a single switch. Continuous has lower planned error than every such combination on {state['beyond']}/4,608 edited inputs. Within those inputs we observe {sub('beats_floor')['gain']} gains and {sub('beats_floor')['lost']} losses against Equal. The candidates define a geometric reference only. No simulated performance was assigned to unexecuted combinations.

---

# 5. Which tasks account for the difference?

[[TASKS]]

| ID | Objects | Equal | Kernel | Continuous | C − E, pp |
|---|---|---:|---:|---:|---:|
{tasksheet}

Each task includes 128 starts, two visual fits and three edits. Continuous beats Equal in {x['tasks_won']} tasks and falls behind in {x['tasks_lost']}. A task-level comparison is descriptive. There are only six independent task categories and a single fixed template per task and edit.

## Sensitivity to visual fit and task composition

| Edited comparison | Paired change, pp | Fit 0 | Fit 1 | Leave-one-task-out range |
|---|---:|---:|---:|---:|
{pr}

For the primary contrast, equally resampling six tasks from the observed task means gives a central 95% range of [{100*float(x['task_lo']):+.2f}, {100*float(x['task_hi']):+.2f}] points. We enumerate all 46,656 ordered draws. This sensitivity analysis changes the unit of analysis. It does not add new tasks or quantify variation across training seeds.

---

# 6. Clean retention and new recoveries

A method can increase edited success by preserving tasks that used to break, by recovering clean failures or by starting from stronger clean performance. For a clean indicator C and the edited outcome Y, the following equality holds per matched trial.

<div class="eq">Y = C + (1 − C) Y − C (1 − Y)</div>

| Method | Clean × 3 | Breaks | Recoveries | Edited success | All four / 1,536 |
|---|---:|---:|---:|---:|---:|
{breakdown}

The clean indicator is reused once per edit for the accounting identity. The rightmost column counts a start and visual fit only when **all four appearances** succeed. A single start still contributes two correlated visual fits. Requiring all appearances under both visual fits gives {m['equal']['ok_all_views_both_folds']} starts for Equal and {m['continuous']['ok_all_views_both_folds']} for Continuous among 768.

## Compare like clean outcomes

| Clean outcome | Paired edits | Only Continuous succeeds | Only Equal succeeds | Net |
|---|---:|---:|---:|---:|
{byclean}

A second breakdown compares whether the retrieval module selected the same training motion under clean and edited images. The reference under the edit is always shared across the three methods. With an unchanged reference, Continuous gains {same['gains']} and loses {same['losses']} among {int(same['n']):,} pairs. With a changed reference, it gains {other['gains']} and loses {other['losses']} among {int(other['n']):,} pairs. Scene difficulty and donor changes can covary. These strata cannot identify the effect of forcing a particular donor.

## Distance to a clean plan

Keeping the clean demonstration fixed in an offline geometry calculation gives mean RMS plan drift under edited estimates of {one(geom('edited','equal','drift_mm'))} mm for Equal, {one(geom('edited','kernel','drift_mm'))} mm for Kernel and {one(geom('edited','continuous','drift_mm'))} mm for Continuous. This measures consistency with the same estimator’s clean position estimate. A consistently biased estimator can have small drift.

---

# 7. Geometry and realized behavior

## The observed commands

We recalculate every issued seven-dimensional command from the initial reference, predicted positions, measured feedback poses and the controller’s clipping and gripper rules. Over edited trials the median first-packet arm RMS difference for Continuous vs Equal is {float(state['first_arm_median']):.6f} in normalized action units. On {state['ever_10mm']}/4,608 pairs the wrist positions differ by at least 1 cm at some shared packet time. The comparison ends when either run stops. Two trajectories share an initial state and may diverge immediately thereafter.

Of {state['flips']} edited pairs with different outcomes, {state['opposite']} favor the method with the **larger** planned error. For the group where Continuous lowers planned squared error there are {strip(sub('better_geometry'))}. In the rest there are {strip(sub('not_better'))}. Comparisons within these groups are descriptive. The groups depend on the predictions and true coordinates.

[[EXAMPLE]]

The top row is {case('gain')}. The bottom row is {case('loss')}. We show the first edited gain and loss ordered by seed, visual fit and view within the respective directions. Both are included regardless of distance, timing or visual quality. The local interactive viewer covers every triplet.

## Failure attribution

The outcome predicate is read directly from the simulator. A failure can have one satisfied placement, two unsatisfied placements or, in the stove task, incomplete activation. We retain every failed predicate string and stop reason in the private record. Terminal predicates and wrist traces do not establish when a grasp failed, which object was contacted or whether a collision occurred.

---

# 8. How much does each component establish?

## Primary result

Continuous vs Equal on edited inputs gives {interval(x)} points. Relative to direct regression the paired contrast is {interval(y)} points. {attribution} The direct regressor vs Equal gives {interval(direct)} points. The two continuous estimators also differ in their training signal, their use of priors and whether they use both discrete readouts. A comparison of complete systems cannot establish a separate causal effect of a specific vector feature.

## A panel shift worth reporting

Under Equal, mean squared location error over edits was {one(se['avg'])} mm² on the old development set and {one(sf['avg'])} mm² on these starts. The corresponding per-start medians are {one(se['median'])} and {one(sf['median'])} mm². The largest old start, {se['peak_seed']} on task {se['peak_task']}, contributes {100*float(se['largest_fraction']):.1f}% of the old error sum. Its most displaced landmark lies {one(se['peak_offset'])} mm from that landmark’s training median in XY. The largest absolute height deviation in that scene is {one(se['peak_z_abs'])} mm. The records do not explain the cause of the extreme reset.

The two panels differ in physical starts and cannot serve as treatment and control. We retain the extreme case in its original panel. The present comparisons pair estimators on identical starts. Reporting both the mean distance and the mean squared distance exposes the influence of large errors.

## Boundaries

This study changes only the movable planar coordinates supplied to a reference controller. It leaves the image-based retrieval step fixed across arms on a given view. No text, object category, camera pose or physical perturbation was added. We did not train Cosmos, evaluate the full LIBERO-Plus benchmark or use the reserved 306 cases. The protocol uses known settings at new starts with two complementary training partitions.

## Conclusion

The measured effect on the supplied coordinates is distinct from the observed effect on completion. {specific} Any claim about a different learned action policy, real-world tasks, unseen templates or general robustness would require a new controlled test. No such claim follows from a lower geometric error alone.

---

# Appendix. An auditable path from images to actions

**Design.** Physical reset seeds are 1201521000 + 1000 × task + j, with j from 0 to 127. Six clean development image sets and the previously exposed lighting, background and sensor templates are held fixed. Initial poses are generated in the original simulator. Both cameras are rerendered in replicas with matching geometry. The sensor edit leaves the wrist image unchanged. The replicas do not control the robot. No external upload or training-time edit was used.

**Separation.** The prior supervision and scalar action calibration are frozen. The latter is unused here. Clean training labels fit the location predictors. The selector uses the original discrete head and its training library. Query truth is separate from controller inputs. The controller receives the chosen motion, initial state for reset and predicted coordinates. No evaluation outcome determines an arm, motion, reset or training update. No overhead from a second teacher is hidden in the inference path. The visual backbone is frozen and shared.

**Reconstruction.** The earlier positions and reference choices were reproduced exactly on 48 historical inputs. For this panel, a second implementation projected both camera grids, recomputed the kernel and residual readouts, and reconstructed all 6,144 nearest-six menus and selected references. Its largest coordinate discrepancy was {check['max_m']:.2e} m. An independent registration calculation verified every stored shift and every planned trajectory difference. Both opening images and the reset are held fixed across the three decisions for a given input.

**Physical replay checks.** The six initial-state signatures cover simulated physical state, control, solver warm start, controller orientation and position targets, and the gripper command. Every arm checks its initial pose. Replaying the 18 technical trials in reverse order reproduced command and terminal digests, goal predicates and horizon. The first runs appear once in the sample. These checks address order effects within these runs and do not imply deterministic behavior on other machines.

**Score reconstruction.** {evidence['steps']:,} executed steps and {evidence['packets']:,} feedback packets were verified. The maximum absolute reconstructed action discrepancy was {evidence['max_command_error']:.2e}. A second analysis reads the raw predicate and command records and resamples the paired starts by direct indexing. All 18 contrasts, including the edited-minus-clean contrasts, reconcile with the weighted computation within {read('audit.json')['max_abs_deviation']:.2e}. The accompanying private bundle contains the numerical records, failed job evidence, reproduction code and checksums.
"""
    store('study.md',paper.encode())
    print('PASS report',len(paper))
if __name__=='__main__':report()
