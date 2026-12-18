from pathlib import Path
import csv,json
D=Path(__file__).resolve().parent
def tab(n):
    with (D/n).open()as f:return list(csv.DictReader(f))
def js(n):return json.loads((D/n).read_bytes())
base=(D/'drafts/study.md').read_text()
assert '334 starts' in base
contrast={(r['first'],r['second'],r['part']):r for r in tab('five_contrasts.csv')}
def delta(a,b,v='edited'):
    r=contrast[a,b,v]
    d,l,h=[float(r[k])for k in ['pp','lo','hi']]
    return f'{d:+.2f} [{l:+.2f}, {h:+.2f}]'
def wins(a,b,v='edited'):
    r=contrast[a,b,v]
    return r['gain']+' / '+r['loss']
p=contrast['continuous','projected','edited']
desc='The interval includes zero. We cannot resolve a net completion gain from the extra freedom in XY.'if float(p['lo'])<=0<=float(p['hi'])else ('The lower bound is positive. Restricting the estimate to this projection reduced completion in the observed panel.'if float(p['lo'])>0 else 'The projected alternative had higher observed completion with an interval below zero for the full method.')
defs=[('continuous','equal','Continuous − Equal'),('continuous','kernel','Continuous − Kernel'),('excluded','kernel','Leave-out − Kernel'),('excluded','continuous','Leave-out − Continuous'),('continuous','projected','Continuous − Projected'),('projected','kernel','Projected − Kernel')]
table='\n'.join(f"| {name} | {wins(a,b)} | {delta(a,b)} | {delta(a,b,'edited_minus_clean')} |" for a,b,name in defs)
counts='\n'.join('| '+v+' | '+' | '.join(f"{int(row[k]):,}"for k in ('n','equal','kernel','continuous','excluded','projected'))+' |' for row,v in zip(tab('five_arms.csv'),['Clean','Light','Texture','Sensor','All edits']))
s=tab('projection_strata.csv')
def breakdown(x):return f"{int(x['n']):,} inputs, {x['gain']} wins and {x['loss']} losses, net {int(x['net']):+d}"
e=js('transfer/audit.json');z=js('projection/audit.json')
agg=tab('five_arms.csv')[-1]
base=base.replace('Do more accurate object locations improve robot control?', 'When does object localization improve robot control?')
base=base.replace('The comparison with direct regression favors the full readout.', 'Against a direct regressor the gain is +3.30 points on edited images and +3.65 on clean images. These comparisons support improved control. They leave an additional benefit specific to visual changes unresolved.',1)
base=base.replace('Each point compares three estimators on a shared motion. The 18,432 executions reuse 768 physical starts.', 'The 18,432 primary executions reuse 768 physical starts. Two subsequent controls add 12,288 executions on those starts.')
base=base.replace('We reuse the same partitions and a held-out set of 42 demonstrations.', 'A separate 42-demonstration set informed earlier diagnostics. It is excluded from all fits.')
base=base.replace('Both planned lower bounds are positive. The gain is larger on edited images than on clean images within this panel.', 'This meets the prespecified condition for an extra benefit over Equal on this panel. The edited-minus-clean contrast against Equal is +4.08 in fit 0 and +0.04 in fit 1. Resampling task means gives [−1.52, +5.90] points.',1)
base=base.replace('The measured effect on the supplied coordinates is distinct from the observed effect on completion. Both planned lower bounds are positive. The gain is larger on edited images than on clean images within this panel.', 'Relative to Kernel the residual readout gained 56 clean completions, 56 under light, 40 under texture and 56 under sensor edits. Its edited-minus-clean contrast is −0.35 [−2.13, +1.43] points. The lower and upper bounds allow either sign.')
base=base.replace('No evaluation outcome determines an arm, motion, reset or training update.', 'The main arms were fixed before scoring. Subsequent controls use all inputs and preserve the fixed motions, images and states.')
base=base.replace('The local interactive viewer covers every triplet.', 'The local viewer covers all five conditions per input, including the two exploratory arms.')
base=base.replace('## Conclusion','## Interpreting the primary comparison')
core,appendix=base.split('# Appendix. An auditable path from images to actions')
extra=f"""# 9. Can mixtures explain the geometric gains?

This analysis was designed after inspecting primary results. A stronger alternative to switching between heads is a convex combination for each physical site. The three candidates are Original, Equal and Kernel. A single triplet of nonnegative weights summing to one applies to both landmarks of the stove. We keep the demonstration and vertical coordinates fixed.

## A feasible control and a diagnostic bound

Let W denote the demonstrated trajectory’s normalized anchor weights sampled every eight commands. The starting wrist and fixed landmarks contribute an offset b. For site s and predictor j, write Vₛⱼ for its contribution to the scheduled planar wrist targets. All blends lie in the convex set

<div class="eq">H = {{ b + ∑ₛ∑ⱼ αₛⱼ Vₛⱼ  |  αₛⱼ ≥ 0,  ∑ⱼ αₛⱼ = 1 for each s }}.</div>

Let C be the Continuous plan and Y the plan using true XY. We measure distances using the RMS norm over scheduled XY targets, up to the common reference horizon. **Projected** chooses the feasible plan P closest to C. It uses the same fitted residuals as Continuous and receives no query labels. We saved every projected layout before opening labels for the following bound.

We next project Y onto H to obtain the best possible geometric blend Q with hindsight. Only P is executable from images. Q has no success score. For either target we check the minimum squared distance with a lower bound from linearizing the convex objective over every site simplex. The largest optimization gap was below 10⁻⁸ mm².

## What can a blend match?

| Appearance | Inputs | Continuous | Projected | Oracle blend | C beats every blend |
|---|---:|---:|---:|---:|---:|
| Clean | 1,536 | 34.03 | 37.61 | 28.37 | 599 (39.0%) |
| Light | 1,536 | 41.27 | 46.21 | 33.79 | 562 (36.6%) |
| Texture | 1,536 | 80.50 | 83.69 | 49.48 | 232 (15.1%) |
| Sensor | 1,536 | 89.12 | 91.22 | 54.89 | 231 (15.0%) |
| All edits | 4,608 | 70.30 | 73.71 | 46.05 | 1,025 (22.2%) |

Errors are in mm². On edited inputs, Continuous improves on Projected by 3.41 [2.92, 3.89] mm². It beats all feasible blends on 22.2% [20.9%, 23.7%] of inputs. The earlier 68.1% comparison allowed only discrete choices from two sources. Both the allowable weights and the presence of Kernel change here.

---

# 10. Two additional closed-loop controls

Both follow-ups were defined after the main results. Each used all 6,144 matched inputs, with six duplicate checks outside the denominator. The 768 physical starts and known visual configurations are shared across studies.

**Leave-out** tests access to labels from the target task during calibration. We reproduced the seven archived coefficients using only the other five tasks for each target, with 146 to 162 distinct clean demonstrations. The task-specific localization models, priors and motion library remain available. This measures transfer of the calibrator alone.

**Projected** uses the frozen per-site mixtures from Section 9. We executed each projected layout with the same initial-state checks, packet feedback, action limits and goal predicates as the main intervention. This tests one constrained projection. A different blend could perform better on completion.

| Appearance | Trials per arm | Equal | Kernel | Continuous | Leave-out | Projected |
|---|---:|---:|---:|---:|---:|---:|
{counts}

[[SUPPLEMENT]]

## Does calibration depend on task-specific labels?

Leave-out achieved 3,817/4,608 under edits against Kernel’s 3,639. Removing the task’s calibration labels preserved a positive average advantage in this test. Four tasks improved against Kernel. T0 lost 52 successes and T6 lost 7. Against pooled Continuous the difference was +0.56 [−0.04, +1.17] points. This comparison does not establish equivalence or select a new checkpoint.

---

# 11. Where does the gain reach the controller?

| Comparison | Edited wins / losses | Edited change, pp | Edited minus clean, pp |
|---|---:|---:|---:|
{table}

The first method is the reference for wins. Differences are first minus second. Every interval uses the original within-task resampling of physical starts. Reuse of the panel and multiple comparisons make the supplementary contrasts exploratory.

## What happens when we restrict the continuous correction?

On edited inputs, Continuous succeeded on 3,791 and Projected on {int(agg['projected']):,}. The paired change is **{delta('continuous','projected')} points**. {desc}

Grouping by whether Continuous beat every blend on true scheduled path error gives the following paired counts for Continuous vs Projected.

- Better than all blends — {breakdown(s[1])}.
- Remaining cases — {breakdown(s[0])}.

This split uses ground truth after locking the predictions. The groups can differ in scene difficulty and action sensitivity. The subgroup counts cannot establish causal mediation or define a deployable switch.

## Separating stronger clean control from robustness

Relative to Equal, Kernel gains 258 completions on edits and 49 on clean. Continuous adds 152 on edits and 56 on clean relative to Kernel. Counting clean three times for the three edits gives 258 − 3 × 49 = 111 and 152 − 3 × 56 = −16. The sum is 95 additional successes beyond the clean gap on 4,608 paired edits. This accounting identity does not isolate the causal contribution of any feature.

## What the evidence supports

The residual estimator increased average completion over both primary baselines on this six-task panel. Its clean advantage explains much of the gain under visual changes. Neither a smaller XY error nor a smaller wrist error alone establishes control robustness. A test of generalization would need new, previously unseen visual configurations and frozen choices.

---

# Appendix. An auditable path from images to actions"""
paper=core+extra+appendix
r=contrast['continuous','kernel','edited']
paper=paper.replace('The comparison with direct regression favors the full readout.',f"Across the 768 starts the full readout improves {r['up']}, worsens {r['down']} and ties {r['tie']} relative to Kernel. It wins on four tasks, with losses of 45 completions on T0 and 11 on T6.")
paper=paper.replace("Continuous beats Equal in 6 tasks and falls behind in 0.", "Continuous beats Equal on all six tasks.")
paper=paper.replace("The six templates per visual family", "The six task-specific templates per visual family")
paper=paper.replace("There are only six independent task categories", "There are only six task categories")
paper=paper.replace("An extra benefit specific to perturbations remains unresolved.", "The advantage over direct regression is similar on clean and edited images.")

paper+=f"""
**Supplementary controls.** Independent reconstruction covered {e['steps']+z['steps']:,} new commands across {e['packets']+z['packets']:,} feedback packets. Maximum absolute command difference was {max(e['max_command_error'],z['max_command_error']):.2e}. Each of the 12 duplicate trials matched its original simulation. The five-condition records retain failures and are indexed by the original seed, visual fit, view and motion identifier.
"""
geo_rows=tab('blend_summary.csv')[:5]
assert [r['view']for r in geo_rows]==['clean','light','texture','sensor','edited']
g_table='\n'.join(f"| {name} | {int(r['n']):,} | {r['radius']} | {r['directional']} | {int(r['beats_all']):,} |"for name,r in zip(['Clean','Light','Texture','Sensor','All edits'],geo_rows))
proof=f"""# Appendix A. When can no convex blend match the plan?

A prediction outside a set of blends need not be more accurate. We use three tests of the stronger claim that the predicted path is closer to the true registration than **every** feasible blend. Each test uses the same scheduled horizon as Section 9. These are diagnostic applications of standard convex geometry.

## Two sufficient conditions

Stack both horizontal coordinates of the scheduled targets, in millimetres, and divide by the square root of the number of targets. Euclidean length is then RMS path distance. Subtracting the same baseline trajectory from every vector leaves distances unchanged. Let C be the prediction, Y the true registration and P the closest point to C in the convex set H. Write d = ‖C − P‖ and e = ‖C − Y‖.

**Radius.** For every blend A, the triangle inequality gives ‖Y − A‖ ≥ d − e. Hence 2e < d suffices. With Y halfway from C to P, the two errors tie, so a larger radius cannot be justified from d alone.

**Direction.** For positive d, take the unit vector n = (C − P) / d. Compute the maximum projection of any feasible path by choosing a vertex for each site separately.

<div class="eq">h = n · b + ∑ₛ maxⱼ (n · Vₛⱼ) &nbsp; &nbsp; m = max(0, n · Y − h)</div>

For every A in H, ‖Y − A‖ ≥ n · (Y − A) ≥ n · Y − h. Thus e < m suffices. For an exact projection h = n · P, so m ≥ d − e. The directional test also works for an approximate normal by recomputing the support h.

## A tighter check using the actual labels

For a feasible approximation Q to the projection of Y, let f(A) = ‖A − Y‖². The tangent plane bounds the minimum from below by f(Q) − max over A in H of 2(Q − Y) · (Q − A). We compute that maximum site by site in uncompressed coordinates. We count a win only if this lower bound exceeds e² by more than 10⁻⁸ mm². The radius test uses a lower bound on d and a 10⁻⁷ mm safety margin.

| Appearance | Inputs | Radius | Direction | Full lower bound |
|---|---:|---:|---:|---:|
{g_table}

Columns count qualifying paths and overlap. On edited inputs, 1,025 paths beat all blends by the full check, including 282 certified by the directional test. Y is available only for analysis. These tests cannot decide which action to take or establish an upper bound on success.

---

# Appendix B. An auditable path from images to actions"""
paper=paper.replace('# Appendix. An auditable path from images to actions',proof)
paper=paper.replace('These comparisons support improved control. They leave an additional benefit specific to visual changes unresolved.', 'In a subsequent control, restricting the predictions to blends of three estimates costs 1.82 points [0.98, 2.67] under edits. An extra benefit specific to perturbations remains unresolved.')
paper=paper.replace('These works establish a strong precedent', 'These studies establish a precedent')
paper=paper.replace('Each of the 12 duplicate trials', 'Each of the 12 supplementary duplicate trials')
paper=paper.replace('The lower bound is positive. Restricting the estimate to this projection reduced completion in the observed panel.', 'The same contrast on clean images is '+delta('continuous','projected','clean')+' points. This comparison tests one executable projection. We have no upper bound on the success of other blend policies.')
assert '1.82 points' in paper and 'Appendix B' in paper
(D/'study.md').write_text(paper)
print('Revised pages',len(paper.split('\n---\n')))
