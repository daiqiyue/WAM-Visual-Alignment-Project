# Current completed evidence (2026-11-24T03:53:25.640954+00:00)

Actual GPU7267423 completed all90measurements in512allocatedseconds; CPU7268180 independently reviewed all90point/window pairs and450parameter-group rows in1second. All three parameter/AdamW/restoredRNG equality proofs passed, with zero policy optimizer updates and no new checkpoint or rollout. The older pending paragraphs below are historical snapshots.

[Completed actual measurements](CPU_7268180/findings.md) · [Interpretation and limits](interpretation.md). Median weighted auxiliary/primary gradient norms are about0.5%, with nearly orthogonal directions. This does not establish an AdamW update share or an OOD cause. Only the first20of120newOODcases are verified,17/20 versus matched17/20 and common-start18/20; do not infer the full benchmark.

# Clean-only gradient diagnosis, separate from policy training/evaluation

CPU admission7267260 actually completed0:0/268seconds. Five synthetic geometry checks passed; they do not measure a real policy. The fixed first30 existing training rows cover30cleantrain episodes, all ten tasks, and three nominal trajectory thirds per task. Validation/Plus images and rollout outcomes are not used to choose them.

GPU7267423 is submitted but has not measured anything yet. It will load three existing weights with their full original optimizer states: commonv18410k, matched no-added-KV15k, and currentKV15k. Every checkpoint uses the same30RGB windows, action/noise rules and original action/video loss definitions. The V-JEPA2 teacher stays frozen and uses current/past clean clips only. Original real-future video supervision contributes only to the primary video-loss gradient, exactly as in existing training.

For each example, compute original primary gradients (actionFM plus videoFM when valid) and weighted auxiliary gradients (lambda0.001) over the actual336trainable tensors, grouped into videoLoRA, bridges, actionQ and actionV. Record Euclidean cosine/norm ratio and a diagonal metric using saved AdamW second moments. The latter is **not a simulated AdamW update**: it excludes momentum, next-moment changes, clipping and weight decay. A conflict indicator in this metric does not establish a harmful executed parameter update or an OOD cause.

No policy optimizer.step, new checkpoint, learned hidden-state disk cache or closed-loop rollout is created by these measurements. Existing runtime initialization can stage old base assets on a compute node; the output flag about checkpoint writes refers to newly computed checkpoint/feature artifacts, not that staging. The trainable parameters and full optimizer are compared before/after each point; RNG is explicitly restored before the full-state equality check. Execution-mode/cache changes are not claimed to be part of that equality.

All90measurements and all fixed groups must be retained, including zero auxiliary gradients. No favorable checkpoint/example selection. Real GPU allocation, restore, gradient and unchanged-state checks remain **not run** until the submitted job actually executes; CPU fixtures do not substitute for them. This diagnostic does not change the locked current15k policy or the ongoing140-case exposed development evaluation. The diagnostic does not automatically launch another training run. Any next experiment should use completed evidence under the user's existing broad authorization; no new permission gate is implied.

[Fixed plan and input/source SHA](plan.json) · [Actual submission attempts](submission.json) · [Implementation](../gradient_diagnosis.py). COE submission was rejected by its per-user submit cap; accepted ICE submission waits within the current account/QOS limits. No other project jobs were changed.


## Independent result review

CPU review7268180 is submitted after actual GPU7267423 and testCPU7268137. It has not run on a model result yet. It verifies all90point/window pairs, the saved GPU state-equality evidence and all subgroup/scalar identities, then preserves450group rows. Missing/zero-gradient cosines remain unavailable. CPU scalar/generator tests7268137 completed successfully; the premeasurement analysis bug and original source remain in analysis_recovery. Do not edit gradient_review.py while this tested-source review is pending without recording a new test receipt. No permission gate for future user-authorized work is implied.
