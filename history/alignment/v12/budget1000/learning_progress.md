# v12 fixed1000: measured learning progress

Original2000 training was stopped for measured cost at the preselected durable1000 checkpoint. Both methods use1000 updates,308 training episodes and999 windows. The30-case list was the pre-GPU fallback; no validation number or new rollout selected it.

|Method|Step|Clean FM|Augmented FM|Own auxiliary|Space|
|---|---:|---:|---:|---:|---|
|Video-memory consistency|0|0.00189449|0.07706744|0.13232503|video memory|
|Video-memory consistency|1000|0.00356694|0.03737374|0.10779598|video memory|
|Action visual-readout consistency|0|0.00189449|0.07706744|1.15910311|action visual readout|
|Action visual-readout consistency|1000|0.00349078|0.03306067|0.58962540|action visual readout|

Against the matched memory control: clean FM-2.13%, augmented FM-11.54%. Clean FM remains above the common C0 starting value. These measurements do not establish closed-loop robustness or convergence.

![Actual validation curves](figures/validation_matched1000.png)

The moving clean-student targets and gradient routes differ between spaces. Equal coefficient0.1 does not imply equal gradient strength. Per-step raw training prefixes and all four measured validation points are retained in CSV; video validation unavailable. All60 primary closed-loop trials are now valid: readout clean10/10, OOD11/20 versus memory8/10 and10/20. See completed_findings.md; these limited development results do not demonstrate a large population gain.
