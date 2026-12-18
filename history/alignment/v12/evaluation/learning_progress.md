# Action visual-readout learning progress

Actual new updates:148/2000; state:running.

|Model|Step|Clean FM|Augmented FM|Auxiliary|Space|
|---|---:|---:|---:|---:|---|
|Augmentation only|0|0.00189449|0.07706744|0.13232503|video memory relative MSE|
|Augmentation only|1000|0.00347420|0.03800539|0.12142323|video memory relative MSE|
|Augmentation only|2000|0.00322557|0.02913445|0.11267343|video memory relative MSE|
|Video-memory consistency|0|0.00189449|0.07706744|0.13232503|video memory relative MSE|
|Video-memory consistency|1000|0.00356694|0.03737374|0.10779598|video memory relative MSE|
|Video-memory consistency|2000|0.00329232|0.02914556|0.09515002|video memory relative MSE|
|Action visual-readout consistency|0|0.00189449|0.07706744|1.15910311|action readout relative MSE|

![Measured losses](figures/loss_partial0148.png)

All validation points and raw training records are retained in CSV. Lines add no measurements. Missing video updates are omitted, never zero-filled. Auxiliary values have different representation spaces; they are not a cross-method ranking. No result here proves improved closed-loop robustness.
