# v9 completed resource measurements

GPU allocation:smoke699+training7363+evaluation3527=11589seconds/3.2192H100GPU-hours. No allocation was multiplied by batch size or summed twice acrossSlurm steps. CPU summaries/plots are separate. This is not the full-project cost.

|Storage scope|Logical bytes|Allocated bytes|
|---|---:|---:|
|v9_checkpoint_files|786945768|786948096|
|v9_generated_assets|246615997|246781440|

Both policies:parentTorch peakallocated22000140800bytes, not full-deviceNVMLpeak. Resident8-action-chunk median latency:control0.258251s/1766chunks;method0.256486s/1728chunks. Excludesrenderer/IPC/loading, includes firstprompt encoding. Same inference architecture and no additional onlinevisualteacher; do not attribute the small sequential timing difference to the training loss.

Newmodel/asset files remain in authorized teamshared storage. Code, logs, metadata and reports remain personal. No publicupload or removal of old data. Stat inputs and rawSlurm accounting: evaluation/evidence/completed_storage.json and completed_job_accounting.json.
