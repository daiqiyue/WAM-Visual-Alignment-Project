# Actual training update costs: partial matched prefix

Cache-cost clarification: all7934 teacher payloads required by the full2000 training schedule and20 validation windows existed before full-v11 admission (2,404,647,210bytes). These update timings reuse cached target features; they do not measure cold Theia encoding. The frozen encoder remains instantiated in training, but cache-hit targets do not call encode. Historical isolated cache-generation cost is unavailable, not zero. Whole original training allocations already include their cache building. Evidence:evidence/theia_cache_reuse_audit.json.

All three use the same episode/window/video-validity sequence. Exclude first16 updates to reduce startup/diagnostic effects. New training remains running; these are not completed job GPU-hours.

|Method|Paired update count|Median update (s)|Mean update (s)|p90 (s)|Update allocator max (GiB)|
|---|---:|---:|---:|---:|---:|
|augmentation_only|750|1.4380|1.4772|1.5809|6.007|
|self_consistency|750|1.4519|1.4796|1.5951|6.003|
|clean_Theia_target|750|1.4359|1.4672|1.5810|6.329|

Sequential observed H100 training runs, not a causal microbenchmark. No dataset-load/staging/validation/checkpoint time in these update timers. Whole allocated-job GPU-seconds remain the official training cost; pending jobs are not completed cost. Theia targets run during training, and no teacher/projector is used for policy inference. Nothing here establishes an OOD gain.
