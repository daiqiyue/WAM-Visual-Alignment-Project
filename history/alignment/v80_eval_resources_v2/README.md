# Evaluation resource handoff

Only evaluation concurrency changes6→16, within actual coe-ice GPUrun-minute reservation1920 (16×2h). Resource override explicitly supersedes only the old plan concurrency field; scientific weights/cases/checkpoint/RNG/physics/source files and original result protocol hashes remain unchanged. No training path added, no policy failure rerun, no GPU cancellation. Existing job registry and lock reused. Old driver untouched; normalized AST equality is checked after reversing only path/import/concurrency substitutions.

A replacement evaluation-only CPU coordinator waits for old CPU7158804 to stop. Paired CPU7158863 dependency is retargeted to the replacement before the old coordinator is cancelled. Actual receipts and queue states retained. All3actual7500 deployments and all60clean cases remain mandatory before any fixedOOD job.
