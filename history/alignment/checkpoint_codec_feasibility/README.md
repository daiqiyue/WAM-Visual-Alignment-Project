## 2026-11-24 更新：旧完整action head的GPU codec资格已完成

CPU7290758 COMPLETED124秒、GPU7290775 COMPLETED630秒；旧v6真实170728200个FP32可训练参数、完整AdamW/RNG，原序列化与字节平面gzip在两个全新runtime的实际下一5001更新、更新前后8×7动作逐值相同。两次探针均恢复丢弃，0保留更新/新模型/rollout/Shared资产。仅证明这一旧checkpoint/窗口，未在当前训练采用该格式。下方未运行说明为历史快照。证据见 `full_action_head/gpu_qualification/GPU_VERIFIED.json`（本目录层级按需解析）。

# Lossless checkpoint codec — measured feasibility only

CPU Slurm7273506 completed successfully in155seconds, without GPU calls or any Shared writes. See [exact measurements](CPU_7273506/summary.json) and [stable pointer](LATEST.json).

For the existing8,160,256-trainable-parameter Cosmos checkpoint, original gzip occupies91,017,668bytes; reversible byte-plane ordering followed by gzip occupies84,599,603bytes:6,418,065bytes saved (7.05%). Encoding4.474seconds, decoding0.880seconds; internal measured benchmark13.540seconds excludes startup and fixture stages. Tensor values, dtypes, completeAdamW, RNG and checkpoint metadata were exactly recovered. Original file/content remains untouched. Scalar, empty, noncontiguous, BF16, integer and boolean fixtures passed; a tiny nonzeroAdamW next-update fixture passed.

This format is **not adopted** in current training or evaluation. The whole-team400GB cap is unchanged. These measurements do not establish storage needs for a full151M-parameter action head, nor a full-Cosmos GPU cold restore/next-update test; both remain unverified. No existing checkpoint was converted, replaced or deleted.

Updated 2026-11-24T09:46:10.504359+00:00: the previously unmeasured full-head case was now measured on actualCPU7278803: raw2.0495GB, ordinarygzip1.8907GB, byteplane+gzip1.7301GB; decodedCPU values exact, original file unchanged. FullGPUcold-resume acceptance and capacity for an entire training run remain unverified; current formats stay unchanged. [Separate complete measurement](full_action_head/README.md).
