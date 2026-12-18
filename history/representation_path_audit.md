# v3 representation path audit

The v2 term current-only describes allowed conditioning inputs, not absence of future slots. Native VAE takes the current RGB plus four normalized zero-padded frames. Output shape is B,C,T,H,W =1,16,2,28,56. The condition mask is one for latent time0 and zero for time1; transformer time1 input is independent Gaussian noise, not encoded padding or real future RGB.

Native patch size1×2×2 produces784 memory tokens:392 at current time and392 at future time, each14×28 grid. External/wrist occupy left/right14 columns. RGB offsets[0,2,4,6,8] compress to groups[0] and[2,4,6,8]. Tokens identify latent positions, not separately decoded RGB frames.

The native checkpoint reads post-block17, zero based. The original action DiT receives all784 as encoder_hidden_states, with no encoder attention mask or temporal pruning. First audit6619045 actually measured that removing future noise changed hidden values and actions, and removing future memory changed actions. The missing-future-interface hypothesis is disproved for this path. Full20-step generation remains distinct from one high-noise action forward.

Strict native matching failed in6619045: hidden max64 and action max0.0078125 for seed17. It remains preserved in interface_audit_attempt0. Source tracing identified pixel normalization in bf16 versus native float32, and premature bf16 timestep conversion versus native float32. v3 now calls native pixel conversion, preserves float32 timestep and native autocast. Re-audit6619143 is pending; no tolerance was relaxed.

AGRA group1 is a future-position representation beginning from noise. Target offset2 is predictive supervision of the first RGB of that compressed group, not same-frame reconstruction. Global attention/VAE receptive fields mix neighbors, so grid mapping is a positional correspondence, not exact receptive-field identity. Per-view DINO patches448→32grid→14grid preserve camera order. Tail masks and gradient tests remain required.

Every v3 branch shares the corrected interface and starts independently from C0. Interface correction effects cannot be attributed to alignment. Original v2 model source and outcomes are immutable.

Re-audit6619143 established exact native/v3 agreement for seed17: hidden max/RMS and action max/RMS were all0. Its second comparison failed because the audit reused a native extractor after the common runtime offloaded the text encoder, changing native device detection. This is an audit harness placement issue, not a model correctness pass for all seeds. The failed record is preserved as interface_audit_attempt1_text_device. Third audit6619297 restores native text-encoder placement before each native comparison and retains strict zero assertions.

AGRA primary paper AppendixC and denoising ablations explicitly use a separate current-condition/pure-future-noise forward for action representations and alignment, with random-timestep video training separate. Its Equation3 chooses the first RGB within each temporal latent group. Thus the inspected v2 design has this intended mechanism; RGB0/2 mapping in the shorter native DiT4DiT horizon is a declared adaptation, not evidence of missing futures. Original AGRA uses17RGB→5latent, multi-layer action readout; this adaptation retains the release5RGB→2latent and one post-block17 action memory.

Full audit6619297 passed on NVIDIA H200 for seeds17,81,319: native/v3 hidden and action maximum and RMS differences are exactly0 for each seed. The actual memory is784, with392 tokens per latent time. Noise and future-memory ablation effects are nonzero in all runs. Interface identity is frozen in alignment/v3/common_interface_v3.json.
