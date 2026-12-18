# Method mapping

All three read native H17 current+future-noise784 tokens plus8 learned residual readers. Original actionDiT base frozen; videoLoRA,actionLoRA,new residual bridge train; no scratch/full action-head claim. none/current/future are independent commonC0 runs;7500retained updates, same308cleanLIBERO10 training episodes,71validation episodes,142fixedvalidationwindows. C0pretrainedlibero_all.

VJEPA2 teacher and frozen semantic readout are loss-only and absent at deployment. Current labels both latent slots with currentteacher; future labelsT1withnear-futureclipfeatures. Shared frozen readout prefit used both current/future clean labels, so current is not a completely future-free prior. Main modules/precision/gain/lambda unchanged; noPlus training augmentation or action-innovation weighting. Old32 failure is an interface result, not alignment benefit.

This evaluation changes only checkpoint admission from former unrun20k protocol to explicitly fixedalready-completed7500, namespaced assets/metadata, and clean-first case ordering. Originalv73 source/protocol/results remain unchanged. Cases are known development Long/LIBERO10 subset, not fullPlus/unseenfinal.
