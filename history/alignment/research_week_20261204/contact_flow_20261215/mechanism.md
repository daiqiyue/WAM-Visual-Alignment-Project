# Why a change to the action sampler can disappear

## What is under test

We start from the fixed v184 10,000-update video policy and its eight routes into the action expert. Its initialization had been exposed to libero_all. Project training used clean LIBERO-10. The current experiment changes no video or action weights. The two first-frame position readouts used here were fitted on 186 clean episodes. Their online inputs are a pair of images, task ID, geometry from the fixed cameras and proprioception. The location-supervised readout uses known object coordinates only to define the training labels. The extra vision model is DINOv2 with registers. The task score uses the simulator predicates.

The question is whether the object location provides a direction a wrist-supervised prediction cannot supply, and whether this direction survives one more inference step. The same four targets were studied with a different, non-video motion controller. The intervention here only addresses pickups. All groups keep the original video model, hand orientation, vertical and gripper generators. Those axes may change through the coupled last denoising computation. The action expert reads the 784-token context including future-noise positions. No true future frame, action or state enters the actor.

## The control calculation

Let the current block have eight commands u and let w₀,…,w₇ be the shared impulse response fitted from the 186 clean training trajectories. For each axis let the predicted wrist motion at step j be the convolution of w with executed and proposed commands. Use zero padding only at episode start. The effect of a change Δu to the next block on its predicted endpoint is hᵀΔu with hᵢ = Σⱼ₌₀⁷⁻ⁱ wⱼ. In the absence of clipping, the least squared-norm intervention for a desired displacement d is

    Δu = h dᵀ / (hᵀ h).

The coefficients have units of metres per command. A rank-one temporal basis moves both horizontal axes. When a command would exceed the correction cap we shrink all eight rows by a common scale. This preserves the direction of d in the response model. The physical dynamics are nonlinear. Hence the paired local simulator check.

We estimate the wrist endpoint from the provisional clean action estimate during inference. We choose the nearest *training mean* grasp site in 3D. Given distance r in metres, the gain is 0.5 max(0, 1 − (r / 0.10)²)² if the last issued gripper command was open or the episode just began. Otherwise the gain is zero. Height uses the horizontal kernel as an approximation solely to select and gate the site. The correction d is the gain times the difference between an image-predicted target and the provisional wrist endpoint. The 0.12 limit is on each step's correction norm in physical command units. It is not a limit on the final hand motion.

For the A, L, C and B variants the site and gain are shared at a fixed state. After the policies diverge, sites and gains can also diverge. C matches target displacement length about the training wrist mean. It does not match correction norm, denoised command change or travelled distance.

## What the last step can erase

In the [DiT4DiT architecture](https://arxiv.org/abs/2603.10448), action generation is conditioned on representations from the video model. The specific implementation tested here uses four Euler evaluations at t = 1, 0.75, 0.5, 0.25. Write x for the noisy action array and v for the predicted velocity, with conditioning c fixed. The third evaluation yields the estimate x − 0.5v. We subtract four times the desired normalized change from the third velocity. Thus the next input receives the requested change up to rounding. The last native update implements F(x) = x − 0.25 v(x, 0.25, c). For the same conditioning, random seeds and incoming perturbation δ, the exact pre-clipping difference in real arithmetic is

    F(x + δ) − F(x) = δ − 0.25 [v(x + δ, 0.25, c) − v(x, 0.25, c)].

The two terms can cancel. The logging path measures both the input to this step and its output. We test four axis-aligned directions on held-out demonstrations to distinguish attenuation of the desired basis from a bad choice of one image target. Inserting the same velocity change at evaluation four is a positive control. In real arithmetic this equals an additive edit at the output.

### A limited theoretical prediction

For an ideal conditional flow trained by squared error on Xₜ = (1 − t)A + t ε, with ε independent standard Gaussian and target ε − A, the minimizer is v*(x,t,c) = E[ε − A | Xₜ = x, c]. Since Xₜ − t(ε − A) = A, the final Euler step with Δt = t is the conditional mean of A. Differentiating the Gaussian likelihood at fixed c gives ∇ₓ log p(x | A,c) = ((1 − t)A − x) / t². Differentiation of the normalized conditional expectation subtracts the mean score, giving the [Gaussian conditional mean identity](https://arxiv.org/abs/2104.01883)

    Jₓ E[A | x,c] = (1 − t) Cov(A | x,c) / t².

At t = 0.25 this is twelve times the conditional covariance in normalized action coordinates. For two unit vectors comprising the normalized temporal response h in X and Y, let U be the matrix with those columns. Projecting the ideal derivative onto this basis gives 12 Uᵀ Cov(A | x,c) U. Concentrated conditional distributions can attenuate external changes in those directions. This identity does not imply contraction for every direction. It requires a continuous Gaussian interpolation and an exact conditional mean. The finite sampled network uses discretized time, trained weights, BF16 arithmetic and clipping. Its measured finite differences can be negative or nonsymmetric. We do not infer the posterior covariance from this test.

### Why the distinction matters for novelty

[DynaGuide](https://arxiv.org/abs/2506.13922) already uses external dynamics predictions during denoising. [UMI-on-Air](https://arxiv.org/abs/2510.02614) uses gradients of a controller tracking cost, and [Guided Action Flow](https://arxiv.org/abs/2607.02092) steers a frozen flow policy with a learned value model. Training-free steering of a frozen policy and the Gaussian derivative identity are established ideas. Our empirical question concerns the extra direction supplied by object labels after wrist supervision and where that signal survives. The same-state numerical controls, timing intervention, physical forks and matched full task scores separate these measurements. There is no claim of priority over all prior work.
