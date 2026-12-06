# How GR00T learns a pick

The native follow-up derives how motor-weight changes pass through the one-step and four-step action solvers. It also derives how to recover a block coordinate when the camera tokens encode position at different scales. Preserving that coordinate in the stock network brought the measured localization error at the motor layers to 2.72 pixels. We then refitted the motor layers on the learner’s own missed picks and tested the fixed weights from home on new layouts. [Stock-network derivation](native-decoder-learning.md#preserving-position-in-the-stock-network) · [Teacher-off results and controls](native-decoder-learning.md#native-gr00t-returning-to-its-own-misses)

We ran the matched retraining experiment derived below, then tested a second architecture that reads early image patches and contextual tokens from frozen GR00T. The experiment report gives the paired physical outcomes, retention measurements, training controls and checkpoints. [Results and reproduction](native-pair-experiment.md)

**Original experimental decision.** Start the native continual-learning experiment from absolute-action V3. Keep the cameras, instruction, vision-language backbone, joint processor and execution cadence fixed. Compare ordinary action-head training with a version that explicitly teaches how the reach must change when the target moves. Give both versions the same verified demonstrations, the same interventions from states the robot actually visits, and the same replay of earlier lessons. Advance a checkpoint on first-attempt picks and retention.

## 1. What a VLA learns

At robot tick $s$, let $I_s^o,I_s^w$ be the overhead and wrist images, $q_s$ the six measured joint positions, and $\ell$ the instruction. The teacher demonstrates a chunk $U_s=(u_s,\ldots,u_{s+H-1})$. A vision-language-action policy models a conditional distribution over that chunk,

$$
\pi_\theta(U_s\mid I_s^o,I_s^w,q_s,\ell,e),
$$

where $e$ identifies the robot embodiment. In the native SO-101 experiment $H=40$ at 30 Hz. Each row specifies five arm joint targets and a gripper target. The bridge converts simulator radians to checkpoint joint coordinates and gripper percentage. The processor normalizes and packs the channels. For a nondegenerate channel with lower and upper scaling bounds $l,h$, the affine part of min–max normalization is $z=2(u-l)/(h-l)-1$. The inverse is $u=l+(z+1)(h-l)/2$ in the unclipped range. Masking, fixed channels, clipping, joint conventions and the saved bounds matter on the way back to the robot. In what follows $Z$ denotes the normalized chunk. [Robot bridge](../src/so101_recovery/volo/learned_client.py) · [Checkpoint packaging](../training/package_groot.py)

There are several ways to represent the distribution. A deterministic head trained with squared error estimates $\mathbb E[Z\mid c]$ for observation $c$. Two equally valid ways around an obstacle can average to an invalid path. An autoregressive token head quantizes actions and minimizes $-\sum_j\log p_\theta(b_j\mid c,b_{<j})$ on the demonstrated bins. Its precision depends partly on binning. GR00T N1.7 uses a continuous flow head. Different noise draws can yield different coherent trajectories from the same observation. [OpenVLA](https://openvla.github.io/) · [NVIDIA GR00T N1.7](https://huggingface.co/nvidia/GR00T-N1.7-3B)

Three stages affect what the robot can do. Vision-language pretraining supplies image and text representations. Cross-embodiment training connects those representations and robot state to actions, using embodiment-specific encoders and decoders for different control spaces. Our post-training starts from a pinned SO-100/101 checkpoint descended from N1.7 and changes selected parameters using ASPIRE demonstrations. The native red-block runs use a fixed instruction. Their spatial test measures whether the reach follows the visible target. Testing whether a *word* selects the target requires varying the instruction within otherwise identical scenes. [NVIDIA model card](https://huggingface.co/nvidia/GR00T-N1.7-3B) · [Exact project starting weights](../training/prepare_groot_base.py)

One way to see the change in supervision is to write down the label at each stage. A common vision-language pretraining loss for caption tokens $w_j$ is $-\sum_j\log p_\phi(w_j\mid I,w_{<j})$. It rewards predicting text from the image and preceding words. An action-training example uses the future motor commands as labels. Over embodiments its objective can be written $\sum_e p(e)\,\mathbb E_{D_e}[L_{\rm action}]$, where $p(e)$ is the sampling mix. For our fine-tune all examples have the same $e$. These equations describe the roles of pretraining and adaptation. The exact historical data mixture and every upstream pretraining loss for this particular checkpoint cannot be reconstructed from its published weights.

## 2. How the cameras affect a motor command

Write $C=F_\phi(I^o,I^w,\ell)$ for the backbone's sequence of contextual visual and language features. The action head embeds $q$ with a state encoder. It separately embeds a perturbed action chunk and its noise time, with a position for each future action. A transformer processes these tokens and attends to $C$. Schematically, in one cross-attention head with action-side features $S$,

$$
Q=SW_Q,\quad K=CW_K,\quad V=CW_V,\qquad
Y=\operatorname{softmax}\left(QK^\top/\sqrt{d_k}\right)V .
$$

The weights in each softmax row tell a state or action token which contextual tokens to read. The values tell it what information to take from them. Residual connections, self-attention, time conditioning and feed-forward layers also contribute. An embodiment-conditioned decoder maps the final action-token features to one predicted velocity per action coordinate and offset. A frozen camera encoder can still produce different features for two images. Training the action transformer can change how much those differences change a reach. [LeRobot v0.7.0 action model](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/groot/groot_n1_7.py)

## 3. Deriving the native training loss and its gradient

Let $\epsilon\sim\mathcal N(0,I)$ be a noise chunk independent of the demonstration. At flow time $\tau$ between zero and one, construct a straight path from noise to the teacher action,

$$
X_\tau=(1-\tau)\epsilon+\tau Z,\qquad
\frac{dX_\tau}{d\tau}=Z-\epsilon .
$$

The training example is now supervised. The model receives $X_\tau,\tau,c$ and predicts $v_\theta$. Its target is the known derivative $Z-\epsilon$. With binary action mask $M$, the actual loss for a sampled batch is

$$
L_{\rm FM}=\frac{\sum M\odot [v_\theta(X_\tau,\tau,c)-(Z-\epsilon)]^2}
                 {\sum M+10^{-6}} .
$$

Here sums cover the batch, horizon and packed coordinates. The implementation samples a transformed beta-distributed time, discretizes the model time into buckets and masks inactive action entries. Flow time describes the noise level of one entire chunk. Robot tick $s$ describes physical progress through a grasp. [Training and inference implementation](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/groot/groot_n1_7.py) · [Flow-matching construction](https://arxiv.org/abs/2210.02747)

Why does this learn a distribution? At a particular $x,\tau,c$, let $T=Z-\epsilon$. For a valid coordinate, minimizing $\mathbb E[(v-T)^2\mid x,\tau,c]$ gives $2(v-\mathbb E[T\mid x,\tau,c])=0$. The ideal continuous-time field therefore predicts $v^*(x,\tau,c)=\mathbb E[Z-\epsilon\mid X_\tau=x,\tau,c]$. In the ideal limit it transports the initial noise distribution to the conditional action distribution along the chosen probability path. A finite model, discretized time and a numerical solver introduce approximation error. [Flow Matching](https://arxiv.org/abs/2210.02747)

For residual $r=v_\theta-T$, let $J_\theta=\partial v_\theta/\partial\theta$. Backpropagation gives

$$
\nabla_\theta L_{\rm FM}=\frac{2}{\sum M+10^{-6}}J_\theta^\top(M\odot r).
$$

For a linear output layer $v=Wh+b$, its weight gradient from one token is the outer product of the output error gradient and $h$. The gradient into $h$ is $W^\top \partial L/\partial v$. It travels back through the transformer, changing the action embeddings, attention projections and decoder according to which blocks the optimizer owns. AdamW uses running first and second moments of these gradients and decoupled weight decay. A frozen block contributes features to the computation while retaining its weights. V6 enabled the state/action projectors and action transformer and froze the visual encoder, language model and vision-language post-processing blocks. The receipt confirms changes in sampled state-encoder, decoder and transformer tensors and identical values in the sampled visual and language tensors. [Training wrapper](../training/finetune_groot.py) · [V6 weight comparison](evidence/groot-v6-training.json)

At deployment the teacher action is unavailable. Start $X_0=\epsilon$. With $K$ Euler steps the solver repeatedly applies

$$
X_{(k+1)/K}=X_{k/K}+\frac1K v_\theta(X_{k/K},k/K,c).
$$

Decode $X_1$ to physical joint targets, execute a prefix, read fresh cameras and state, and sample again. Forty executed actions span about 1.33 seconds. Eight span about 0.27 seconds. A shorter prefix changes when vision gets another chance to correct a reach. It also changes which states the policy visits. [Native solver](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/groot/groot_n1_7.py) · [Teacher-off evaluation loop](../src/so101_recovery/volo/teacher_off_eval.py)

## 4. What changed in the existing trials

I recomputed the following quantities from the published camera-clear probe. At tick 33, all six measured joint coordinates and the instruction were identical across seven development layouts. For each layout $i$, $a_i$ is the teacher's 40th command and $\hat a_i$ is the average of three sampled policy endpoints. The slope $b=\sum_i(a_i-\bar a)(\hat a_i-\bar{\hat a})/\sum_i(a_i-\bar a)^2$ measures how much the policy moves along the teacher's direction across scenes. The signed offset $\bar{\hat a}-\bar a$ measures average bias. A slope of one still allows bias and individual errors. [Raw V3 commands](evidence/groot-v3-expert-frame-errors.json) · [Raw V4 commands](evidence/groot-v4-expert-frame-errors.json)

| Joint | V3 slope | V3 mean bias | V4 slope | V4 mean bias |
| --- | ---: | ---: | ---: | ---: |
| Shoulder pan | 0.51 | +4.08° | 0.60 | +4.58° |
| Shoulder lift | 0.96 | +2.86° | 0.98 | +2.93° |
| Elbow flex | 0.96 | +3.24° | 0.99 | +3.11° |

V3's pan error across all draws was 8.20° RMS. Predicting the same best-fit constant on those seven scenes gives 9.02°. For shoulder lift the corresponding errors were 6.70° and 20.99°. The head already uses scene information. Pan is one identifiable weakness. V4 improved the pan slope and still scored 0/7 development and 0/32 wide, so this diagnostic alone cannot identify the cause or select a checkpoint. Target location and other scene details also varied together. [V4 rollouts](evidence/groot-v4-evaluation.json) · [Wide comparison](evidence/groot-blind32-comparison.json)

V5 to V6 tells us what another narrow fine-tune bought. V6 received 800 updates on 528 frames from three learner-visited regrasp demonstrations on one layout. The mean arm error in the first sampled chunk fell from 8.99° to 5.82°. The three changes were 10.41° to 10.68°, 6.12° to 4.75°, and 10.44° to 2.04°. It picked on 0/3 training takeovers and 0/3 attempts at each of two execution cadences from an earlier miss. The export also omitted one takeover control from each lesson. The first observation/action boundary deserves a timestamp check in the next collection. [Training data](evidence/groot-v5-onpolicy-dataset.json) · [First-chunk errors](evidence/groot-v6-first-chunk.json) · [Physical trials](evidence/groot-v6-regrasp-evaluation.json)

A pick is a threshold event. Locally, fingertip error obeys $\delta p\approx J_{\rm hand}(q)\delta q$. The same joint error can have very different effects on jaw position depending on pose and direction. Error just before closure can put both jaws on one side of the block. The loss also averages over approach, closure and hold. Finally, training observations come from a demonstration distribution, while after a bad action the next observation comes from the learner's trajectory. These facts explain how action error can fall while the lift rate stays flat. They motivate measuring approach offset, requested versus applied commands, closure timing, bilateral contact and lift on the same trajectory. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [Project pick criteria and trials](evidence/groot-v3-evaluation.json)

The V6 failure logs also identify a second concrete target for retraining. The recorded stop reason was gripper reopening before the hold on eight of the nine V6 attempts. All three of its training-takeover attempts lifted less than 4 mm. This can arise from poor placement, mistimed closure or an early release. In the next acquisition round, save the last pre-close observation, jaw-to-target offset, time of first bilateral contact and first reopening. A teacher correction from that state can distinguish the movement the robot needs to learn. Simulator diagnostics can label these events while the student still receives the two RGB views and joint state. [V6 per-attempt evidence](evidence/groot-v6-regrasp-evaluation.json)

## 5. A training signal for moving the target

Choose matched pairs of demonstrations with the same robot state, prompt, background and approach phase. Change the visible target position. Save the corresponding teacher chunks $Z_i,Z_j$ in the same normalized coordinates. Use a camera-clear observation at which the expert trajectories actually diverge. Check initial velocity and controller state when constructing simulator matches. A common camera-clearing movement supplies very little information about target location.

At the noise endpoint, $X_0=\epsilon$. In the ideal continuous-time field, independence of $\epsilon$ gives

$$
v^*(\epsilon,0,c)=\mathbb E[Z\mid c]-\epsilon .
$$

Use the **same noise** for both scenes. Subtraction cancels it. The difference between the two initial velocities should equal the difference between the two conditional mean teacher chunks. This suggests an auxiliary loss,

$$
L_{\rm pair}=\mathbb E\left\|P\left[
 v_\theta(\epsilon,0,c_i)-v_\theta(\epsilon,0,c_j)-(Z_i-Z_j)
\right]\right\|_2^2 .
$$

$P$ selects and scales valid arm coordinates and reach offsets fixed from training demonstrations before evaluation. Normalize by the number of selected coordinates. Match the embodiment, time bucket and dropout masks across the two forwards. Keep consistent teacher approach styles or collect repeats to estimate their means. The solver queries bucket zero on its first step, so we can supervise that boundary directly. A predictor that gives both images the same output pays for the full demonstrated difference. A common bias cancels too, so ordinary flow matching must still train the absolute trajectories, gripper and timing. At positive flow times the noised chunk already contains part of the teacher action. The cancellation above specifically motivates the zero-time loss. This is a proposed auxiliary objective. The endpoint table measures *decoded* trajectories after integration and provides motivation to test it.

## 6. Continual retraining and the acceptance test

1. **Use a common starting policy.** Absolute V3 achieved 2/7 on development. The matched relative-action version achieved 1/7, picking a different layout, and both scored 0/32 wide. Fix V3's processor and 40-command cadence across the primary comparison. Keep the original weights as a frozen control. [Representation comparison](evidence/groot-relative-v3-evaluation.json)
2. **Collect complementary lessons.** Use verified full picks from the existing 96-demo collection after auditing layout identities, observation/action alignment, coverage and train/test separation. Generate target-shift pairs with controlled distractors. On separate acquisition layouts run the current student from home, save the first approach error and collect a verified correction from that exact state. Record the observation immediately before the first teacher command. Preserve the link to the originating home rollout. Use complete trajectories through grasp and hold. With an unchanged prompt the first two rounds can teach lateral approach and then off-centre closure. [96-demo positive control](visual-imitation.md) · [Data collection design](vla-training-design.md)
3. **Compare three conditions.** Evaluate frozen V3, replay plus ordinary flow matching, and replay plus flow matching plus the paired loss. Both trained conditions see the same paired images, labels and learner corrections. Start with half the flow examples from old lessons and half from new lessons, sampling episodes before windows. Start both from identically initialized rank-8 adapters in the action transformer's visual-context key/value projections. For a projection $W$, use $W'=W+(\alpha/8)BA$, with $B=0$ initially. Freeze the remaining weights. Match examples, update count, optimizer schedule and training seeds, and report additional computation for the auxiliary forwards. Select the pair weight on development only. The pilot trainer now implements the pair sampler, shared-noise forward pass and adapters. Verify a zero adapter reproduces the parent and that deployment loads the trained change. [Paired trainer](../training/train_native_pairs.py) · [LoRA](https://arxiv.org/abs/2106.09685)
4. **Measure interference.** For new and old losses with gradients $g_n,g_o$, a plain gradient step $-\eta g_n$ changes the old loss by approximately $-\eta g_o^\top g_n$. A negative dot product predicts local forgetting. For a mixed direction $g_n+\lambda g_o$, the first-order old-loss change is nonpositive if $\lambda\geq\max(0,-g_o^\top g_n/\|g_o\|^2)$ when $g_o\ne0$. This motivates replay. With AdamW, log the old gradient dotted with the actual parameter displacement, including preconditioning and decay. Measure retained picks after every round. Gradient alignment on a minibatch cannot guarantee retained behavior. [Gradient Episodic Memory](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html)
5. **Use the simulator to decide.** Freeze acquisition, development, fresh test and retention layouts separately before the first candidate trains. Build a retention bank covering previously learned conditions with measurable parent success, and report its selection and baseline. After each round record $R_{kj}$, first-attempt success after update $k$ on cohort $j$. For an old cohort, $\max_{m<k}R_{mj}-R_{kj}$ measures forgetting. Use matched parent and candidate layouts and paired rollout seeds. Report each training seed, average repeats within layout, and compute paired uncertainty with layouts as the independent scenes. Record target displacement and clipping before closure, two-jaw force, lift, and failure phase as diagnostics. Only a native home-start pick with a 30 mm lift and 0.4 continuous seconds of bilateral contact within eight seconds counts for the primary score. [Current scoring implementation](../src/so101_recovery/volo/teacher_off_eval.py)
6. **Set a decision before opening the test.** Proposed thresholds are at least **+10 percentage points** over frozen V3 on fresh layouts, a paired 95% lower bound above zero, and a lower bound above **−5 points** for retention change. Use at least three training seeds and start with 128 new layout pairs per primary cohort. Check interval widths using a separate development pilot and size the locked cohorts before evaluation. Report the paired-versus-ordinary difference with its own interval to attribute any gain to the new loss. If the interval spans zero, the data can support the training recipe as a whole while leaving that attribution open. Replicate the chosen recipe on a second untouched set. Better action slopes with unchanged picks prompt a check of contact, clipping, closure and lift. If the small adapters cannot fit verified paired training trajectories, widen the trainable action blocks on development before spending another blind cohort.

For the controlled two-round comparison, collect each round's corrections from a single, recorded acquisition policy and give both candidates the identical lessons. This keeps a difference in which mistakes the candidates encounter from confounding the effect of the loss. After the controlled comparison, let the selected student collect its own mistakes to test the full feedback loop. Report the second cohort's change from immediately before to immediately after its lesson, alongside retention of the first cohort since its own lesson.

The matched native pilot and the structured visual-head follow-up have now run. The structured head combined early GR00T features with contextual tokens, then mapped an image coordinate to a learned motor trajectory. Updating both visual heads increased first-attempt picks from 100/128 to 125/128. The report gives the native results, matched training-budget controls and the separate trial of teaching the policy from its own misses. [Study and paired results](native-pair-experiment.md) · [Earlier color-grounding replication](evidence/grounded-replication-64.json)
