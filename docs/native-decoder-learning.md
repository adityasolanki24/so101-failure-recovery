# Learning from failed picks in GR00T’s native action decoder

NVIDIA describes GR00T N1.7 as a vision-, language- and state-conditioned action transformer. The released model predicts a 40-position action chunk. The project’s SO-101 uses the first six motor channels at each position. [NVIDIA model card](https://huggingface.co/nvidia/GR00T-N1.7-3B) · [NVIDIA inference guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/policy.md)

## Native GR00T returning to its own misses

We initialized spatial channels in GR00T’s existing vision and action layers, trained the visual key and calibrated positions with 60 labeled training homes, then fitted the two native motor layers on eight demonstrations. The first checkpoint missed 54 of 112 fresh acquisition homes. A fixed grasp script used the team's teacher tools to recover all 54 from the learner’s recorded states. The corrected checkpoint picked **43/54 of those same homes** from reset. Old-data replay picked 4/54. On 16 older homes the first, corrected and replay checkpoints picked 8, 9 and 8.

On the first 64 unseen layouts, picks went from **25/64 to 44/64**. Old-data replay yielded **20/64** and uniformly sampled fresh labels yielded **45/64**. The comparison with replay gave 29 gains and 5 losses, +37.5 percentage points (95% interval +21.9 to +53.1, exact *p* = 3.86e-05). Both fresh-data arms added 162 training windows and 4,752 action targets. The uniform draw included 29 of the 54 misses. Against uniform fresh labels, selecting failures yielded 10 gains and 11 losses, -1.6 percentage points (95% interval -15.6 to +12.5, exact *p* = 1). Picks rose from **28/64 to 50/64** with the same two frozen checkpoints on the two independent confirmation cohorts, with replay at **25/64**. The pre-specified primary comparison with replay gave 29 gains and 4 losses, +39.1 percentage points (95% interval +23.4 to +53.1, exact *p* = 1.09e-05). [Paired outcomes](evidence/native-decoder-study.json) · [First gained training home](evidence/native-mass-revisit.mp4) · [First gained fresh home](evidence/native-mass-pick.mp4) · [Stock checkpoint verification](evidence/native-mass-export-verification.json)

## What changes inside the model

GR00T receives overhead RGB, wrist RGB, joint position and the red-block instruction. Its vision-language backbone, state and action encoders, action transformer and embodiment-specific decoder remain on the inference path. The first experiment updates the existing SO-101 decoder’s final affine layer. The first movement, gripper closure and lift are all commands predicted by GR00T. The experiment uses a fixed simulated station and a single instruction. [Native flow derivation](native-vla-math.md) · [Implementation](../training/native_decoder_fit.py)

For the deployed one-step Euler solver, let $h_{ij}$ be the existing decoder’s penultimate activation at observation $i$ and action position $j$. It is the output of the native embodiment-specific first decoder layer and ReLU. Let $W,b$ be the last layer restricted to the six physical channels. When the solver starts from a fixed Gaussian draw $\epsilon$, the normalized action is

$$
\hat a_{ij}=\epsilon_j+h_{ij}W+b.
$$

Here $h$ includes the native transformer’s response to the images, instruction, robot state, action noise and token position. A single solver step makes the endpoint affine in the last layer. For expert action $a$, form residuals $R=a-\hat a$. Center the activation matrix and divide each column by its training standard deviation, floored at 0.025, to obtain $X$. The fitted correction in those coordinates is

$$
D=(X^\top X+n\lambda I)^{-1} X^\top(R-\bar R).
$$

We convert $D$ back to the native feature coordinates and adjust the native bias to account for centering. At deployment the normal GR00T decoder calculates the action. The fit uses the checkpoint’s own action normalizer. We select the ridge penalty using whole held-out training layouts, then refit on the full set. The equality above is in real arithmetic. The deployed forward pass uses the checkpoint’s finite-precision kernels. With multiple Euler steps the hidden states depend on earlier predictions, so this closed-form fit is specific to the one-step solver.

## Failure data and controls

The original V3 checkpoint missed on a published 32-layout evaluation and a separate 24-layout acquisition cohort. We turned the first 32 layouts into training data for this study and reserved distinct new seeds for evaluation. A teacher cleared the camera view, localized the red block using RGB-D, and demonstrated the complete pick. It had to lift the block at least 30 mm with continuous force from both jaws for 0.4 seconds within eight seconds. Moving farther to the side improved teacher coverage from 24/32 and 18/24 to 32/32 and 24/24. The same 56 trajectories also passed when replayed using four-tick knots and joint interpolation. [Teacher and trajectory verification](../teacher/native_decoder_lessons.py)

We compare the original 30 Hz action clock with a 7.5 Hz representation. In the latter, GR00T predicts 40 six-joint targets per call. The actuator interpolates between successive predictions at 30 Hz. The first call executes eight knots before observing again. No phase-specific finger pose, clearing command or motor trajectory is inserted. We also compare the full overhead image with one fixed rectangular crop of the same camera. The wrist image stays full-frame. A separate pilot chooses the candidate before the next acquisition round. [Protocol](../training/native_decoder_protocol.json) · [Teacher-off evaluator](../teacher/eval_native_decoder.py)

## The original four-step action solver

With an initial Gaussian sample $x_0$, GR00T predicts a velocity and takes four steps of size $\Delta=1/4$. Write $J_k=\partial v_k/\partial x_k$. A small change to the output projection obeys

$$
\delta x_{k+1}=(I+\Delta J_k)\delta x_k+\Delta(h_k\delta W+\delta b).
$$

This follows by differentiating each Euler step at its current state. Successive state Jacobians can amplify or cancel an update. The experiment approximates the direct derivative using the average $h_k$, solves a regularized least-squares problem, takes 60% of the proposed step, and reruns the actual four-step solver. It keeps the candidate when endpoint error falls on six reserved training layouts. All four steps, the original 30 Hz action clock, fresh Gaussian noise per episode and both uncropped cameras are present at evaluation. The replay-only continuation matches the number of training windows and update sweeps. [Four-step implementation](../training/native_multistep_decoder.py) · [Protocol](../training/native_four_step_protocol.json)

## Training both native decoder layers

The final GR00T action token $r_j$ contains information from the VLM, robot state, action noise and learned sequence position. With a zero initial sample and one Euler step, its six commands are $\operatorname{ReLU}(r_j W_1+b_1)W_2+b_2$. We fit the same two layers to normalized joint trajectories. On the training set we center the tokens at $m$ and estimate a projection $P$ from temporal and between-scene variation. Fitting a network on $z_j=(r_j-m)P$ gives native weights $W_1=P A$ and $b_1=c-m P A$, where $A,c$ are its fitted first layer. Folding these tensors into the checkpoint preserves the native inference graph. Old examples and physically verified corrections from the current learner are replayed together during retraining. Its control continues from exactly the same weights on an equal number of old training tokens. [Two-layer fit](../training/native_decoder_mlp.py) · [Data and controls](../training/native_mlp_protocol.json)

A separate architecture adds an early-vision connection. Its first native decoder activation becomes $\operatorname{ReLU}(r_jW_1+b_1+uV)$. The same three numbers $u$ condition every action position. They are the two image-plane moments and confidence from a frozen patch classifier trained on GR00T's own overhead patch embeddings. The native transformer supplies the time-varying action tokens. All six commands, including the opening camera-clearing motion, come from the two native decoder layers. This variant requires the additional visual connection at inference. [Visual conditioning](../training/native_visual_conditioning.py)

## Teaching the native transformer where to attend

The attention experiment starts from the first cropped, four-tick native output-layer fit. It optimizes both native decoder layers and low-rank changes to the queries, keys and values of the action transformer's visual cross-attention. For a native projection $W$, the trained map is $W+UD$. The evaluator merges the product into $W$, so no added visual module is needed for this variant.

Let $e_{ij}=\hat a_{ij}-a_{ij}$. The first loss averages $e^2$ over executed knots and the six active joints. For examples after the clearing motion, a second loss averages $(e_{ij}-\bar e_j)^2$ over knots 12–32 and the first four joints. This penalizes errors in *differences between layouts* at the same action position, including differences hidden by a good mean trajectory. During training only, a linear probe predicts the visibly segmented block's two image coordinates from the native decoder activations. Its gradient trains the native visual-attention projections. The first learning rate and loss combination selected the unchanged initial weights in every arm. The second fit uses 1, 0.35 and 0.005 for action, between-layout and coordinate losses. It averages gradients from two minibatches and uses smaller updates for the native weights than for the auxiliary probe. The target coordinate and the probe are absent from the evaluated action path. The round-two replay control matches training updates and token counts. [Native attention and decoder trainer](../training/native_attention_decoder.py)

## Why reaching accuracy matters

We restored 23 acquisition states held out from a native decoder fit. From each state we replayed the proposed grasp in the simulator. Substituting the teacher's gripper channel for the learner's channel recovered 2/23. Substituting only base rotation recovered 9/23. Substituting the five arm channels and retaining the learner's gripper recovered 23/23, as did all six teacher channels. These are diagnostic interventions from already visited training states. The held-out first-attempt evaluations below run the complete policy from home. [Physical selection and joint substitutions](../training/native_physical_fit.py)

The receding-horizon experiment also changes when GR00T gets its next image. Write the simulator transition as $s_{t+1}=F(s_t,a_t)$ and let $e_t$ denote a small state deviation. With open-loop commands, $e_{t+1}\approx F_s e_t+F_a\delta a_t$. A new observation lets the next command depend on that deviation, giving the local feedback term $F_a\pi_o O_s e_t$ for observation map $O$ and policy $\pi$. This can reduce or amplify an error, depending on the fitted policy. The experiment measures which happens. It executes eight predicted knots (32 simulation ticks) on every query. The training data include matched observations during approach, closure and lift. Each teacher trajectory has to pass the physical gate under this exact action clock before admission. [Native feedback experiment](../training/native_feedback_decoder.py)

## A spatial connection into the native decoder

The workcell variant keeps GR00T's native visual-language and action transformer on the motor path. It adds two inputs to the first layer of its native SO-101 action decoder. One comes from a previously trained, frozen classifier on GR00T's 16 × 16 overhead RGB patch projections. Each patch predicts target presence, coverage and a subpatch location. A fixed rectangle in the overhead camera excludes distractors outside the tabletop work area. If $w_i$ is the predicted mass and $p_i$ the predicted position in patch $i$, the normalized image-plane location is $\bar p=\sum_i w_ip_i/\max(\sum_iw_i,0.01)$. On 24 training-validation scenes, restricting the patch moments to this region reduced mean localization error from 27.1 to 1.0 pixels. The wrist image and the original two-camera transformer still determine the native action features. [Patch features and inference](../training/native_visual_conditioning.py)

Let $u$ contain linear, quadratic and cubic terms in the two coordinates, plus confidence. At action slot $j$ the six motor channels are generated by the actual native decoder,

$$
\hat a_j = \operatorname{ReLU}(r_j W_1+b_1+uV+P_j)W_2+b_2 .
$$

$P_j$ is a fixed bias indexed by position within the predicted chunk. Its entries gate phase-specific hidden units, with a shared bias of −64 for inactive slots. The native DiT token $r_j$ distinguishes home from the state after clearing at the first eight slots. A group's seven hidden units implement six affine motor predictions by subtracting a shared active ReLU gate. We fit the spatial coefficients and the residual dependence on the native token using ridge regression. Training-layout validation selects the penalties. These changed connections are required during inference. All six applied motor channels come from the two-layer decoder. [Fitting the spatially conditioned native decoder](../training/native_workcell_decoder.py)

Two curricula use the same frozen perception model. Its patch classifier was previously trained on 32 labeled scenes and 142 additional verified lessons. The eight and 60 counts below refer to motor-training homes in the new experiments. The first starts with demonstrations for 32 earlier V3 failures and 28 additional training homes. The second starts with the first eight of those V3 failures and zero additional training homes. Both reserve the same 24 in-training validation layouts. For each curriculum its own first checkpoint attempts 112 acquisition homes. The updated checkpoint receives only failed layouts and verified corrections. Its control draws an equal number of old windows of the same lengths. Each curriculum has its own unseen test and repeat cohorts. [Perception checkpoint provenance](evidence/vlm-readout-study.json) · [Eight-miss protocol](../training/native_few_shot_protocol.json)

The first motor fit is frozen during acquisition. The next fit retains the old demonstrations and solves for the motor layers again with the newly verified data. Replay repeats old windows in the same length groups. All motor weights are frozen during evaluation. This is a two-round experiment with memory of the earlier demonstrations. The retention cohort measures one form of forgetting. Retention across a longer sequence of tasks remains open.

## Testing what GR00T preserves about position

After the native backbone has processed both images and the instruction, let $c_i$ be the contextual embedding of camera token $i$. A native attention head can give all action slots the same query. With a learned key vector $k$ its distribution over image tokens is then $p_i=\exp(k^\top c_i)/\sum_\ell\exp(k^\top c_\ell)$. In a training-only diagnostic, we compared the image-plane center from the known camera-token grid, $\sum_i p_i g_i$, with a center estimated through learned native value projections, $\sum_i p_i(Vc_i+b)$. The grid uses each patch's location after the standard camera crop and Qwen's spatial merge. At 900 fitting steps the former had a 3.36-pixel mean error on 24 reserved images, while the latter had a 15.70-pixel mean error. This measured a loss of spatial precision between finding the target patch and expressing its location through the native values. These are image measurements. The robot experiments measure picks separately. [Native-token diagnostic](../training/native_token_localization.py)

Two stock-architecture experiments test this diagnosis. The first compiles learned key and value maps into existing heads in the last visual cross-attention block. For head dimension $d$, choosing $q=(\sqrt d,0,\ldots)$ makes the normal scaled dot product equal the learned scalar key. The original attention mask still selects the two cameras, and the learned values enter the native attention output projection. The second changes the existing 48 × 48 vision position table. It tests amplitudes along spatial directions from the pretrained table, then backpropagates dense token-position loss and target-location loss through the original vision-language backbone into the table. For target center $g$ and predicted center $\hat g=\sum_i p_i v_i$, the derivative with respect to logit $\ell_i$ is $p_i(v_i-\hat g)$. This lets location error train where attention falls as well as what the selected values represent. The reserved images select the weights before teacher-off acquisition and physical evaluation. [Native weight folding](../training/native_attention_weights.py) · [Position calibration](../training/native_position_calibration.py) · [Vision-weight fine-tuning](../training/finetune_native_position.py)

A third experiment changes the computation in one of the 32 heads in that block. Its keys read the original GR00T contextual camera tokens. Its values carry fixed spatial features of the camera grid, so the actual native attention operation averages those features under $p$. A connection from the attended values to the first native decoder layer supplies the position estimate during inference. The other 31 heads continue to feed the standard residual stream. Both rounds learn the attention key and the native motor decoder. The first round uses 16 earlier V3 failure layouts and starts without the earlier patch classifier. [Position-aware attention](../training/native_grid_attention.py) · [Training and controls](../training/native_grid_protocol.json)

## Preserving position in the stock network

A fourth experiment encodes position within GR00T’s existing weight tensors. Twenty vision channels carry signed low-order functions of the patch coordinates. Setting the corresponding rows of the residual updates to zero gives $h^{l+1}_{P}=h^l_P$ for the protected channels $P$. The existing patch merger uses paired hidden units. Since $\mathrm{GELU}(z)-\mathrm{GELU}(-z)=z$, its second linear map can transmit signed coordinates through the merger. The original LayerNorm and RMSNorm still affect the scale. Three vision initializations compete on the same 24 reserved images before fitting the motor layers.

The action transformer similarly reserves directions for action-slot identity and the attended block coordinates. Its last block adds two opposite constants before the final normalization. Taking differences against a reference channel cancels the common LayerNorm mean. The constants stabilize the denominator. The trainer directly measures the error in the resulting slot identities. If the native action token contains slot features $s_j$ and attended location features $u_j$, adding $P$ and $V$ to the corresponding rows of $W_1$ gives the spatially conditioned preactivation through the original matrix product. The deployed attention, nonlinearities and motor-layer widths all retain the stock LeRobot implementation. The first motor fit uses eight corrected homes. Training the visual attention uses separately labeled camera views. [Native parameter changes](../training/native_residual_channels.py) · [Training program](../training/native_residual_study.py) · [Frozen evaluation plan](../training/native_residual_protocol.json)

The retained camera channels exposed a scale error. Opposite signed channels canceled the additive shift, but their magnitude still varied across patches. On the training-validation images, learned native value projections estimated the block center with 12.31 pixels mean error in the best protected vision configuration. Regressing on the summaries of four stock attention heads reduced this to 11.71 pixels. We could recover considerably more position information by reading the paired coordinates relative to their own constant reference. [Four-head calibration](../training/native_attended_values.py)

For camera token $i$, write the paired-channel differences as $s_i[\phi_i,1]$, with spatial basis $\phi_i$ and a positive scale $s_i$. A learned native visual key gives attention weights $p_i$. Linear native values can then carry both $A=\sum_i p_i s_i \phi_i$ and $B=\sum_i p_i s_i$. The desired normalized estimate is $A/B$. We send $A$, $B$, $+MB$ and $-MB$ through the existing attention output projection, with $M=8192$. The opposite anchors cancel in the mean. For width $d=1536$ their variance contribution is $2M^2B^2/d$. Subtracting a reference output cancels the LayerNorm mean, and scaling the final projection by $M\sqrt{2/d}$ yields approximately $A/B$. The approximation depends on the variance in the other channels. The motor trainer uses tokens measured from actual native forwards. All these operations use stock model layers, and training supplies the target coordinates only for calibration.

With the same 60 training homes and 24 validation homes, this fit reduced mean block-center error to **2.66 pixels**, with a median of 1.98. At the actual input to the stock motor decoder, after the native attention, normalization and mixed-precision projections, the measured mean error was **2.72 pixels**. These measurements used images after the clearing step. The red-block experiment separately fits the native motor layers from eight demonstrations, collects its actual misses and freezes all arms for two teacher-off tests and an independent confirmation. [All 24 measured motor-input locations](evidence/native-mass-localization.json) · [Mass-normalized native attention](../training/native_mass_attention.py) · [Training protocol](../training/native_mass_protocol.json) · [Independent confirmation](../training/native_mass_confirmation.json)

On layout 74064, the original learner lifted the block 0.7 mm. After correction it lifted the block 52.1 mm and held it for 0.4 seconds. [Recorded native miss and retry](evidence/native-mass-revisit.mp4)

## Physical results

The one-step final-layer experiment produced three new simulated picks and lost two after retraining. The first 32-layout test went from 0/32 to 3/32. The disjoint repeat went from 2/32 to 0/32 with the same frozen weights. Across 64 layouts that is 2/64 before teaching and 3/64 after teaching, a paired difference of 1.56 percentage points (two-sided exact McNemar $p=1.0$). Frozen V3 and a frozen V3 using the same modified action clock each scored 0/64. The teacher successfully demonstrated all 24 second-query corrections on the learner's own failed acquisition trajectories. The aggregate change is inconclusive. [Paired outcomes and checkpoints](evidence/native-decoder-study.json) · [Replay of the first newly successful layout](evidence/native-decoder-pick.mp4)

Layout 72007 ended at 0 mm lift before this update. Afterwards the native decoder lifted the red block 48.1 mm and held it for 0.4 seconds. Replaying the recorded six-joint commands on the evaluation worker reproduced the original stop reason, tick count, peak lift and hold duration in both arms. The video shows one selected gain. The other two gained layouts were 72018 and 72025.

The two-layer native decoder improved on both discovery cohorts. The first went from 1/32 to 2/32 and the repeat went from 0/32 to 4/32. Across 64 layouts, the first checkpoint and equal-budget replay each scored 1/64, the corrected checkpoint scored 6/64, and frozen V3 and its matched clock control each scored 0/64. The corrected model gained six layouts and lost one relative to each trained comparator (paired exact $p=0.125$, stratified bootstrap 95% interval 0 to +15.6 percentage points). Its comparison with frozen V3 gave $p=0.03125$ before accounting for model selection. The discovery comparison selected the two-layer decoder for a separate, frozen 128-layout confirmation. [Matched two-layer replay](evidence/native-mlp-pick.mp4) · [Confirmation protocol](../training/native_mlp_confirmation.json)

The stock four-step solver picked 2/64 before teaching and 1/64 afterwards, with 1/64 under replay. The earlier three-feature visual connection scored 6/64 before teaching, 8/64 afterwards and 7/64 under replay. Each trajectory passed the same action-trace, starting-state, camera-pair and gate audit. [All layouts, snapshot identities and paired comparisons](evidence/native-decoder-study.json)

In the independent confirmation the same three two-layer checkpoints scored 4/64 before, 7/64 after and 4/64 under replay on the first cohort. All three scored 1/64 on the repeat. Compared with replay the corrected model gained seven layouts and lost four, a net +2.34 percentage points (95% paired bootstrap interval −2.34 to +7.81, exact $p=0.549$). The test leaves the effect of teaching uncertain at this yield. A standard LeRobot export of the corrected two-layer model reproduced both native query tensors and all 160 six-channel commands on layout 72005. [Independent paired outcomes](evidence/native-decoder-study.json) · [Export verification](evidence/native-mlp-export-verification.json)

Sending the stock two-layer learner back to its 24 original missed homes recovered **5/24** from home after the correction round. The initial learner and equal-budget old-data replay both picked **0/24**. On the same 16 older retention layouts all three scored 0/16. On revisited layout 63002 the uncorrected learner achieved zero lift and the corrected learner lifted 51.6 mm with a 0.4-second hold. [Replayed original miss](evidence/native-mlp-revisit.mp4) · [Revisit and retention audit](../training/revisit_native_misses.py)

## Follow-up comparisons

| Frozen policy family | Held-out layouts | Before the correction round | After the correction round | Continued old-data replay |
| --- | ---: | ---: | ---: | ---: |
| Native four-step solver, output projection | 64 | 2 | 1 | 1 |
| Native one-step solver, both decoder layers, discovery | 64 | 1 | 6 | 1 |
| Same frozen two-layer weights, confirmation | 128 | 5 | 8 | 5 |
| Native cross-attention and decoder, lower learning rates | 64 | 0 | 0 | 2 |
| Native higher-resolution crop and phase-specific decoder | 64 | 0 | 0 | 0 |
| Eight existing native visual attention heads and motor decoder | 64 | 5 | 4 | 5 |
| Native vision-position gradients, attention and decoder | 64 | 10 | 12 | 10 |
| Native receding-horizon feedback, eight knots per observation | 64 | 1 | 0 | 1 |
| Added camera-grid values in one attention head | 64 | 44 | 52 | 40 |
| Stock learned attention with protected channels and constant normalization | 64 | 5 | 23 | 6 |
| Stock mass-normalized attention | 64 | 25 | 44 | 20 |
| Same frozen mass-normalized weights, confirmation | 64 | 28 | 50 | 25 |
| Initial three-feature visual connection | 64 | 6 | 8 | 7 |
| Workcell visual connection, 60 initial training homes | 64 | 61 | 57 | 60 |
| Workcell visual connection, eight initial motor homes | 64 | 27 | 55 | 29 |
| Native final projection, third round | 128 | 6 | 1 | 2 |
| Native final projection, physically selected third round | 128 | 6 | 4 | 2 |

The larger native final-layer study acquired 127 misses in 128 attempts. A teacher produced 126 verified exact-state takeovers. The before and after snapshots each picked 2/16 older retention layouts. Its high-volume correction round reduced held-out pick yield. In the workcell study the first checkpoint picked 102/112 acquisition homes and the teacher recovered all ten misses. On fresh homes the first cohort went from 30/32 to 27/32 and the repeat went from 31/32 to 30/32. Relative to the initial model, one layout gained a pick and five lost one. The visually conditioned model demonstrated high baseline competence on this task. Its correction round reduced measured yield. [Cohorts, acquisition counts and paired tests](evidence/native-decoder-study.json)

With eight starting motor demonstrations, the visually conditioned learner missed 65 of 112 acquisition layouts. All 65 takeovers passed at the actual four-tick action clock. Fresh picks rose from 14/32 to 29/32 and from 13/32 to 26/32. The replay-only control picked 14/32 and 15/32. Against the original model the corrected model gained 32 layouts and lost four (paired difference +43.75 percentage points, 95% interval +28.1 to +57.8, exact $p=0.00000194$). Against replay it gained 30 and lost four (+40.625 points, 95% interval +26.6 to +54.7). The model used the same previously trained patch perception in both rounds. On the first gained layout the lift rose from 3.9 to 50.0 mm. [Teacher-off replay](evidence/native-few-pick.mp4) · [Scores and raw-trace audit](evidence/native-decoder-study.json)

A fresh-label control drew 65 of the same 112 acquisition homes uniformly with seed 90831. The sample included 37 original misses and 28 original successes. Both curricula added 195 motor-training windows and 5,720 supervised action knots. All 65 uniform takeovers passed the four-tick physical gate. Uniform labeling yielded 27/32 and 28/32, also **55/64** overall. Relative to uniform labeling, failure selection gained eight layouts and lost eight (net zero, paired 95% interval −12.5 to +12.5 points). New verified training data improved yield substantially over old-data replay in this experiment. Selecting only failures gave the same measured yield as uniformly selecting fresh homes. [Uniform-control protocol](../training/native_uniform_control.json) · [Paired audit](evidence/native-decoder-study.json)

A follow-up used the same 54 native misses to update the visual key and a low-rank portion of the native value projection. Its centroid prediction was the ratio $\mu=\sum_i p_i s_i \phi_i/\sum_i p_i s_i$. Differentiation gives $\partial\mu/\partial\ell_i=p_i s_i(\phi_i-\mu)/\sum_j p_j s_j$, where $\ell_i$ is the key logit. We minimized position and moment error, with a penalty on divergence from the earlier attention distribution. On the 24 reserved images, mean error reached 2.39 pixels using new lessons and 2.61 pixels using old-data replay. Both exceeded the predeclared 2.16-pixel threshold for another robot trial. These are camera results only. [Joint calibration program](../training/native_joint_calibration.py) · [Decision rule](../training/native_joint_calibration_protocol.json) · [Weights and validation traces](https://github.com/adityasolanki24/so101-failure-recovery/releases/download/native-decoder-studies-v2/native-joint-study.zip)

## Reproducing the comparison

The public parent release reconstructs the 12,576,215,312-byte V3 weights from the pinned public SO-101 model. Its numbered updates and saved runtime total 4.14 GB. The restore script verifies each asset, rebuilds the original safetensors file and checks its complete SHA-256 before installing the checkpoint. Rebuilding the two-layer corrected model from this reconstructed parent reproduced both native query tensors and all 160 applied six-joint commands on layout 72005. Use Python 3.12 and the project’s LeRobot environment. The first command downloads the two upstream models. [V3 differences and processors](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-v3-parent) · [Pinned SO-101 source](https://huggingface.co/hqfang/groot-so100_101/tree/f5e17af8948a647e4c23186a27927bf73d6d784e) · [Verified reconstruction](https://github.com/adityasolanki24/so101-failure-recovery/releases/download/native-v3-parent/native-parent-export-verification.json)

~~~sh
python training/prepare_groot_base.py models
gh release download native-v3-parent --repo adityasolanki24/so101-failure-recovery --dir v3-release
python training/restore_native_parent.py models/groot-so101-2cam v3-release models/v3
export V3="$PWD/models/v3"
~~~

Built on NVIDIA Cosmos. The model release includes the NVIDIA attribution notice and the upstream agreement. [Model notice](../training/NOTICE.txt) · [NVIDIA Open Model License](../training/NVIDIA-Open-Model-License.pdf)

The first release contains the four 16-layout pilot comparisons, all 56 home-start demonstrations, both selected native weight deltas, acquisition snapshots, teacher corrections and test commands. Computing the paired counts uses Python and NumPy. Running the policies also requires the matching V3 base weights, its native LeRobot processor, CUDA and the pinned simulator. Use the commands below from the repository root after unpacking the archives. [Download the native clock experiment](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-clock-v1) · [Archive hashes](evidence/native-clock-archives.json) · [Environment and simulator](reproduction.md)

~~~sh
python training/compare_native_decoders.py comparison.json clock-study
python training/package_native_decoder.py "$V3" clock-study/weights/round2.pt exported-clock
PYTHONPATH="training:teacher:src:$PYTHONPATH" python training/verify_native_export.py exported-clock clock-study/test/round2 export-replay.json
~~~

The one-step deployment uses the stored crop, fixed noise and knot timing. These settings accompany the exported LeRobot weights in `decoder_training.json`. Reloading the exported clock checkpoint reproduced both native query tensors and all 161 applied six-joint commands on layout 72007. The replay again lifted the block 48.1 mm and passed the hold gate. [Export verification](evidence/native-export-verification.json)

To run the corrected mass-normalized stock model, unpack its study archive and merge the native parameter changes into the reconstructed V3 weights. The evaluator and verifier use the original two-camera processor, a fixed workcell crop, a 384-pixel short edge, one solver step and deterministic latent noise. The arm executes four interpolated 30 Hz ticks per predicted knot. The first image update occurs after eight knots. Keep these settings when reproducing a recorded pick.

~~~sh
gh release download native-decoder-studies-v2 --repo adityasolanki24/so101-failure-recovery --pattern native-mass-study.zip
python -m zipfile -e native-mass-study.zip .
export PYTHONPATH="training:teacher:src:$PYTHONPATH"
python training/package_native_decoder.py "$V3" mass-study/round2.pt exported-mass
python training/verify_native_export.py exported-mass mass-study/mass_test/round2 export-replay.json --before mass-study/mass_test/round1
~~~

On the first newly successful test layout, the exported model reproduced both native queries and all 158 applied commands. The block lifted 50.8 mm and passed the hold gate. [Stock export verification](evidence/native-mass-export-verification.json) · [Matched replay](evidence/native-mass-pick.mp4)

To audit the counts and controls with Python and NumPy, unpack the four mass-normalized study archives into the same directory and run the comparison below from the repository root. The audit checks the hashes of saved actions and frozen weight updates, matched initial physics and camera states, and the number and lengths of training windows. It also checks that the confirmation used the same checkpoints and deployment settings. [Checkpoints and raw trials](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-decoder-studies-v2) · [Asset hashes](evidence/native-decoder-archives.json)

~~~sh
gh release download native-decoder-studies-v2 --repo adityasolanki24/so101-failure-recovery --pattern 'native-mass-*.zip' --dir mass-archives
for archive in mass-archives/*.zip; do python -m zipfile -e "$archive" mass-audit; done
python training/compare_native_decoders.py mass-comparison.json mass-audit/mass-study mass-audit/mass-confirm --mass-random mass-audit/mass-random --transfers mass-audit/mass-transfer
~~~

The follow-up release also includes 192 independent teacher trajectories, original home-state arrays, native decoder snapshots and action traces for the earlier studies. Each archive unpacks to its named directory.
