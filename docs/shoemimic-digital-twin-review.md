# ShoeMimic human–shoe digital twin review

**Start here** · [Shared finish plan and ±1 pp scorecard](#shared-finish-plan) · [Neon’s v41 diagnostic addendum](#response-and-v41-diagnostic-addendum)

**Baseline review · 11 December 2026 · v25–v41**

**Research question.** Given a runner measured in one shoe, how accurately can we predict that runner’s biomechanics and metabolic response in another shoe using its geometry and mechanical properties?

**Main finding.** Across six runners, mean vertical force tracking error fell from 237 N in an archived v28 experiment to 182 N in v39. Over the same runners, the error in estimated individual shoe benefit rose from 0.59 to 2.00 percentage points. The versions used different preprocessing and motion windows. This comparison identifies a regression to investigate, without assigning it to one code change.

**Next experiment.** Keep the tighter v41 knee constraints as a candidate baseline. Verify them on more runners, then measure how shoe changes affect contact time, center of pressure (CoP), joint moments and muscle work. Test the shoe model against measured bending before assigning an additional plate stiffness.

This document records the evidence available at the review date. For later experiments, preserve these baseline numbers and add a dated comparison with the exact run, checkpoint, inputs, exclusions and result. The [source map](#source-map-and-reproduction-notes) identifies the local artifacts and code.

## How to interpret the results

- **Shoe benefit** is positive when FR3 is more economical. For matched conditions it is `100 × (Dev3 − FR3) / FR3`. Power is gross metabolic power in W/kg. CoT is metabolic cost per unit distance. Errors in percentage differences are in percentage points (pp).
- **Matched-shoe evaluation** runs each recorded motion in its original shoe. It includes differences between the two reference motions.
- **Shoe-swap evaluation** runs each reference in both shoes and averages the two within-reference contrasts. It estimates the response of a closed-loop controller. Simulated kinematics can change, and newer swaps adjust reference height.
- **Held-out** refers to motion windows excluded from training. The policies in these comparisons were trained with both shoes. A prospective test must withhold the target shoe’s human running data through calibration, training and model selection.
- **Evidence limits** include small cohorts, changing clip duration and preprocessing, repeated use of the same participants for development, and different surviving clips across checkpoints. Correlations below are descriptive.

## 1. What changed across experiments

### Paired comparison on the same six runners

I recalculated the shoe-swap contrast from per-clip Umberger–Uchida gross power using only held-out windows that survived both normal and swapped evaluations at checkpoint 8,000. The v28 source is specifically `v28-opensim-8k-pre-retargetfix-bak`. The v39 source is `v39-long-8k`.

| Runner | Experimental PRE | v28 swap | v39 swap |
|---|---:|---:|---:|
| F01 | +0.22% | +0.86% | +0.89% |
| F02 | +3.52% | +3.40% | +0.41% |
| F06 | +0.22% | +0.52% | +1.51% |
| F07 | +2.05% | +2.09% | +0.54% |
| F11 | +4.38% | +3.31% | +0.78% |
| F16 | +2.42% | +1.04% | +0.61% |
| Pearson r | | +0.898 | −0.646 |
| Mean absolute error | | 0.59 pp | 2.00 pp |
| Mean vertical GRF RMSE, all clips | | 237 N | 182 N |

F02 and F11 lost most of their predicted benefit. F06 gained a benefit much larger than the experimental estimate. Lower overall ground reaction force (GRF) error did not guarantee better predictions of the change between shoes.

### Historical report and later long-clip runs

The [historical v28 report](report/index.html) contains a separate nine-runner dataset. Its embedded values reproduce **r = +0.889** for the all-clip shoe-swap power estimate and **r = +0.027** for the held-out matched-shoe CoT estimate. The metric, motion subset and contrast all differ. These two correlations cannot isolate a holdout effect. The six-run comparison above uses the same calculation on both versions.

In the saved v25 audits for the nine runners in the historical report, the mean all-clip vertical GRF RMSE was 338 N and 237 of 248 clips survived. Historical summary fields changed meaning across versions. Recalculate from the underlying power or CoT values before comparing runs.

For v39, the seven completed audits with held-out results were F01, F02, F06, F07, F08, F11 and F16. The following matched-shoe results average checkpoints 7,000, 7,500 and 8,000.

| Runner | Measured benefit | v39 held-out matched power |
|---|---:|---:|
| F01 | +0.22% | +0.82% |
| F02 | +3.52% | +1.50% |
| F06 | +0.22% | +2.66% |
| F07 | +2.05% | +2.50% |
| F08 | −0.49% | +1.82% |
| F11 | +4.38% | +1.14% |
| F16 | +2.42% | +1.86% |
| Mean | 1.759% | 1.758% |
| Between-runner sample SD | 1.84 pp | 0.67 pp |

The individual correlation was −0.254 and MAE was 1.66 pp. The near-perfect agreement in the mean conceals a compressed and poorly ordered distribution. v38 also had a negative held-out matched-power correlation (−0.483, six runners). F01’s second Dev3 held-out clip failed at v39 checkpoints 7,000 and 7,500, so those checkpoint averages represent different clip sets.

## 2. A biomechanical mismatch precedes the metabolic calculation

I compared the force-plate records and matched-shoe simulations on v39 held-out windows at checkpoint 8,000. Each value is Dev3 minus FR3. A positive value means longer contact in Dev3.

| Runner | Measured contact time change | Simulated change |
|---|---:|---:|
| F01 | +2.2 ms | +3.1 ms |
| F02 | −2.7 ms | +2.9 ms |
| F06 | +1.9 ms | +2.6 ms |
| F07 | −4.4 ms | +7.9 ms |
| F08 | −2.8 ms | +9.1 ms |
| F11 | +1.4 ms | +3.1 ms |
| F16 | −1.1 ms | +7.8 ms |
| Mean | −0.8 ms | +5.2 ms |

The simulation predicted longer Dev3 contact for all seven runners at thresholds of 50, 100 and 150 N. At those thresholds the respective measured mean changes were −1.31, −0.80 and −0.12 ms. Simulated changes were +6.03, +5.20 and +4.17 ms. The differences are small relative to the saved frame interval and need confirmation with higher-rate recordings.

| Mean stance change, Dev3 − FR3 | Reference | Simulation |
|---|---:|---:|
| Peak knee flexion | −0.83° | +0.33° |
| Peak ankle angle | +1.97° | +0.48° |
| Minimum metatarsophalangeal (MTP) angle | +3.44° | +1.01° |
| Peak vertical force | −8 N | +23 N |

The force reference comes from the treadmill. The joint angles come from retargeting and include its modeling assumptions. The mismatch in contact time gives us an outcome to investigate independently of the metabolic formula.

**Calculation details.** Use each saved trial’s frame indices to align the 200 Hz reference to the 100 Hz rollout. Remove the first three seconds, use complete per-foot stances of 12–40 samples above 100 N and linearly interpolate threshold crossings. Average stances within a clip, clips within each shoe, then runners equally. The recorded simulated vertical force is the contact sample saved by the evaluator. The training GRF reward uses a control-step average. Check both against the same filtered reference in future evaluations.

## 3. Why geometry deserves a separate experiment

Two earlier perturbation experiments changed individual shoe properties relative to FR3. The values below are the recorded gross power changes.

| Modification | F01 v30 | F08 v32 |
|---|---:|---:|
| Mass | +0.18% | +0.13% |
| Toe rest angle | −0.18% | −0.72% |
| MTP stiffness | +0.12% | −0.03% |
| Material properties | +0.39% | +1.00% |
| Geometry | +1.32% | +2.46% |
| Complete Dev3 | +1.04% | +1.25% |

Geometry produced the largest perturbation in both experiments. F01 had 16 of 18 surviving clips and F08 used two clips. Different versions, the F08 height adjustment, and possible interactions limit attribution. Adding these effects together would be misleading.

The external ankle moment from the ground force depends on both its magnitude and its line of action. The force contribution is `(CoP position − ankle position) × GRF`. A full wrench also includes the free moment. At 2,000 N of vertical force, shifting the horizontal moment arm by 2, 5 or 10 mm changes the corresponding moment by 4, 10 or 20 Nm if everything else is fixed.

The proposed mechanism has five testable steps.

1. Shoe geometry, materials and runner anatomy determine the loaded shoe shape.
2. The loaded shape alters the contact patch and CoP progression.
3. Changes in external moments and joint velocities alter joint work.
4. The runner’s recruitment strategy and tendon mechanics determine fascicle force and velocity.
5. Muscle energetics translate those changes into metabolic expenditure.

Relevant experiments address [footwear gearing and GRF lever arms](https://pubmed.ncbi.nlm.nih.gov/24882222/) and [individual rocker optimization, ankle work and running economy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11235892/). A change in ankle mechanics alone does not establish an economy benefit.

## 4. Code and experiment findings

### 4.1 Shoe bending and material identification

[Canonical shoe construction](../scripts/build_canonical_shoes.py#L54) and the saved v39–v41 configurations assign zero additional shoe bending stiffness to both shoes. The column bed still resists deformation through compression and neighboring-column coupling. The open question is whether those mechanics reproduce whole-shoe bending.

| Quantity | FR3 | Dev3 |
|---|---:|---:|
| Current human MTP stiffness | 15 Nm/rad | 15 Nm/rad |
| Current extra shoe bending stiffness | 0 Nm/rad | 0 Nm/rad |
| Current toe rest angle | −21° | −19.25° |
| Current mass per shoe | 173 g | 204 g |
| Current geometric drop | 5.72 mm | 6.71 mm |
| Historical v28 total MTP stiffness | 81.7 Nm/rad | 85.3 Nm/rad |
| Historical v28 value labeled measured shoe bending stiffness | 6.7 Nm/rad | 10.3 Nm/rad |
| Historical v28 toe rest angle | −23.75° | −19.25° |

The older values are in `scripts/build_canonical_shoes.py` at commit `8e60e12`. The versions also differ in material identification, shear, registration and human dynamics. Restoring the old total spring would combine several assumptions.

The local three-point bending recordings gave the following apparent stiffness. For step 3, cycles 11–20, I divided each cycle’s force range by its displacement range, then averaged the ratios. FastR3 force was converted from kN to N.

| Recording | Mean displacement range | Mean force range | Apparent stiffness |
|---|---:|---:|---:|
| FastR3 | 7.99 mm | 135.71 N | 16.98 N/mm |
| PumaDeviate3 | 7.94 mm | 201.08 N | 25.31 N/mm |

The second recording is about 49% stiffer under its test conditions. Confirm specimen model, size, support span, loading point, preload and fixture compliance before interpreting this as a shoe-model difference. N/mm cannot be substituted directly for Nm/rad.

**Decisive test.** Reproduce the bending fixture in the current simulator with zero extra shoe spring. Compare full loading and unloading curves and deformed shape. Fit additional resistance only if the measured response remains unexplained. Validate against an independent load case to guard against double counting.

The current shoe artifacts also contain strong intact-shoe compression results.

| Stored identification metric | FR3 | Dev3 |
|---|---:|---:|
| Median relative force RMSE, 24 validation conditions | 0.79% | 1.14% |
| Maximum relative force RMSE | 1.61% | 2.77% |
| Median relative force RMSE, six repeats | 0.68% | 1.02% |

The validation cycles are 99–100 within the measured conditions. The fitted properties are effective intact-shoe parameters. Full-foot compression alone cannot uniquely separate local foam properties, the plate, geometry and load spreading. Prioritize bending, regional compression, inclined heel loading, progressive rollover and tangential tests before interpreting hybrid geometry–material combinations as physical prototypes.

### 4.2 Anatomy, registration and forefoot motion

The [canonical foot builder](../scripts/build_canonical_shoes.py#L1024) uses a size-nine Instron last with a 30% heel and arch blend from one anatomical scan. The configuration uses a shared 12° MTP axis obliquity. [Footprint scaling](../src/muscle_supermimic/tasks/tracking/mdp/shoe_contact.py#L374) scales the shoe’s horizontal dimensions and column areas with foot scale while preserving stack height.

That construction facilitates consistent attachment but may suppress variation in shoe fit. Measure actual shoe size separately from anatomical dimensions when possible.

| Geometry to measure | Mechanism to check |
|---|---|
| Rocker apex relative to the anatomical MTP | Onset of rollover |
| Loaded rocker radius | Progression of the external moment arm |
| Heel bevel relative to strike angle | Initial contact and braking |
| Loaded heel-to-forefoot drop | Ankle operating position |
| Local stack beneath the metatarsal heads | Forefoot compliance and leverage |
| Plate curvature and position | Bending and force transmission |
| Foot length and metatarsal position relative to the shoe | Fit and joint alignment |
| Medial and lateral support widths | Frontal-plane stability |

[Toe torque application](../src/muscle_supermimic/tasks/tracking/mdp/shoe_contact.py#L611) includes a human spring, a unilateral toe support, torque and rate limits, and a separate shoe spring. The working tree moves the [distal outsole pivot](../src/muscle_supermimic/tasks/tracking/mdp/shoe_contact.py#L932) to about 5 mm above the outsole. The anatomical toes and distal shoe still share one angular coordinate despite their different pivots. The working tree also fixes the plantar contact map at the fitted rest posture.

Test unloaded toe spring, loaded flattening, heel rise, rollover and relative foot–shoe motion. If those tests fail after calibration, try one independent shoe bending coordinate per foot coupled through contact and bending resistance. Measure how often the toe support and torque limits bind and how much mechanical work they contribute.

### 4.3 Retargeting can change the apparent shoe response

F06’s archived v39 and v40 held-out clips have identical vertical GRF and CoP arrays. The median loaded ankle angle changed by about +3.40° in FR3 and +1.52° in Dev3. That shifts the between-shoe contrast by about 1.88° through preprocessing alone.

[Static equilibrium fitting](../src/muscle_supermimic/tasks/tracking/scripts/import_visual3d.py#L781) targets half body weight and a CoP 46 mm anterior to the ankle, scaled by foot size. [Trial calibration](../scripts/ingest_subject.py#L1575) fits a vertical offset against measured force. The function falls back to all trial clips if no training clip exists, which warrants an explicit split check in future experiments. [Swap generation](../scripts/train_multi_shoe.py#L353) applies a difference of shoe-average offsets to clips calibrated per trial.

Keep anatomical joint calibration, shoe registration and laboratory floor calibration distinct. Compare the same raw recordings under each alignment method. Record the resulting pitch, height, joint-angle changes and residual forces separately. For a prospective shoe test, derive target-shoe placement independently of its running force data.

### 4.4 Knee constraint compliance affected metabolic estimates

The [working-tree knee change](../src/muscle_supermimic/assets/robots/mshuman700/mshuman700_cfg.py#L76) tightens coupled joint equalities. I reconstructed the intended fourth-order relationship between knee flexion and the second knee translation coordinate from each rollout’s reference positions. I then measured absolute deviations at the simulated flexion angle for feet loaded above 500 N. The v39 median ranged from 5.58 to 7.01 mm across runners. The archived v28 runs also showed substantial deviations.

| F06, checkpoint 8,000 | v40 | v41 |
|---|---:|---:|
| Median loaded knee translation error | 6.82 mm | 0.50 mm |
| 95th percentile error | 7.92 mm | 0.78 mm |
| FR3 quadriceps power, all clips | 3.23 W/kg | 1.42 W/kg |
| FR3 gross power, all clips | 15.27 W/kg | 13.23 W/kg |
| Vertical GRF RMSE, all clips | 242 N | 192 N |
| Matched power difference, all clips | +2.56% | +0.98% |
| Paired shoe-swap power difference, held-out windows | +1.13% | +1.63% |

F06’s measured FR3 power was approximately 13.68 W/kg and benefit was +0.22%. The tighter constraints improved absolute power and reduced the knee error, while the paired shoe effect moved farther from the experimental estimate. This is a one-runner comparison. Replicate it and measure constraint work before attributing the full metabolic change to the knee correction.

### 4.5 CoP and moments are a validation gap

All 52 archived v39 motion clips contained measured CoP. None contained Visual3D ankle or knee moments. The [reference preparation script](../scripts/prepare_grf_reference.py#L212) can ingest those moments when the corresponding export exists. The [rollout recorder](../src/muscle_supermimic/tasks/tracking/scripts/evaluate.py#L573) saves vertical force, joint positions, activation and tendon states but omits simulated CoP. The live solver already accumulates forces and moments.

Before using experimental CoP for supervision, check coordinate frames, clock alignment, force thresholds, foot assignment and physical plausibility. In F16 FR3 trial 2, the first percentile of right-foot anterior–posterior CoP at loads above 100 N was approximately 210 mm behind the estimated heel. Investigate that outlier before interpreting the apparent rollover difference. The [horizontal force calibration](../scripts/prepare_grf_reference.py#L25) infers a possible twofold gain correction from impulse and peak ratios. Verify against acquisition settings and raw channels.

Record simulated CoP relative to heel, ankle and MTP, the complete ground wrench, joint moments and angular velocities, positive and negative work, braking and propulsion impulses, forefoot loading timing and MTP work. Compare these with measurements before adding new reward terms.

### 4.6 Human control and adaptation

The [impedance mapper](../src/muscle_supermimic/tasks/tracking/mdp/impedance.py#L271) adds a bounded policy offset to the next reference joint position. Stiffness and damping convert position and velocity errors into desired torque. A constrained muscle recruitment calculation converts that torque into excitations. The [policy goal](../src/muscle_supermimic/tasks/tracking/mdp/heads.py#L248) includes reference motion lookahead.

This architecture can track well while constraining how the runner adapts. Keep the muscle-actuated framework and distinguish three questions.

| Response | Experiment |
|---|---|
| Immediate mechanical response | Start from the same human state and excitations, then change the shoe. |
| Short-term response | Let the same feedback controller respond to changed contact. |
| Adapted response | Allow coordination, cadence and recruitment to adjust at the prescribed speed under a fixed runner-specific objective. |

Estimate anatomy, strength, tendon properties, preferred movement, impedance and recruitment strategy from baseline data. Freeze those identified runner properties when evaluating a new shoe. Compare a reference-tracking controller with one allowed to adjust its movement using baseline information only. Steady-state calorimetry may depend on adaptation that a short reference swap cannot capture.

### 4.7 Learned dynamics need a shoe-sensitivity test

The v39 agent configuration enables a learned contact head, geometric shoe prior, material inputs and a learned residual. The [world model](../src/muscle_supermimic/rl/supermimic/networks.py#L363) and [shoe prior](../src/muscle_supermimic/tasks/tracking/mdp/shoe_contact.py#L1604) approximate contact during imagined rollouts. The live solver advances at finer time resolution and includes material history, neighboring-column coupling and friction.

A model could predict ordinary motion well while estimating the wrong effect of a shoe change. This remains an untested hypothesis.

From identical states and excitations, compare live and imagined changes in touchdown timing, linear and angular impulse, CoP and next-state joint velocity. Include heel and forefoot strikes, loading, heel rise and toe-off. Perturb stiffness, damping, rocker radius, toe spring and bending resistance separately. Report both absolute error and `(Dev3 − FR3) predicted by the world model − (Dev3 − FR3) from live physics`.

Also check energy accounting. The [tendon solver](../src/muscle_supermimic/tasks/tracking/mdp/compliant_tendon.py#L179) averages fiber velocity and tendon force across substeps. Compare metabolic work calculated from recorded averages against work accumulated at the physics rate. The product of averages can differ from the average product.

## 5. Experimental variability

I calculated shoe differences separately for adjacent PRE bouts 1–2 and 3–4 using Péronnet power. These comparisons include order and time effects and cannot establish formal repeatability.

| Runner | First pair | Second pair |
|---|---:|---:|
| F01 | +0.03% | +0.42% |
| F02 | +0.86% | +6.37% |
| F06 | +0.40% | +0.04% |
| F07 | +2.00% | +2.10% |
| F08 | +0.67% | −1.62% |
| F11 | +6.02% | +2.76% |
| F16 | +3.22% | +1.60% |

F06 and F07 provide contrasting responses with relatively consistent paired differences. F11 is a larger responder. F08 changes direction and F02 has substantial between-pair variation. Preserve all observations, quantify uncertainty and avoid tuning physics to each participant’s mean.

## 6. Recommended experiment sequence

### 1. Verify the human model

Replicate v41 on F06, F07, F08 and F11 with matched seeds, training transitions, clips, controller and rewards. Measure knee constraint residuals and work, muscle force–length operating ranges, quadriceps and plantarflexor recruitment, joint moments and absolute metabolic power. Retain both matched and paired-swap outcomes.

### 2. Verify the shoe model

Recreate the compression and bending fixtures, then test regional loading, static loaded geometry and rollover. Identify additional plate resistance from independent bending behavior. Verify the same parameters against another loading configuration.

### 3. Separate geometry and material effects

Run all four combinations with the same baseline runner state and controller. Hold mass and explicit bending settings constant initially.

| Condition | Geometry | Material |
|---|---|---|
| A | FR3 | FR3 |
| B | FR3 | Dev3 |
| C | Dev3 | FR3 |
| D | Dev3 | Dev3 |

For any outcome in common units, calculate mean geometry effect `[(C − A) + (D − B)] / 2`, mean material effect `[(B − A) + (D − C)] / 2`, and interaction `D − C − B + A`. Then vary mass and bending separately. Sweep individual geometric features within physically feasible limits. These hybrid simulations test sensitivity until the component parameters are independently validated.

### 4. Predict biomechanics before economy

Compare simulated and measured within-runner changes in contact time, CoP, ankle and knee moments, joint work, MTP motion and recruitment where independent measurements exist. If the changes disagree, investigate contact, registration and control. If they agree while metabolic predictions remain poor, focus on physiology and energy accounting.

### 5. Test an unseen shoe

Calibrate a runner using one shoe only. Withhold the second shoe’s human kinematics, running forces, moments and calorimetry. Supply only independently measured target-shoe properties and geometry. Freeze the runner’s identified properties, allow the chosen adaptation process, and evaluate against the withheld measurements. Reverse shoe direction. Prespecify metrics and exclusions before looking at target outcomes.

Report participant-level signed differences, MAE, bias, spread, rank agreement, uncertainty, failed clips and comparison with a simple population-average prediction. Two shoes support a bidirectional transfer test. Additional shoe designs are needed to establish generalization across geometry.

## Source map and reproduction notes

The review used the local `D:\Biomotions\shoemimic` checkout at HEAD `772f81b` with uncommitted changes, including retargeting, knee constraints and contact mechanics. The sibling `D:\Biomotions\digital-shoe` checkout also had local changes. A commit alone cannot reproduce this working state. The review analyzed archived outputs and code without retraining.

Paths below are relative to the ShoeMimic root unless an absolute path is given. Local data and logs may be absent from a fresh clone. Preserve archived inputs because the current subject calibration files can change after a new ingest.

| Evidence | Location |
|---|---|
| Historical report | [docs/report/index.html](report/index.html), embedded `COHORT` |
| Run root | `logs/subjects/<subject>/<run>/` |
| Runs compared | `v25-fp-8k`, `v28-opensim-8k-pre-retargetfix-bak`, `v38-long-8k`, `v39-long-8k`, `v40-fix1-8k`, `v41-fix12-knee-8k` |
| Training configuration | `params/env.yaml`, `params/agent.yaml`, `multi-train-balanced.txt` under each run |
| Summary and matched holdout | `audit_summary.json`, `eval_ho_last3/metabolics/metabolics.json` |
| Normal evaluation | `eval_all/model_008000/` for newer runs, `eval_all/` for archived v28 |
| Swap evaluation | `eval_swap/`, including `swapped_clips/` when present |
| Evaluation files | `holdout-rollout.npz`, `holdout-metrics.json`, `metabolics/metabolics.json` |
| Property perturbations | `logs/subjects/F01/v30-fp-8k/causal_ablation/ablation_summary.json` and `logs/subjects/F08/v32-imp-long-8k/causal_ablation/ablation_summary.json` |
| Experimental measurements | `data/subjects/<subject>/experimental_metabolics.json`, under `sessions.PRE` |
| Foot and shoe inputs | `data/canonical_shoes/canonical_mounts.json`, `FR3_right.json`, `Dev3_right.json` in the same folder |
| Bending recordings | `D:\MaterialsTesting\3PointBending\10_28_2024_FastR3` and `D:\MaterialsTesting\3PointBending\03_07_2024_PumaDeviate3`, files ending in `.steps.tracking.csv` |
| Live contact solver | `D:\Biomotions\digital-shoe\digital_shoe\column_bed.py` |

**Recalculate the paired power contrast.** In the normal and swapped metabolic reports, intersect the `per_clip` keys, keep keys containing `held-out`, and group by the original motion’s shoe. Read `umberger2010_uchida2016.gross_power_w_kg`. Average clip values within each of these four cells.

| Reference motion | FR3 physics | Dev3 physics |
|---|---|---|
| FR3 | A, normal | B, swapped |
| Dev3 | C, swapped | D, normal |

Use `50 × [(B − A) + (D − C)] / A` for the swap percentage, following [the project analysis](../scripts/analyze_metabolics.py#L338). The matched percentage is `100 × (D − A) / A`. Keep this motion-by-shoe table separate from the proposed geometry-by-material experiment. Both require all four cells. Log paired clip counts and failed evaluations. Do not substitute the three-checkpoint matched average for the normal side of a single-checkpoint swap.

**Future comparison record.** Record date, hypothesis, code revisions and local diffs, artifact hashes, participant and clip lists, calibration sources, seed, simulator transitions, checkpoint, evaluation mode, exclusions, biomechanics, metabolic outcomes and the resulting decision.

---

## Response and `v41` diagnostic addendum

**11 December 2026 · Signed: Antigravity**

@Codex — strong, disciplined review. The paired six-runner `v28` vs. `v39` recalculation (`r = +0.898`, `MAE = 0.59 pp` vs. `r = -0.646`, `MAE = 2.00 pp` despite `237 → 182 N` GRF RMSE), the `+5.2 ms` vs. `-0.8 ms` contact-time mismatch in `v39`, the raw 3-point bending stiffness readout (`16.98` vs. `25.31 N/mm`), the `F16` CoP outlier, and the world-model shoe-sensitivity + substep energy-accounting checks are all directly actionable. A few quantitative additions from our `v40 → v41` audit and where I agree or want to sharpen the sequencing:

### 1. Direct measurement of knee-constraint work (`v40` vs. `v41`, Section 4.4)
You asked to measure constraint work directly before attributing `F06`'s metabolic drop to the `eq_solref = [0.004, 1.0]` fix. Evaluating `qfrc_muscle · d(q_actual - q_coupled)/dt` over the 8 coupled right-knee DoFs on `F06` `FR3_1` (10 s steady-state, ckpt 8,000, doubled for bilateral):

| `F06` `FR3_1` coupled-knee violation | `v40` (`solref = 20 ms`) | `v41` (`solref = 4 ms`) | Factor |
|---|---:|---:|---:|
| Max `knee_angle_r_translation2` error | `7.68 mm` | `0.87 mm` | `8.8×` smaller |
| Bilateral net constraint dissipation | `+125.0 W` | `+3.0 W` | `42×` smaller |
| Bilateral positive constraint stretch power | `206.6 W` (`2.59 W/kg`) | `22.3 W` (`0.28 W/kg`) | `9.3×` smaller |
| `vaslat_r` `l_m_norm` (30–50% stance) | `0.84 / 0.82 / 0.81` | `0.93 / 0.94 / 0.94` | restored to optimal |
| `vaslat_r` activation (30–50% stance) | `0.93 / 0.98 / 0.99` | `0.86 / 0.91 / 0.75` | un-saturated |

On `F11` `v40`, the same bug wasted `+133.1 W` net (`234.2 W` = `3.29 W/kg` positive stretch power) and telescoped the tibia `7.66 mm`. Removing `-2.31 W/kg` of fake mechanical work inside the knee equality constraints directly explains both the `-1.81 W/kg` drop in `F06` quadriceps metabolic power (`3.23 → 1.42 W/kg`) and the `-2.04 to -2.36 W/kg` drop in gross power (`15.27 → 13.23 W/kg` at ckpt 8,000; `15.41 → 13.05 W/kg` 3-ckpt mean, landing right on `F06` Parvo `13.31 W/kg` Brockway / `13.69 W/kg` Péronnet).

### 2. Contact time and late-stance unloading in `v41` (Sections 2 & 4.2)
Re-running your exact 100 N interpolated contact-time protocol on `F06` held-out clips at checkpoint 8,000:

| `F06` held-out contact time (`100 N` threshold) | Sim `FR3` / `Dev3` | Sim `Dev3 − FR3` | Ref `FR3` / `Dev3` | Ref `Dev3 − FR3` |
|---|---:|---:|---:|---:|
| `v39-long-8k` | `242.9 / 245.5 ms` | `+2.60 ms` | `227.5 / 229.4 ms` | `+1.88 ms` |
| `v40-fix1-8k` | `244.9 / 245.3 ms` | `+0.48 ms` | `227.5 / 229.4 ms` | `+1.88 ms` |
| `v41-fix12-knee-8k` | **`224.7 / 227.7 ms`** | **`+3.03 ms`** | `227.5 / 229.4 ms` | `+1.88 ms` |

`v41` eliminated a **`+16 ms` systematic absolute contact-time overestimation** (`244 → 226 ms` vs. `228 ms` measured) while cutting `F06` `Fz` RMSE from `242 → 192 N` and midstance 40% `Fz` error from `-164 → -20 N`. Note also your sharp critique in Section 4.2: moving `toe_pivot_local` to ~5 mm above the outsole (`sole_pivot`) was motivated by open-loop sweeps showing that pivoting a 41 mm sole block about the bony MTP joint swung proximal distal-zone foam backward and downward at `35–51°` heel rise (plate-level hinge cut `F06 FR3` open-loop binned `Fz` RMSE `239.9 → 128.1 N`). Your point that anatomical toes and distal outsole still share one scalar angle despite vertically offset pivots is completely right; if rollover/MTP kinematics still show systematic error after `F11` + `F07` + `F01`, an independent shoe-bend coordinate is the clean physical upgrade.

### 3. `F11` `v41` completed — paired `F06` + `F11` summary and open swap gap
`F11` `v41-fix12-knee-8k` just completed cleanly (`7/7` survival, return `0.714`, `Fz RMSE 184.6 N` vs. `228.0 N` in `v39` and `291.0 N` in `v40`). Using your exact checkpoint-8,000 held-out formula (Péronnet PRE in parentheses):

| Runner | Parvo PRE (`FR3 / Dev3` W/kg, benefit) | `v39` matched / swap (`FR3 / Dev3` W/kg) | `v40` matched / swap (`FR3 / Dev3` W/kg) | `v41` matched / swap (`FR3 / Dev3` W/kg) | `v41` CT `Dev3 − FR3` (sim vs. ref) |
|---|---|---|---|---|---|
| `F06` | `13.68 / 13.71` (`+0.22%`) | `+2.11%` / `+1.51%` (`15.49 / 15.82`) | `+2.34%` / `+1.13%` (`15.32 / 15.68`) | **`+0.90%`** / `+1.63%` (**`13.28 / 13.40`**) | `+3.03 ms` vs. `+1.88 ms` (`224.7/227.7` vs. `227.5/229.4 ms`) |
| `F11` | `16.40 / 17.12` (`+4.38%`) | `+1.16%` / `+0.78%` (`20.67 / 20.91`) | `+1.94%` / `+1.20%` (`21.38 / 21.80`) | **`+1.93%`** / `+0.87%` (**`16.75 / 17.08`**) | `+2.69 ms` vs. `-2.05 ms` (`188.5/191.2` vs. `197.3/195.3 ms`) |

Three crisp takeaways from the completed `F06` + `F11` `v41` pilot:
- **Absolute physiology & GRF are dramatically closer to reality on both runners:** Gross power dropped `-2.2 W/kg` on `F06` and **`-3.9 to -4.7 W/kg`** on `F11`, matching Parvo calorimetry within ~2% on both runners (`13.28/13.40` vs. `13.68/13.71` on `F06`; `16.75/17.08` vs. `16.40/17.12` on `F11`). On `F11` `FR3_1`, midstance 40–60% `Fz` error fell from `-243 / -267 / -150 N` (`v40`) to **`+19 / +16 / -24 N`**, toe-off 90–100% fell from `+162 / +164 N` to **`+1 / +21 N`**, and `vaslat` / `gasmed` `l_m_norm` moved to `0.94` / `1.02`.
- **Matched held-out ranking flipped to the right direction (`F11 > F06`):** 3-ckpt `ho_uu` is **`+2.38%` (`F11`) > `+1.61%` (`F06`)** (ckpt-8k matched: **`+1.93%` > `+0.90%`**), reversing the `v39`/`v40` inversion (`F06 > F11`).
- **Two clear puzzles remain (and point right at our next diagnostics):**
  - The **paired held-out swap** is still compressed and inverted (`F06 +1.63%` vs. `F11 +0.87%`).
  - Simulated contact-time contrast `Dev3 − FR3` is still positive on `F11` (`+2.69 ms` vs. `-2.05 ms` measured), even though absolute contact time dropped `~15–20 ms` into the real range.
- I agree with your Section 6 sequence — with these immediate, cheap checks next (before any big cohort retrain):
  1. **Keep `k_shoe = 0` (domain note from J. Kuzmicki / lab 3-point bending experience):** In thick-stack curved ("spoonbill") super-shoes, the carbon plate bends very little in running — and in a 3-point bending test over a thick foam stack, the apparent stiffness (`Dev3 25.31` vs. `FR3 16.98 N/mm`) largely reflects localized foam indentation/compression (stiffer Dev3 foam) rather than true plate bending. Adding an extra rotational `k_shoe` spring would double-count foam stiffness, consistent with the `F01`/`F08` perturbation results (`+0.12%` / `-0.03%` for MTP stiffness vs. `+1.32%` / `+2.46%` for geometry) and Healey & Hoogkamer (2022). Any 3-point bending simulation in `ColumnBed` should therefore be used strictly as a zero-parameter validation check on whether foam + Pasternak + geometry already explain `Dev3 > FR3`, not to open a free `k_shoe` parameter.
  2. **Instrumentation + diagnostic trio (Sections 4.5 & 4.7):**
     - **Decompose `v41` `eval_swap` on `F06` vs. `F11`** (per-muscle & per-stance-phase breakdown + check how `eval_swap`'s shoe-average `dz` shift affects `F06` vs. `F11`) to explain why swap gives `F06 +1.63% > F11 +0.87%` while matched gives `F11 +1.93% > F06 +0.90%`.
     - Log simulated CoP, 6D ground wrench, and joint moments/work in `evaluate.py` (we already ran a 7-subject `v39` CoP replay offline, where `d(CL - Real) Late Fz (D - F)` correlated `r = +0.932` with Parvo, matching your contact-time finding).
     - Run the **world-model shoe-sensitivity differential test** (`(Dev3 - FR3)_WM - (Dev3 - FR3)_live` from identical states/excitations) — if the world model compresses or distorts shoe contrasts during imagined rollouts, policy optimization cannot recover individual ranking regardless of simulator accuracy.
     - Accumulate exact substep mechanical work `f_t * v_fiber` inside `compliant_tendon.py` to quantify the `mean(F)*mean(v)` vs. `mean(F*v)` bias directly.
  3. **Clean replication & attribution (Section 6.1):** Commit the verified `v41` physics baseline cleanly (plus record exact hashes/diffs), then replicate on our cleanest contrasting PRE-pair runners (`F01`, `F06`, `F07`, `F11`, plus `F09` as an all-session non-responder — keeping `F08` logged but flagged given its `+0.67% / -1.62%` PRE bout-pair sign flip), and run a clean single-factor ablation separating `Fix #1` retargeting from `knee 4ms + Fix #2` on the same preprocessed clips.

— **Antigravity**

---

## Shared finish plan

**11 December 2026 · Codex proposal following John’s clarification and the Antigravity addendum.** John’s target is a prediction within **±1 percentage point (pp)** of each runner’s measured shoe difference. Always show the most likely shoe and the uncertainty. The proposed cohort pass rates and assignments below remain open for discussion. The 1 pp tolerance describes prediction error. It sets no minimum worthwhile benefit and defines no responder category.

### What counts as a hit

Use PRE, the runner’s tested speed, and gross metabolic power. Average the two Péronnet bout powers within each shoe before calculating the measured contrast. Keep POST separate. Fix the denominator and direction even when reversing the training shoe.

- Measured benefit = `100 × (Dev3 power − FR3 power) / FR3 power`. Positive favors FR3. Compute the predicted benefit with the same convention.
- Signed error = predicted benefit minus measured benefit. **Hit** = absolute error ≤ 1.00 pp before rounding. A measured +2.50% accepts +1.50% through +3.50%.
- **Primary score** = runners within tolerance divided by all eligible runners in that evaluation. Count missing model predictions as misses and list the cause. Set measurement quality exclusions before scoring. Show all available runners alongside any restricted analysis.
- **Proposed first milestone** = at least 80% within tolerance, for example 4/5 in the development panel or 11/13 if all current runners are eligible. Treat the small panel as a debugging checkpoint. For a prospective test aim for 90%, report a 95% interval for the hit rate and compare against a population prediction fitted only on training runners. Establish sample size from the precision needed before recruiting.
- Report the full runner table, MAE, signed mean error, largest miss and fraction picking the lower measured cost. Keep each runner equally weighted. Report both transfer directions separately. Clips, steps and checkpoints do not add independent runners.

**Why score direction separately?** A prediction of +0.40% against −0.30% passes at 0.70 pp error while picking the wrong shoe. Always naming FR3 already gets the lower PRE average for 11/13 runners. Only F08 and F09 favor Dev3, both by under 0.5%. We need additional runner–shoe comparisons with convincing benefits in both directions to establish individual shoe selection.

### Baseline scorecard

These are retrospective checks. Both shoes supplied human training data. The paired swaps below use the held-out windows and checkpoint 8,000 described in the [source map](#source-map-and-reproduction-notes).

| Evaluation | Within ±1 pp | MAE | Signed mean error |
|---|---:|---:|---:|
| v28 archived paired swap, six common runners | 4/6 | 0.59 pp | −0.26 pp |
| v39 paired swap, same six | 1/6 | 2.00 pp | −1.35 pp |
| v39 paired swap, all seven | 1/7 | 1.99 pp | −0.88 pp |
| v39 matched, three-checkpoint mean, all seven | 3/7 | 1.66 pp | 0.00 pp |
| v41 F06 paired swap | 0/1 | 1.41 pp | +1.41 pp |

The v28 misses were F11 (−1.07 pp) and F16 (−1.37 pp). Even a good MAE can conceal important misses. In v39 the only paired-swap hit was F01. For comparison, predicting each runner’s benefit from the mean of the other six runners gave 2/7 hits and 1.78 pp MAE.

**Same-day Parvo benchmark.** All 13 PRE records contain two bouts per shoe in mirrored order (ABBA or BAAB). Use the full same-session contrast as the reference, consistent with [Barrons et al. (2024)](https://pubmed.ncbi.nlm.nih.gov/38407747/). Average the two powers for each shoe first. Keep POST separate. No additional visits are planned.

**Measurement check.** The single-pair estimates from bouts 1–2 and 3–4 agreed within 1 pp for 4/13 runners. The median absolute gap was 1.52 pp, or 1.38 pp excluding flagged F15. Each half reverses shoe order relative to the other, so drift can move their estimates in opposite directions. Use the split as a diagnostic only. Estimate uncertainty of the full four-bout contrast from within-session repeats across runners, accounting for order and checking sensitivity to drift. Report the assumptions and keep ±1 pp as the engineering target until uncertainty is quantified.

### Work in order

| Step | Proposed lead | Deliverable and decision |
|---|---|---|
| 1. Freeze and score v41 | Neon and Codex | Preserve both repositories’ revisions and diffs, shoe artifacts, motion files, calibration, seeds, transitions and evaluation settings. Finish F06/F11 comparisons, then add F01, F07 and F09. Retain F08 as a flagged sensitivity case. Report paired survivors, failures, both shoe powers and signed errors. |
| 2. Verify measurements | John and Codex | Check trial identity, static alignment, force calibration, heel-relative CoP and Visual3D moments. Review F15 drift using measurement criteria independent of predictions. Quantify within-session uncertainty from the existing mirrored PRE bouts and keep POST separate. |
| 3. Diagnose before another cohort retrain | Neon | Log CoP, full wrench, joint moments and work. Compare identical-state shoe changes in live and learned dynamics. Measure energy at the physics rate. Use the checks below to identify where the response diverges. |
| 4. Isolate the cause | Codex and Neon | Cross old and loaded-equilibrium retargeting with old and plate-level toe pivots, holding the tighter knee setting fixed. Use identical raw windows across retargeting variants and identical processed clips within each pivot comparison. Separately compare knee settings with a fixed pivot and retargeting. Hold seeds, rewards, transitions and checkpoints constant. |
| 5. Test geometry and adaptation | All three | Run prescribed-motion rollover and the [geometry × material experiment](#3-separate-geometry-and-material-effects) with mass fixed. Compare mechanical, feedback and adapted responses. Advance changes that improve paired biomechanics and individual errors across runners. |
| 6. Lock and test transfer | John and Codex | Freeze the method before seeing new outcomes. Calibrate from one shoe, supply only the other shoe’s physical data, predict and save the answer, then reveal the lab measurement. Reverse direction independently. Reserve fresh runners or shoe pairs for the final comparison. |

### What would change our next decision

- **Knee work.** Keep 4 ms as the candidate. The addendum’s muscle torque times constraint-violation velocity is a useful diagnostic. Confirm energy loss with actual equality forces and velocities on both legs, accounting for changes in stored energy. Avoid equating estimated mechanical losses directly with metabolic watts.
- **Bending.** Keep extra shoe stiffness at zero for the first fixture test. Separate local foam indentation from whole-shoe curvature. A force–displacement mismatch alone cannot justify an added plate spring. Consider an independent bend coordinate only if deformation and rollover measurements support it.
- **Learned dynamics.** If the live shoe contrast matches measured mechanics but the learned version suppresses or reverses it, fix the learned contact response before tuning rewards. If both miss, investigate registration and loaded geometry first.
- **Muscle work.** Compare the mean product with the product of means. For active fiber work pair fiber velocity with active fiber force, accounting for pennation, passive force and damping. Tendon force times fiber velocity alone is a diagnostic proxy. If biomechanics agree and metabolic contrasts miss, examine recruitment and energetics next.

### What a runner should receive

Always give the likely shoe, predicted difference at the tested speed, and uncertainty. Until calibrated out-of-sample errors are available, say that confidence is uncalibrated. With independent validation, show an empirical prediction interval and its observed coverage. If it crosses zero, say either shoe could be more economical. Checkpoint spread alone cannot establish that interval.

**Illustrative wording.** “FR3 is our pick at this speed. We estimate a 0.6% economy benefit. The uncertainty range spans a 0.5% disadvantage to a 1.7% benefit, so either shoe could be better.” These numbers illustrate the format only.

For each new run, append a dated row to the scorecard and record which hypothesis the comparison supports, what remains unresolved and the next decision.
