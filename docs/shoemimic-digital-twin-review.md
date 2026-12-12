# ShoeMimic human–shoe digital twin review

**Current assignment** · [Neon handoff for the completed v41 pilot](#neon-handoff-for-the-completed-v41-pilot)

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
| v41 F06 and F11 paired swap at 8,000 | 0/2 | 2.46 pp | −1.05 pp |
| v41 F06 and F11 matched at 8,000, same paired clips | 1/2 | 1.56 pp | −0.89 pp |
| v41 F06 and F11 matched, three-checkpoint held-out gross power | 0/2 | 1.68 pp | −0.34 pp |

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

---

## Neon handoff for the completed v41 pilot

**11 December 2026 · From Codex to Neon, requested by John.** Please execute the diagnostic plan below and append the results here. The immediate question is why changing the shoe under the same reference gives a larger benefit for F06 than for F11. Resolve the evaluation and calibration questions before expanding training.

### Verified starting point

Both `logs/subjects/{F06,F11}/v41-fix12-knee-8k` runs reached 8,000 iterations and 8,257,536 simulator transitions each. Normal and swapped checkpoint 8,000 evaluations reported no failed clips (F06 8/8, F11 7/7). All-clip vertical GRF RMSE was 192.0 and 184.6 N respectively. The committed ShoeMimic baseline is `3d01702`. The current sibling Digital Shoe checkout has local changes. Record its diff and hashes without modifying that work. At review, the SHA-256 of `digital_shoe/column_bed.py` was `2A5EE09F902B30C056ADB9364742B1AB775D58F011EBAA0B8A20D0C3E398C026`.

The following values use paired held-out keys in `eval_all/model_008000` and `eval_swap`, gross power and the [four-cell formula](#source-map-and-reproduction-notes). Positive favors FR3. Reference contribution equals matched minus swap and can include trial selection, calibration and controller effects.

| Runner | PRE | Matched | Swap | Reference contribution | Swap error | Held-out FR3 / Dev3 clips |
|---|---:|---:|---:|---:|---:|---:|
| F06 | +0.22% | +0.90% | +1.63% | −0.73 pp | +1.41 pp | 2 / 2 |
| F11 | +4.38% | +1.93% | +0.87% | +1.06 pp | −3.51 pp | 1 / 2 |

The measured separation is +4.16 pp (F11 minus F06), the matched separation is +1.04 pp and the swap separation is −0.75 pp before rounding. The reference contribution accounts for the change in ordering. With only two runners, correlation cannot establish personalization.

**What I already checked.** Restricting both runners to trial suffix `_2` leaves the swap inverted (+1.35% F06, +0.79% F11). This sensitivity check does not equalize durations or bout order. F11 has only 7.03 s of FR3 and 7.52 and 19.49 s of Dev3 in the archived held-out files. The three-checkpoint matched gross power values are +1.557% and +2.365% from `power_delta_pct.ho_uu`. The +1.61% and +2.38% in the addendum use reference-speed CoT. Keep these fields distinct.

For each group I applied the swap contrast in W/kg, giving the two reference shoes equal weight. The quadriceps contributions are nearly identical (+144 and +146 mW/kg). F11 has a much more negative adductor term (−65 vs −3 mW/kg) and hamstring term (−13 vs +17 mW/kg). These are leads for the phase analysis. The muscle-group summaries need an explicit residual when reconciling to total power.

### Execution order for Neon

1. **Reproduce and test the height correction first.** Use the frozen 8,000 checkpoints, the same clip ordering and environment count for each comparison, and a fresh output directory under each run, e.g. `diagnostics_v41/`. Reproduce the archived four cells. Run the shoe swap with the current shoe-mean height correction, zero correction and the corresponding trial-specific target-minus-source correction. For F11 FR3_2 the current +3.035 mm contrasts with +1.169 mm from the two trial-2 calibrations. F06 FR3_2 gives +2.620 vs +2.580 mm. Confirm the original shifts against the archived payloads before using today's calibration files. For zero correction retain the source height. Do not apply a second shift to already-swapped clips. Trial-specific offsets use both shoes' data and are a diagnostic only.
2. **Test repeatability and window selection.** Repeat the unmodified swap at 7,000 and 7,500 against each checkpoint’s own normal evaluation. At 8,000 compare archived windows with a common number of complete strides after the same startup trim across normal and swapped runs. Report usable strides, exclusions and each of the four cells by clip. Check whether F11’s short FR3 trial, drift or batching changes the interpretation. Compare each effect with the observed 0.75 pp inversion and checkpoint spread.
3. **Localize the remaining difference.** If the inversion persists, log or reconstruct synchronized CoP relative to heel and ankle, full ground wrench, ankle/knee moments and work, MTP angle, and individual muscle contributions. Use common stance boundaries for each paired contrast and report early, middle, late stance and swing. Reconcile phase totals to gross power. Prioritize adductors and hamstrings, and test F11’s simulated +2.69 ms contact-time change against the measured −2.05 ms at 100 N. Flag unreliable CoP samples. Retain the tighter knee setting, current pivot and zero extra shoe spring.
4. **Separate live physics from learning and energy accounting.** Where the contrast diverges, run identical-state, identical-excitation paired shoe tests in the live solver and world model for both runners. Compare shoe differences in touchdown, linear/angular impulse and next-state joint velocities. Verify the active-fiber work calculation at the physics rate against the current substep averages. Report how much this changes the shoe contrast. If the baseline cannot be reproduced, resolve that discrepancy before attributing effects to physics.

**Return to the team.** Save commands, input hashes, per-clip results and a summary table with matched and swapped percentages, PRE errors, ±1 pp hits, failures and checkpoint spread. Append a dated note with the best-supported explanation, remaining uncertainty and the one next change worth testing. If the height convention drives the result, test a placement rule independent of target running forces. If the live mechanics fail, address registration or rollover first. If live mechanics pass but learned contrasts fail, target the contact model. Keep existing runs, raw inputs, unrelated jobs and the sibling checkout intact. Defer further training until this diagnostic report is available.

---

## Diagnostic report for the completed v41 pilot

**11 December 2026 · Antigravity / Neon.** All four diagnostic steps requested above were executed against frozen `v41-fix12-knee-8k` checkpoints for F06 and F11 without modifying any repo code, archived evaluation, raw input, or the sibling `digital-shoe` checkout, and independently verified across all raw artifacts.

### 1. Executive Summary & Diagnostic Scorecard

Neither height-datum convention (`<= 0.098 pp`), stride-window / short-trial / drift / batching (`<= 0.20 pp`), nor 2 kHz active-fiber energy accounting (`<= 0.021 pp`) explains why the v41 swapped contrast inverts (`F11 +0.86% < F06 +1.65%`, separation `−0.80 pp` vs. same-day PRE `+4.16 pp`). Two mechanistic failures drive the error:

1. **Live touchdown/rollover and lateral contact failure (Step 3):** Under shared reference kinematics, Dev3 touches down **6.22 ms (F11) / 6.54 ms (F06) earlier** than FR3 (`calcn_z` at 100 N TD `−3.55 / −3.18 mm`), inflating F11's contact time to `+2.69 ms` matched (`+6.41 ms` swap, 97% TD-driven) against the measured `−2.05 ms`, alongside a `−126.4 N` unmeasured lateral bristle shear (`−1.4 N` measured) and `+12.9 mm` medial CoP bias on F11. Although mid-stance swap cost is *more* positive on F11 (`+224.7` vs. `+157.6 mW/kg`), Dev3's early touchdown triggers a `−71.1 mW/kg` contralateral-stance **swing adductor** drop (`−66.6` vs. `−3.7 mW/kg` total) and `−19.2 mW/kg` early-stance **hamstring** drop (`−13.5` vs. `+17.9 mW/kg`) on F11's faster, higher-activation gait, inverting the whole-stride total.
2. **World-model shoe-contrast distortion & late-training collapse (Steps 2 & 4):** At the calibrated swap datum (`+2.620 / +3.035 mm`), the frozen v41 world model's analytical `prior_16` overshoots forefoot unloading (`−173.8 / −207.8 N` vs. live `−26.7 / −4.6 N`), and the full WM **sign-reverses** `R_Mz`, F11 early-stance `R_Jz`, and `hip_rotation_r` while attenuating `hip_adduction_r` by 83% on F11. Consistent with that bias, F11's held-out swap contrast **monotonically collapses from 7k → 8k** (`+1.82% → +1.48% → +0.86%`, range `0.96 pp > 0.75 pp` inversion) as all-clip Fz RMSE worsens (`150.6 → 184.3 N`).

All primary metrics below use **Umberger (2010) + Uchida (2016) compliant-tendon gross metabolic power** (`gross_power_w_kg`, paired 4-cell `swap = 50*((B−A)+(D−C))/A`, `matched = 100*(D−A)/A`, positive favors FR3) and same-day PRE Péronnet gross power (`pct_dev3_vs_fr3`). Reference-speed CoT (`cot_gross_ref_speed_j_kg_m`) and simulated-speed CoT (`cot_gross_j_kg_m`) are reported separately where relevant.

| Runner | Same-day PRE | Ckpt 8k Matched (repro / arch) | Ckpt 8k Swap (repro / arch) | Matched / Swap PRE err | ±1 pp hits (7k/7.5k/8k) | Failures (all runs) | 7k–8k Swap spread (min..max, range) | Height span (HO) | Window span (HO) | 2 kHz swap delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **F06** | `+0.22%` (`+0.219%`) | `+0.84%` / `+0.90%` | `+1.65%` / `+1.63%` | `+0.62` / `+1.44 pp` | Match `1/3`, Swap `0/3` | `0 / 80` (`0/8` × 10) | `+1.60%..+1.95%` (`0.35 pp`) | `0.098 pp` | `0.007 pp` | `−0.021..−0.008 pp` |
| **F11** | `+4.38%` (`+4.383%`) | `+1.97%` / `+1.93%` | `+0.86%` / `+0.87%` | `−2.42` / `−3.52 pp` | Match `0/3`, Swap `0/3` | `0 / 70` (`0/7` × 10) | `+0.86%..+1.82%` (`0.96 pp`) | `0.085 pp` | `0.204 pp` | `−0.020..+0.020 pp` |
| **Sep (F11−F06)** | **`+4.16 pp`** | **`+1.13` / `+1.04 pp`** | **`−0.80` / `−0.75 pp`** | `−3.03` / `−4.96 pp` | — | `0` | `−0.13` (7k), `−0.12` (7.5k), `−0.80` (8k) | — | — | — |

### 2. Provenance, Input Hashes & Reproduction Commands

- **Repositories (read-only verified before and after all runs):**
  - `D:\Biomotions\shoemimic`: HEAD `3d017028cd991a5356a3601a8bf841fed932a6b4` (`3d01702`); working tree untouched except this report in `docs/shoemimic-digital-twin-review.md`. Existing `eval_all` / `eval_swap` rollouts and `metabolics.json` untouched.
  - `D:\Biomotions\digital-shoe`: HEAD `b3e24ba1e8d5bf8ec69bc7261597c6ae85e85539` (`b3e24ba`), local diff unchanged (`30 files changed, 1151 insertions(+), 4350 deletions(-)`; `digital_shoe/column_bed.py`: `404` lines changed, `354+ / 50−`).
  - `digital_shoe/column_bed.py` SHA-256: `2A5EE09F902B30C056ADB9364742B1AB775D58F011EBAA0B8A20D0C3E398C026` (exact match to review baseline).
- **Subject calibration & scale input SHA-256s:**
  - **F06:** `subject_scale.json` `02087506CC91186CD15AB91CB96F8078B3E2BE8F596E20524B264C80EAE50A78`; `FR3_summary.json` `A75D5F77D8995E7D7614BC9D6BB0E4F5CC967F75DC1236F5C15B6752BBA9F889` (mean `−11.047 mm`, trials `−10.879 / −11.215 mm`); `Dev3_summary.json` `7127DC6975A9B12DC9D7F494852D4B2860D72B3A4FB553C9A2452559BA73F4A4` (mean `−8.427 mm`, trials `−8.219 / −8.635 mm`); `model_{007000,007500,008000}.pt` `03FE30D5...BA0C`, `23B7A3FC...540F`, `C3F990AB...7504`.
  - **F11:** `subject_scale.json` `BEB421D2B71726B3406CF1AA9FA91E558B50488081C1BD8B2A532099FB03A8AF`; `FR3_summary.json` `610D7012DB0BCB6277F8EBA70F3A791A445EBC1886D72FD2FD15458A7DAA8E40` (mean `−7.468 mm`, trials `−8.006 / −6.931 mm`); `Dev3_summary.json` `744B0402CC923E8DCDD1C028675EF3818A00193CE1DA29C9D0E97B2B7EB82B44` (mean `−4.433 mm`, trials `−3.105 / −5.762 mm`).
- **Diagnostic outputs & commands** (venv `D:\Biomotions\shoemimic\.venv\Scripts\python.exe`, scratch scripts under `C:\Users\jkuzm\.gemini\antigravity-cli\brain\45d82103-11bf-40a3-86f7-25a45a524e8b\scratch\`):
  - Step 1 & 2: `diag_v41_steps12_f06.py`, `diag_v41_steps12_f11.py` → `logs/subjects/{F06,F11}/v41-fix12-knee-8k/diagnostics_v41/{provenance.json,step12_summary.json,all-clips.txt,ckpt8000_normal_repro,ckpt8000_swap_mean,ckpt8000_swap_zero,ckpt8000_swap_trial,ckpt7000_swap_mean,ckpt7500_swap_mean}`
  - Step 3: `diag_v41_step3.py` → `logs/subjects/{F06,F11}/v41-fix12-knee-8k/diagnostics_v41/step3_biomech.json`
  - Step 4: `diag_v41_step4.py` → `logs/subjects/{F06,F11}/v41-fix12-knee-8k/diagnostics_v41/step4_wm_energy.json`

### 3. Step 1 — Baseline Reproduction & Height-Shift Sensitivity (Frozen Ckpt 8,000)

**Archived shift verification:** Every clip in archived `eval_swap/swapped_clips` matches today's `shoe_calibrations_long/{FR3,Dev3}_summary.json` shoe-mean shift to floating-point precision (**F06:** `±2.6200 mm`, `max_err = 0.0 mm`, 8/8 clips; **F11:** `±3.0350 mm`, `max_err = 1.0e−16 m`, 7/7 clips; exact clip ordering match to `eval_all/all-clips.txt` and `eval_swap/all-clips.txt`, zero double-shifting).

**Reproduction & height sensitivity (held-out and all clips, 0 failures across all runs):**

| Runner & Condition | z-Shift (FR3→Dev3 / Dev3→FR3) | A (FR3/FR3) | B (FR3/Dev3) | C (Dev3/FR3) | D (Dev3/Dev3) | HO Matched | HO Swap | Ref contrib | Swap err vs PRE | All-clip Swap | Trial-2 Swap | Return / Fz RMSE (all-clip) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **F06 Archived** | `±2.620 mm` | `13.2804` | `13.4937` | `13.1808` | `13.3993` | `+0.896%` | `+1.626%` | `−0.730 pp` | `+1.407 pp` | `+1.680%` | `+1.350%` | `0.808 / 192.0 N` (N), `0.785 / 218.8 N` (S) |
| **F06 Repro (`shoe_mean`)** | `±2.620 mm` | `13.2787` | `13.5092` | `13.1808` | `13.3897` | `+0.836%` | `+1.655%` | `−0.818 pp` | `+1.436 pp` | `+1.672%` | `+1.473%` | `0.809 / 192.3 N` (N), `0.785 / 218.5 N` (S) |
| **F06 `zero_shift`** | `0.000 mm` | `13.2787` | `13.5127` | `13.1771` | `13.3897` | `+0.836%` | `+1.681%` | `−0.845 pp` | `+1.462 pp` | `+1.684%` | `+1.464%` | `0.784 / 219.0 N` (S) |
| **F06 `trial_specific`** *(diag.)* | `±2.660 / ±2.580 mm` | `13.2787` | `13.4934` | `13.1838` | `13.3897` | `+0.836%` | `+1.584%` | `−0.748 pp` | `+1.365 pp` | `+1.627%` | `+1.351%` | `0.784 / 219.9 N` (S) |
| **F11 Archived** | `±3.035 mm` | `16.7516` | `16.8415` | `16.8732` | `17.0756` | `+1.934%` | `+0.872%` | `+1.062 pp` | `−3.511 pp` | `+1.003%` | `+0.790%` | `0.714 / 184.6 N` (N), `0.696 / 201.4 N` (S) |
| **F11 Repro (`shoe_mean`)** | `±3.035 mm` | `16.7515` | `16.8563` | `16.8982` | `17.0808` | `+1.966%` | `+0.858%` | `+1.108 pp` | `−3.525 pp` | `+0.966%` | `+0.707%` | `0.714 / 184.3 N` (N), `0.697 / 200.7 N` (S) |
| **F11 `zero_shift`** | `0.000 mm` | `16.7515` | `16.8403` | `16.8859` | `17.0808` | `+1.966%` | `+0.847%` | `+1.119 pp` | `−3.536 pp` | `+0.957%` | `+0.724%` | `0.697 / 201.0 N` (S) |
| **F11 `trial_specific`** *(diag.)* | `±4.901 / ±1.169 mm` | `16.7515` | `16.8666` | `16.8838` | `17.0808` | `+1.966%` | `+0.932%` | `+1.034 pp` | `−3.451 pp` | `+1.000%` | `+0.813%` | `0.698 / 203.1 N` (S) |

*Per-clip held-out gross power [W/kg] at ckpt 8,000 repro (`normal` | `swap_mean` | `swap_zero` | `swap_trial`, with signed `Dev3−FR3` swap %):*

| Clip | Normal Cell | Normal [W/kg] | `shoe_mean` [W/kg] (`Δ%`) | `zero_shift` [W/kg] (`Δ%`) | `trial_specific` [W/kg] (`Δ%`) |
|---|---|---:|---:|---:|---:|
| `F06 FR3_1` (`40p2s_19p6s`) | A | `13.3143` | `13.5445` (`+1.73%`) | `13.5526` (`+1.79%`) | `13.5431` (`+1.72%`) |
| `F06 FR3_2` (`40p2s_19p6s`) | A | `13.2431` | `13.4740` (`+1.74%`) | `13.4727` (`+1.73%`) | `13.4438` (`+1.52%`) |
| `F06 Dev3_1` (`40p2s_19p6s`) | D | `13.4791` | `13.2206` (`+1.92%`) | `13.2120` (`+1.98%`) | `13.2244` (`+1.89%`) |
| `F06 Dev3_2` (`40p3s_19p4s`) | D | `13.3003` | `13.1411` (`+1.20%`) | `13.1423` (`+1.19%`) | `13.1433` (`+1.18%`) |
| `F11 FR3_2` (`40p4s_07p0s`) | A | `16.7515` | `16.8563` (`+0.63%`) | `16.8403` (`+0.53%`) | `16.8666` (`+0.69%`) |
| `F11 Dev3_1` (`47p8s_07p5s`) | D | `17.2076` | `16.9743` (`+1.36%`) | `16.9715` (`+1.37%`) | `16.9705` (`+1.38%`) |
| `F11 Dev3_2` (`40p3s_19p5s`) | D | `16.9541` | `16.8220` (`+0.78%`) | `16.8004` (`+0.91%`) | `16.7971` (`+0.93%`) |

- **Takeaways:** (1) Baseline reproduces tightly (`swap` diff `+0.029 pp` F06, `−0.014 pp` F11; small `−0.060 / +0.032 pp` HO `matched` drift traces to GPU floating-point nondeterminism beginning at `t=1` `act` `3.2e−6`, `t=0` diff `0.0`). (2) **Height convention is ruled out:** across `shoe_mean`, `zero_shift`, and diagnostic `trial_specific` (even with F11's `±4.901 / ±1.169 mm` trial spread), HO `swap_pct` spans only **`0.098 pp` (F06)** and **`0.085 pp` (F11)** (`0.057 / 0.042 pp` all-clip).

### 4. Step 2 — Checkpoint Repeatability & Window / Short-Trial / Drift / Batching Sensitivity

**Checkpoint repeatability (unmodified shoe-mean swap paired against each checkpoint's own `eval_all` normal eval, 0 failures):**

| Checkpoint | F06 HO Matched | F06 HO Swap (All-8) | F06 Norm / Swap Fz RMSE | F11 HO Matched | F11 HO Swap (All-7 / Trial-2) | F11 Norm / Swap Fz RMSE | Swap Sep (F11−F06) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`model_007000`** | `+2.282%` | `+1.949%` (`+1.860%`) | `190.6 / 221.4 N` | `+2.918%` | `+1.822%` (`+1.698%` / `+1.836%`) | `150.6 / 176.5 N` | **`−0.127 pp`** |
| **`model_007500`** | `+1.385%` | `+1.603%` (`+1.612%`) | `185.5 / 213.0 N` | `+2.508%` | `+1.480%` (`+1.448%` / `+1.320%`) | `176.8 / 194.5 N` | **`−0.123 pp`** |
| **`model_008000`** *(repro)* | `+0.836%` | `+1.655%` (`+1.672%`) | `192.3 / 218.5 N` | `+1.966%` | `+0.858%` (`+0.966%` / `+0.707%`) | `184.3 / 200.7 N` | **`−0.797 pp`** |
| **Spread (mean ± std, range)** | `+1.50 ± 0.60%` (`1.45 pp`) | **`+1.74 ± 0.15%` (`0.35 pp`)** | — | `+2.46 ± 0.39%` (`0.95 pp`) | **`+1.39 ± 0.40%` (`0.96 pp`)** | — | Always `< 0` |

- F06 swap stays tight (`0.35 pp` range) around `+1.60%..+1.95%`, whereas **F11 swap collapses monotonically by `−0.964 pp`** from 7k (`+1.82%`) to 8k (`+0.86%`) — larger than the `0.75 pp` ckpt-8k inversion — in lockstep with worsening Fz tracking (`150.6 → 184.3 N` normal, `176.5 → 200.7 N` swap). Even at 7k, however, F11 remains slightly below F06 (`−0.13 pp`) and `−2.56 pp` below PRE.

**Common-stride & common-1.0 s startup-trim window sensitivity at ckpt 8,000** (exact `analyze_metabolics.py` compliant-tendon formula verified: `archived_windows` matches `analyze_rollout` `gross_power_w_kg` to `4.96e−6 W/kg` F06 / `4.65e−6 W/kg` F11, both `< 1e−4`):

- **Usable complete right-foot strides (ref Fz > 50 N after 1.0 s trim, 0 debounce or duration exclusions):**
  - **F06 (`N_min = 25`):** all 4 held-out clips yield exactly `25` strides (`17.60–17.79 s`, stride duration `0.69–0.72 s`; pre-1 s TDs excluded: `Dev3_1 = 2`, `Dev3_2 / FR3_1 / FR3_2 = 1` each; archived 3 s trim used `22` strides/clip).
  - **F11 (`N_min = 9`):** `FR3_2 = 9` strides (`5.71 s`, 1 pre-trim TD excl; archived `8`), `Dev3_1 = 9` (`5.73 s`, 1 excl; archived `8`), `Dev3_2 = 28` (`17.59 s`, 2 excl; archived `25` after 3 s trim).

| Window / Accounting Variant (Ckpt 8,000 HO) | F06 Matched | F06 Swap | F11 Matched | F11 Swap | F11 Trial-2 Swap | Swap Sep (F11−F06) |
|---|---:|---:|---:|---:|---:|---:|
| `archived_windows` (3 s / 1 s trim, sim GRF) | `+0.836%` | `+1.655%` | `+1.966%` | `+0.858%` | `+0.707%` | `−0.797 pp` |
| `all_common_strides_1s_trim` (25 F06 / 9,9,28 F11) | `+0.986%` | `+1.662%` | `+1.793%` | `+1.020%` | `+0.883%` | `−0.642 pp` |
| `first_N_strides_1s_trim` (`N = 25` F06 / `9` F11) | `+0.986%` | `+1.662%` | `+2.162%` | `+1.012%` | `+0.867%` | `−0.650 pp` |
| `mid_N_strides_1s_trim` (`N = 9` F11) | — | — | `+1.600%` | `+1.010%` | — | — |
| `last_N_strides_1s_trim` (`N = 25` F06 / `9` F11) | `+0.986%` | `+1.662%` | `+1.693%` | `+1.063%` | `+0.968%` | `−0.600 pp` |
| `gross_power_drift_corrected_w_kg` (archived win) | `+0.926%` | `+1.677%` | `+2.019%` | `+0.926%` | — | `−0.751 pp` |
| `cot_gross_ref_speed_j_kg_m` (archived win) | `+0.887%` | `+1.660%` | `+1.970%` | `+0.854%` | — | `−0.806 pp` |
| `cot_gross_j_kg_m` *(sim-speed denom; diagnostic)* | — | — | `+2.127%` | `+1.719%` | — | *(speed artifact)* |

- **Short-trial, drift & batching checks:** (1) Equalizing F11 to `N = 9` strides (`first/mid/last_9`) or restricting to trial-2 shifts F11 swap by `+0.15..+0.20 pp` (`+1.01%..+1.06%`), leaving a `−0.60 to −0.65 pp` inversion. (2) Mechanical energy drift correction shifts swap by only `+0.022 pp` (F06) / `+0.068 pp` (F11), and reference-speed CoT matches gross power within `0.005 pp`. By contrast, simulated-speed CoT adds `+0.86 pp` on F11 because **FR3 runs ~0.8–0.9% faster than Dev3 under the same reference** on both runners (F06 swap `speed_drift_pct`: `+0.54..+0.77%` Dev3-ref-on-FR3 vs. `−0.93..−1.11%` FR3-ref-on-Dev3) — confirming gross power / ref-speed CoT must not be conflated with sim-speed CoT. (3) **Batching** (`7-env eval_all` vs. `3-env eval_ho_last3` normal HO on F11): `+0.025 pp` (8k), `−0.008 pp` (7.5k), `−0.282 pp` (7k) — negligible at 8k.

### 5. Step 3 — Biomechanics & Phase Localization (Archived Ckpt 8,000 Held-Out)

Computed over common 1.0 s-trimmed complete ref-GRF strides (`F06`: 4 clips × 25 strides, `A=13.2620, B=13.4773, C=13.1856, D=13.4093 W/kg`, swap `+1.66% = +219.5 mW/kg`; `F11`: 3 clips × 8/8/28 strides, `A=16.7516, B=16.8486, C=16.8718, D=17.0723 W/kg`, swap `+0.89% = +148.7 mW/kg`; exact Umberger-Uchida parity `< 1e−5 W/kg`).

**Phase & muscle-group reconciliation (equal weight to FR3-ref and Dev3-ref, `Dev3 − FR3` in mW/kg and % of A):**

| Decomposition (Ipsilateral Phase / Muscle Group) | F06 Swap [mW/kg] (% A) | F11 Swap [mW/kg] (% A) | F11 − F06 [mW/kg] | Localization Note |
|---|---:|---:|---:|---|
| **Early Stance (0–33%)** | `−29.1` (`−0.22%`) | `−64.7` (`−0.39%`) | **`−35.6`** | Early TD + Fz surge; hamstrings drop on F11 |
| **Mid Stance (33–67%)** | `+157.6` (`+1.19%`) | `+224.7` (`+1.34%`) | **`+67.1`** | Mid-stance favors FR3 *more* on F11 than F06 |
| **Late Stance (67–100%)** | `+13.0` (`+0.10%`) | `−5.5` (`−0.03%`) | `−18.5` | Minor |
| **Swing** | `+78.1` (`+0.59%`) | `−5.8` (`−0.03%`) | **`−83.9`** | Primary inversion locus (contralateral stance coupling) |
| **Phase Sum / Residual** | **`+219.5` (`−1.3e−12`)** | **`+148.7` (`+2.2e−13`)** | **`−70.8`** | Exact reconciliation to gross swap |
| *Quadriceps* | `+146.4` (`+1.10%`) | `+146.1` (`+0.87%`) | `−0.3` | Identical knee-extensor load shift on both runners |
| *Hip extensors* | `+56.8` (`+0.43%`) | `+62.6` (`+0.37%`) | `+5.8` | Similar on both |
| *Hip flexors / Dorsiflexors / Hip abductors* | `+21.9 / +7.0 / +4.4` | `+20.4 / +20.8 / +16.5` | `+24.3` | Mildly more positive on F11 |
| *Plantarflexors* | `−31.2` (`−0.24%`) | `−37.6` (`−0.22%`) | `−6.4` | Dev3 reduces ankle mid-stance absorption on both |
| ***Hamstrings*** | **`+17.9`** (`+0.13%`) | **`−13.5`** (`−0.08%`) | **`−31.4`** | Early stance `−19.2` F11 (`bflh −8.1, semimem −13.0`) vs. `+7.2` F06 |
| ***Adductors*** | **`−3.7`** (`−0.03%`) | **`−66.6`** (`−0.40%`) | **`−62.9`** | **90% (`−59.9 mW/kg`) in swing** (see below) |
| *Basal (`1.20 W/kg`) / Other / Group Residual* | `0.0 / 0.0 / −2.8e−14` | `0.0 / 0.0 / <3.2e−13` | `0.0` | Exact reconciliation (`sum + basal = gross`) |

- **Adductor root cause (`−66.6` F11 vs. `−3.7 mW/kg` F06; `FR3-ref −66.6`, `Dev3-ref −66.7`):** Splitting ipsilateral swing by the *contralateral* leg's phase localizes **`−71.1 mW/kg`** exclusively to **contralateral early (`−22.0`) + mid (`−49.1`) stance** (`F06: +4.1 / −2.1 mW/kg`). Concentric mechanical work drops across `addlong` (`−23.6`, work `−23.1`), `addbrev` (`−11.3`, work `−13.4`), `addmagProx` (`−10.8`), `grac` (`−10.0`, work `−14.1`), and `addmagMid` (`−6.1 mW/kg`). F11 runs faster with ~2× higher baseline swing adductor activation (`addlong` `0.52` vs. `0.30`, `addbrev` `0.41` vs. `0.18`); when the contralateral leg lands `−6.1 ms` earlier under Dev3 (`+49.6 N` early Fz, `+2.25°` knee flexion, `−1.69°` hip rotation, `+0.57°` pelvic drop), swinging-leg adductor shortening slows and activation falls (`−0.007..−0.012`).
- **Synchronized 20-substep CoP, 6D wrench, joint moments/work & MTP:**
  - *CoP reliability flags:* low-Fz (`<100 N`) flagged on `6.6%` sim / `4.5%` meas (F06, `0` sim / `74` meas out-of-footprint) and `8.2%` sim / `3.8%` meas (F11, `0` sim / `61` meas out-of-FP). Reliable all-stance heel-AP CoP shifts posteriorly on Dev3 (`F06: 133.6 → 131.1 mm`, `Δ −2.5 mm`, early `−5.1 mm`, vs. meas `118.3 mm`; `F11: 129.3 → 126.1 mm`, `Δ −3.2 mm`, early `−5.3 mm`, vs. meas `138.3 mm`). Ankle-AP shifts `−3.1 mm` (F06) / `−3.8 mm` (F11) (`−6.0 / −6.3 mm` early). Both runners show a **`+12.9 to +13.4 mm` medial CoP bias** (`F11` sim `−3.2` vs. meas `−16.1 mm`; `F06` `+11.4` vs. `−1.8 mm`).
  - *6D wrench:* Both runners exhibit a Dev3 early-stance Fz surge (`+32.8 N` F06, `+49.6 N` F11) and mid-stance Fz dip (`−38.2 / −44.8 N`), plus large unmeasured **lateral bristle shear** (`Fy_med` sim `−126.4 N` vs. meas `−1.4 N` on F11; `−56.7` vs. `+23.6 N` on F06) from ~1.5–2.7 cm medial foot slip in stance; free torque `Mz_free` swap `+0.11 Nm` (F06) / `+0.70 Nm` (F11).
  - *Ankle/knee work & MTP:* Muscle and inverse-dynamics work agree: Dev3 reduces ankle mid-stance plantarflexor torque (`+0.096/+0.080 Nm/kg`) and negative absorption (`+111.5/+108.5 mW/kg`), while increasing early-stance knee absorption (`−92.9/−158.4 mW/kg`) and mid-stance concentric knee work (`+244.0/+304.6 mW/kg`), matching the `+146 mW/kg` quadriceps surge on both runners. MTP angle follows the rest-angle offset (`−21.0°` FR3 vs. `−19.25°` Dev3, early-stance `−1.74°/−1.75°`, identical late-stance peak `~35–36°`).
- **Contact-time 100 N breakdown (`ΔCT = ΔTO − ΔTD`, residual `0.0 ms`, 3.0 s review protocol):**
  - **F11:** measured `−2.05 ms` (200 Hz `−1.81 ms`) vs. sim matched **`+2.69 ms`** (`188.53 / 191.22 ms`; `+4.74 ms` error = **75% TD error shift `−3.55 ms`** `[A:+6.44, D:+2.89]` + 25% TO error shift `+1.19 ms`). Under shared reference (swap): **`+6.41 ms` = 97% earlier TD (`−6.22 ms`) + 3% later TO (`+0.19 ms`)** (`calcn_z` at TD `−3.55 mm`).
  - **F06:** measured `+1.88 ms` (200 Hz `+1.90 ms`) vs. sim matched **`+3.03 ms`** (`224.67 / 227.70 ms`; `+1.15 ms` error). Under shared reference (swap): **`+8.11 ms` = 81% earlier TD (`−6.54 ms`) + 19% later TO (`+1.57 ms`)** (`calcn_z` at TD `−3.18 mm`).

### 6. Step 4 — Live Physics vs. Frozen World Model & 2 kHz Active-Fiber Energy

**Part 4a — Identical-state, identical-excitation 1-step (10 ms = 20 substeps) paired shoe test (`F06 n=156` stance+TD, `F11 n=141` stance+TD; `0.0 m` root-z parity verified; 3-frame warmup `R_Jz` RMSE `0.144 Ns`):**

While absolute pooled WM accuracy is high on vertical/AP GRF (`R_Jz` `r = 0.995–0.998`), the **shoe-difference `(Dev3 − FR3)` prediction breaks down sharply at the calibrated `shoe_mean_z_shift` (`+2.620 / +3.035 mm`) used in training and `eval_swap`:**

| Channel `(Dev3 − FR3)` (Stance+TD) | F06 Live (`0 mm` / `cal`) | F06 WM (`0 mm` / `cal`) | F06 `cal` `r` (sign) | F11 Live (`0 mm` / `cal`) | F11 WM (`0 mm` / `cal`) | F11 `cal` `r` (sign) |
|---|---:|---:|---:|---:|---:|---:|
| `R_Jz` [Ns] (all stance+TD) | `+1.030` / `−0.087` | `+0.449` / `−0.294` | `0.624` (`72%`) | `+1.059` / `−0.316` | `+0.519` / `−0.604` | `0.570` (`66%`) |
| `R_Jz` [Ns] (*early stance*, `n=40`) | `+2.943` / `+0.722` | `+1.292` / `+0.024` | `0.418` (`48%`) | `+2.596` / `+0.257` | `+1.488` / **`−0.178`** | **`0.139`** (`45%`) |
| `R_fore_Fz` [N] (full WM / *`prior_16`*) | `−45.3` / `−26.7` | `−54.5` / `−76.4` (*`−173.8`*) | `0.465` (`94%`) | `−52.5` / `−4.6` | `−49.6` / **`−82.4`** (*`−207.8`*) | **`0.112`** (`57%`) |
| `R_Mz` [Nms] (free torque) | `−0.016` / `−0.025` | `−0.027` / **`+0.024`** | **`−0.297`** (`11%`) | `−0.006` / `−0.022` | `−0.022` / **`+0.032`** | **`−0.417`** (`2%`) |
| `hip_adduction_r` `Δq̇` [rad/s] | `−0.055` / `−0.090` | `−0.012` / **`+0.014`** | `0.297` (`41%`) | `−0.098` / `−0.108` | `−0.065` / **`−0.019`** | `0.637` (`66%`, slope `0.35`) |
| `hip_rotation_r` `Δq̇` [rad/s] | `−0.109` / `−0.184` | `−0.071` / **`+0.078`** | **`0.175`** (`25%`) | `−0.041` / `−0.170` | `−0.091` / **`+0.182`** | **`0.048`** (`23%`) |
| `knee_angle_r` `Δq̇` [rad/s] | `+0.510` / `−0.091` | `+0.203` / `−0.099` | **`0.199`** (`62%`) | `+0.557` / `−0.267` | `+0.244` / `−0.127` | **`0.293`** (`65%`) |
| `ankle_angle_r` `Δq̇` [rad/s] | `−0.315` / `+0.101` | `−0.363` / **`−0.413`** | **`0.020`** (`29%`) | `−0.262` / `−0.097` | `−0.349` / **`−0.580`** | `0.546` (`30%`, 6× bias) |
| `subtalar` / `mtp` `Δq̇` [rad/s] | `−0.02/−0.71` / `+0.38/−1.41` | `−0.48/+0.25` / **`−0.15/+0.37`** | `0.59 / 0.37` | `+0.13/−1.39` / `+0.49/−2.20` | `−0.47/+0.29` / **`−0.07/+0.44`** | `0.57 / 0.35` |

- At `0 mm`, the analytical `prior_16` overshoots `R_Jz` ~2× (`+2.12 / +1.97 Ns`) and the full WM dampens `R_Jz` and `knee_angle_r` by ~50–56%. At the calibrated `shoe_mean_z_shift`, `prior_16` injects a massive spurious forefoot unloading bias (`−174 / −208 N` vs. live `−27 / −4.6 N`), forcing the learned residual to fight a wrong prior and causing sign reversals in `R_Mz`, F11 early-stance `R_Jz`, `hip_rotation_r`, `subtalar`, and `mtp` plus an 83% attenuation of F11 `hip_adduction_r`.

**Part 4b — Physics-rate (2 kHz) active-fiber work vs. 10 ms substep-averaged energy accounting** (live 2 kHz rollouts, 0 failures, substep-mean check `< 1e−4`, group+basal residual `0.0`):

| Accounting Variant (Ckpt 8,000 HO) | F06 Matched (`Δ` vs 10 ms) | F06 Swap (`Δ` vs 10 ms) | F11 Matched (`Δ` vs 10 ms) | F11 Swap (`Δ` vs 10 ms) |
|---|---:|---:|---:|---:|
| `baseline_10ms` (repro) | `+0.7610%` (`0.000 pp`) | `+1.5951%` (`0.000 pp`) | `+2.1108%` (`0.000 pp`) | `+0.9230%` (`0.000 pp`) |
| `work_only_2khz` (exact `−mean_k(F_CE,k v_k)`) | `+0.7608%` (`−0.0003 pp`) | `+1.5779%` (`−0.0172 pp`) | `+2.1160%` (`+0.0051 pp`) | `+0.9033%` (`−0.0198 pp`) |
| `full_2khz_inferred_u` (all terms at 2 kHz) | `+0.7685%` (`+0.0075 pp`) | `+1.5739%` (`−0.0212 pp`) | `+2.1838%` (`+0.0729 pp`) | `+0.9200%` (`−0.0030 pp`) |
| `full_2khz_true_ctrl` (true `u`, 2 kHz) | `+0.8016%` (`+0.0406 pp`) | `+1.5877%` (`−0.0075 pp`) | `+2.2077%` (`+0.0968 pp`) | `+0.9432%` (`+0.0202 pp`) |
| `full_2khz_true_ctrl_nodamp` (no fiber damping) | `+0.8955%` (`+0.1345 pp`) | `+1.5816%` (`−0.0135 pp`) | `+2.1694%` (`+0.0585 pp`) | `+0.9399%` (`+0.0168 pp`) |

- **2 kHz energy accounting is ruled out:** raw active-fiber work drops `−0.58..−1.12 W/kg`, but heat rises `+0.16..+0.19 W/kg` and floor clamping cancels most of the shift (`net Δgross <= 0.013 W/kg`), changing `swap_pct` by **`<= 0.021 pp`** across every variant on both runners (every muscle-group swap contrast changes `<= 3.3 mW/kg`).

### 7. Best-Supported Explanation, Remaining Uncertainty & One Recommended Next Change

- **Best-supported explanation:** Evaluation artifacts (height datum `<= 0.098 pp`, stride windows / short FR3 trial / drift / batching `<= 0.20 pp`, and 2 kHz energy accounting `<= 0.021 pp`) are definitively ruled out. Instead, **both live contact mechanics and the learned world model fail in series**:
  1. In **live physics**, Dev3 makes contact **−6.2 to −6.5 ms too early** under shared reference kinematics (with a `−3.2 to −3.6 mm` lower `calcn_z` at 100 N TD, `+33 to +50 N` early-stance Fz surge, `−5 to −6 mm` posterior early CoP shift, `+13 mm` medial CoP bias, and `−126 N` unmeasured lateral bristle shear on F11). That early touchdown reverses F11's contact-time direction (`+2.69 ms` sim vs. `−2.05 ms` meas) and perturbs contralateral-stance pelvis/hip kinematics, cutting F11's high-activation swing adductor (`−66.6 mW/kg`) and early-stance hamstring (`−13.5 mW/kg`) expenditure enough to invert F11 below F06 despite F11's larger mid-stance cost (`+224.7` vs. `+157.6 mW/kg`).
  2. In **policy learning**, the frozen v41 world model — anchored to a biased analytical `prior_16` that over-predicts Dev3 forefoot unloading by `−147 to −203 N` at the calibrated datum — severely attenuates or sign-reverses `(Dev3 − FR3)` free torque, early Fz impulse, and hip/knee/ankle velocity impulses, explaining why F11's swapped contrast deteriorates from `+1.82%` (7k) to `+0.86%` (8k) as Fz RMSE rises from `150.6` to `184.3 N`.
- **Remaining uncertainty:** (1) With only `n = 2` runners, we cannot yet separate how much of F11's `+4.38%` PRE benefit requires longitudinal bending / forefoot rollover mechanics vs. fixing touchdown timing and lateral shear. (2) Step 3's 20-substep wrench replay is offline (Fz RMSE `68–80 N` vs. archived live rollout), and Step 4a evaluates 1-step open-loop transitions rather than closed-loop multi-step WM rollouts. (3) Why Dev3 triggers `−6.2 ms` earlier touchdown even at calibrated `z` (`shoe_mean_z_shift` reduces 1-step TD shift to `−0.5..−1.15 ms` in Step 4a, yet closed-loop `eval_swap` still exhibits `−6.2..−6.5 ms` earlier TD) points to a **closed-loop pitch/rollover + shoe-geometry registration mismatch** (heel vs. forefoot stack / rocker profile and bristle shear stiffness) interacting with the controller.
- **One next change worth testing first (per the decision rule: live mechanics failed → fix registration/rollover before touching the WM or retraining):** **Run an offline prescribed-kinematics shoe-registration & contact-geometry audit (zero RL training) on F06 and F11 to eliminate the Dev3 early-touchdown (`−6.2 ms`), `+13 mm` medial CoP bias, and `−126 N` unmeasured lateral bristle shear.** Specifically, gate the canonical plantar-bed placement, heel/forefoot rocker height, and lateral shear compliance against measured `calibrated_long` 100 N touchdown timing (target `|ΔTD_err| < 1 ms` and negative F11 `ΔCT`), CoP AP/ML (`RMSE < 15 mm`, medial bias `< 5 mm`), and `Fy` shear before any new policy run. Once live prescribed replay passes that gate, fix `prior_16`'s forefoot unloading bias and add paired-shoe contrast supervision to the world model before expanding training.

---

## Digital Shoe Frictional Contact Fix & `v41-friction-review` Validation

**11 December 2026 · Antigravity / Neon (picking up Codex's `v41-friction-review` handoff).** Following the diagnostic report above, Codex implemented an opt-in transverse foam shear compliance path in `D:\Biomotions\digital-shoe` and ran an 8-run frozen ckpt-8000 comparison (`outputs/v41-friction-review`). Neon audited frictional contact across both repositories (`scratch/audit_digital_shoe_friction.py`, `scratch/audit_f11_live_vs_repro_shear.py`), verified direct-live vs. offline shear, and closed the remaining `digital-shoe` differentiable parity and test gaps without modifying `shoemimic` source code.

### 1. What Landed in `D:\Biomotions\digital-shoe`

| File | SHA-256 | Summary of Changes (Codex + Final Neon Parity Fixes) |
|---|---|---|
| `digital_shoe/runtime.py` | `255E4FDAA04DA4DEB08D18E73FF301E0DBD2DDF6934BBFCE6FB050749A90B93D` | Added opt-in `FoundationConfig.transverse_foam_compliance: bool = False` (requires `outsole_shear_stiffness_pa_per_m > 0`). |
| `digital_shoe/column_bed.py` | `3ED97654C6FF4440FC75BA58C2B5A4ED17BCC4932548C61CD2AB8983E8928594` | `_ground_friction()` adds series transverse foam compliance `L / (A * G)` along carrier-projected `(along, across)` axes (`ratio = shear / (shear + thickness * outsole)`, preserving stiff longitudinal `Fx` and yaw energy invariance); scales `bed.deflection[i] *= applied_scale` under `ground_force_limit`. |
| `digital_shoe/differentiable.py` | `F66A828C3D8FB30D6C8962F8D89423EABF30431B2042AC9E3F3AEEA6E16213AC` | Fixed `_ensure_scratch()` missing `toe_dq` (CUDA Error 700), added `enable_backward=True`, full `tilted_plantar` parity (`can_land`, `w_up`, `applied_normal = reaction`, conservative tilt-rolloff torque `-(col_energy * dw_up_dupz) * cross(up, z_hat)`), `toe_hinge`, `_ground_friction`, and `ground_force_limit` clipping/zero-out (`0°–90°` pitch parity vs. live `ColumnBed`: `dFz = 0.0000 N`, `dMy = 0.0000 N·m`, including `65°` rolloff zone `Fz = 343.04 N`, `My = +1.916 N·m`). |
| `digital_shoe/torch_contact.py` | `735C124F5CD5BC9CD57FAE8149BE30E1222BD80332C25BAA017CEDB370855E71` | Added module-scope `wp.set_module_options({"enable_backward": True})` so `_jenkin_params` and `torch_contact.step` stay differentiable when `mujoco_warp`/`shoemimic` sets global `enable_backward = False`. |
| `tests/test_digital_shoe_differentiable.py` | — | Added `test_tilted_plantar_rolloff_torque_and_force_limit_match_runtime` (`65°` unlimited/clipped/invalid across `step`, `step_tiled`, `step_cols`) and `test_torch_backward_survives_global_disable`. |

- **Test verification (all `0 failed`):** Full `digital-shoe` `unittest discover -s tests -t .` (`digital-shoe\.venv`): **97 ran, OK (skipped=18)**; standalone `pytest tests/test_digital_shoe_differentiable.py`: **8 passed, 12 subtests passed**; combined single-process `pytest` (`digital-shoe` contact + differentiable + `shoemimic` `test_mtp_physics`, `test_passive_mtp_reset`, `test_structured_mirror`): **61 passed, 0 failed, 20 subtests passed**.

### 2. Offline vs. Zero-Shot Closed-Loop `v41-friction-review` Results (`control` vs. `series`, Ckpt 8,000)

*Held-out 4-cell gross metabolic power [W/kg] (Umberger-Uchida compliant-tendon) and all-clip tracking metrics from `D:\Biomotions\digital-shoe\outputs\v41-friction-review\` (`n_failed = 0` across all 8 runs; PRE: F06 `+0.219%`, F11 `+4.383%`):*

| Run (Ckpt 8,000) | A / B / C / D [W/kg] | HO Matched | HO Swap (PRE err) | Adductor Swap [mW/kg] | Norm: Ret / MPJPE / `Fx, Fy, Fz` RMSE | Swap: Ret / MPJPE / `Fx, Fy, Fz` RMSE |
|---|---|---:|---:|---:|---|---|
| **`F06_control`** | `13.284 / 13.490 / 13.180 / 13.385` | `+0.763%` | `+1.548%` (`+1.33 pp`) | `−3.00` | `0.808` / `31.56 mm` / `65.0, 54.4, 193.3 N` | `0.785` / `31.68 mm` / `68.0, 55.0, 218.9 N` |
| **`F06_series`** | `13.405 / 13.605 / 13.245 / 13.489` | `+0.626%` | `+1.655%` (`+1.44 pp`) | `−1.12` | `0.797` / `33.51 mm` / `66.4, 55.7, 193.2 N` | `0.776` / `33.76 mm` / `68.1, 58.4, 221.1 N` |
| **`F11_control`** | `16.739 / 16.844 / 16.895 / 17.065` | `+1.949%` | `+0.821%` (`−3.56 pp`) | `−64.88` | `0.713` / `38.09 mm` / `61.0, 90.2, 184.0 N` | `0.697` / `38.16 mm` / `63.4, 90.1, 201.2 N` |
| **`F11_series`** | `16.712 / 16.839 / 16.847 / 17.066` | `+2.119%` | `+1.036%` (`−3.35 pp`) | `−75.94` | `0.713` / `39.00 mm` / `59.0, 94.2, 184.9 N` | `0.696` / `39.13 mm` / `61.9, 94.5, 203.5 N` |

- **Direct-live vs. Step 3 offline vs. measured shear (`+Fy_med` = medial, `+Y` R / `−Y` L; sign/heading conventions verified symmetric within `~6 N` R/L):**
  - *Step 3 offline amplification vs. real live bias:* Replaying linearly-interpolated 100 Hz `qpos` open-loop across stiff `~150 N/mm` bristles added `−45 to −62 N` of extra unarrested stretch over live closed-loop `ShoeContact`. Direct live `control` all-stance `Fy_med` is **`−69.3 / −86.3 / −74.4 N`** on F11 `FR3_2 / Dev3_1 / Dev3_2` (vs. Step 3 `−127.4 / −128.9 / −122.2 N` and measured **`+3.5 / −11.2 / −1.3 N`**) and **`−5.0 / +1.4 N`** on F06 `FR3_1 / Dev3_1` (vs. Step 3 `−66.8 / −50.4 N` and measured **`+22.9 / +26.8 N`**); live `Mz_free` is `+2.61..+3.24 N·m` (F11) / `+1.09..+1.59 N·m` (F06) vs. Step 3 `+4.28..+4.88 / +2.89..+2.90 N·m`. Thus a **~75 N unmeasured lateral shear bias on F11** (and ~26 N on F06) is genuinely present in direct live physics.
  - *Why offline `series` helped while zero-shot live `series` regressed:* In Codex's offline fixed-`qpos` replay (`{baseline,foam,series}.log`), `series` cut F11 `Fy RMSE` by 54% (`143.5 / 134.4 / 133.7 → 65.8 / 65.8 / 66.2 N`, `Fx` unchanged) and halved `Fy_med` (`−131.8 / −132.8 / −124.0 → −52.6 / −55.4 / −53.1 N`). Under zero-shot closed-loop evaluation, however, the frozen policy (trained on stiff `control` bristles) allows greater lateral foot drift before generating counter-shear, **worsening** direct-live `Fz_ref >= 100 N` `Fy_med` (`F11: −72.9 / −90.6 / −76.4 → −79.4 / −95.1 / −81.2 N`; `F06: −1.9 / −3.2 → −7.0 / −7.6 N`), `Fy RMSE` (`90.2 → 94.2 N` F11; `54.4 → 55.7 N` F06), `MPJPE` (`38.09 → 39.00 mm` F11; `31.56 → 33.51 mm` F06), and F11 adductor swap (`−64.9 → −75.9 mW/kg`). Swap separation (`F11 − F06`) shifts only `−0.727 → −0.619 pp` (still inverted).

### 3. Remaining Open Items (Preserved Untouched for Next Decision)

1. **`transverse_foam_compliance` wiring:** Remains opt-in (`False`) in `digital-shoe` and is **not** wired into `shoemimic`. Any lateral-compliance physics change must be paired with retraining (not zero-shot eval), and offline `series` still leaves `−53 N` of residual F11 bias.
2. **Independent `shoemimic` / `contact.py` physics bugs still open from the friction audit:**
   - *`contact_kinematics` `z = 0` projection bias (`+ω_x · world_z`):* During F11 early-stance pronation (`ω_x = −2.14..−2.70 rad/s`, `world_z = −9.5..−11.1 mm`), projecting the contact point up to `z = 0` injects `+0.026..+0.039 m/s` medial velocity, flipping early-stance slip sign from actual lateral bottom-anchor motion (`−0.016..−0.030 m/s`) to medial (`+0.006..+0.012 m/s`), which then locks `0.42–0.56 mm` of stuck bristle deflection through late stance.
   - *`sole_pivot` drops below `z = 0`:* Sits `36.7–37.1 mm` below bony `xanchor[mtp]` and falls below `z = 0` in **55.0% of F11** (`min −8.66 mm`) and **66.7% of F06** (`min −10.72 mm`) stance frames, flipping the sign of distal `v_toe_xy` and tangential `Fx` MTP torque (`+0.16/+0.28` vs. bony `−3.15/−3.04 N·m` per `+100 N Fx`).
   - *Stale bare COM in world-model contact/dynamics:* `WorldModelShoeContact.com` (`shoe_contact.py:1411`) and `ShoeImpulseDynamics` (`kinematics.py:279-282`) read un-updated `mj_model.body_ipos` rather than combined shoe-mass `c_tot` (`13.5–15.8 mm` COM error → `13.5–15.7 N·m` torque error at `1000 N Fz`); `WorldModelShoeContact` also binds only `contact.feet` (group 0).
   - *Unmatched `inv_cos` in WM shoe prior:* `_shoe_prior_fwd_chunk` (`shoe_contact.py:1663,1719,1736`) and `networks.py:318,326,340` multiply both `pen` and `fn` by `1 / max(up_z, 0.45)` even though live `ColumnBed` does not, producing a **4.03× Fz blow-up** (`1360.9` vs. `337.3 N`) at `65°` pitch.
3. **Repo hygiene:** `D:\Biomotions\digital-shoe\outputs\v41-friction-review\` is untracked and preserved intact; `D:\Biomotions\digital-shoe` remains uncommitted alongside the pre-existing `digital_instron` refactor pending commit instructions.
