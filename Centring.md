# Whole-slide centring: why it helps, where it fails, and how it relates to harmonization

As of 6 December 2026. Tumor vs Non Tumor nucleus classification, ER / PR / Ki67 IHC, per-stain models. Companion to the "LEMON + QuPath: results summary" doc and the Set Transformer project doc; this doc collects every centring result in one place.

## 1. Bottom line

Subtracting each slide's own per-feature mean (computed from all detections of that slide, no labels) is the largest single improvement found in this project, larger than LEMON, larger than any set-transformer architecture, and larger than changing the classifier to gradient-boosted trees. On Ki67 it adds +4.7 points on the annotated reference regions and +7.1 on all detections.

The evidence points to one explanation: **each slide carries an additive stain-intensity offset in its QuPath features, and centring removes it.** Concretely:

1. Reference slides sit up to about 2 training standard deviations away from the training mean in stain-intensity features.
2. Uncentred, the model ranks nuclei well within a slide (AUC 0.93 to 0.98 on the affected slides) but puts the Tumor / Non Tumor threshold in the wrong place. Centring moves the threshold back. It is mostly a calibration fix, not a better ranking.
3. Centring only the 45 stain-intensity features recovers 100% of the gain on annotated regions and 89% on all detections. Texture and shape features need no centring.
4. A set transformer that compares nuclei within the same slide learns the same correction on its own, and LightGBM gains from centring too, so the effect is in the features, not specific to the MLP.

In harmonization terms, this is **location-only batch correction with the slide as the batch**, the additive half of ComBat without the scale term and without empirical Bayes shrinkage (section 9).

The effect is stain-dependent: large on Ki67, neutral on PR and ER on the reference slides, and in cross-validation on the training slides it is the reverse (large on ER and PR, small on Ki67). Section 7.

Tested on 6 December (sections 6.6 and 6.7): **the plain mean is the best statistic.** Median centring, Yeo-Johnson-transformed centring and median + IQR scaling are all worse on all three stains, and global z-scoring is a separate, smaller effect that is not the same thing as centring.

## 2. What centring does

For every slide *s* and QuPath feature *j*:

1. Global z-score with training statistics: z = (x - mu_train,j) / sigma_train,j, clipped to +-20.
2. Whole-slide mean m_s,j of that z-scored feature over **every detection of the slide** (`slide_stats.py`, cached), not only the annotated or scored nuclei.
3. Centred value z - m_s,j, clipped to +-20.

Global z-scoring (step 1) uses one set of statistics for all slides, so it cannot remove slide-to-slide offsets. Centring (steps 2-3) is the per-slide step. They are separate (section 6.7).

Flags: `--slide_norm center --slide_norm_stats all`. Only the 108 QuPath features are centred by default; the LEMON block is left as is. No labels are used, the same statistics are used on both test sets, and the statistics are available at deployment for any new slide. `--center_features` (added 3 December, `feature_groups.py`) restricts centring to named feature groups.

Variants tried:

| Variant | Statistic | Flag | Status |
|---|---|---|---|
| Centring, scored-nuclei statistics | mean of the nuclei being scored | `--slide_norm center --slide_norm_stats scored` | tried, fragile (section 6.1) |
| z-scoring, scored-nuclei statistics | mean and SD of the scored nuclei | `--slide_norm z --slide_norm_stats scored` | tried, fragile |
| **Centring, whole-slide statistics** | whole-slide mean | `--slide_norm center --slide_norm_stats all` | **used** |
| z-scoring, whole-slide statistics | whole-slide mean and SD | `--slide_norm z --slide_norm_stats all` | tried, hurts (section 6.2) |
| Centring the LEMON block as well | mean of the embedded nuclei | `--lemon_center` | tried, hurts on all detections (section 6.3) |
| Centring a feature subset | whole-slide mean, chosen groups | `--center_features` | tried, diagnostic (section 5.3) |
| Mean from a 50k-detection sample | sample mean | `--slide_stat mean_sample` | tried, identical to exact mean (6.6) |
| Median centring | sample median | `--slide_stat median` | tried, worse (6.6) |
| Median centring + IQR scaling | sample median, (Q3-Q1)/1.349 | `--slide_norm z --slide_stat median` | tried, much worse (6.6) |
| Yeo-Johnson, then centring | mean of transformed features | `--transform yeojohnson` | tried, slightly worse (6.6) |
| No global z-score | raw units, no clipping | `--no_zscore` | tried, diagnostic (6.7) |
| Per-slide quantile normalisation | per-slide distribution matching | not built | **not run** (section 10) |

## 3. Size of the effect

### 3.1 Current numbers (updated phase 1 training sets, 3 seeds)

Slide-mean accuracy %, annotated regions / all classified detections of the 6 reference slides per stain.

| Stain | MLP | MLP centred | Gain | Fusion | Fusion centred | Gain |
|---|---|---|---|---|---|---|
| Ki67 | 82.80 / 76.76 | 87.46 / 83.84 | +4.66 / +7.09 | 84.76 / 78.14 | 88.42 / 82.19 | +3.66 / +4.05 |
| PR | 93.62 / 88.11 | 93.01 / 88.95 | -0.62 / +0.84 | 94.38 / 85.81 | 95.87 / 89.48 | +1.49 / +3.67 |
| ER | 95.63 / 89.96 | 95.61 / 89.72 | -0.02 / -0.24 | 93.99 / 88.91 | 94.71 / 89.10 | +0.72 / +0.19 |

Fusion = QuPath + two-scale LEMON (10 + 50 um, 768 dims, no PCA, 876 inputs); only the QuPath block is centred.

- Ki67 gains most, on both test sets, for both inputs.
- For the QuPath MLP, centring is neutral on PR and ER annotated regions. For fusion it helps PR on all detections (+3.7), mostly by repairing a weak uncentred fusion (85.81).
- Centring is a bigger effect than LEMON: on Ki67, centred QuPath (87.46 / 83.84) beats uncentred fusion (84.76 / 78.14) by 2.7 / 5.7 points.

### 3.2 Older comparison of normalisation variants (Ki67, old training set)

Annotated reference and the labelled-binary 3k subset (superseded as a test set, but it is where the variants were separated). 3 seeds.

| Model | Annotated | Labelled-binary (3k subset) |
|---|---|---|
| MLP | 83.06 | 87.26 |
| Set transformer, 48 random same-slide nuclei (`part_shuffle48`) | 86.39 | 89.54 |
| MLP, centred with scored-nuclei mean | 85.73 | 84.03 |
| MLP, z-scored with scored-nuclei mean and SD | 85.79 | 85.12 |
| **MLP, centred with whole-slide mean** | **87.29** | **91.25** |
| MLP, z-scored with whole-slide mean and SD | 85.01 | 81.47 |

Whole-slide centring is best on both test sets. Every variant that uses the scored nuclei, or divides by an SD, is worse on at least one of them.

## 4. Do the slides actually differ? Feature offsets

`train.py` prints, for every slide, the distance between its whole-slide mean and the training mean in global-z units. The largest per-feature shifts on the Ki67 reference slides are in stain intensity, mostly the smoothed (50 and 75 um neighbourhood) features:

| Slide | Feature | Shift (training SD) |
|---|---|---|
| PLS24-009859 | smoothed DAB Min | +1.76 |
| PLS24-009859 | smoothed DAB Mean | +1.45 |
| RDS24-012921 | smoothed Hematoxylin Min | +2.05 |

A shift of 1.5 to 2 training SDs applied to every nucleus of a slide is large enough to push many nuclei across a learned decision boundary. These are offsets of the whole slide, i.e. staining or scanning differences, not differences in tumour content.

## 5. Why centring helps: the evidence

### 5.1 It fixes the threshold, not the ranking

QuPath MLP, Ki67, seed 42, all detections, uncentred -> centred (old training set).

| Slide | True Tumor fraction | Predicted Tumor fraction | Accuracy | AUC |
|---|---|---|---|---|
| CIS24-000938 | 0.54 | 0.32 -> 0.59 | 74.4 -> 86.3 | 0.925 -> 0.936 |
| FHS24-019049 | 0.42 | 0.23 -> 0.45 | 70.4 -> 73.4 | 0.777 -> 0.813 |
| MIS24-007597 | 0.67 | 0.38 -> 0.67 | 66.2 -> 84.9 | 0.833 -> 0.916 |
| PLS24-009859 | 0.35 | 0.59 -> 0.36 | 75.2 -> 92.8 | 0.969 -> 0.977 |
| RDS24-012921 | 0.25 | 0.15 -> 0.37 | 83.3 -> 77.9 | 0.863 -> 0.870 |
| RVS24-009627 | 0.68 | 0.66 -> 0.63 | 86.5 -> 85.4 | 0.925 -> 0.922 |

- On CIS24 and PLS24 the uncentred model already separates the classes well (AUC 0.93 and 0.97) but calls the wrong share of nuclei Tumor (0.32 instead of 0.54; 0.59 instead of 0.35). Centring brings the predicted fraction to within 0.05 of the truth and accuracy jumps 12 and 18 points while AUC barely moves.
- MIS24 is the exception where ranking also improves (AUC +0.08).
- RDS24 gets worse: its predicted fraction overshoots (0.15 -> 0.37 against 0.25). Section 6.4.

So most of the centring gain is a **per-slide threshold (calibration) correction**: the offset slides the whole score distribution of a slide sideways, and centring slides it back.

### 5.2 The same correction, learned: random same-slide sets

A set transformer fed 48 randomly chosen nuclei **from the same slide** (no spatial neighbourhood) beat the MLP by +3.3 points on Ki67 annotated regions (86.39 vs 83.06, 5/6 slides), while spatially grouped sets did not (`set32`: -0.03). Hand-made centring with scored-nuclei statistics recovered +2.7 of those +3.3 points, and whole-slide centring went beyond it (87.29). Once both were centred, the set models and the MLP landed within 86.7-87.8.

Reading: the set model's gain came from comparing each nucleus with other nuclei of its own slide, which is a learned version of subtracting the slide mean. Neighbourhood context itself added nothing.

### 5.3 Which features carry the offset: subset ablation

MLP, Ki67, updated training set, 3 seeds. Each row centres only the named group; all other features stay globally z-scored. "Recovered" is the share of the full centring gain (+4.66 annotated, +7.09 all detections).

| Centred features | Count | Annotated | All detections | Recovered |
|---|---|---|---|---|
| none | 0 | 82.80 | 76.76 | 0% / 0% |
| all | 108 | 87.46 | 83.84 | 100% / 100% |
| smoothed (50 and 75 um, all kinds) | 44 | 87.42 | 83.20 | 99% / 91% |
| smoothed stain intensity | 30 | 87.23 | 82.64 | 95% / 83% |
| own-nucleus stain intensity | 15 | 86.15 | 81.14 | 72% / 62% |
| all stain intensity (own + smoothed) | 45 | 87.46 | 83.05 | 100% / 89% |
| all own-nucleus (intensity, texture, shape) | 64 | 86.47 | 82.05 | 79% / 75% |

Stain intensity = DAB, Hematoxylin and OD Sum: Max, Mean, Median, Min, Std.dev. Groups are defined in `feature_groups.py` from the feature names, before any run.

- **Stain intensity carries the offset.** The 45 intensity features alone match full centring on annotated regions and reach 89% on all detections.
- **Own and smoothed intensity carry the same offset.** Each alone recovers most of it (72% and 95%), far more than 100% combined. The smoothed features are averages of the own ones over neighbouring nuclei, so both see the slide's stain level; correcting either removes most of the error.
- **Smoothed features matter slightly more** (99% vs 79% for the whole blocks). This fits the hypothesis that the MLP leans on the neighbourhood stain level, but does not prove it; the test would be removing those features, which was ruled out because the 108 features are always used.
- On all detections every subset falls 0.6-1.2 points short of full centring, so features outside the intensity groups contribute a little there.

Differences under about 0.2 points (about 4% of the annotated denominator) are noise at 3 seeds and 6 slides.

### 5.4 Not specific to the MLP: LightGBM

LightGBM gains from centring on Ki67 too (+3.50 / +4.95, against +4.66 / +7.09 for the MLP). A tree model is not invariant to a per-slide shift, because each slide moves by a different amount, so the gain shows the offset is in the features. The MLP gains more, so it was somewhat more sensitive to the offset uncentred. Full LightGBM results: section 8.

## 6. Where centring fails, and why

### 6.1 Statistics from the scored nuclei

Centring with the mean of the nuclei being scored (instead of the whole slide) helped on annotated regions (+2.7) but **hurt** on the labelled-binary subset (87.26 -> 84.03), with RDS falling from 95.6 to 65.9. The scored nuclei are a non-random subset with their own class mix, so their mean contains real biology (how much tumour is in the scored region), and subtracting it removes signal. Whole-slide statistics fixed this (RDS back to 96.0, labelled-binary 91.25). **The statistic has to come from a population whose class mix does not depend on what is being scored.**

### 6.2 Dividing by the slide SD

Adding the scale step (whole-slide z-scoring) was worse than centring alone on both test sets (85.01 vs 87.29 annotated; 81.47 vs 91.25 labelled-binary), with RDS labelled-binary at 43.9. The first hypothesis was that each slide's SD is inflated by outlier or non-nucleus detections (debris, folds, edge artefacts). **The robust-scale test (section 6.6) does not support that:** a median/IQR scale, which ignores outliers, was worse still. The current reading is that the per-slide spread carries real information and dividing by it, especially for near-constant features, adds noise. The mean shift is the useful part; the scale term hurts. Not tested further.

### 6.3 Centring the LEMON embeddings

Also centring the LEMON block per slide (`--lemon_center`), Ki67, 3 seeds: +0.2 to +0.5 on annotated regions but -0.9 to -1.7 on all detections, for both the plain and the Y-shaped fusion network. Only annotated and context nuclei of the training slides were embedded, so the LEMON slide mean is taken over a class-biased subset, the same failure as 6.1. Not used.

### 6.4 Over-correction when a slide's tumour content is unusual

RDS24 Ki67 gets worse with centring (all detections 83.3 -> 77.9; predicted Tumor fraction 0.15 -> 0.37 against a true 0.25). Its annotated nuclei differ strongly from its whole slide. Any per-slide mean also contains the slide's biology: a slide that is mostly Tumor has a higher mean DAB because of the tumour, not only because of staining, and centring partly removes that. This is the known weakness of batch correction when a biological variable is unevenly spread across batches (section 9).

### 6.5 Trees on PR

LightGBM on PR loses 3.5 points on annotated regions with centring (92.77 -> 89.23), while the MLP loses only 0.6. On all detections LightGBM is flat (-0.04). Not yet explained; a per-slide check (one slide like RDS24 dominating) is the first thing to look at.

### 6.6 Robust statistics, transforms, and the sampled mean (6 December)

MLP, QuPath features only, updated training sets, 3 seeds, slide-mean accuracy % (annotated / all detections). All variants use the same flags as the centred mean plus the flags listed; slide statistics for the last four rows come from a seeded random sample of up to 50,000 detections per slide (`slide_stats.py`), cached.

| Stain | Centred mean (exact) | Mean, 50k sample | Median | Yeo-Johnson + mean | Median + IQR scale |
|---|---|---|---|---|---|
| Ki67 | 87.46 / 83.84 | 87.46 / 83.86 | 85.11 / 79.68 | 86.73 / 82.86 | 82.82 / 76.74 |
| PR | 93.01 / 88.95 | 93.03 / 88.97 | 90.98 / 82.28 | 92.56 / 87.91 | 85.78 / 79.01 |
| ER | 95.61 / 89.72 | 95.61 / 89.71 | 92.47 / 86.49 | 94.82 / 88.79 | 87.88 / 81.59 |

Change against the exact centred mean (annotated / all detections):

| Variant | Ki67 | PR | ER |
|---|---|---|---|
| Mean, 50k sample | 0.00 / +0.02 | +0.02 / +0.02 | 0.00 / -0.01 |
| Median | -2.35 / -4.16 | -2.03 / -6.67 | -3.14 / -3.23 |
| Yeo-Johnson + mean | -0.73 / -0.98 | -0.45 / -1.04 | -0.79 / -0.93 |
| Median + IQR scale | -4.64 / -7.10 | -7.23 / -9.94 | -7.73 / -8.13 |

- **Sampling is not an issue.** The sampled mean reproduces the exact whole-slide mean within 0.03 points on every stain (Ki67 seed 42: 0.87410 / 0.83757 vs 0.87411 / 0.83754), so the other rows are fair comparisons.
- **The median is worse than the mean on every stain** (2-3 points annotated, 3-7 all detections). Hypothesis, untested: many QuPath features are skewed or zero-heavy, so the mean tracks tail mass (for example the share of strongly stained nuclei), which the median ignores.
- **Yeo-Johnson before centring does not help** (0.5-1.0 points worse). Skew correction adds nothing on top of centring. Without centring, Yeo-Johnson and a quantile-normal transform were also no better than the plain z-score: Yeo-Johnson 83.76 / 77.53 (Ki67), 93.29 / 88.84 (PR), 95.63 / 90.81 (ER); quantile 83.63 / 77.23, 92.73 / 87.93, 94.15 / 88.90, against 82.80 / 76.76, 93.62 / 88.11, 95.63 / 89.96 for the z-score.
- **Median + IQR scaling is the worst variant, and falls below no centring on PR and ER.** On Ki67 it returns to the uncentred level (82.82 / 76.74 against 82.80 / 76.76); on PR it is 7.8 / 9.1 below uncentred, on ER 7.8 / 8.4 below. It bundles the median change with the scale change, so compared with the median row the scale step alone costs a further 2.3 to 5.2 annotated and 2.9 to 5.0 all-detection points.
- **Clipping is not a problem.** Only 25 of 18,489,276 z-scored values exceeded +-20 (clipping check, 3 December).
- All gaps above are several points, well beyond 3-seed noise. No variant beat the mean, so nothing was selected on the reference slides.

### 6.7 Global z-scoring vs per-slide centring (`--no_zscore`, 6 December)

`--no_zscore` skips the global z-score and the +-20 clip (raw units; centring then subtracts each slide's raw mean). MLP, 3 seeds, annotated / all detections.

| Stain | z-scored | no z-score | z-scored + centred | no z-score + centred |
|---|---|---|---|---|
| Ki67 | 82.80 / 76.76 | 82.79 / 77.20 | 87.46 / 83.84 | 85.69 / 80.25 |
| PR | 93.62 / 88.11 | 91.85 / 86.26 | 93.01 / 88.95 | 91.82 / 89.18 |
| ER | 95.63 / 89.96 | 95.21 / 89.04 | 95.61 / 89.72 | 95.26 / 88.96 |

- **Centring works without z-scoring.** Ki67: +2.9 / +3.1 without z-score, +4.7 / +7.1 with. The gain comes from removing the per-slide offset, not from rescaling.
- **Z-scoring adds a smaller, separate gain once centred** (Ki67 1.8 / 3.6 points on top of centring alone). My guess, untested, is feature scaling and clipping helping optimisation.
- **Uncentred Ki67 does not need z-scoring** (BatchNorm in the MLP probably absorbs the scale); PR needs it (-1.8 / -1.9 without).
- Global z-scoring uses one mean for all slides, so it cannot remove per-slide offsets. It is not the same operation as centring.

## 7. Stain dependence, and cross-validation vs the reference slides

Change from centring, MLP, old training set. CV = 5-fold slide-grouped cross-validation on the training slides (seed 42); reference = annotated reference regions (3 seeds).

| Stain | CV gain | Reference gain |
|---|---|---|
| Ki67 | +0.42 | +4.23 |
| PR | +5.93 | +0.05 |
| ER | +3.58 | -0.25 |

On Ki67 the reference slides are offset from the training slides and centring fixes that; inside the training cohort, Ki67 slides are already similar, so CV gains little. On ER and PR it is the other way round: training slides differ from each other (CV gains), but the reference slides happen to sit close to the training mean (no reference gain). So centring is not a "reference-slide trick". It helps wherever slides in the evaluation set differ from the slides the model was trained on, and how much depends on the stain and the cohort. With only 6 reference slides per stain, which stain shows the effect is partly luck of the draw.

## 8. LightGBM baseline

### 8.1 Setup

`lgbm_model.py`, called from `train.py --lgbm`. Same inputs, same centring flags, same scoring and RESULT line as the MLP. Fixed settings chosen in advance (500 trees, 63 leaves, learning rate 0.05, row and column subsampling 0.8, `reg_lambda` 1, `min_child_samples` 100); no early stopping and no tuning on reference slides. Sample weights are the MLP's own 1/count^0.5, normalised to mean 1, so both models have the same effective class prior. Training accuracy is about 0.998: the trees nearly memorise the training slides.

### 8.2 Results (updated training sets, 3 seeds)

Annotated regions / all detections.

| Stain | MLP | LightGBM | MLP centred | LightGBM centred | Centring gain, MLP | Centring gain, LightGBM |
|---|---|---|---|---|---|---|
| Ki67 | 82.80 / 76.76 | 83.71 / 77.99 | 87.46 / 83.84 | 87.20 / 82.95 | +4.66 / +7.09 | +3.50 / +4.95 |
| PR | 93.62 / 88.11 | 92.77 / 87.99 | 93.01 / 88.95 | 89.23 / 87.96 | -0.62 / +0.84 | -3.54 / -0.04 |
| ER | 95.63 / 89.96 | 92.95 / 88.25 | 95.61 / 89.72 | 95.71 / 90.55 | -0.02 / -0.24 | +2.75 / +2.30 |

### 8.3 Findings

- **Centred, the MLP and LightGBM are close.** MLP ahead on Ki67 (+0.3 / +0.9) and PR (+3.8 / +1.0); LightGBM ahead on ER (+0.1 / +0.8). The MLP is not clearly better than a tree baseline on ER.
- **Uncentred**, LightGBM is ahead on Ki67 (+0.9 / +1.2) and behind on PR and ER.
- **Centring gain differs by model and stain.** Ki67: both gain, the MLP more. ER: trees need centring (+2.8 / +2.3), the MLP does not. PR: centring hurts trees on annotated regions (-3.5).
- So the stain offset is a property of the features (Ki67 gain in both models), but how much it hurts depends on the model: the MLP is more robust to the ER offset, trees are more robust to the Ki67 offset.
- LightGBM is almost deterministic across seeds, so the seed spread understates the uncertainty; the 6 reference slides dominate it. Differences under about 1 point are not meaningful.

### 8.4 Next for LightGBM

1. Per-slide table for PR centred LightGBM, to see whether one slide explains the -3.5.
2. Gain or SHAP feature importances, uncentred vs centred, to check whether the stain-intensity features dominate as in the subset ablation.
3. The subset-centring ablation with `--lgbm` on all three stains, to see whether trees and the MLP draw on the same offset.
4. Report it in the thesis as the standard tabular baseline, with the settings fixed in advance.

## 9. Is this harmonization? Yes, a simple form of it

In radiomics (CT, MRI, PET) features extracted from images vary with scanner, protocol and reconstruction, a "centre effect". The standard fix is **ComBat**, a batch-correction method from genomics that models each feature as a global mean plus an **additive** batch effect gamma and a **multiplicative** batch effect delta, estimated per batch with empirical Bayes and then removed. Orlhac et al. introduced it for PET radiomics, and it is now widely used for CT, MRI and PET features.

Mapping to this project:

| ComBat | This project |
|---|---|
| batch = scanner, site or protocol | batch = slide (staining run, scanner, section) |
| features = radiomic features | features = 108 QuPath features per nucleus |
| additive effect gamma (location) | the per-slide mean that centring subtracts |
| multiplicative effect delta (scale) | the per-slide SD that z-scoring divides by (tried, hurts) |
| empirical Bayes: shrink batch estimates toward a common prior | not used; plain means (each slide has thousands to millions of detections, so shrinkage would change little) |
| biological covariates kept in the model so they are not removed | not used; the slide mean can include real tumour content (section 6.4) |
| fitted on all data, batches known | fitted per slide from its own detections, so any new slide can be corrected at deployment without retraining |

So whole-slide centring is **location-only, per-slide harmonization in the feature domain**, without shrinkage and without covariates. Image-domain stain normalisation (Macenko, Reinhard, Vahadane) is the other family; it changes pixels before feature extraction, and was not used here.

Two ComBat lessons transfer directly:

- **Scale correction was less useful than location correction here**, with plain SD (6.2) and with a robust IQR scale (6.6); the robust scale did not rescue it, so the outlier explanation for the SD result is not supported. A ComBat-style scale term with empirical Bayes shrinkage has not been tried.
- **If a biological factor is unevenly distributed across batches and not modelled, harmonization partly removes the biology.** Here the biological factor is the slide's tumour fraction. That is the RDS24 failure (6.4) and the scored-nuclei failure (6.1). A covariate-aware version would need each slide's tumour fraction, which is unknown at test time; the EM prior estimate (section 10) could supply it.

Possible extensions, none run: ComBat itself with slide as batch (location and scale with empirical Bayes) and per-slide quantile normalisation (match each slide's per-feature distribution to the training distribution). Median and IQR were run and did not help (6.6).

## 10. What has and has not been tested

| Idea | Status | Result or reason |
|---|---|---|
| Whole-slide mean centring | done, all stains, MLP, fusion, LightGBM | main result; Ki67 +4.7 / +7.1 |
| Scored-nuclei mean centring | done, Ki67 | fragile, breaks on a different scored subset |
| Divide by slide SD (scored or whole-slide) | done, Ki67 | hurts; outlier explanation not supported (6.2, 6.6) |
| Centring the LEMON block | done, Ki67 | hurts on all detections |
| Centring only feature subsets | done, Ki67, MLP | stain intensity carries the offset |
| Mean from a 50k sample | done, all stains | identical to the exact mean |
| Median centring | done, all stains | worse by 2-3 / 3-7 points (6.6) |
| Median + IQR scaling | done, all stains | worst variant (6.6) |
| Yeo-Johnson / quantile transform, uncentred | done, all stains | no gain over z-score (6.6) |
| Yeo-Johnson then centring | done, all stains | 0.5-1.0 points worse (6.6) |
| No global z-score, with and without centring | done, all stains | centring works without it; z-score is a separate, smaller effect (6.7) |
| Clipping at +-20 | checked | 25 of 18,489,276 values |
| Per-slide quantile normalisation | **not run** | would need per-slide distributions beyond the sample statistics |
| ComBat (location + scale, empirical Bayes) | **not run** | would show whether a principled scale term helps where plain SD and IQR did not |
| EM prior adjustment (Saerens et al.) | **not run** | tests 5.1 directly: if correcting each slide's class prior alone recovers most of the gain, centring is a calibration fix |
| BBSE (black-box shift estimation) | **not run** | lower priority; needs out-of-fold CV predictions and estimates the same quantity as EM |
| Intensity-only centring as the final model | **not validated** | chosen from reference results here; would need CV on training slides |
| Subset ablation on PR, ER, LightGBM | **not run** | - |

## 11. Next steps, in order

1. **EM prior adjustment** on the uncentred and centred MLP. Needs per-nucleus probabilities on the reference sets (`--save_pred`) and the effective training prior, which is the class mix after 1/count^0.5 weighting, not the raw mix. Check calibration first.
2. **LightGBM follow-ups** (section 8.4).
3. **Subset ablation on PR and ER**, MLP and LightGBM.
4. **Median-vs-mean check** (untested hypothesis in 6.6): compare per-feature median and mean offsets across slides for the stain-intensity features using the `slide_stats` cache.
5. Optional: ComBat with slide as batch, as the standard harmonization baseline reviewers will recognise.

Robust slide statistics, previously step 2, are done and did not help.

## 12. Caveats

- 6 reference slides per stain from 6 cases, 3 seeds. Differences under about 1 point are within noise; the gaps in 6.6 are several points.
- The all-detection labels are another classifier's calls, not pathologist labels, so those numbers measure agreement with that classifier.
- `center` vs `z` was first chosen after seeing Ki67 reference results. ER and PR, the LightGBM runs, the subset ablation and the robust-statistic runs were run afterwards with the choice fixed; none of the 6 December variants was selected using the reference slides.
- Sections 3.2, 4, 5.1, 5.2, 6.1-6.4 and 7 use the training sets before the phase 1 update. The phase 1 re-run moved centred QuPath by under 0.4 points.
- The explanation (additive stain offset -> threshold shift) is supported by four independent lines of evidence but has not been tested by removing the intensity features or by EM prior correction.
- The median-versus-mean and scale-step explanations in 6.2 and 6.6 are hypotheses, not tested.

## Sources

- Orlhac F. et al., "A guide to ComBat harmonization of imaging biomarkers in multicenter studies", J Nucl Med 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC8805779
- Da-ano R. et al., "Performance comparison of modified ComBat for harmonization of radiomic features for multicenter studies", Sci Rep 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7314795
- Impact of ComBat harmonization on PET radiomics-based tissue classification (dual-centre PET/MRI and PET/CT), J Nucl Med 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9536705
- Horng H. et al., OPNested ComBat, Sci Rep 2022. https://pmc.ncbi.nlm.nih.gov/articles/pmid/36348002
- TRAECR, PET preprocessing tool (ComBat and uneven biological covariates). https://arxiv.org/pdf/2511.04458
- Saerens M., Latinne P., Decaestecker C., "Adjusting the outputs of a classifier to new a priori probabilities", Neural Computation 2002 (EM prior adjustment; not opened here).
- Lipton Z. et al., "Detecting and correcting for label shift with black box predictors", ICML 2018 (BBSE; not opened here).
