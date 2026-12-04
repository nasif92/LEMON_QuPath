# LEMON + QuPath: results summary

Nov 23, 2026 · @Nasif Hossain

## Question and answer

Frozen LEMON embeddings improve on QuPath alone in cross-validation on the 86 training slides (+4.3 points slide-mean accuracy with a two-scale 10 + 50 µm crop, p < 0.001), but not on the 18 untouched reference slides (+0.06 points, p = 0.93). The reference slides are the cleaner test, so no LEMON gain on held-out cases has been shown. Earlier 10 µm results on the reference slides: +0.4 points over all 108 QuPath features (p = 0.49), and LEMON alone about +2.3 over QuPath's own-nucleus features.

**Update, 3 December.** After the phase 1 annotation update, QuPath-only and fusion were re-run on the new training sets (30 slides per stain, 90 in total). The numbers move by under 1 point in almost every cell and the conclusion stays: fusion beats centred QuPath clearly only on PR (+2.9 points on annotated regions, +0.5 on all detections); on Ki67 it wins on annotated regions (+1.0) and loses on all detections (-1.7), and on ER it is slightly worse on both (-0.9, -0.6). Details are in the section "Phase 1 annotation update and re-run".

**Task.** Tumor vs Non Tumor classification of nuclei in ER, PR and Ki67 IHC breast cancer slides. Other labels (Ghost, Normal Epithelium, MIXED, Artifact, BadTissue) are dropped.

**Test data.** 18 reference slides, never used for training or tuning: 6 cases, each stained for ER, PR and Ki67. Test nuclei: Ki67 20,769, PR 10,016, ER 16,072.

**Training data.** One model per stain, trained on annotation phases 1 to 3 with the phase 1 annotations updated on 2 December: Ki67 171,197 nuclei (30 slides), PR 172,655 (30), ER 152,932 (30). Before that update the training sets were Ki67 179,999 nuclei (28 slides), PR 120,900 (28), ER 167,045 (30); the cross-validation, the 10 µm reference results and the LEMON-alone results below were run on those older sets. The first 10 µm reference run, reported below, used the earlier annotation set (Ki67 185,526, PR 123,231, ER 170,590).

**Model.** MLP with hidden layers 96-48-24-12-6, dropout 0.5, learning rate 1e-4, batch 10,000, class reweighting power 0.5, 200 epochs with a cosine schedule, final epoch kept. Three seeds (42, 43, 44).

**Inputs.** QuPath features (108 including aspect ratio; 44 neighbourhood, 64 own-nucleus). LEMON: frozen ViT-S/8, 384 dimensions per crop, each crop resized to 40 x 40. The first runs used a 10 µm crop centred on each nucleus (about 38 px at the slides' 0.263 µm/px). Later runs tried 15, 20, 30 and 50 µm crops and a two-scale input: the 10 µm and 50 µm embeddings concatenated (768 dimensions, 876 inputs with QuPath).

**Metric.** Slide-mean accuracy: the mean over the 6 reference slides of each slide's accuracy, averaged over seeds.

## Reference slides, 10 µm crop: results by stain

LEMON plus all QuPath features gains on Ki67 and PR and loses on ER; the three-stain average is 0.914 against 0.910. Slide-mean accuracy, mean ± SD over 3 seeds, on the 6 reference slides per stain.

| Configuration | Ki67 | PR | ER | Mean of 3 stains |
| --- | --- | --- | --- | --- |
| QuPath all (108) | 0.840 ± 0.002 | 0.931 ± 0.004 | **0.958 ± 0.001** | 0.910 |
| LEMON + QuPath all | **0.852 ± 0.001** | **0.940 ± 0.004** | 0.950 ± 0.001 | 0.914 |
| LEMON + QuPath all, PCA to 32 | 0.838 ± 0.011 | 0.922 ± 0.020 | 0.953 ± 0.004 | 0.904 |
| LEMON alone (384) | 0.822 ± 0.002 | 0.911 ± 0.002 | 0.882 ± 0.002 | 0.872 |
| QuPath neighbourhood (44) | 0.818 ± 0.008 | 0.904 ± 0.011 | 0.949 ± 0.004 | 0.890 |
| LEMON + QuPath neighbourhood | 0.846 ± 0.007 | 0.937 ± 0.008 | 0.951 ± 0.003 | 0.912 |
| QuPath own-nucleus (64) | 0.769 ± 0.003 | 0.883 ± 0.004 | 0.896 ± 0.002 | 0.849 |

The first six rows were planned before any result was seen. The own-nucleus row was added afterwards to test whether LEMON replaces those features, so treat it as exploratory.

The own-nucleus row comes from separate per-stain runs. A single run trained on all three stains together scored 0.764 (Ki67), 0.891 (PR) and 0.912 (ER); ER is 1.6 points higher than the per-stain run, more than the seed spread. This was not studied further.

## Paired comparisons over 18 slides

Only the neighbourhood comparison reaches p < 0.05, and the 18 slides are not independent. Each comparison pairs the same slide under two configurations, averaged over 3 seeds.

| A vs B | Mean difference (A - B) | A better on | Paired t-test |
| --- | --- | --- | --- |
| LEMON + all vs QuPath all | +0.44 points | 11 of 18 | t = 0.70, p = 0.49 |
| LEMON + neighbourhood vs QuPath neighbourhood | +2.16 points | 13 of 18 | t = 2.79, p = 0.012 |
| LEMON + neighbourhood vs QuPath all | +0.20 points | 8 of 18 | t = 0.33, p = 0.75 |
| LEMON alone vs QuPath own-nucleus (64) | +2.26 points | 11 of 18 | not recorded |

**Slides are grouped by case.** The 18 slides are 6 cases stained three ways. Averaging the neighbourhood difference per case gives +2.2, +1.3, +0.9, +1.4, +2.1 and +5.1 points: all six cases are positive. A t-test on those six numbers gives roughly t = 3.4, p = 0.02 (my arithmetic from the per-slide table, not a script output).

**LEMON alone vs own-nucleus features is uneven.** The median slide gains 1.4 points; four slides gain 7 to 12 points (Ki67 MIS, PR FHS, Ki67 RVS, Ki67 FHS). By stain: Ki67 +5.3 points (5 of 6 slides better), PR +2.8 (4 of 6), ER -1.4 (2 of 6).

**One slide stands out.** Ki67 RDS24-012921 is worse with LEMON in the all-feature and neighbourhood comparisons (-6.6 and -4.5 points) and one of the two hardest slides (accuracy about 0.72). Nothing has been checked on why.

## Cross-validation on the training slides, 10 µm crop

To test LEMON before touching the reference slides, I ran 5-fold cross-validation grouped by slide on the 86 training slides (Ki67 28, PR 28, ER 30), with the same folds for every configuration. Fusion beats QuPath all by +1.8 points (p = 0.014); LEMON alone beats own-nucleus features by +2.4 (p < 0.001). Slide-mean accuracy, seed 42, updated annotations.

| Configuration | Ki67 | PR | ER | Mean of 3 stains |
| --- | --- | --- | --- | --- |
| QuPath all (108) | 0.8465 | 0.8469 | 0.9056 | 0.8663 |
| LEMON + QuPath all | 0.8711 | 0.8795 | 0.9047 | 0.8851 |
| LEMON + QuPath all, PCA to 32 | 0.8373 | 0.8405 | 0.9015 | 0.8598 |
| LEMON alone | 0.8365 | 0.8671 | 0.8977 | 0.8671 |
| QuPath neighbourhood (44) | 0.8334 | 0.8118 | 0.8274 | 0.8242 |
| LEMON + QuPath neighbourhood | 0.8700 | 0.8793 | 0.9030 | 0.8841 |
| QuPath own-nucleus (64) | 0.8004 | 0.8355 | 0.8931 | 0.8430 |

Paired over the 86 held-out slides (A - B), 10 µm:

| A vs B | Mean difference | A better on | p |
| --- | --- | --- | --- |
| LEMON + all vs QuPath all | +1.83 points | 52 of 86 | 0.014 |
| LEMON + neighbourhood vs QuPath neighbourhood | +6.03 points | 57 of 86 | < 0.001 |
| LEMON + neighbourhood vs QuPath all | +1.73 points | 44 of 86 | 0.033 |
| LEMON alone vs QuPath own-nucleus | +2.36 points | 64 of 86 | < 0.001 |

The gain is concentrated in Ki67 (+2.5) and PR (+3.3); ER is a tie (-0.1). A first cross-validation on the earlier phase 2 annotations (85 slides) gave the same pattern: fusion +2.1 points over QuPath all, p = 0.002.

## Crop size and two-scale input

Larger crops help LEMON alone, fusion plateaus from 15 µm, and concatenating the 10 µm and 50 µm embeddings is best for every stain. Slide-mean accuracy on the training slides, seed 42, 5-fold cross-validation, same folds throughout.

| Crop | LEMON alone, mean | LEMON + QuPath all: Ki67 | PR | ER | Mean |
| --- | --- | --- | --- | --- | --- |
| 10 µm | 0.8671 | 0.8711 | 0.8795 | 0.9047 | 0.8851 |
| 15 µm | 0.8765 | 0.8806 | 0.8820 | 0.9091 | 0.8906 |
| 20 µm | 0.8813 | 0.8858 | 0.8826 | 0.9076 | 0.8920 |
| 30 µm | 0.8844 | 0.8930 | 0.8793 | 0.9040 | 0.8921 |
| 50 µm | 0.8832 | 0.8977 | 0.8709 | 0.9081 | 0.8922 |
| 10 + 50 µm (768 dimensions) | 0.8972 | 0.9055 | 0.8923 | 0.9154 | 0.9044 |

Single crops trade stains against each other: Ki67 keeps improving up to 50 µm (0.871 to 0.898) while PR peaks at 20 µm and falls to 0.871 at 50 µm. The two-scale input beats the best single size on all three stains. The sweep is one seed, and I chose the two-scale pair after seeing it, so treat it as exploratory.

## Cross-validation with the two-scale input (3 seeds)

With the 10 + 50 µm input, fusion beats QuPath all by +4.3 points (p < 0.001) and LEMON alone (0.898) beats all 108 QuPath features (0.858). Slide-mean accuracy on 86 training slides, mean over seeds 42, 43 and 44.

| Configuration | Ki67 | PR | ER | Mean of 3 stains |
| --- | --- | --- | --- | --- |
| QuPath all (108) | 0.8451 | 0.8286 | 0.9007 | 0.8581 |
| LEMON + QuPath all | 0.9048 | 0.8912 | 0.9102 | 0.9020 |
| LEMON + QuPath all, PCA to 32 | 0.8661 | 0.8566 | 0.9082 | 0.8770 |
| LEMON alone | 0.8928 | 0.8901 | 0.9120 | 0.8983 |
| QuPath neighbourhood (44) | 0.8345 | 0.8105 | 0.8317 | 0.8256 |
| LEMON + QuPath neighbourhood | 0.9062 | 0.8889 | 0.9116 | 0.9022 |
| QuPath own-nucleus (64) | 0.8012 | 0.8383 | 0.8942 | 0.8446 |

| A vs B | Mean difference | A better on | p |
| --- | --- | --- | --- |
| LEMON + all vs QuPath all | +4.31 points | 65 of 86 | < 0.001 |
| LEMON + neighbourhood vs QuPath neighbourhood | +7.67 points | 74 of 86 | < 0.001 |
| LEMON + neighbourhood vs QuPath all | +4.33 points | 66 of 86 | < 0.001 |
| LEMON alone vs QuPath own-nucleus | +5.29 points | 70 of 86 | < 0.001 |

By stain, LEMON + all vs QuPath all is Ki67 +6.0, PR +6.3 and ER +1.0. LEMON + neighbourhood (0.9022) matches LEMON + all (0.9020) with 64 fewer features. QuPath all on PR is unstable across seeds (0.847, 0.794, 0.846), which inflates the PR gap somewhat.

By annotation phase of the held-out slide (accuracy, mean over slides):

| Configuration | Phase 1 | Phase 2 | Phase 3 |
| --- | --- | --- | --- |
| QuPath all | 0.9581 | 0.8499 | 0.7827 |
| LEMON alone | 0.9630 | 0.8780 | 0.8634 |
| LEMON + QuPath all | 0.9728 | 0.8859 | 0.8574 |
| LEMON + QuPath neighbourhood | 0.9725 | 0.8838 | 0.8604 |

Phase 1 slides are near ceiling for every configuration; the gain is largest on phase 3 slides (+7.5 points). The p-values treat slides as independent, and the three seeds are averaged rather than counted as extra samples.

## Model size: ViT-B/8 vs ViT-S/8

The larger LEMON model (ViT-B/8, 768 dimensions per crop) gives no gain over ViT-S/8 in cross-validation. With the two-scale input, LEMON + QuPath scores 0.906 against 0.902 and LEMON alone 0.901 against 0.898, differences of 0.3 to 0.4 points that are within seed noise. Slide-mean accuracy on the 86 training slides, 5-fold; ViT-B/8 over 5 seeds for fusion and QuPath, and over the 4 seeds that trained for LEMON alone.

| Configuration | Ki67 | PR | ER | Mean of 3 stains |
| --- | --- | --- | --- | --- |
| QuPath all (108) | 0.846 | 0.837 | 0.902 | 0.862 |
| LEMON alone, ViT-S/8 | 0.893 | 0.890 | 0.912 | 0.898 |
| LEMON alone, ViT-B/8 | 0.896 | 0.893 | 0.913 | 0.901 |
| LEMON + QuPath all, ViT-S/8 | 0.905 | 0.891 | 0.910 | 0.902 |
| LEMON + QuPath all, ViT-B/8 | 0.911 | 0.895 | 0.911 | 0.906 |

At a single 10 µm crop (seed 42) ViT-B/8 is also within a point of ViT-S/8: LEMON alone 0.871 against 0.867, fusion 0.893 against 0.885.

One of five seeds (43) of ViT-B/8 LEMON alone collapsed to chance on all three stains (0.51 to 0.57), in every fold; fusion and the other seeds were unaffected. This is a training failure of the 6-unit MLP on the 1,536-dimensional input, not a property of the embeddings, and ViT-S/8 did not show it. The ViT-B/8 means above leave that seed out for LEMON alone; with it, the three-seed mean is 0.777. ViT-S/8 stays the choice: it is smaller and already extracted.

On the 18 reference slides the two models also give the same answer. Slide-mean accuracy with the two-scale input, 5 seeds for ViT-B/8 and 3 seeds for the other rows.

| Configuration | Mean of 3 stains | Difference from QuPath all | Better on | Paired p |
| --- | --- | --- | --- | --- |
| QuPath all (108) | 0.9104 |  |  |  |
| LEMON + QuPath all, ViT-S/8 | 0.9110 | +0.06 points | 10 of 18 | 0.93 |
| LEMON + QuPath all, ViT-B/8 | 0.9121 | +0.16 points | 10 of 18 | 0.84 |
| LEMON alone, ViT-S/8 | 0.9047 | -0.57 points | 10 of 18 | 0.50 |
| LEMON alone, ViT-B/8 | 0.9047 | -0.58 points | 11 of 18 | 0.55 |

The larger model does not move the reference result, and the same slides are weak for both (Ki67 RDS24-012921 and FHS24-019049, ER RVS24-009627). The choice between the two models was made from cross-validation, not from the reference slides.

## Reference slides with the two-scale input

On the 18 reference slides, LEMON + QuPath all and QuPath all tie: 0.9110 against 0.9104, fusion better on 10 of 18 slides, paired t-test p = 0.93. The cross-validation gain did not carry over. Slide-mean accuracy, mean ± SD over 3 seeds; training on the updated annotations, nothing tuned on these slides.

| Configuration | Ki67 | PR | ER | Mean of 3 stains |
| --- | --- | --- | --- | --- |
| QuPath all (108) | 0.8426 ± 0.0018 | 0.9326 ± 0.0022 | 0.9561 ± 0.0008 | 0.9104 |
| LEMON (10 µm) + QuPath all | 0.8509 ± 0.0015 | 0.9365 ± 0.0014 | 0.9479 ± 0.0004 | 0.9118 |
| LEMON (10 + 50 µm) + QuPath all | 0.8429 ± 0.0063 | 0.9456 ± 0.0029 | 0.9446 ± 0.0024 | 0.9110 |
| Difference, 10 µm minus QuPath | +0.83 | +0.39 | -0.82 | +0.13 |
| Difference, 10 + 50 µm minus QuPath | +0.03 | +1.30 | -1.15 | +0.06 |

Per slide, averaged over seeds (A = LEMON + QuPath all, B = QuPath all):

| Slide | A | B | A - B |
| --- | --- | --- | --- |
| Ki67 RDS24-012921 | 0.6586 | 0.7218 | -6.3 |
| ER RDS24-012921 | 0.9078 | 0.9417 | -3.4 |
| ER RVS24-009627 | 0.9166 | 0.9448 | -2.8 |
| Ki67 FHS24-019049 | 0.7015 | 0.7233 | -2.2 |
| ER FHS24-019049 | 0.8956 | 0.9172 | -2.2 |
| PR FHS24-019049 | 0.9583 | 0.9769 | -1.9 |
| PR RVS24-009627 | 0.9632 | 0.9697 | -0.7 |
| Ki67 CIS24-000938 | 0.9211 | 0.9226 | -0.2 |
| ER MIS24-007597 | 0.9882 | 0.9860 | +0.2 |
| PR PLS24-009859 | 0.9781 | 0.9744 | +0.4 |
| Ki67 MIS24-007597 | 0.9338 | 0.9286 | +0.5 |
| ER PLS24-009859 | 0.9782 | 0.9730 | +0.5 |
| ER CIS24-000938 | 0.9812 | 0.9740 | +0.7 |
| PR RDS24-012921 | 0.8915 | 0.8766 | +1.5 |
| Ki67 RVS24-009627 | 0.9345 | 0.9060 | +2.9 |
| PR CIS24-000938 | 0.9442 | 0.9150 | +2.9 |
| Ki67 PLS24-009859 | 0.9080 | 0.8533 | +5.5 |
| PR MIS24-007597 | 0.9382 | 0.8828 | +5.5 |

Fusion loses most on slides from cases RDS24-012921 and FHS24-019049, which are also among the lowest-accuracy slides for both models. It gains on a different set (Ki67 PLS24-009859, PR MIS24-007597). Eighteen slides from six cases cannot detect a one or two point difference. Re-run at 10 µm on the updated annotations (3 seeds), fusion also ties QuPath all: +0.13 points, better on 10 of 18 slides, p = 0.68 (ER -0.8, Ki67 +0.8, PR +0.4). The two-scale input did not improve the reference result over 10 µm (-0.07 points, p = 0.88). The earlier 10 µm run on the previous annotations gave +1.2 (Ki67), +0.9 (PR) and -0.8 (ER).

Training accuracy at the end of training is 0.984 for fusion and 0.960 for QuPath all; the extra fit does not carry to the reference slides.

## Follow-up tests (27 November)

Ki67 only unless stated. QuPath features are `all_derived` (108); fusion uses the two-scale 10 + 50 µm ViT-S/8 embeddings (768 dims, 876 inputs) unless stated. Cross-validation uses the training slides only; the reference slides were scored once per setting and not used to choose anything.

### Accuracy by annotation phase (cross-validation)

Slide-mean accuracy of the held-out slides, pooled over the three stains, grouped by the annotation phase of the slide (column order as printed by `cv.py`; the number of slides per phase is not yet recorded here).

| Setting, input | Phase 1 | Phase 2 | Phase 3 |
| --- | --- | --- | --- |
| 10 µm, QuPath | 0.9635 | 0.8575 | 0.7935 |
| 10 µm, LEMON alone | 0.9320 | 0.8657 | 0.8143 |
| 10 µm, fusion | 0.9635 | 0.8773 | 0.8263 |
| 10 + 50 µm, QuPath (3 seeds) | 0.9581 | 0.8499 | 0.7827 |
| 10 + 50 µm, LEMON alone (3 seeds) | 0.9630 | 0.8780 | 0.8634 |
| 10 + 50 µm, fusion (3 seeds) | 0.9728 | 0.8859 | 0.8574 |

With the two-scale input, fusion beats QuPath by +1.5 points on phase 1, +3.6 on phase 2 and +7.5 on phase 3, so most of the cross-validation gain comes from the later phases. LEMON alone beats QuPath by 8 points on phase 3, which is the opposite of its behaviour on the reference slides.

### Wider first layer (reference slides, seed 42)

10 µm fusion (492 inputs), uncentred.

| Hidden layers | Ki67 slide-mean | Final training accuracy |
| --- | --- | --- |
| 96, 48, 24, 12, 6 (default) | 0.851 | about 0.985 |
| 512, 96, 48, 24, 12, 6 | 0.840 | 0.967 |
| 512, 128, 96, 48, 24, 12, 6 | 0.847 | 0.964 |

No gain, and the wider networks fit the training set less, not more. The narrow first layer is not what limits the embeddings. One seed on six slides, so differences under about one point are noise.

### Whole-slide centring (Ki67)

Each slide's mean QuPath feature values, computed over every detection on the slide (no labels), are subtracted from its nuclei after the global z-score (`train.py --slide_norm center --slide_norm_stats all`). Only the QuPath block is centred; the LEMON columns are unchanged, since there are no embeddings for all detections. Three seeds (42, 43, 44).

| Test | QuPath, centred | Fusion, centred | Difference | Slides better | p |
| --- | --- | --- | --- | --- | --- |
| Reference slides (6) | 87.29 | 87.92 | +0.64 | 4/6 | 0.53 |
| Cross-validation (28 training slides) | 85.24 | 92.00 | +6.76 | 24/28 | < 0.001 |

Centring raises QuPath on the reference slides by about 3 to 4 points and does not change the pattern: LEMON gains strongly in cross-validation and ties on the reference slides. The centred QuPath and fusion numbers match the set-transformer project's `mlp_norm` (87.29) and `fus_mlp_norm` (87.84).

### Case-leakage check (Ki67)

The 28 Ki67 training slides come from 28 different cases, so no case is split across cross-validation folds. Case leakage does not explain the cross-validation gain.

### Random same-slide group size, set transformer (cross-validation, seed 42)

`train_partition.py --shuffle_sets`, QuPath input, same folds as the MLP runs.

| Model | Uncentred | Centred |
| --- | --- | --- |
| MLP | 84.65 | 85.07 |
| Set transformer, groups of 48 | 87.93 | 87.97 |
| Set transformer, groups of 96 | 87.72 | 87.96 |
| Set transformer, groups of 128 | 87.10 | 87.20 |

Larger groups do not help, and centring does not change the set model (it already compares nuclei within their slide). The gain over the uncentred MLP is about +3 points (48: +3.28, p = 0.044; seven comparisons on one seed, so not conclusive).

### Which gains carry from cross-validation to the reference slides (Ki67)

| Idea | Gain in cross-validation | Gain on reference slides |
| --- | --- | --- |
| Whole-slide centring, MLP | +0.4 | +4.2 |
| Random same-slide groups of 48 | +3.3 | +2.7 |
| Spatial groups of 32 | +5.7 | -0.03 |
| LEMON fusion, centred | +6.8 | +0.6 |

Reference figures for the set models come from the set-transformer project (3 seeds); cross-validation figures for them are seed 42. Gains based on slide-relative statistics carry over; gains based on the tissue around a nucleus (LEMON, spatial groups) do not. One explanation is that the training annotations are large single-class regions, so surrounding tissue predicts the region label within the training slides; this is a hypothesis and has not been tested.

## All detections, LEMON alone and fusion (30 November to 1 December)

On every classified detection of the 18 reference slides, fusion does not beat centred QuPath: Ki67 -2.1, ER -0.3, PR +0.1 points. Slide-mean accuracy, mean over seeds 42, 43 and 44. QuPath is the 108 `all_derived` features; fusion is QuPath plus the two-scale 10 + 50 µm ViT-S/8 embeddings (768 dims, no PCA, 876 inputs); centred means whole-slide centring of the QuPath block only.

The tables in this section were produced before the phase 1 update, on the training sets of 179,999, 120,900 and 167,045 nuclei. The re-run on the updated training sets is in the section "Phase 1 annotation update and re-run" and changes the QuPath and fusion numbers by under 1 point on annotated regions.

### Test set

The earlier labelled-binary test used about 3 to 5 thousand nuclei per slide for Ki67 and ER (about 5% of each slide); that subset is superseded. Every detection of the 6 reference slides per stain was embedded at both scales (about 1 hour for all six jobs) and scored: Ki67 3,004,058, ER 2,817,438 and PR 2,704,476 nuclei. The labels are another classifier's Tumor / Non Tumor calls (Ghost and BadTissue dropped), not pathologist labels, so these numbers measure agreement with that classifier. Which model produced the labels is not yet confirmed. A duplicate ER detection file for CIS24-000938 is excluded, so every stain has 6 slides.

### Fusion and QuPath, all detections vs annotated regions

| Stain | Test set | QuPath | QuPath centred | LEMON alone (MLP) | Fusion | Fusion centred |
| --- | --- | --- | --- | --- | --- | --- |
| Ki67 | All detections | 76.42 | 83.48 | 76.95 | 77.51 | 81.40 |
| Ki67 | Annotated regions | 83.06 | 87.29 | 84.90 | 84.30 | 87.91 |
| ER | All detections | 90.28 | 89.40 | 87.38 | 88.84 | 89.07 |
| ER | Annotated regions | 95.84 | 95.58 | 91.72 | 94.54 | 94.62 |
| PR | All detections | 88.12 | 89.25 | 85.39 | 86.23 | 89.34 |
| PR | Annotated regions | 92.90 | 92.95 | 94.38 | 94.64 | 95.71 |

Fusion minus QuPath (uncentred / centred): Ki67 +1.2 / +0.6 on annotated regions and +1.1 / -2.1 on all detections; ER -1.3 / -1.0 and -1.4 / -0.3; PR +1.7 / +2.8 and -1.9 / +0.1. PR has the largest swing between the two test sets. Differences under about 1 point are within noise with 6 slides. Centring helps Ki67 most (QuPath +7.1 on all detections), is neutral for PR and slightly negative for ER.

The fusion models here use two-scale LEMON without PCA, unlike the PCA-64 `fus_` runs in the set-transformer project; the numbers are not interchangeable.

### LEMON alone: linear probe and MLP

The LEMON authors evaluate frozen embeddings with a linear probe, so I ran logistic regression (standardised, class weights, C chosen by the same slide-grouped 5-fold CV on training slides) next to the MLP on the same input. Slide-mean accuracy; the MLP is the full 768-dim input, 3 seeds.

| Stain | Input | Probe: CV | Probe: annotated | Probe: all detections | MLP: annotated | MLP: all detections |
| --- | --- | --- | --- | --- | --- | --- |
| Ki67 | 10 µm | 83.30 | 81.33 | 74.52 |  |  |
| Ki67 | 10 + 50 µm | 87.96 | 83.99 | 76.94 | 84.90 | 76.95 |
| ER | 10 µm | not recorded | 87.00 | 83.81 |  |  |
| ER | 10 + 50 µm | 90.15 | 92.00 | 86.70 | 91.72 | 87.38 |
| PR | 10 µm | 85.97 | 90.13 | 84.46 |  |  |
| PR | 10 + 50 µm | 88.13 | 93.06 | 84.53 | 94.38 | 85.39 |

The MLP is within about 1 point of the linear probe on every stain and test set, so the classifier head is not what limits LEMON. Adding the 50 µm crop to the probe gains +2.7 (Ki67), +5.0 (ER) and +2.9 (PR) on annotated regions, but only +2.4, +2.9 and +0.1 on all detections. With 10 µm alone LEMON is below uncentred QuPath on every stain. LEMON alone does not beat centred QuPath, except PR on annotated regions (94.38 against 92.95, a tie within noise). CIS24-000938 is weak for LEMON on all detections in all three stains (MLP: Ki67 73.0, ER 70.2, PR 77.0, against 92.4, 84.8 and 94.6 on its annotated regions); the cause was not identified.

### Why centring changes Ki67 so much

QuPath MLP, Ki67, seed 42, all detections, predicted Tumor fraction and accuracy, uncentred to centred.

| Slide | True Tumor fraction | Predicted fraction | Accuracy | AUC |
| --- | --- | --- | --- | --- |
| CIS24-000938 | 0.54 | 0.32 to 0.59 | 74.4 to 86.3 | 0.925 to 0.936 |
| FHS24-019049 | 0.42 | 0.23 to 0.45 | 70.4 to 73.4 | 0.777 to 0.813 |
| MIS24-007597 | 0.67 | 0.38 to 0.67 | 66.2 to 84.9 | 0.833 to 0.916 |
| PLS24-009859 | 0.35 | 0.59 to 0.36 | 75.2 to 92.8 | 0.969 to 0.977 |
| RDS24-012921 | 0.25 | 0.15 to 0.37 | 83.3 to 77.9 | 0.863 to 0.870 |
| RVS24-009627 | 0.68 | 0.66 to 0.63 | 86.5 to 85.4 | 0.925 to 0.922 |

Most of the jump is a threshold shift: on CIS24 and PLS24 the uncentred model already ranks nuclei well (AUC 0.93 and 0.97) but calls the wrong share Tumor, and centring moves the cut-off back. PLS24 (the 15-point jump on annotated regions, 82.5 to 97.6) is reproduced and is correct. The largest shifts between a slide's whole-slide mean and the training mean are in the smoothed 50 and 75 µm context features, in stain intensity (PLS24 smoothed DAB Min +1.76 and Mean +1.45 training SD; RDS24 smoothed Hematoxylin Min +2.05). RDS24's annotated nuclei differ strongly from its whole slide, so centring over-corrects them. The explanation that the MLP leans on context features carrying a slide-level stain offset is a hypothesis; the test without those features has not been run. Centring is per-feature, per-slide mean subtraction using all detections of the slide and no labels, not stain normalisation of the image.

### Literature check and next steps

The LEMON paper (Chadoutaud et al., arXiv 2603.25802) trained on about 10 million H&E cell crops from TCGA at 40x, expects 40 x 40 px crops at 0.25 µm/px, and evaluates with logistic or ridge regression on frozen embeddings; it does not combine them with handcrafted features. No published recipe was found for a deep MLP on LEMON or for LEMON plus handcrafted fusion. A full search of papers citing LEMON or Nuc2Vec has not been done; two citing papers were found (arXiv 2611.26316 and 2611.19325).

The Y-shaped fusion network (QuPath branch 108, 96, 48; LEMON branch 768, 384, 192, 96, 48; merged before the final layers) was run on Ki67 and did not help, so it and the cross-attention variant are not pursued (see the phase 1 section below).

## Phase 1 annotation update and re-run (2 to 3 December)

Re-running QuPath-only and fusion on the updated phase 1 annotations changes the slide-mean accuracies by under 1 point on annotated regions, so the LEMON conclusion stands: fusion helps clearly only on PR. Reference slides are unchanged (6 per stain: Ki67 20,769, PR 10,016, ER 16,072 annotated nuclei; all detections as before), so old and new runs are scored on the same test nuclei and any difference comes from the training data.

### What changed in the training data

| Stain | Training nuclei, new (old) | Training slides, new (old) | Tumor fraction, new (old) |
| --- | --- | --- | --- |
| Ki67 | 171,197 (179,999) | 30 (28) | 0.462 (0.431) |
| PR | 172,655 (120,900) | 30 (28) | 0.385 (0.417) |
| ER | 152,932 (167,045) | 30 (30) | 0.408 (0.386) |

The export added two slides each for Ki67 and PR and also relabelled or trimmed existing regions: PR gained 43% more nuclei, and Ki67 and ER lost 5% and 8%, mostly Non Tumor nuclei. The class balance moved by about 3 points or less. There are now 30 training slides for every stain (90 in total), and the 86-slide cross-validation above was not re-run.

The LEMON embeddings were re-extracted for every nucleus (training, reference and all detections) at both scales from rebuilt per-stain manifests, about 1 hour for the six jobs. For Ki67, the 3,183,055 nuclei present in both the old and new files match to cosine similarity 0.999999 or higher (largest single-value difference 6e-3), so the extraction is reproducible; 12,969 nuclei are new. The old per-stain files also held the annotated nuclei of the other two stains (314,033 rows for Ki67); the new files hold only their own stain, and nothing in the fusion runs depended on those rows.

### QuPath and fusion on the updated training sets

Slide-mean accuracy, mean over seeds 42, 43 and 44; the value before the update is in brackets. Fusion is QuPath plus the two-scale 10 + 50 µm embeddings (876 inputs, no PCA); centred is whole-slide centring of the QuPath block.

| Stain | Test set | QuPath | QuPath centred | Fusion | Fusion centred | Fusion minus QuPath, centred |
| --- | --- | --- | --- | --- | --- | --- |
| Ki67 | Annotated regions | 82.80 (83.06) | 87.46 (87.29) | 84.76 (84.30) | 88.42 (87.91) | +0.96 |
| Ki67 | All detections | 76.76 (76.42) | 83.84 (83.48) | 78.14 (77.51) | 82.19 (81.40) | -1.65 |
| PR | Annotated regions | 93.62 (92.90) | 93.01 (92.95) | 94.38 (94.64) | 95.87 (95.71) | +2.86 |
| PR | All detections | 88.11 (88.12) | 88.95 (89.25) | 85.81 (86.23) | 89.48 (89.34) | +0.53 |
| ER | Annotated regions | 95.63 (95.84) | 95.61 (95.58) | 93.99 (94.54) | 94.71 (94.62) | -0.90 |
| ER | All detections | 89.96 (90.28) | 89.72 (89.40) | 88.91 (88.84) | 89.10 (89.07) | -0.62 |

- The update moves centred QuPath by +0.2, +0.1 and +0.0 points on annotated regions (Ki67, PR, ER) and by +0.4, -0.3 and +0.3 on all detections. Centred fusion moves by +0.5, +0.2 and +0.1 on annotated regions and +0.8, +0.1 and +0.0 on all detections.
- Centring still matters most for Ki67 (QuPath +4.7 on annotated regions and +7.1 on all detections) and is neutral for PR and ER on annotated regions.
- Fusion versus centred QuPath: PR is the only stain where fusion is ahead on both test sets; Ki67 is ahead on annotated regions only; ER is behind on both. With 6 reference slides and 3 seeds, differences under about 1 point are within noise, so only the PR annotated gain (+2.9) is solid.
- The old ER centred all-detection value in the table (89.40) is the one reported earlier in this document. The logs in `runs/lab_all` give 88.54 for the same configuration. The two have not been reconciled; against 88.54 the update would be +1.2 for that cell.

Not re-run on the updated annotations: slide-grouped cross-validation, LEMON alone (linear probe and MLP), the ViT-B/8 and crop-size comparisons, and all set-transformer models. Their numbers still describe the old training sets.

### Y-shaped fusion network (Ki67): no gain

Two MLP branches (QuPath 108, 96, 48; LEMON 768, 384, 192, 96, 48) concatenated and passed through a head (96, 48, 24, 12, 6, 2) trained jointly with one loss (415,652 parameters). Ki67 only, three seeds, trained on the old training set of 179,999 nuclei.

| Model | Annotated regions | All detections |
| --- | --- | --- |
| Fusion (plain MLP) | 84.30 | 77.51 |
| Fusion, Y-shaped | 85.01 | 76.82 |
| Fusion centred (plain MLP) | 87.91 | 81.40 |
| Fusion centred, Y-shaped | 87.44 | 80.30 |
| QuPath centred (for reference) | 87.29 | 83.48 |

Uncentred, the Y network is +0.7 on annotated regions and -0.7 on all detections; centred it is -0.5 and -1.1. The centred loss on all detections comes mainly from PLS24-009859 (-6.8 points); the other five slides average -0.1. It stays below centred QuPath alone. The Y network and the cross-attention variant are not pursued; ER and PR were not run, and the Y network was not re-run on the updated phase 1 data.

### Centring the LEMON block as well: no gain (Ki67)

The `--lemon_center` option subtracts each slide's mean from the LEMON block too, using the embedded nuclei of that slide. Ki67, three seeds, old training set.

| Model | Annotated regions | All detections |
| --- | --- | --- |
| Fusion centred, QuPath block only | 87.91 | 81.40 |
| Fusion centred, LEMON block centred as well | 88.40 | 80.53 |
| Y-shaped centred, QuPath block only | 87.44 | 80.30 |
| Y-shaped centred, LEMON block centred as well | 87.65 | 78.62 |

Centring the LEMON block adds 0.2 to 0.5 points on annotated regions and costs 0.9 to 1.7 on all detections. All detections is the main test here, because there the slide mean comes from the whole slide; on annotated regions the mean comes from the annotated nuclei, whose class mix biases it. The option is not used.

## Earlier QuPath-only experiments (Ki67)

Neighbourhood features carry most of the signal in QuPath alone, and no mixture-of-experts variant beat a single MLP. Ki67 slide-mean accuracy on the same 6 reference slides, 3 seeds, trained on 28 slides with no holdout.

| Feature group | Features | Slide-mean accuracy |
| --- | --- | --- |
| Shape | 7 | 0.755 |
| Intensity | 57 | 0.745 |
| Neighbourhood (context only) | 44 | 0.814 |
| All, with aspect ratio | 108 | 0.837 |

- The 108-feature baseline in this project (0.840) matches the earlier 0.837, so the standalone code reproduces the original setup.
- Per-slide normalisation of DAB made no difference (0.827 and 0.826 against 0.832) and was dropped.
- Mixture-of-experts: no gate type or grouping beat the plain MLP, and a uniform gate matched the learned gate.

Not summarised here: the sub-feature MLPs (Haralick, neighbourhood texture, intensity and shape) and the Cellpose-DINO tumor-only fine-tuning runs. Their numbers are in your earlier logs, not in this document.

## Conclusions and limits

Cross-validation supports a LEMON gain and the reference slides do not; both results should be reported together.

1. In slide-grouped 5-fold cross-validation on 86 training slides, LEMON + QuPath with the 10 + 50 µm input beats QuPath all by +4.3 points (65 of 86 slides, p < 0.001; Ki67 +6.0, PR +6.3, ER +1.0). The gain is smaller at 10 µm alone (+1.8 to +2.1, p = 0.002 to 0.014).
2. On the 18 reference slides at the same setting, the two tie: 0.9110 against 0.9104, fusion better on 10 of 18 slides, p = 0.93 (PR +1.3, Ki67 0.0, ER -1.2).
3. LEMON alone beats QuPath's own-nucleus features in cross-validation (+5.3 points, p < 0.001) and beats all 108 QuPath features (0.898 against 0.858). On the reference slides at 10 µm it was +2.3 over own-nucleus features.
4. Crop size matters for LEMON alone and little for fusion: LEMON alone rises from 0.867 (10 µm) to 0.884 (30 µm); fusion plateaus near 0.892 from 15 µm up. Combining 10 and 50 µm gives the best cross-validation result for every stain (fusion 0.904).
5. PCA to 32 components lowers accuracy in every comparison; keep the full embedding.
6. Whole-slide centring of the QuPath features does not close the gap (Ki67): fusion is +6.8 points over centred QuPath in cross-validation (p < 0.001) and +0.6 on the reference slides (p = 0.53). Centring itself adds about 3 to 4 points on the reference slides.
7. A wider first layer, a larger ViT-B/8 encoder and PCA all fail to improve the reference result, and the Ki67 training slides contain no repeated cases. Gains that rely on slide-relative statistics carry to the reference slides; gains that rely on surrounding tissue do not.

**Limits.**

- Six cases. The 18 reference slides are not independent, single slides swing by 5 to 9 points, and a difference of one or two points cannot be detected.
- Crop sizes and the two-scale input were chosen by cross-validation on the training slides, so those numbers are somewhat optimistic. The reference slides were not used for any choice.
- The crop-size sweep is one seed (42) and one fold split; only the final 10 + 50 µm cross-validation used three seeds. No paired tests were run between crop sizes.
- LEMON was trained on H&E, not IHC, and is used frozen. No other frozen encoder was tried, so the result says a pretrained histology embedding helps in cross-validation, not that LEMON is the best choice.
- The all-detection test set uses another classifier's labels rather than pathologist labels, so it measures agreement with that classifier; which model produced them is not yet confirmed.
- ER is near its ceiling (about 0.90 in cross-validation, 0.95 on the reference slides), so there was little room to gain.
- The own-nucleus comparison was added after seeing results, and the combined-stain training result for ER differs from per-stain training.

**Open items.**

- Find out why the cross-validation gain does not carry to the reference slides. One untested idea is a stain or scan shift between cohorts that affects embeddings more than QuPath's measurements.
- Check the two slides that are worst for both models: Ki67 RDS24-012921 and Ki67 FHS24-019049 (fusion loses 6.3 and 2.2 points on them).
- If a shift is found, try stain normalisation before extraction and judge it by cross-validation.
- Compare against another frozen encoder to see how much of the gain is specific to LEMON.
- Confirm which classifier produced the detections-binary labels used as the all-detection test set.
- Decide whether to report the per-stain or combined-stain own-nucleus baseline.
- Whole-slide centring for ER and PR is done (see the all-detection section). The Y-shaped fusion network was tried on Ki67 and did not help (see the phase 1 section below). QuPath without the smoothed context features will not be run, because the 108 features are always used.
- Boundary split: compare fusion and QuPath on nuclei near the other class against nuclei deep inside a region, in cross-validation and on the reference slides, to test whether LEMON's cross-validation gain comes from the annotation layout.
- Record the number of slides per annotation phase, and check the cross-validation gain with phase 3 excluded.
