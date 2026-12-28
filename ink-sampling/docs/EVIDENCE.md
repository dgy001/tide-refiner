# Evidence and limits

The tables summarize experiments on real exposed Herculaneum fragments. Registered infrared photographs and their optical ink tracings are independent of the CT prediction pipeline. They are related optical evidence, so they cannot be treated as two independent ground truths. Registration, manual tracing and missing markings limit the comparison.

## Primary result

The model family, matching comparison, primary pair and three seeds were fixed before acquiring the four held-out optical references. The original prediction hashes preceded those downloads in the local record. No third-party timestamp is claimed. F1 and F2 were used for development and training. F3 and F4 belong to a single held-out scroll. F5 and F6 are separate tests at different energies.

Average precision (AP) uses non-interpolated precision at score ties. R05 measures recall at a 5% background false positive rate. P10 measures precision in the highest scoring tenth of the support. Ties at a fixed budget are split linearly. Optical labels are area-averaged on 4 × 4 cells and thresholded above 127. Threshold selection for the fixed false positive metric uses the reference and is only an evaluation convention.

| Metric | Original | Local | Change |
|---|---:|---:|---:|
| Mean AP, primary pair | .270600 | .380069 | +.109469 |
| Mean R05 | .202480 | .312400 | +.109919 |
| Mean P10 | .310606 | .413556 | +.102950 |

The 95% paired spatial interval for the mean AP change is **[+.081624, +.136663]**. Each fragment uses 1500 paired draws of 512 × 512 input-pixel blocks, seed 730. Equal-weight pairing across fragments uses permutation seed 1923. Exact scores determine the point estimate. Interval computation uses 1024 quantile bins per score map. Blocks remain correlated. The interval describes variation within these images and does not measure uncertainty across new scrolls or training runs.

[Primary table](../tables/primary.csv) · [Pair means](../tables/primary_mean.csv) · [Method scores](../tables/controls.csv) · [Paired AP changes](../tables/contrasts.csv)

## What can reverse a result?

| Question | Result |
|---|---|
| Does freezing the model preserve the gain? | Freezing raw-only weights and changing their input reduced AP on F3, F4 and F6. F5 improved. With mixed training, the same input switch gained .104 and .143 on F3 and F4. Both baselines differ. |
| Could interpolation or a shifted field explain it? | On F3 and F4, local beat the fractional-offset control by .062 and .147 and a spatially displaced field by .177 and .213 in AP. |
| Does a different reader agree? | A smaller 3D voxel reference trained separately changed by −.015 on F3 and +.017 on F4. The primary reader uses local texture moments. |
| Is the wider fit always better? | With per-scan normalization, F5 local AP was .316 and air-side AP was .235. On F6 the two scored .322 and .481. |
| Are lower geometry errors sufficient? | On F6 the held-out CT edge error fell from 3.84 to 2.14 layers while primary AP changed by −.003, with a 95% spatial interval from −.058 to +.062. |
| Did every optical check improve? | F3 local infrared darkness correlation fell from .324 to .308 despite higher AP. |

[Training and transfer](../tables/transfer.csv) reports the actual specimen names. The raw-only switch was added after scoring the original experiment. The sign of an AP change cannot identify a specimen. Match the original specimen, energy, test grid, split, estimator, interpolation, normalization and training exposure first.

In the controls, `fraction` retains the fractional part of the normal shift after nearest-layer rounding. `shifted` applies a circular translation by 73 rows and 119 columns on the stride-4 grid. Both are deliberate interventions on measured CT, with no artificial ink. `norm_*` uses scan-level feature normalization. `mixed_*` uses one reader trained on original, local and air inputs. The 65-layer CNN and reduced 3D model are separate historical controls, not implementations of the published method. Their aggregate scores remain visible in the tables.

## Does the signal stay continuous?

A post hoc optical check subdivided skeleton paths into non-overlapping 250 µm segments. It required valid samples on both flanks along at least 80% of the arc. At least 60% had to be darker at the center than both flanks by five grayscale levels, using 3 × 3 means. The flag required an uninterrupted run covering 80% of a segment above a strict top-tenth cutoff, excluding boundary ties.

On the primary pair, 139 of 651 supported segments passed before correction and 210 passed after. Of those, 109 were gained and 38 were lost. Another 403 passed under neither condition. These are continuous segments of a tracing. They do not count characters, newly discovered writing or independent observations.

[Aggregated segment transitions](../tables/optical_check.csv)

## Strong display controls

The [display comparison](../tables/published_display.csv) scores the visible signal at the native resolution of the published panels. Only the exposed surfaces in Parsons et al. (2023) were used. The study could access the published displays, but had no access to the original continuous network predictions. Figure 1(b) includes CT background texture. Figure 2(b) provides a separate F3 display without that background. All methods use the overlap of valid support masks on the comparison grid. There was no optical alignment fit. The study compared both unsmoothed signals and mask-normalized Gaussian smoothing with sigma four display pixels. The F3 grid also intersects Figure 2(b) support.

A strong reference matters. F3 Figure 2(b) yielded .564 AP without smoothing and .647 after smoothing. The cross-scroll standardized air method yielded .402 and .399 on that same grid. Training protocols differ. The publication used the opposite half of the same target fragment in its training set. The cross-scroll test excluded the entire source scroll.

An extra [F4 stress test](../tables/display_stress.csv) used a closer half-holdout protocol with a 512-pixel training exclusion belt. A local texture reader with air correction scored .431, compared with .475 for the published composite. Combining both sources by equal normal ranks scored .521. That last result reuses an existing CT prediction. Simple smoothing alone raised the original display to .560 in 8-bit output. With equal smoothing, a fixed 20% contribution from the corrected reader scored .562. Removing an approximate background first changed .576 to .570. The initial combination therefore cannot establish superiority over a strong display baseline.

The background estimate subtracts the paper display from a 47-layer maximum CT projection with negative results clipped. It is a sensitivity check. The 20% combination maps each new CT score to the corresponding quantile of the reference and averages in the reference intensity scale. No optical pixels enter the combination. The two display tables use floating-point postprocessing and actual 8-bit outputs respectively. Their tied scores and support rules differ from the primary logit analysis.

## Reproduction boundary

The standalone package reproduces the main texture reader, transfer test, mixed training, normalization, fractional and shifted controls, raw contrast baseline and edge probe. The tables also retain historical comparisons marked `external_control`, optical path counts and paper-display analyses. Those are aggregate reference values. Reconstructing them requires separate models, photographs or authorized article panels and analysis outside this distribution. All methods require legally obtained data. There are no enclosed-scroll claims, simulated ink results or reader studies.
