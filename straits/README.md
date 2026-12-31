# Straits · Try a second repair before accepting a papyrus surface

Use this when you trust both edges of a rectangular gap on **one winding** and have a registered binary M7 volume. Compare an editable TIFXYZ proposal with GrowPatch in the same CT frame. The source stays intact.

**[Download the two-case field kit · 15.9 MiB](https://github.com/dgy001/tide-refiner/raw/refs/heads/main/straits/Straits-Field-0.3.2.zip)** · [Full research archives](https://github.com/dgy001/tide-refiner/releases/tag/straits-research-v0.3.1) · [See all 12 ink comparisons](#all-12-ink-comparisons)

> **Use Field 0.3.2 for new inputs.** The old 0.3 field command can refill coordinates suppressed by a separate mask. The new entry point refuses conflicting masks, even with `--replace`. Never remove a mask to force a repair. Confirm any intentional erasure yourself.

**24 gains in 33 controlled repairs.** On PHerc0814 and PHerc0343P, Straits improved area-weighted surface agreement from 72.66 to 80.06 over GrowPatch. [See the junction it preserved](b42.png) and [the fibers it missed](b32.png), then replay both on CPU.

## Can a repair reconnect an ink trace?

On PHerc0841, GrowPatch detected both ends of the marked region. Only Straits connected them at the same 0.50 cutoff. The intact surface also gave a continuous trace. Compare the last two columns.

![PHerc0841 i01, mark 1. An interruption in the GrowPatch result becomes a continuous path with Straits. Both panels use the same E1 mask.](i01.png)

**The reverse on i04.** Only GrowPatch connects the first mark, even though Straits improves the tile’s average precision. This tile overlaps earlier work. Both marked regions touch a crop edge. These are controlled tests on existing annotations.

![PHerc0841 i04, mark 1. Straits raises average precision but only GrowPatch connects the marked component.](i04.png)

## Where the two drafts differ

In **b32**, both tools fill all 6,175 missing positions. Straits reports no automatic warning, yet the right-hand view loses the fiber pattern across the upper part of the patch. The middle panel is the hidden published surface. Check the matched CT section below each image.

![b32. GrowPatch scores 98.42 and Straits 66.38 against the hidden surface.](b32.png)

In **b42** the central junction is better preserved by Straits. Neither draft passes the whole-strip test. Both examples use PHerc0343P and the same gap dimensions. We selected them to show opposite outcomes.

![b42. GrowPatch scores 32.49 and Straits 80.27 against the hidden surface.](b42.png)

## Run both cases

Unzip the kit. With [uv](https://docs.astral.sh/uv/) and a C++17 compiler, run the following from the extracted folder.

```sh
uv run --script trial.py ../straits-trial
```

The first run may fetch Python and packages. The trial runs locally without a GPU. It recomputes Straits, rescores the recorded GrowPatch coordinates, checks that each of the 1,690 retained positions stayed fixed and compares the new XYZ arrays with the original hashes. The kit includes actual inputs and editable outputs for comparison. Look in `../straits-trial/b32/proposal.tifxyz` and `review.tif` in the same case directory. Repeat with b42. Tested on macOS arm64. Exact matches can depend on platform.

Across 33 eligible erasures out of 66 requests on PHerc0814 and PHerc0343P, area-weighted agreement rose from 72.66 to 80.06. There were 24 gains and nine losses. These are controlled erasures. Natural tears remain untested.

## Does the repair help ink detection?

On seven screened tiles from three charts of PHerc0841, pooled average precision increased from 0.6057 to 0.6614 with the same frozen ScrollFiesta reader. At a fixed cutoff of 0.5, that meant **170,898 more annotated positives and 107,815 fewer false positives**. Continuous crossings improved from 0 to 2 of 14 eligible components. False joins also increased from one pair to three.

**With SurfNet applied to both drafts**, pooled AP rose from 0.6153 to 0.7136 on those seven tiles. Four improved and three regressed. At 0.5 the Straits route found 291,492 more labeled positive pixels with 109,486 fewer false positives. Both routes linked one of 14 components and made one false join. This was a secondary comparison on one scroll. See the [E1 supplement](https://github.com/dgy001/tide-refiner/releases/download/straits-research-v0.3.1/Straits-E1-20261230.zip) for per-tile scores and the registered protocol.

The table below is an additional retrospective check. For each row, cap false calls at GrowPatch's count at 0.5. Include only whole Straits score bins that fit under that cap. This uses the labels to select a diagnostic cutoff per row. It cannot specify a threshold for a new scroll.

| Region | GrowPatch hits | Straits hits | GrowPatch false calls | Straits false calls | Change in hits |
|---|---:|---:|---:|---:|---:|
| Seven screened interiors | 1,624,699 | 1,876,889 | 849,413 | 848,874 | +252,190 |
| Same seven, deeper center | 511,686 | 489,871 | 228,925 | 228,708 | −21,815 |
| Five with prior overlap | 2,063,083 | 1,990,466 | 628,357 | 627,132 | −72,617 |
| All twelve, including PHerc0500P2 | 3,687,782 | 3,951,195 | 1,477,770 | 1,477,278 | +263,413 |

Pixels on a chart are correlated. Every PHerc0500P2 tile had prior overlap. These counts do not demonstrate new letters or establish a gain on independent scrolls.

Download [false_calls.py](false_calls.py) and run `python3 false_calls.py` with Python 3.10 or later. It retrieves only the 0.63 MiB E1 supplement, verifies its SHA-256 and recounts its 1,024-bin histograms without installing packages. For offline use, supply the original E1 ZIP path. [All 80 rows](false_calls.csv) include the losses and matched SurfNet comparisons. This is a recount of archived predictions. It does not rerun the reader.

## All 12 ink comparisons

Read each row from left to right. The two CT images show the middle slice (11 of 21) along each proposed surface. White shows the human ink annotation. **Teal** marks correctly detected ink, **orange** marks misses and **purple** marks false detections on reviewed paper. The cutoff is 0.50 throughout. Average precision (AP) uses the full range of thresholds.

### PHerc0841 · Seven screened tiles

![PHerc0841 i00 and i01. Straits reconnects two labeled marks. Both extra false joins occur on i00.](E1-00-01.png)

![PHerc0841 i02 and i03. Straits detects more of the center of i03 and adds false detections.](E1-02-03.png)

![PHerc0841 i06 improves and i07 declines on the same chart.](E1-06-07.png)

![PHerc0841 i08. Straits misses much of the upper mark. This is the largest AP loss among the screened tiles.](E1-08.png)

### Five tiles overlapping earlier work

The first two are from PHerc0841. The last three show how the same comparison looks on a second scroll, PHerc0500P2.

![PHerc0841 i04 gains pixel AP but loses the crossing. AP drops on i05. Both tiles overlap earlier work.](E1-04-05.png)

![PHerc0500P2 i12, i13 and i14. These three tiles overlap earlier work and show similar AP for the two repairs.](E1-12-14.png)

## Recompute the pixel and path scores

Extract [the E1 replay](https://github.com/dgy001/tide-refiner/raw/refs/heads/main/straits/Straits-E1-replay.zip), then run `uv run --script check.py > measured.csv` inside the extracted folder. Compare with `expected.csv`. The archive contains registered human masks, cropped float32 predictions, protocols and the scorer. It replays measurements without model weights or GPU inference. SHA-256 `92a40d052524c49efc9c609948fe10682f711dd3b0a1485c8c5fee2a9164c9de`.

**Why keep the two maps separate?** In a follow-up check, a simple mean of the two original maps raised pooled AP to 0.6725 on the screened seven, but neither of the two new connections survived at 0.50.

![Upper left mark on i01 at 0.50. Only Straits connects it among the three predictions. Averaging the maps breaks the path.](E1-mean.png)

[ScrollFiesta](https://github.com/Hob3rMallow/scrollfiesta_public/tree/2eff02240fb131f8248ebc43079235ca980cd57f) supplied the E1 holdouts and ink reader. The close-ups isolate a single annotated component. The full-tile panels include the surrounding reviewed paper. Only the displayed panels are reduced. Computations use the full E1 label grid. [Data attribution](NOTICES.md) applies to the derived views and replay.

## Field notes

If you try a real strip, [report a reproducible result](https://github.com/dgy001/tide-refiner/issues/new?title=Straits%200.3.2%20field%20report). Which proposal would you keep after checking the CT, and where did the other one leave the correct winding? A public scan ID, region, software version and settings help. Do not post unpublished readings, private paths or restricted images.

Original software is [MIT](LICENSE). [Credits and data terms](NOTICES.md) cover the Vesuvius Challenge scans, M7 and derivative images under CC BY-NC 4.0. Significant AI assistance was used. The compact kit SHA-256 is `0db7a7cb873a504f329b0b7047998b395d0d74bbd821b492b3a42183035c09a1`.
