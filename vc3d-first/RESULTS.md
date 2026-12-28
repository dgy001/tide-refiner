# What survives a repair?

## Real edits and round trips

Six VC3D push/pull operations on existing PHercMANBp segmentation and CT produced ten candidate edits across permission settings. After adding, undoing, redoing and reopening them, an independent check found **zero new open-interior pairs in all ten candidates** and identical re-exported coordinates and masks. This is an automated desktop integration test on real grids. The ten candidates share inputs and do not represent ten independent users. Two of 32 requested CT chunks were missing. Geometry checks cover the grid. Visual evidence is incomplete there.

The test found four practical problems. The current panel accounts for unscored groups, uses the new name after redo, restores editing after saving a fully undone native edit and detects stale review snapshots after a candidate changes. Retest on Linux passed 43 checks and the synthetic two-process restart. A screenshot harness crashed once when repeatedly destroying and rebuilding independent Tk roots in one process. The ordinary single-window switch test passed. Mac installation remains unverified.

**An important counterexample.** On a reverse pull in fold B the edit left 168 crossing pairs, nine of them new. First left 202, none new. On fold A expanding the allowed mask reduced the count from 223 to 175 and moved 65 additional vertices. Widening the mask on B yielded no further reduction. Review the resulting CT and the locations of extra moves before accepting a candidate.

## Replay of 72 archived draft grids

On PHercMANBp we used eight signed offsets from w4. On PHerc0172 we used eight offsets from w068 at each of eight stations. A numerical adaptation of SnapMeshes with an M7 guide generated the proposals. We compare whole endpoints on the same chart. The unit is a pair of triangles with an open-interior transverse intersection in the native triangulation of complete quads. The check includes long edges and one-shared-vertex pairs. Counts are summed over drafts. They do not characterize coplanar overlap, all contacts, winding identity or inter-chart collisions.

| Policy | New pairs | Old pairs removed | Pairs left | Exact requested moves |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 3,969 | 0 |
| Direct proposal | 2,216 | 1,233 | 4,952 | 99,736 |
| Reject any unsafe draft | 0 | 0 | 3,969 | 60,125 |
| Joint baseline | 0 | 512 | 3,457 | 97,514 |
| First | 0 | 515 | 3,454 | 97,148 |

All eight MANBp proposals introduced crossings. None of the 64 PHerc0172 proposals did. On the affected drafts, First preserved 37,195 requested moves exactly and Joint preserved 37,561. On the remaining 64, First preserved 59,953 of 60,125. In [the totals by roll](charts_summary.csv), closed is the earlier TIDE closed policy, Two is the repair-first order alone and RepairOnly targets existing conflicts without applying the proposed motion.

## Replay of 203 simulated point requests

Each archived request starts from a fresh grid. A reference XYZ and material hint stand in for an annotation. We restore a 41 × 41 tile into the full grid and score proximity on a ring two to eight original material steps away. Area-weighted credit is full at two voxels or closer and declines linearly to zero at seven. A benefit requires a hit within five voxels and an improvement above three percentage points. A loss is a decline over three points.

The default editor yielded 105 benefits. Of 203 proposals, 33 failed the endpoint checks. Reverting those 33 retained 91 of the original benefits. Applying First to them retained 104. **Losses increased from 27 with rejection to 34 with First.** Joint also retained 104. With the benefit threshold raised to five points, First retained 81 of 81 and rejection retained 71. [Point totals](points_summary.csv) count events and overlapping pair occurrences. Repeated events are correlated.

## Reproduction boundary

The repository supplies executable tools, generated fixtures, arithmetic checks and aggregate tables. Run `python check_results.py` to check balances. The archived proposals and reference grids are external to this release. The generated test checks the software path, and cannot reproduce the real-grid totals by itself. The 72-grid and 203-request replays are retrospective. The new desktop tests check saved candidates. There is no claim of new text, measured operator time savings, a field adoption rate or perfect surface recovery.
