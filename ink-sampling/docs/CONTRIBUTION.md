# Surface Ink for the Vesuvius Challenge

## Problem

A segmented sheet can look smooth while drifting away from the layer that carries ink. A fixed depth window then samples inconsistent material. A better surface fit can also remove cues used by an existing detector. The practical question is how to correct the sampled surface and preserve a measurable ink signal.

## Contribution

Surface Ink adds a normal-offset stage to an existing surface-volume pipeline. It exports signed offset fields and estimated support, measures texture at the adjusted depth and trains a compact reader on the matching representation. The same software runs the uncorrected baseline, model transfer tests and deliberate controls. A checkpoint-free contrast renderer provides an immediate view of the sampled material.

The software runs locally on CPU. It accepts standard surface TIFF stacks and local Zarr arrays, preserves UV coordinates, and writes TIFF fields, NumPy scores, PNG views and JSON records. The reader trains from a user's authorized examples. No external account, remote inference or third-party model weights are required.

## Results

On the two designated Paris 1 fragments, average precision increased from .271 to .380. With independent optical tracings as the reference, the mean recall at 5% background false positives rose from .202 to .312. The matched comparison improved on a third fragment and was inconclusive on a fourth. Directly transferring an unadapted raw-only model decreased AP on three of four fragments. Stronger published display comparisons and an optical continuity check are reported in EVIDENCE.md.

## Verification

The worked protocol in REPLICATION.md identifies all six exposed specimens, scan energies, split and scoring rules. Build the two matched models with test labels absent. Record the digest. Introduce the optical references for scoring. Use the compare command separately on all four test fragments to inspect side-by-side results, including failures. Use the air-side and mixed-input controls for a second check.

This contribution concerns known surface ink. It makes no claim to have segmented a whole roll, read a hidden passage or outperformed every established ink detector. Data and figure permissions are separate from the software license.
