# When is a missing vertex intentional?

Use Straits Field 0.3.2 on new inputs. The older Research 0.3 field command can propose filling an area that an operator excluded through mask.tif while keeping valid X, Y and Z values. It writes a separate proposal. Original files stay unchanged.

To reproduce the distinction on PHerc0343P b32, copy the reference TIFXYZ and give the copy the input chart’s mask. This keeps valid coordinates behind 6,175 exclusions. The old field path filled those addresses without warning. The new path refuses the ambiguity, including when an explicit replacement is requested. Do not remove the mask to make the tool run. Inspect the source in CT and export a checked crop.

An intentional removal already encoded as three missing coordinates cannot be distinguished from a gap. Review the requested area before solving. A complete output may follow the wrong winding.

The compact trial recomputes b32 and b42 from their actual masked inputs. Both preserve 1,690 retained vertices per case and match the archived XYZ on the tested macOS arm64 environment. See test_masks.py in the kit for the conflicting-mask regression.
