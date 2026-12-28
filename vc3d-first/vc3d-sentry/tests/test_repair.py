import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backend
from repair import check_copy, digest, geometry, preview, publish, review_items, tifffile, write
from session import Session


class TestRepair(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xyz = np.arange(36, dtype="<f4").reshape(3, 4, 3)
        self.meta = dict(format="tifxyz", uuid="a", scale=[.05, .05],
                         coordinates=dict(volume_uuid="vol", scale_factor=1))
        self.source = self.root / "original"
        self.surface(self.source, self.xyz, self.meta)
        self.context = dict(store="main", store_uuid="store-1", project="/a", volume="vol")

    def surface(self, path, xyz, meta):
        path.mkdir(parents=True)
        write(path / "meta.json", meta)
        for axis, plane in zip("xyz", np.moveaxis(xyz, 2, 0)):
            tifffile.imwrite(path / f"{axis}.tif", plane.copy(), metadata=None)
        tifffile.imwrite(path / "mask.tif", np.full(xyz.shape[:2], 255, "u1"), metadata=None)

    def test_mask_all_pixels_required(self):
        mask = np.full((6, 12), 255, "u1")
        mask[3, 8] = 0
        tifffile.imwrite(self.source / "mask.tif", mask, metadata=None)
        expected = self.xyz.copy()
        expected[1, 2] = -1
        np.testing.assert_array_equal(geometry(self.source)[1], expected)

    def test_raw_change_behind_mask(self):
        mask = np.full((3, 4), 255, "u1")
        mask[0, 0] = 0
        tifffile.imwrite(self.source / "mask.tif", mask, metadata=None)
        copy = self.root / "export"
        shutil.copytree(self.source, copy)
        self.xyz[0, 0, 0] = 10
        tifffile.imwrite(copy / "x.tif", self.xyz[..., 0].copy(), metadata=None)
        with self.assertRaisesRegex(ValueError, "raw x"):
            check_copy(self.source, copy)

    def test_wrong_pitch_and_nonfinite(self):
        meta = self.source / "meta.json"
        meta.write_text(json.dumps(dict(self.meta, scale=[.05, .2])))
        with self.assertRaisesRegex(ValueError, "pitch"):
            geometry(self.source)
        meta.write_text(json.dumps(self.meta))
        self.xyz[1, 1, 0] = np.nan
        tifffile.imwrite(self.source / "x.tif", self.xyz[..., 0].copy(), metadata=None)
        with self.assertRaisesRegex(ValueError, "finite"):
            geometry(self.source)

    def test_packet_isolation(self):
        packet = self.root / "fake"
        packet.write_bytes(b"not Sentry")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            backend.prepare(packet, self.root / "never")
        self.assertFalse((self.root / "never").exists())
        self.assertFalse(any("data/" in name or "trial" in name or "evaluation" in name
                             for name in backend.FILES))

    def test_rectangle(self):
        try:
            from region import rectangle
        except ImportError:
            self.skipTest("Optional Tk panel unavailable")
        mask = np.zeros((4, 4), bool)
        mask[rectangle((3, 1), (1, 3))] = True
        self.assertEqual(mask.sum(), 9)
        self.assertTrue(mask[3, 3])

    def test_review(self):
        (self.root / "regions.csv").write_text(
            "kind,id,separated,cleared,remaining,count,sample_row,sample_column\n"
            "native,3,0,1,0,4,2,1\nall,0,0,0,3,4,1,1\n")
        (self.root / "additional.csv").write_text("row,column,displacement\n1,2,0.5\n0,3,3.5\n")
        items = review_items(self.root)
        self.assertEqual(len(items), 3)
        self.assertIn("low margin", items[0]["label"])
        self.assertEqual(items[1]["col"], 3)

    async def test_unbound_or_no_scope(self):
        vc = AsyncMock()
        vc.context.return_value = self.context
        vc.surfaces.return_value = {"a": dict(bound=False)}
        for proposal in (None, "b"):
            with self.assertRaises(ValueError):
                await preview(vc, self.root / "run", None, None, "a", proposal, None, "joint")
        vc.export.assert_not_awaited()

    async def test_partial_import(self):
        vc = Session("unused")
        vc.job = AsyncMock(return_value=dict(ingested=0, problems=["bad frame"]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            await vc.insert(self.source, "a", "main", [])

    async def test_stale_preview_and_changed_project(self):
        vc = AsyncMock()
        vc.context.return_value = dict(self.context, project="/another")
        vc.surfaces.return_value = {}
        vc.export.return_value = dict(version=2)
        candidate = dict(self.meta, uuid="b")
        audit = self.root / "audit"
        self.surface(audit / "accepted.tifxyz", self.xyz, candidate)
        original = dict(uuid="a", version=1, geometryRevision="g")
        sha = digest(self.xyz)
        write(self.root / "preview.json", dict(context=self.context, candidate=candidate,
              sha=sha, sources=dict(original=original), release=backend.RELEASE, exact=dict(new=0)))
        write(audit / "exact.json", dict(before=sha, after=sha, interior=dict(new=0),
                                        overlay=dict(new=0), touch=dict(new=0)))
        write(audit / "report.json", dict(input=dict(sha=sha), output=dict(sha=sha)))
        with self.assertRaisesRegex(ValueError, "Project"):
            await publish(vc, self.root)
        vc.context.return_value = self.context
        with self.assertRaisesRegex(ValueError, "changed since"):
            await publish(vc, self.root)
        vc.insert.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
