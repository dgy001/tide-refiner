"""Small offline checks for the First companion. No historical surface is included."""
import asyncio
import fcntl
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit
from audit import digest, seal, sealed, sha, tifffile, write
import backend
from compare import compare, difference
import editing
import lifecycle
from repair import collection, focus_mark, point_request
import sections
from session import Session


class FirstTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.meta = dict(uuid="raw", type="seg", format="tifxyz", scale=[.05, .05],
                         coordinates=dict(volume_uuid="vol", scale_factor=1))
        r, c = np.indices((5, 7))
        self.x = np.stack((20*c, 20*r, r*c+50), -1).astype("f4")
        self.source = self.folder / "original"
        self.surface(self.source, self.x)
        self.ctx = dict(store="route", store_uuid="local", project="/project", volume="vol")
        self.snap = dict(geometryRevision="g", uuid="raw", store="route", version=dict(version=1, store="local"))

    def surface(self, path, xyz):
        path.mkdir()
        write(path / "meta.json", self.meta)
        for i, k in enumerate("xyz"):
            tifffile.imwrite(path / (k + ".tif"), xyz[..., i].copy(), metadata=None)

    def preview_files(self):
        y, z = self.x.copy(), self.x.copy()
        y[0, 0, 0] += 3
        z[0, 0, 0] += 2
        z[2, 1, 2] += 6
        z[1, 4, 0] += 1
        self.surface(self.folder / "proposal", y)
        cand = audit.materialize(self.source, self.folder / "candidate.tifxyz", "test", z)
        allowed = np.ones(y.shape[:2], bool)
        allowed[-1] = False
        tifffile.imwrite(self.folder / "permission.tif", allowed.astype("u1"), metadata=None)
        (self.folder / "audit").mkdir()
        data = dict(mode="first", schema=2, sources={"original": self.snap,
                    "proposal": dict(self.snap, uuid="draft")}, sha=digest(z), context=self.ctx,
                    scope=digest(allowed), files=audit.inventory(self.folder), candidate=cand)
        seal(self.folder / "preview.json", data)
        return data

    def test_float32_bytes_include_sign(self):
        b = self.x.copy()
        b[0, 0, 0] = -0.
        b[0, 1, 1] = np.nextafter(np.float32(0), np.float32(1))
        result = difference(self.x, b)
        self.assertFalse(result["equal"])
        self.assertEqual(result["vertices"], 2)
        b[1, 1] = -1
        with self.assertRaisesRegex(ValueError, "support"):
            difference(self.x, b)

    def test_masked_original_survives_candidate(self):
        mask = np.ones((10, 14), np.uint8)
        mask[2, 2] = 0
        tifffile.imwrite(self.source / "mask.tif", mask, metadata=None)
        dest = self.folder / "derived"
        audit.materialize(self.source, dest, "test")
        self.assertTrue(compare(self.source, dest)["same_raw"])
        plane = tifffile.imread(dest / "z.tif")
        plane[1, 1] += 1.
        tifffile.imwrite(dest / "z.tif", plane, metadata=None)
        report = compare(self.source, dest)
        self.assertTrue(report["equal"])
        self.assertFalse(report["same_raw"])

    def test_mask_layout_is_part_of_a_copy(self):
        mask = np.ones((5, 14), np.uint8)
        tifffile.imwrite(self.source / "mask.tif", mask, metadata=None)
        dest = self.folder / "different"
        audit.materialize(self.source, dest, "test")
        tifffile.imwrite(dest / "mask.tif", mask.reshape(10, 7), metadata=None)
        report = compare(self.source, dest)
        self.assertTrue(report["equal"])
        self.assertEqual(*report["raw_planes"]["mask"])
        self.assertFalse(report["same_raw"])

    def test_unknown_side_channel(self):
        (self.source / "extra.bin").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Additional channels"):
            audit.materialize(self.source, self.folder / "copy", "test")

    def test_requested_changes_only(self):
        y = self.x.copy()
        y[0, 0] += 1
        self.assertEqual(audit.permission(self.folder, self.x, y, None).sum(), 1)
        mask = np.ones(y.shape[:2], np.uint8)
        mask[0, 0] = 0
        tifffile.imwrite(self.folder / "permission.tif", mask, metadata=None)
        with self.assertRaisesRegex(ValueError, "outside"):
            audit.permission(self.folder, self.x, y, None)

    def test_tighter_scope_does_not_modify_snapshot(self):
        data = self.preview_files()
        dest = self.folder / "lock.tif"
        result = audit.restrict_extras(self.folder, dest, over=5)
        self.assertEqual(result["held"], 1)
        changed = tifffile.imread(dest)
        self.assertEqual(changed[2, 1], 0)
        self.assertNotEqual(changed[1, 4], 0)
        self.assertNotEqual(changed[0, 0], 0)
        self.assertFalse(changed[-1].any())
        with self.assertRaises(FileExistsError):
            audit.restrict_extras(self.folder, dest, cell=[1, 4])
        with self.assertRaisesRegex(ValueError, "Extra"):
            audit.restrict_extras(self.folder, dest, cell=[0, 0])
        self.assertEqual(audit.checked(self.folder), data)

    def test_guard_only_excessive_movement(self):
        self.assertEqual(audit.cap_issues({"max_extra":5.0}, 5), [])
        self.assertTrue(audit.cap_issues({"max_extra":5.00001}, 5))
        with self.assertRaises(ValueError):
            audit.cap_issues({"max_extra":0.0}, float("nan"))

    def test_tampered_review(self):
        self.preview_files()
        (self.folder / "audit" / "new.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            audit.checked(self.folder)
        (self.folder / "preview.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed"):
            sealed(self.folder / "preview.json")

    def test_discard_cannot_be_reapplied(self):
        data = self.preview_files()
        lifecycle.discard(self.folder)
        self.assertEqual(lifecycle.status(self.folder), "discarded")
        with self.assertRaisesRegex(ValueError, "already"):
            lifecycle.stage(self.folder, data, False)

    def test_no_overwrite_redo(self):
        data = self.preview_files()
        with lifecycle.lock(self.folder):
            with self.assertRaisesRegex(ValueError, "already"):
                with lifecycle.lock(self.folder):
                    self.fail()
        lifecycle.stage(self.folder, data, False)
        active, copy, first = lifecycle.staging(self.folder, data)
        self.assertEqual(lifecycle.status(self.folder), "applying")
        seal(active / "undone.json", dict(sha=data["sha"]))
        lifecycle.stage(self.folder, data, True)
        later, again, new = lifecycle.staging(self.folder, data)
        self.assertNotEqual(first, new)
        self.assertTrue(compare(copy, again)["same_raw"])
        self.assertEqual(later.name, "redo-0001")
        (again / "x.tif").write_bytes((again / "y.tif").read_bytes())
        with self.assertRaises(ValueError):
            lifecycle.staging(self.folder, data)

    async def test_refuse_edited_or_retagged_candidate(self):
        data = self.preview_files()
        lifecycle.stage(self.folder, data, False)
        active, folder, uid = lifecycle.staging(self.folder, data)
        row = dict(name=data["candidate"]["name"], store="route", bound=True, writable=True, tags=["changed"])
        vc = AsyncMock()
        vc.surfaces.return_value = {uid: row}
        with self.assertRaisesRegex(ValueError, "retagged"):
            await lifecycle.verify_candidate(vc, active, folder, uid, data)
        vc.export.assert_not_awaited()
        row["tags"] = lifecycle.tags(data, uid)
        vc.export.return_value = dict(version=dict(version=2, store="local"))
        with self.assertRaisesRegex(ValueError, "later edits"):
            await lifecycle.verify_candidate(vc, active, folder, uid, data)
        vc.retire.assert_not_awaited()

    async def test_resume_accepts_only_exact_application(self):
        data = self.preview_files()
        lifecycle.stage(self.folder, data, False)
        active, folder, uid = lifecycle.staging(self.folder, data)
        vc = AsyncMock()
        vc.surfaces.return_value = {uid: dict(name=data["candidate"]["name"], store="route", bound=True,
                                             writable=True, tags=lifecycle.tags(data, uid))}

        async def export(identifier, path, store):
            shutil.copytree(folder, path)
            return dict(self.snap, uuid=identifier, store=store)
        vc.export.side_effect = export
        with patch("lifecycle.checked", return_value=data), patch("lifecycle.recheck", new=AsyncMock()):
            await lifecycle.apply(vc, self.folder, resume=True)
        vc.insert.assert_not_awaited()
        vc.activate.assert_awaited_once_with(uid)
        self.assertEqual(lifecycle.status(self.folder), "applied")
        self.assertEqual(sealed(active / "verified.json")["uuid"], uid)

    async def test_check_applied_is_read_only_and_detects_later_edits(self):
        data = self.preview_files()
        lifecycle.stage(self.folder, data, False)
        active, folder, uid = lifecycle.staging(self.folder, data)
        row = dict(name=data["candidate"]["name"], store="route", bound=True, writable=True,
                   tags=lifecycle.tags(data, uid))
        snap = dict(self.snap, uuid=uid)
        seal(active / "verified.json", snap)
        shutil.copytree(folder, active / "exported")
        vc = AsyncMock()
        vc.context.return_value = self.ctx
        vc.surfaces.return_value = {uid: row}

        async def export(identifier, path, store):
            shutil.copytree(folder, path)
            return snap

        vc.export.side_effect = export
        with patch("lifecycle.recheck", new=AsyncMock()):
            await lifecycle.check_applied(vc, self.folder)
            snap["version"] = dict(version=2, store="local")
            with self.assertRaisesRegex(ValueError, "later edits"):
                await lifecycle.check_applied(vc, self.folder)
            vc.surfaces.return_value = {}
            with self.assertRaisesRegex(ValueError, "missing"):
                await lifecycle.check_applied(vc, self.folder)
        vc.activate.assert_not_awaited()
        vc.retire.assert_not_awaited()
        vc.insert.assert_not_awaited()
        self.assertEqual(sealed(active / "verified.json")["version"]["version"], 1)
        self.assertEqual(lifecycle.status(self.folder), "applied")

    async def test_candidate_on_wrong_project(self):
        data = self.preview_files()
        vc = AsyncMock()
        vc.context.return_value = dict(self.ctx, project="/other")
        with self.assertRaisesRegex(ValueError, "Project"):
            await lifecycle.recheck(vc, self.folder, data)
        vc.export.assert_not_awaited()
        self.assertFalse(lifecycle.version_matches(self.snap, dict(self.snap, geometryRevision="new")))

    def test_hosted_and_autosave(self):
        store = dict(id="route", available=True, hosted=False, writable=True, storeUuid="local")
        state = dict(project=dict(path="/project"), volume=dict(id="vol"), stores=[store],
                     segmentationEditingEnabled=False, routes=dict(surface="route"))
        self.assertEqual(Session.frame(state), self.ctx)
        for delta in (dict(job="busy"), dict(autosave={"saving":True}), dict(segmentationEditingEnabled=True)):
            with self.assertRaises(ValueError):
                Session.frame(dict(state, **delta))
        store["hosted"] = True
        with self.assertRaisesRegex(ValueError, "local"):
            Session.frame(state)
        with self.assertRaises(ValueError):
            editing.same_frame(dict(self.meta, coordinates=dict(volume_uuid="vol", scale_factor=.5)), self.ctx)

    async def test_focus_and_point_collection_order(self):
        path = self.folder / "point.json"
        write(path, dict(vc_pointcollections_json_version=1, collections={
            "a": dict(points={"1":dict(p=[4., 5., 6.])}, anchor2d=[5, 2])}))
        self.assertEqual(collection(path, None), ([4., 5., 6.], [2, 5]))
        vc = AsyncMock()
        vc.frame = lambda _: self.ctx
        vc.call.return_value = dict(activeSurface=dict(id="raw"), focusPoi=dict(position=dict(z=6, x=4, y=5)))
        self.assertEqual((await focus_mark(vc, "raw", "guide"))["xyz"], [4, 5, 6])
        with self.assertRaisesRegex(ValueError, "Activate"):
            await focus_mark(vc, "other", "guide")

    def test_point_support_and_frame(self):
        level = self.folder / "0"
        level.mkdir()
        write(self.folder / "meta.json", dict(uuid="vol", width=8, height=6, slices=4))
        write(level / ".zarray", dict(shape=[4, 6, 8]))
        mark = point_request(level, [7, 4, 1], [2, 5], self.ctx, self.x)
        self.assertEqual(mark["xyz"], [7., 4., 1.])
        with self.assertRaisesRegex(ValueError, "outside"):
            point_request(level, [1, 4, 7], [2, 5], self.ctx, self.x)
        with self.assertRaisesRegex(ValueError, "project"):
            point_request(level, [7, 4, 1], [2, 5], self.ctx, self.x, frame={"volume":"other"})
        raw = np.zeros((45, 45, 3), np.float32)
        self.assertEqual(audit.permission(self.folder, raw, raw, dict(cell=[22, 22])).sum(), 41*41)

    def test_target_cut_and_binary_pages(self):
        origin = np.array([1.5, 1.5, 1.])
        plane = sections.target_frame(self.x, (2, 2), origin)
        self.assertAlmostEqual(float((self.x[2, 2] - origin) @ plane[1]), 0., places=9)
        level = self.folder / "0"
        level.mkdir()
        write(self.folder / "meta.json", {})
        write(level / ".zarray", dict(shape=[4, 4, 8], chunks=[4]*3))
        page = level / "0.0.0"
        data = np.zeros((4, 4, 4), np.uint8)
        data[1, 2, 1] = 255
        page.write_bytes(data.tobytes())
        pages = {page.name:sha(page)}
        mark = dict(m7=str(level), layout=sha(level / ".zarray"), frame=sha(self.folder / "meta.json"))
        section = sections.response_cut(mark, pages, (origin, None, np.eye(3)[:, :2]), side=110)
        self.assertEqual(section[54, 54], 1)
        self.assertEqual(section[55, 54], 0)
        self.assertEqual(section[54, 60], -1)
        self.assertEqual(audit.binary_pages(level, pages), [])
        data[1, 2, 3] = 4
        page.write_bytes(data.tobytes())
        self.assertIn("changed", audit.binary_pages(level, pages)[0])
        self.assertIn("Non-binary", audit.binary_pages(level, {page.name:sha(page)})[0])

    def test_contacts_and_native_planes(self):
        proof = {f"exact_{kind}_{field}":0 for kind in ("interior","touch","overlay","zero")
                 for field in ("old","now","added","removed")}
        proof["exact_interior_old"] = 1
        with self.assertRaises(ValueError):
            audit.contacts(proof)
        proof["exact_interior_removed"] = 1
        self.assertEqual(audit.contacts(proof)["interior"]["after"], 0)
        tri = np.array([[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]])
        other = np.array([[-2., 0., -2.], [2., 0., -2.], [0., 0., 2.]])
        length, plane = sections.crossing(tri, other)
        self.assertAlmostEqual(float(length), 2.)
        np.testing.assert_allclose(plane[0], [0., 0., 0.])

    async def test_cancel_while_cache_is_locked(self):
        stop = Event()
        cache = self.folder / "cache"
        cache.mkdir()
        with (cache / "compile.lock").open("a") as lock, patch("backend.identify", return_value=backend.FIRST), \
                patch("backend.prepare_first"), patch("backend._run") as run:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stop.set()
            with self.assertRaises(InterruptedError):
                await asyncio.wait_for(asyncio.to_thread(backend.solve, Path("unused"), cache, self.source,
                    self.source, self.folder / "out", None, "first", "portable", None, stop), timeout=3)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
