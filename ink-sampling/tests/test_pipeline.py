"""Numerical and I/O fixtures only. No experimental evidence or historic content."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import tifffile

from surfink.experiment import build, plan, score
from surfink.render import compare, quick
from surfink.scoring import evaluate, point, resamples
from surfink.surface import MODES, features, field, guarded, moments, prepare
from surfink.volume import Volume, convert, read_json, write_json


def numbers(height=96, width=104, seed=1):
    # Arbitrary numbers and a spatially constant interface. No simulated ink.
    noise = np.random.default_rng(seed).integers(0, 10, (65, height, width), dtype="uint8")
    noise[:37] += 110
    noise[37:] += 20
    return noise


class Fixture(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.p = Path(td.name)

    def test_format_equivalence_and_crop(self):
        v = numbers(99, 107)
        src = self.p / "planes"
        src.mkdir()
        for i, x in enumerate(v):
            tifffile.imwrite(src / f"{i:02d}.tif", x.astype("uint16") * 256 + 31)
        convert(src, self.p / "cache")
        np.save(self.p / "one.npy", v)
        for loc in [src, self.p / "cache", self.p / "one.npy"]:
            a = Volume(loc)
            np.testing.assert_array_equal(a.strip(50, 9, 30), v[50, 9:30])
        for loc, cache in [(src, "a"), (self.p / "one.npy", "b")]:
            r = prepare(loc, self.p / cache, modes=MODES)
            self.assertEqual(r["shape"], [99, 107])
            self.assertEqual(r["eligible"]["4"], 24 * 26)
            self.assertEqual(features(self.p / cache, "air", True).shape, (12, 13, 48))
        self.assertEqual(
            read_json(self.p / "a/cache.json")["sha256"],
            read_json(self.p / "b/cache.json")["sha256"],
        )
        with self.assertRaises(FileExistsError):
            prepare(src, self.p / "a")

    @unittest.skipUnless(importlib.util.find_spec("zarr"), "optional Zarr dependency")
    def test_zarr_group(self):
        import zarr

        v = numbers()
        root = self.p / "input.zarr"
        group = zarr.open_group(str(root), mode="w")
        opts = {"shape": v.shape, "chunks": (5, 32, 52), "dtype": "u1"}
        a = (
            group.create_array("0", **opts)
            if hasattr(group, "create_array")
            else group.create_dataset("0", **opts)
        )
        a[:] = v
        self.assertTrue(np.array_equal(Volume(root, "0").strip(14, 3, 27), v[14, 3:27]))
        with self.assertRaises(ValueError):
            Volume(root)

    def test_invalid_inputs(self):
        for v in (np.zeros((64, 80, 80), "uint8"), np.zeros((65, 80, 80), "f")):
            np.save(self.p / "bad.npy", v)
            with self.assertRaises(ValueError):
                Volume(self.p / "bad.npy")
        with self.assertRaises(ValueError):
            Volume(self.p)
        fn = self.p / "plan.json"
        write_json(fn, {"train": {"t": {}}, "test": {"t": {}, "u": {}}, "primary": ["t", "u"]})
        with self.assertRaises(ValueError):
            plan(fn)

    def test_interface_and_interpolation(self):
        x = np.full((32, 32, 44), 20, dtype="uint8")
        x[:, :, :27] = 130
        local, strength = field(x, "local")
        self.assertTrue(np.all((local > 4) & (local < 5)))
        self.assertTrue(np.all((strength >= 0) & (strength <= 1)))
        air, support = field(x, "air")
        # The original air model expects texture on the interior side.
        # A flat, high-contrast step exposes its unsupported boundary choice.
        self.assertTrue(np.all(air == -16))
        self.assertTrue(np.all(support == 0))
        np.testing.assert_array_equal(guarded(local, air, support), local)
        np.testing.assert_array_equal(guarded(local, -local, np.ones_like(local)), -local)
        t = np.broadcast_to(2 * np.arange(60, dtype="uint8"), (8, 12, 60))
        a = moments(t, np.full((4, 6), 1.5, "f"))
        self.assertEqual(a.shape, (2, 3, 48))
        np.testing.assert_array_equal(a[0, 0, :12], 2 * np.arange(18, 42, 2) + 3)
        self.assertTrue(np.all(a[:, :, 12:] == 55))

    def test_quick_and_no_input_changes(self):
        fn = self.p / "x.npy"
        v = numbers()
        np.save(fn, v)
        out = self.p / "out"
        obj = quick(fn, out, check=True)
        self.assertGreater(obj["held_out_edge"]["used"], 0)
        self.assertEqual(obj["columns"], ["raw", "global", "local", "air"])
        self.assertFalse(obj["ink_probability"])
        self.assertTrue(np.array_equal(v, np.load(fn)))
        self.assertEqual(cv2.imread(str(out / "comparison.png"), 0).shape, (24, 104))

    def test_ranking_and_ties(self):
        y = np.array([0, 0, 1, 1])
        for x, target in [(y, [1, 1, 1, 1]), (np.ones(4), [0.5, 0.5, 0.05, 0.5])]:
            np.testing.assert_allclose(list(point(y, x).values()), target)
        np.testing.assert_allclose(point(y, np.array([0, 1, 1, 2]))["ap"], (1 + 2 / 3) / 2)
        with self.assertRaises(ValueError):
            point(np.zeros(4), y)
        m = np.ones((12, 12), bool)
        label = np.indices(m.shape)[0] % 2 == 0
        q = np.arange(m.size).reshape(m.shape)
        a = resamples(label, m, q, 16, 154)
        b = resamples(label, m, 2 * q + 1, 16, 154)
        np.testing.assert_array_equal(a["ap"], b["ap"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional reader dependency")
    def test_fit_freeze_reveal(self):
        # The two evaluation label files do not exist during training/inference.
        from surfink.model import predict

        size = 384
        spec = {"train": {}, "test": {}, "primary": ["b", "c"]}
        artificial_classes = ((np.indices((size, size))[1] // 32) % 2).astype("uint8") * 255
        cv2.imwrite(str(self.p / "mask.png"), np.full((size, size), 255, np.uint8))
        for j, key in enumerate("abc"):
            np.save(self.p / (key + ".npy"), numbers(size, size, j))
            spec["train" if j == 0 else "test"][key] = {
                "source": key + ".npy",
                "mask": "mask.png",
                "labels": key + ".png",
            }
        cv2.imwrite(str(self.p / "a.png"), artificial_classes)
        path = self.p / "plan.json"
        write_json(path, spec)
        root = self.p / "run"
        obj = build(path, root, steps=20, seeds=[17])
        self.assertEqual(obj["files"], 24)
        cache = root / "cache/b"
        with self.assertRaises(ValueError):
            predict(cache, root / "models/raw", self.p / "unintended", "local")
        for key in "bc":
            cv2.imwrite(str(self.p / (key + ".png")), artificial_classes)
        summary = score(path, root, rounds=15, block=128)
        self.assertIn("ci95", summary["ap"])
        b = root / "predictions/b"
        v, _ = evaluate(cache, self.p / "b.png", b / "raw", b / "raw", 128, 5)
        self.assertEqual(v["ci95"]["ap"], [0.0, 0.0])
        compare(cache, b / "raw", b / "local", self.p / "panel.png", self.p / "b.png")
        self.assertEqual(cv2.imread(str(self.p / "panel.png"), 0).shape[1], 3 * (size // 4 + 12))
        # Reject modified evidence before evaluating.
        with (b / "raw/score.npy").open("ab") as f:
            f.write(b"X")
        with self.assertRaises(ValueError):
            score(path, root, 0)


if __name__ == "__main__":
    unittest.main()
