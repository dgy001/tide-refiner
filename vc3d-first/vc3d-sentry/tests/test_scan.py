"""CT registration, orientation, interpolation and unknown-coverage checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import sha, write
from scan import Scan, raster, sample_grid
from repair import point_request


class SectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.ct = folder / "ct"
        self.level = self.ct / "0"
        self.level.mkdir(parents=True)
        self.context = dict(project=str(folder / "test.vcproj"), volume="scan")
        write(folder / "test.vcproj", dict(volumes=[dict(location="ct")]))
        self.meta = self.ct / "meta.json"
        write(self.meta, dict(name="Synthetic CT", format="zarr", type="vol", uuid="scan",
                              width=96, height=80, slices=64, voxelsize=8.5))
        self.header = self.level / ".zarray"
        write(self.header, dict(zarr_format=2, shape=[64, 80, 96], chunks=[32, 32, 32],
                                compressor=None, order="C", dtype="|u1"))
        self.data = self.level / "0.0.0"
        z, y, x = np.indices((32, 32, 32))
        self.values = (3*z + 2*y + x + 1).astype("u1")
        self.data.write_bytes(self.values.tobytes())
        self.frame = np.array([12.25, 15., 18.5]), np.eye(3)[2], np.eye(3)[:, :2]

    def test_pixel_centres(self):
        grid = sample_grid(self.frame, 55)
        np.testing.assert_array_equal(grid[:, 27, 27], [18.5, 15, 12.25])
        image = Scan(self.level, self.context).sample(self.frame, 55)
        self.assertEqual(image[27, 27], 98.75)
        self.assertEqual(image[27, 28], 100.75)
        self.assertEqual(image[26, 27], 102.75)
        self.assertEqual(image[27, 39], -1)
        self.assertEqual(image[0, 0], -1)
        self.assertEqual(raster(image).shape, (55, 55, 3))

    def test_explicit_prediction_registration(self):
        level = self.ct.parent / "m7" / "0"
        level.mkdir(parents=True)
        write(level / ".zarray", dict(shape=[64, 80, 96]))
        meta = dict(uuid="model", width=96, height=80, slices=64, voxelsize=8.5,
                    coordinates=dict(volume_uuid="scan", scale_factor=1), source_meta_sha256=sha(self.meta))
        write(level.parent / "meta.json", meta)
        args = (level, [12, 14, 50], [0, 0], self.context, np.ones((2, 2, 3)))
        self.assertEqual(point_request(*args)["ct"]["sha256"], sha(self.meta))
        for update in (dict(voxelsize=9), dict(source_meta_sha256="wrong"), dict(coordinates={})):
            (level.parent / "meta.json").write_text(json.dumps(dict(meta, **update)))
            with self.assertRaises(ValueError):
                point_request(*args)

    def test_oblique(self):
        basis = np.array([[.6, 0], [0, 1], [.8, 0]])
        image = Scan(self.ct, self.context).sample((self.frame[0], [.8, 0., -.6], basis), 55)
        self.assertAlmostEqual(image[27, 28], 104.75, places=4)
        with self.assertRaises(ValueError):
            sample_grid((self.frame[0], [0, 1, 0], basis * 2), 55)

    def test_mask_and_missing(self):
        self.values[18, 15, 12] = 0
        self.data.write_bytes(self.values.tobytes())
        self.assertEqual(Scan(self.ct, self.context).sample(self.frame, 1).item(), -1)
        write(self.ct / "coverage.json", dict(schema=1, meta=sha(self.meta), layout=sha(self.header),
              low_z=19, pages={"0.0.0": dict(sha256=sha(self.data))}))
        ct = Scan(self.ct, self.context)
        self.assertEqual(ct.sample(self.frame, 1).item(), -1)
        self.data.write_bytes(bytes(self.values.size))
        with self.assertRaisesRegex(ValueError, "page changed"):
            ct.sample(self.frame, 55)

    def test_reject_foreign_or_changed_volume(self):
        with self.assertRaises(ValueError):
            Scan(self.ct, dict(self.context, volume="other"))
        ct = Scan(self.ct, self.context)
        self.meta.write_text(json.dumps(dict(json.loads(self.meta.read_text()), name="M7 predictions")))
        with self.assertRaisesRegex(ValueError, "headers"):
            ct.sample(self.frame)
        with self.assertRaisesRegex(ValueError, "grayscale"):
            Scan(self.ct, self.context)
        Path(self.context["project"]).write_text('{"volumes": []}')
        with self.assertRaisesRegex(ValueError, "registered"):
            Scan(self.ct, self.context)
