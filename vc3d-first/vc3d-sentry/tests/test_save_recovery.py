"""Saving a native edit after Undo must not leave a misleading editing state."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import editing
from audit import digest, seal


class SaveRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def attempt(self, initially=True, active="copy"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        ctx = {"store": "local", "volume": "ct"}
        x = np.zeros((2, 2, 3), "f4")
        seal(root / "edit.json", dict(context=ctx, original={}, working="copy", sha=digest(x)))
        state = dict(activeSurface=dict(id="copy"), segmentationEditingEnabled=initially)
        calls = []

        async def call(method, **params):
            if method == "segmentation.enable_editing":
                calls.append(params["enabled"])
                state["segmentationEditingEnabled"] = params["enabled"]
            return dict(state)

        async def export(*args):
            state["activeSurface"] = dict(id=active)
            return {}

        vc = AsyncMock()
        vc.frame = Mock(return_value=ctx)
        vc.context.return_value = ctx
        vc.call.side_effect = call
        vc.export.side_effect = export
        meta = dict(coordinates=dict(volume_uuid="ct", scale_factor=1))
        with patch("editing.fresh", return_value=digest(x)), patch("editing.geometry", return_value=(meta, x)):
            with self.assertRaises(ValueError) as caught:
                await editing.finish(vc, root)
        self.assertFalse((root / "finished.json").exists())
        self.assertFalse((root / "after").exists())
        return calls, str(caught.exception)

    async def test_continue_after_native_undo(self):
        calls, message = await self.attempt()
        self.assertEqual(calls, [False, True])
        self.assertIn("editing resumed", message)

    async def test_never_enable_on_another_surface(self):
        calls, message = await self.attempt(active="other")
        self.assertEqual(calls, [False])
        self.assertIn("working copy", message)

    async def test_respect_disabled_editing(self):
        calls, message = await self.attempt(initially=False)
        self.assertEqual(calls, [])
        self.assertIn("Enable editing", message)
