"""VC3D project operations using villa's own local bridge transport."""
import asyncio
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vc3d-mcp"))
from vc3d_mcp.bridge_client import BridgeClient, BridgeClientConfig, BridgeError


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Session:
    def __init__(self, socket):
        self.socket = socket
        self.client = BridgeClient(BridgeClientConfig(socket=socket, request_timeout=120))

    async def __aenter__(self):
        await self.client.connect()
        return self

    async def __aexit__(self, *_):
        await self.client.close()

    async def call(self, method, **params):
        return await self.client.call(method, params)

    async def job(self, method, **params):
        start = await self.call(method, **params)
        return await self.wait(method, start)

    async def wait(self, method, start):
        if not start.get("jobId"):
            return start
        async with asyncio.timeout(600):
            while True:
                status = await self.call("job.status", jobId=start["jobId"])
                if status["state"] == "succeeded":
                    return status["result"]
                if status["state"] in ("failed", "canceled", "cancelled"):
                    raise RuntimeError(f"{method} failed: {status}")
                await asyncio.sleep(.1)

    async def surfaces(self, expected=None):
        async with asyncio.timeout(30):
            while True:
                result = await self.call("segments.list")
                rows = {row["id"]: row for row in result["segments"]}
                if not result["loading"] and (expected is None or expected in rows):
                    return rows
                await asyncio.sleep(.1)

    async def context(self):
        return self.frame(await self.call("state.get"))

    @staticmethod
    def frame(state, editing=False):
        require(state.get("project") and state.get("volume"), "Open a local project and volume.")
        require(editing or not (state["segmentationEditingEnabled"] or state.get("job")
                                or any((state.get("autosave") or {}).values())),
                "Finish editing and wait for saved changes and jobs before repair.")
        route = state["routes"]["surface"]
        store = next((s for s in state["stores"] if s["id"] == route), None)
        require(store and store["available"] and not store["hosted"] and store["writable"],
                "Choose a writable local surface store.")
        return dict(project=state["project"]["path"], volume=state["volume"]["id"],
                    store=route, store_uuid=store["storeUuid"])

    async def export(self, uid, path, store):
        result = await self.job("objects.export", uuid=uid, path=str(path), store=store)
        require(result["uuid"] == uid and result["kind"] == "surface" and
                result["store"] == store and Path(result["path"]) == path, "Unexpected export")
        return result

    async def insert(self, path, uid, store, tags):
        result = await self.job("objects.import", path=str(path), kind="surface",
                                store=store, tags=tags)
        require(result["ingested"] == 1 and result["uuids"] == [uid] and
                result["store"] == store and not result["existing"] and
                not result["problems"] and not result.get("cancelled") and
                not result.get("fatalError"), f"Import incomplete: {result}")
        await self.surfaces(uid)
        return result

    async def activate(self, uid):
        response = await self.call("segments.activate", segmentId=uid)
        require(response["activated"] and response["segment"]["id"] == uid
                and response["segment"]["active"], "Surface activation failed")
        return response["segment"]

    async def retire(self, uid):
        result = await self.call("segments.delete", segmentId=uid, confirm=True)
        require(result.get("deleted") == [uid], "Retirement was not confirmed by VC3D")
        async with asyncio.timeout(30):
            while uid in await self.surfaces():
                await asyncio.sleep(.1)
        return result

    async def focus(self, uid, point, anchor):
        """Center the material grid and the volume POI. A bridge pan alone leaves old slice depths."""
        state = await self.call("state.get")
        context = self.frame(state)
        require((state.get("activeSurface") or {}).get("id") == uid, "Selection changed during lookup")
        await self.call("viewer.center_on_point", viewer="segmentation", point=anchor)

        async def navigate(viewer, target):
            before = await self.call("state.get")
            require(self.frame(before) == context and (before.get("activeSurface") or {}).get("id") == uid,
                    "Editing, selection or project changed during navigation")
            # VC3D's Ctrl-click recentres linked panes. Shift would invoke point tools.
            await self.call("canvas.click", viewer=viewer, space="volume", position=target,
                            modifiers=["ctrl"], button="left")
            after = await self.call("state.get")
            actual = (after.get("focusPoi") or {}).get("position")
            require(actual and self.frame(after) == context and after["activeSurface"]["id"] == uid,
                    "No confirmed VC3D focus")
            return actual

        def distance(position):
            return math.dist([point[k] for k in "xyz"], [position[k] for k in "xyz"])

        # A preview or cut centre may be far from the active mesh. Intersect two
        # orthogonal slice views instead of picking a nearer winding.
        actual = None
        if point == anchor:
            try:
                actual = await navigate("segmentation", anchor)
            except BridgeError as exc:
                if exc.code != -32003:
                    raise
        if not actual or distance(actual) > .01:
            state = await self.call("state.get")
            axes = state.get("axisAlignedSlices") or {}
            focus = (state.get("focusPoi") or {}).get("position")
            names = {v["surfName"] for v in state["viewers"]}
            require(focus and axes.get("enabled") and not axes.get("segYZRotationDeg") and
                    {"xy plane", "seg yz"} <= names,
                    "Enable unrotated axis-aligned XY and YZ slices to inspect this off-surface location.")
            await navigate("xy plane", dict(point, z=focus["z"]))
            actual = await navigate("seg yz", point)
        # This is a UI feedback check. It never changes a stored vertex or an audit.
        require(distance(actual) <= .01, "VC3D did not center the requested coordinate")
        return actual
