"""Draw explicit edit permission on the source grid. Coordinates are row/column."""
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import ttk
import uuid

import numpy as np
from PIL import Image, ImageTk

from repair import geometry, require, tifffile


async def load_grid(vc, uid, workspace):
    context = await vc.context()
    workspace.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=workspace) as folder:
        surface = Path(folder) / "source"
        snapshot = await vc.export(uid, surface, context["store"])
        meta, xyz = geometry(surface)
        require(meta["uuid"] == uid, "Wrong surface export")
        return snapshot, xyz


def rectangle(a, b):
    (r0, c0), (r1, c1) = np.minimum(a, b), np.maximum(a, b)
    return np.s_[r0:r1+1, c0:c1+1]


class Region:
    def __init__(self, parent, name, xyz, workspace, done):
        self.win = tk.Toplevel(parent)
        self.win.title("Edit permission  /  " + name)
        self.win.transient(parent)
        self.win.grab_set()
        self.done, self.workspace = done, workspace
        self.valid = xyz[..., 0] >= 0
        self.boxes = []
        self.start = None
        rr, cc = np.nonzero(self.valid)
        self.crop = np.s_[rr.min():rr.max()+1, cc.min():cc.max()+1]
        self.origin = np.array([rr.min(), cc.min()])
        self.shape = np.array(self.valid[self.crop].shape)
        factor = min(6, 540/self.shape[0], 790/self.shape[1])
        self.size = np.maximum(1, np.rint(self.shape * factor).astype(int))
        self.xyz = xyz
        ttk.Label(self.win, text="Drag to permit changes inside a rectangle. Only valid vertices in gold may move.",
                  padding=10).pack()
        self.canvas = tk.Canvas(self.win, width=self.size[1], height=self.size[0], highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind("<Motion>", self.hover)
        self.status = tk.StringVar()
        self.cursor = tk.StringVar(value="Material grid  /  darker to lighter indicates increasing Z")
        ttk.Label(self.win, textvariable=self.cursor, padding=6).pack()
        controls = ttk.Frame(self.win, padding=8)
        controls.pack(fill="x")
        ttk.Label(controls, textvariable=self.status).pack(side="left")
        self.use = ttk.Button(controls, text="Use for repair", command=self.save)
        self.use.pack(side="right")
        ttk.Button(controls, text="Undo box", command=self.undo).pack(side="right")
        self.redraw()

    def vertex(self, event):
        rc = np.array([event.y, event.x]) * self.shape // self.size
        return np.clip(rc, 0, self.shape-1) + self.origin

    def hover(self, event):
        r, c = self.vertex(event)
        xyz = self.xyz[r, c]
        label = "  ".join(f"{v:.2f}" for v in xyz) if self.valid[r, c] else "void"
        self.cursor.set(f"Row {r}   Column {c}    /    XYZ   {label}")

    def begin(self, event):
        self.start = self.vertex(event)

    def move(self, event):
        if self.start is not None:
            self.hover(event)
            self.redraw([rectangle(self.start, self.vertex(event))])

    def finish(self, event):
        if self.start is not None:
            self.boxes.append(rectangle(self.start, self.vertex(event)))
            self.start = None
            self.redraw()

    def undo(self):
        if self.boxes:
            self.boxes.pop()
        self.redraw()

    def redraw(self, extra=()):
        self.mask = np.zeros_like(self.valid)
        for box in (*self.boxes, *extra):
            self.mask[box] = self.valid[box]
        z = self.xyz[..., 2][self.valid]
        shade = (55 + 170 * (z-z.min()) / max(1., float(np.ptp(z)))).astype("u1")
        colors = np.full((*self.valid.shape, 3), [21, 36, 44], dtype="u1")
        colors[self.valid] = shade[:, None]
        colors[self.mask] = [248, 187, 69]
        self.photo = ImageTk.PhotoImage(Image.fromarray(colors[self.crop]).resize(
            tuple(self.size[::-1]), Image.Resampling.NEAREST))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        count = int(self.mask.sum())
        self.status.set(f"{count:,} authorized vertices")
        self.use.configure(state="normal" if count and not extra else "disabled")

    def save(self):
        path = self.workspace / f"permission-{uuid.uuid4().hex}.tif"
        tifffile.imwrite(path, self.mask.astype("u1") * 255, metadata=None)
        self.done(path)
        self.win.destroy()
