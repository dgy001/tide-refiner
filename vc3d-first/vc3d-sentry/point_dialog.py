"""One local guide mark, read from the live slice focus or a VC3D point collection."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from repair import collection, focus_mark, require


class PointDialog:
    def __init__(self, app, original, guide):
        self.app = app
        self.original, self.guide = original, guide
        self.win = tk.Toplevel(app.win)
        self.win.title("SnapHook   /   One point on the intended sheet")
        self.win.transient(app.win)
        self.win.grab_set()
        self.win.resizable(False, False)
        form = ttk.Frame(self.win, padding=16)
        form.pack(fill="both", expand=True)
        self.focus = None
        self.volume = tk.StringVar(value=str(app.m7 or ""))
        self.xyz = tk.StringVar()
        self.address = tk.StringVar()
        if app.view.cell:
            self.address.set("  ".join(map(str, app.view.cell)))
        ttk.Label(form, text="Choose the target in VC3D, then read its focus. Or load one saved mark.",
                  style="Section.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        for row, (label, var) in enumerate((("Volume XYZ", self.xyz), ("Mesh row, column", self.address),
                                            ("Binary M7 level 0", self.volume)), 2):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(form, textvariable=var, width=60).grid(row=row, column=1, sticky="ew", padx=10)
        self.grab = ttk.Button(form, text="Read VC3D focus", command=self.capture)
        self.grab.grid(row=2, column=2, sticky="ew")
        ttk.Button(form, text="Load mark...", command=self.load).grid(row=3, column=2, sticky="ew")
        ttk.Button(form, text="Browse...", command=self.choose).grid(row=4, column=2, sticky="ew")
        self.note = tk.StringVar(value="Row and column are vertex indices. Check the winding at this address.")
        ttk.Label(form, textvariable=self.note, style="Muted.TLabel", wraplength=580).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Label(form, text="Use a binary response in the active volume frame. Do not use raw CT or probabilities.",
                  wraplength=615).grid(row=6, column=0, columnspan=3, sticky="w")
        self.submit = ttk.Button(form, text="Review point", command=self.prepare, style="Primary.TButton")
        self.submit.grid(row=7, column=2, sticky="ew", pady=(12, 0))
        ttk.Button(form, text="Cancel", command=self.win.destroy).grid(
            row=7, column=1, padx=10, sticky="e", pady=(12, 0))

    def capture(self):
        def update(result):
            if self.win.winfo_exists():
                self.focus = result
                self.xyz.set("  ".join(map(str, result["xyz"])))
                self.note.set("Live focus captured. Check the XYZ and supply the material row and column.")
        self.app.task("Reading the linked slice focus", lambda vc: focus_mark(vc, self.original, self.guide),
                      update)

    def cell(self):
        values = [int(v) for v in self.address.get().replace(",", " ").split()]
        require(len(values) == 2, "Supply two integers in row, column order.")
        return values

    def load(self):
        path = filedialog.askopenfilename(parent=self.win, title="One VC3D v1 point",
                                          filetypes=[("Point collection", "*.json")])
        if not path:
            return
        try:
            # Prefer the file's own anchor over a previously selected row.
            try:
                xyz, cell = collection(Path(path), None)
            except ValueError:
                xyz, cell = collection(Path(path), self.cell())
            self.focus = None
            self.xyz.set("  ".join(map(str, xyz)))
            self.address.set("  ".join(map(str, cell)))
            self.note.set("Loaded " + Path(path).name + ". Verify the material row and column.")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            messagebox.showerror("Point collection", str(exc), parent=self.win)

    def choose(self):
        path = filedialog.askdirectory(parent=self.win, title="Choose the binary M7 Zarr level 0 folder")
        if path:
            self.volume.set(path)

    def prepare(self):
        if self.app.busy:
            return
        try:
            xyz = [float(v) for v in self.xyz.get().replace(",", " ").split()]
            volume = Path(self.volume.get()).expanduser()
            require(len(xyz) == 3 and (volume / ".zarray").is_file(),
                    "Enter XYZ and select the M7 level containing .zarray.")
            mark = dict(m7=volume.resolve(), cell=self.cell(), xyz=xyz)
            if self.focus and xyz == self.focus["xyz"]:
                mark["frame"] = self.focus["frame"]
        except (ValueError, OSError) as exc:
            messagebox.showerror("Point fit", str(exc), parent=self.win)
            return
        self.app.m7 = mark["m7"]
        self.win.destroy()
        self.app.prepare(mark)
