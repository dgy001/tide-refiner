"""Material map, selectable review queue and co-registered mesh section views."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

import sections
import scan
from audit import checked, geometry, read, review_items, tifffile

NAVY = "#122a34"
COLOURS = ("#c3d8e4", "#fdc361", "#50dfbe")
TITLES = ("Original", "Proposal", "Candidate")
ROLES = ("original", "proposal", "candidate")
FILTERS = ("All entries", "Open groups", "Separated", "Extra moves", "Proposal differences", "Point fit")


def category(label):
    if label.startswith("Group"):
        return FILTERS[2 if "separated" in label else 1]
    if label.startswith(("Mark hint", "Point fit")):
        return FILTERS[5]
    return FILTERS[3 if label.startswith("Extra") else 4]


def raster(audit, valid):
    if (audit / "motion.tif").exists():
        motion = tifffile.imread(audit / "motion.tif")
        codes = np.select([motion > 5, motion > 2, motion > 0], [208, 144, 64], 0)
    else:
        codes = tifffile.imread(audit / "review.tif")
    palette = np.zeros((256, 3), dtype="u1")
    palette[[0, 64, 144, 208, 255]] = [[73, 98, 108], [47, 190, 163], [248, 187, 69],
                                         [255, 104, 84], [198, 150, 252]]
    rgb = palette[codes]
    rgb[~valid] = [18, 42, 52]
    rr, cc = np.nonzero(valid)
    top, left = int(rr.min()), int(cc.min())
    return Image.fromarray(rgb[top:rr.max()+1, left:cc.max()+1]), top, left


class Review(ttk.Frame):
    def __init__(self, parent, jump, ct=None):
        super().__init__(parent)
        self.jump = jump
        self.items = []
        self.ct = ct
        self.context = None
        self.show_ct = tk.BooleanVar(value=ct is not None)
        self.lines = tk.BooleanVar(value=True)
        self.mark = None
        self.at_mark = False
        self.response = None
        self.zoom = 1
        self.cell = self.index = self.directory = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=3)
        self.rowconfigure(3, weight=2)
        self.title = tk.StringVar(value="Material grid")
        self.detail = tk.StringVar(value="Choose a surface, then edit a copy or compare a registered proposal.")
        self.legend = tk.StringVar()
        ttk.Label(self, textvariable=self.title, style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=4)
        header = ttk.Frame(self)
        header.grid(row=0, column=1, sticky="ew")
        self.count = ttk.Label(header, text="Review", style="Section.TLabel")
        self.count.pack(side="left")
        self.filter = ttk.Combobox(header, width=21, values=FILTERS, state="readonly")
        self.filter.current(0)
        self.filter.pack(side="right", pady=3)
        self.filter.bind("<<ComboboxSelected>>", self.populate)
        self.map = tk.Canvas(self, width=400, height=186, background=NAVY, highlightthickness=0)
        self.map.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        self.map.bind("<Configure>", self.draw)
        self.map.bind("<Button-1>", self.pick)
        frame = ttk.Frame(self)
        frame.grid(row=1, column=1, sticky="nsew")
        self.table = ttk.Treeview(frame, columns=("item", "cell"), show="headings",
                                  height=7, selectmode="browse")
        self.table.heading("item", text="Finding", anchor="w")
        self.table.heading("cell", text="Row, col")
        self.table.column("item", width=267)
        self.table.column("cell", width=85, stretch=False, anchor="center")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.tag_configure("Open groups", foreground="#ab3927")
        self.table.tag_configure("Extra moves", foreground="#975500")
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.select)
        self.table.bind("<Double-Button-1>", lambda _: self.navigate("candidate"))
        ttk.Label(self, textvariable=self.legend, style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=5)
        help_bar = ttk.Frame(self)
        help_bar.grid(row=2, column=1, sticky="ew")
        ttk.Button(help_bar, text="CT...", command=self.choose_scan).pack(side="left")
        self.scan_switch = ttk.Checkbutton(help_bar, text="Show CT", variable=self.show_ct,
                                           command=self.redraw, state="normal" if ct else "disabled")
        self.scan_switch.pack(side="left", padx=5)
        ttk.Checkbutton(help_bar, text="Lines", variable=self.lines, command=self.overlay).pack(side="left")
        self.hold = ttk.Button(help_bar, text="Lock extras...", state="disabled")
        self.hold.pack(side="right")
        panel = ttk.Frame(self)
        panel.grid(row=3, column=0, columnspan=2, sticky="nsew")
        panel.rowconfigure(0, weight=1)
        self.panes = []
        for i, label in enumerate(TITLES):
            panel.columnconfigure(i, weight=1, uniform="panes")
            pane = tk.Canvas(panel, width=200, height=138, background=NAVY, highlightthickness=0)
            pane.grid(row=0, column=i, sticky="nsew", padx=(0, 3 if i < 2 else 0))
            pane.bind("<Configure>", lambda e, k=i: self.draw_cut(k))
            pane.bind("<Button-1>", lambda e, k=i: self.navigate(ROLES[k]))
            pane.bind("<MouseWheel>", lambda e: self.magnify(1 if e.delta > 0 else -1))
            pane.bind("<Button-4>", lambda e: self.magnify(1))
            pane.bind("<Button-5>", lambda e: self.magnify(-1))
            self.panes.append(pane)
        foot = ttk.Frame(self)
        foot.grid(row=4, column=0, columnspan=2, sticky="ew", pady=4)
        foot.columnconfigure(0, weight=1)
        ttk.Label(foot, textvariable=self.detail, style="Muted.TLabel", wraplength=610).grid(
            row=0, column=0, sticky="w")
        self.same = tk.BooleanVar(value=False)
        self.align = ttk.Checkbutton(foot, text="At cut", variable=self.same, state="disabled")
        self.align.grid(row=0, column=1)
        for i, role in enumerate(ROLES):
            ttk.Button(foot, text="Go to " + role, command=lambda r=role: self.navigate(r)).grid(
                row=0, column=2+i, padx=(4, 0))

    def choose_scan(self):
        if not self.directory:
            messagebox.showinfo("CT", "Open a review of a CT-bound surface first.")
            return
        folder = filedialog.askdirectory(title="Select the active grayscale CT volume with meta.json")
        if not folder:
            return
        try:
            scan.Scan(folder, self.context)
        except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError) as exc:
            messagebox.showerror("CT", str(exc))
            return
        self.ct = Path(folder)
        self.scan_switch.configure(state="normal")
        self.show_ct.set(True)
        self.redraw()

    def overlay(self):
        for k in range(3):
            self.draw_cut(k)

    def redraw(self):
        if self.directory and self.cell is not None:
            self.show(self.cell, self.index)

    def clear(self):
        self.cell = self.index = self.directory = None
        self.items = []
        self.grids = []
        self.title.set("Material grid")
        self.detail.set("Preview a proposal or mark an editable area.")
        self.legend.set("")
        self.populate()
        self.draw()
        for k in range(3):
            self.draw_cut(k)

    def load(self, directory):
        data = read(directory / "preview.json")
        modern = data.get("schema") == 2
        if modern:
            data = checked(directory)
        audit = directory / "audit"
        result = directory / "candidate.tifxyz" if modern else audit / "accepted.tifxyz"
        self.grids = [geometry(path)[1] for path in (directory / "original", directory / "proposal", result)]
        self.image, self.top, self.left = raster(audit, self.grids[0][..., 0] >= 0)
        self.context = data.get("context")
        self.lines.set(True)
        self.mark = data.get("mark")
        self.same.set(bool(self.mark))
        self.pages = read(audit / "report.json")["profile_source"]["pages"] if self.mark else {}
        self.legend.set("Teal  up to 2 vox     Gold  2-5     Red  >5     ·     Point fit" if data.get("mark")
                        else "Teal  followed     Gold  reduced     Red  redirected     Violet  held")
        self.contacts = sections.groups(audit / "contacts.csv")
        self.items = review_items(audit, self.contacts)
        self.directory = directory
        self.cell = self.index = None
        self.filter.current(0)
        self.populate()
        if not self.items:
            r, c = np.nonzero((self.grids[0] != self.grids[-1]).any(2))
            if not len(r):
                r, c = np.nonzero(self.grids[0][..., 0] >= 0)
            self.show((int(r[0]), int(c[0])))
        return data

    def position(self):
        return self.cell, self.index, self.filter.current(), self.same.get(), self.lines.get()

    def restore(self, position):
        cell, index, active, same, lines = position
        if cell is None:
            return
        self.filter.current(active)
        self.populate()
        self.same.set(same)
        self.lines.set(lines)
        if index is not None and self.table.exists(str(index)):
            self.table.selection_set(str(index))
            self.table.see(str(index))
        else:
            self.table.selection_remove(*self.table.selection())
        self.show(cell, index)

    def select_group(self, number):
        for i, row in enumerate(self.items):
            if row["label"].startswith(f"Group {number} ·"):
                self.table.selection_set(str(i))
                self.table.see(str(i))
                self.select()
                self.same.set(True)
                return
        raise ValueError(f"No crossing group {number} in this review")

    def populate(self, event=None):
        self.table.delete(*self.table.get_children())
        shown = []
        for i, item in enumerate(self.items):
            group = category(item["label"])
            if self.filter.current() and self.filter.get() != group:
                continue
            self.table.insert("", "end", iid=str(i), tags=(group,),
                              values=(item["label"], f"{item['row']}, {item['col']}"))
            shown.append(str(i))
        self.count.configure(text=f"Review   {len(shown)}")
        if shown:
            self.table.selection_set(shown[0])
            self.table.focus(shown[0])
            self.table.yview_moveto(0)
            self.table.see(shown[0])
            self.select()

    def select(self, event=None):
        selection = self.table.selection()
        if selection and self.index != int(selection[0]):
            i = int(selection[0])
            row = self.items[i]
            self.show((row["row"], row["col"]), i)

    def navigate(self, role):
        if self.cell and self.directory:
            self.jump(role, self.cell, (self.at_mark or self.pair is not None) and self.same.get())

    def show(self, cell, index=None):
        self.cell, self.index = cell, index
        event = self.contacts.get(cell, ()) if index is not None and self.items[index]["label"].startswith("Group") else ()
        plane, self.pair = sections.frame(self.grids[0], cell, event)
        self.at_mark = bool(self.mark and list(cell) == self.mark["cell"])
        self.response = None
        note = "Mesh sections. Scroll to zoom. Check the scan in VC3D."
        if self.at_mark:
            plane = sections.target_frame(self.grids[0], cell, self.mark["xyz"])
        if self.ct and self.show_ct.get():
            try:
                samples = scan.Scan(self.ct, self.context).sample(plane)
                self.response = Image.fromarray(scan.raster(samples))
                fraction = 100 * np.mean(samples >= 0)
                n = len(samples) // 2
                centre = "centre masked" if samples[n, n] < 0 else "centre sampled"
                note = f"CT   ·   {fraction:.1f}% supported   ·   {centre}   ·   hatched = zero or missing"
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError, ImportError) as exc:
                note = "No CT shown. " + str(exc)[:80]
        elif self.at_mark:
            try:
                response = sections.response_cut(self.mark, self.pages, plane)
                rr, cc = np.indices(response.shape)
                colours = np.full((*response.shape, 3), [18, 42, 52], dtype="u1")
                colours[response > 0] = [99, 119, 131]
                colours[(response < 0) & ((rr + cc) % 12 < 3)] = [79, 68, 77]
                self.response = Image.fromarray(colours)
                note = "Ring = mark. Grey = binary M7. Hatching = unknown. Check CT separately."
            except (OSError, ValueError, KeyError, ImportError, RuntimeError):
                note = "Ring = mark. No verified M7 background. Check the surrounding sheet in VC3D."
        self.align.configure(text="At mark" if self.at_mark else "At cut",
                             state="normal" if self.at_mark or self.pair is not None else "disabled")
        self.cuts = [sections.lines(grid, plane) for grid in self.grids]
        xyz = [g[cell].astype(float) for g in self.grids]
        source = "guide" if self.mark else "draft"
        self.title.set(f"Material grid    /    row {cell[0]}    col {cell[1]}    ·    "
                       f"move {np.linalg.norm(xyz[2] - xyz[0]):.2f} vox    ·    "
                       f"from {source} {np.linalg.norm(xyz[2] - xyz[1]):.2f} vox")
        label = "Target" if self.at_mark else "Original crossing" if self.pair else "Vertex"
        self.detail.set(f"{label} cut at XYZ  " + "   ".join(f"{p:.2f}" for p in plane[0]) +
                        "\n" + note)
        self.draw()
        for k in range(3):
            self.draw_cut(k)

    def draw(self, event=None):
        canvas = self.map
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if not self.directory:
            canvas.create_text(w/2, h/2, text="No preview yet", fill="#a0bac3")
            return
        half = w // 2
        r, c = self.cell or (self.top, self.left)
        span = min(31, self.image.width, self.image.height)
        left = max(0, min(self.image.width - span, c - self.left - span//2))
        top = max(0, min(self.image.height - span, r - self.top - span//2))
        crop = self.image.crop((left, top, left+span, top+span))
        self.transforms = []
        self.photos = []
        for i, (img, x0, y0) in enumerate(((self.image, 0, 0), (crop, left, top))):
            scale = min(max(1, half-16)/img.width, max(1, h-16)/img.height)
            size = tuple(max(1, round(s*scale)) for s in img.size)
            self.photos.append(ImageTk.PhotoImage(img.resize(size, Image.Resampling.NEAREST)))
            dx, dy = (half-size[0])//2 + i*half, (h-size[1])//2
            sx, sy = size[0]/img.width, size[1]/img.height
            self.transforms.append((dx, dy, sx, sy, x0+self.left, y0+self.top, *size))
            canvas.create_image(dx, dy, anchor="nw", image=self.photos[-1])
            if not i:
                for item in self.items:
                    if item["label"].startswith("Group"):
                        x, y = dx+(item["col"]-self.left+.5)*sx, dy+(item["row"]-self.top+.5)*sy
                        canvas.create_oval(x-3, y-3, x+3, y+3, outline="white")
                canvas.create_rectangle(dx+left*sx, dy+top*sy, dx+(left+span)*sx,
                                        dy+(top+span)*sy, outline="#c1f1df", dash=(3, 3))
            x, y = dx+(c-x0-self.left+.5)*sx, dy+(r-y0-self.top+.5)*sy
            radius = 5 if not i else 8
            canvas.create_oval(x-radius, y-radius, x+radius, y+radius, outline="white", width=2)
        canvas.create_line(half, 0, half, h, fill="#335061")
        canvas.create_text(9, 8, text="Grid", fill="#a8c6cf", anchor="nw")
        canvas.create_text(half+9, 8, text=str(span)+" x "+str(span), fill="#a8c6cf", anchor="nw")

    def pick(self, event):
        if not self.directory:
            return
        for dx, dy, sx, sy, left, top, w, h in self.transforms:
            if dx <= event.x < dx+w and dy <= event.y < dy+h:
                r = int((event.y - dy)//sy) + top
                c = int((event.x - dx)//sx) + left
                break
        else:
            return
        if self.grids[0][r, c, 0] < 0:
            return
        for i, item in enumerate(self.items):
            if (item["row"], item["col"]) == (r, c) and self.table.exists(str(i)):
                self.table.selection_set(str(i))
                self.table.see(str(i))
                return
        self.table.selection_remove(*self.table.selection())
        self.show((r, c))

    def magnify(self, step):
        self.zoom = max(1, min(16, self.zoom * 2 ** step))
        for i in range(3):
            self.draw_cut(i)

    def draw_cut(self, k):
        pane = self.panes[k]
        pane.delete("all")
        w, h = pane.winfo_width(), pane.winfo_height()
        colour = COLOURS[k]
        if self.cell and w > 5 and h > 5:
            # Render a common world-space plane at the same scale in all three views.
            factor = 2
            scale = min(w / 110, h / 60) * self.zoom
            img = Image.new("RGB", (w*factor, h*factor), NAVY)
            if self.response is not None:
                # Match each sample to its world-space offset in the current viewport.
                step = self.response.width / (110 * scale * factor)
                x0 = (self.response.width - step * w * factor) / 2
                y0 = (self.response.height - step * h * factor) / 2
                img = self.response.transform(img.size, Image.Transform.AFFINE, (step, 0, x0, 0, step, y0),
                                              resample=Image.Resampling.NEAREST, fillcolor=NAVY)
            draw = ImageDraw.Draw(img)
            if self.lines.get():
                strokes = self.cuts[k] * [scale, -scale] + [w/2, h/2]
                if self.response is not None:
                    for segment in strokes:
                        draw.line(tuple(segment.ravel()*factor), fill="#132631", width=3*factor)
                for segment in strokes:
                    draw.line(tuple(segment.ravel()*factor), fill=colour, width=2*factor)
            pane.photo = ImageTk.PhotoImage(img.resize((w, h), Image.Resampling.LANCZOS))
            pane.create_image(0, 0, anchor="nw", image=pane.photo)
            if self.lines.get():
                pane.create_oval(w/2-4, h/2-4, w/2+4, h/2+4, outline="white")
            pane.create_line(w-13-10*scale/self.zoom, h-11, w-13, h-11, fill="white", width=2)
            pane.create_text(w-13, h-16, text=f"{10/self.zoom:g} vox", fill="white", anchor="se")
        label = "Guide" if self.mark and k == 1 else TITLES[k]
        name = pane.create_text(10, 9, text=f"{label}   {self.zoom:g}x", fill=colour,
                                anchor="nw", font="TkHeadingFont")
        bg = pane.create_rectangle(*pane.bbox(name), fill=NAVY, outline=NAVY, width=3)
        pane.tag_raise(name, bg)
