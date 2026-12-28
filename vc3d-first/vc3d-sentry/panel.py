"""Local VC3D companion for protected editing, contact inspection and reversible import."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from threading import Event
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid

import backend
import editing
import history
import lifecycle
from audit import read, restrict_extras, sealed
from region import Region, load_grid
from point_dialog import PointDialog
from repair import Session, locate, preview, publish
from review_view import NAVY, Review


def action(parent, label, callback, **kw):
    return ttk.Button(parent, text=label, command=callback, **kw)


def theme(win):
    from tkinter import font
    if "DejaVu Sans" in font.families(win):
        for label in ("TkDefaultFont", "TkTextFont", "TkHeadingFont"):
            font.nametofont(label).configure(family="DejaVu Sans", size=10)
    style = ttk.Style(win)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure(".", background="#f1f5f6", foreground=NAVY, font="TkDefaultFont")
    style.configure("Thin.Horizontal.TProgressbar", thickness=3, borderwidth=0, background="#139882",
                    troughcolor="#cfdee3", lightcolor="#139882", darkcolor="#139882")
    style.configure("TButton", padding=(7, 4))
    style.configure("Primary.TButton", background="#0d7164", foreground="white")
    style.map("Primary.TButton", background=[("disabled", "#bbc9cc"), ("active", "#0a584e")],
              foreground=[("disabled", "#4e646b")])
    style.configure("Top.TFrame", background=NAVY)
    style.configure("Top.TLabel", background=NAVY, foreground="#ecf9f7", font=("DejaVu Sans", 14, "bold"))
    style.configure("Hint.TLabel", background=NAVY, foreground="#9fdfd0")
    style.configure("Section.TLabel", font="TkHeadingFont")
    style.configure("Muted.TLabel", foreground="#405963")
    style.configure("Warning.TLabel", foreground="#aa3827", font="TkHeadingFont")
    style.configure("Treeview", rowheight=23, background="white", fieldbackground="white")
    style.map("Treeview", background=[("selected", "#0d7164")], foreground=[("selected", "white")])


class Panel:
    def __init__(self, window, args):
        self.win, self.args = window, args
        self.busy = False
        self.applied_checked = False
        self.stop = None
        self.ids = {}
        self.context = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.run = self.drawn = self.edit = self.saved = None
        self.m7 = getattr(args, "m7", None)
        self.mask = tk.StringVar()
        self.max_extra = None
        self.status = tk.StringVar()
        self.summary = tk.StringVar(value="No changes yet. Preview does not add a surface.")
        self.connection = tk.StringVar(value="Connecting to VC3D")
        self.first = backend.identify(args.packet) == backend.FIRST
        self.joint = getattr(args, "joint", None)
        window.title("Sentry  /  VC3D surface repair")
        window.minsize(975, 700)
        window.geometry(f"{min(window.winfo_screenwidth()-32, 1170)}x{min(window.winfo_screenheight()-75, 850)}")
        theme(window)
        top = ttk.Frame(window, padding=(14, 8), style="Top.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text="Sentry   /   " + ("First 0.4" if self.first else "Joint 0.3"),
                  style="Top.TLabel").pack(side="left")
        ttk.Label(top, textvariable=self.connection, style="Hint.TLabel").pack(side="left", padx=16)
        action(top, "Open session...", self.open_review).pack(side="right")
        action(top, "History", lambda: history.show(self)).pack(side="right", padx=(6, 0))
        action(top, "Refresh", self.refresh).pack(side="right", padx=6)
        body = ttk.Frame(window, padding=(14, 10))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)
        control = ttk.Frame(body)
        control.grid(row=0, column=0, sticky="ew")
        control.columnconfigure(1, weight=1)
        self.source, self.target = [ttk.Combobox(control, width=34, state="readonly") for _ in range(2)]
        for i, (label, combo) in enumerate((("Original", self.source), ("Proposal", self.target))):
            ttk.Label(control, text=label).grid(row=i, column=0, sticky="w")
            combo.grid(row=i, column=1, sticky="ew", padx=9, pady=2)
            combo.bind("<<ComboboxSelected>>", self.selected)
        self.new = action(control, "Edit a copy", self.begin)
        self.new.grid(row=0, column=2, sticky="ew")
        self.finish = action(control, "Save edit", lambda: self.end(False), state="disabled")
        self.finish.grid(row=0, column=3, sticky="ew", padx=5)
        self.cancel = action(control, "Return to original", lambda: self.end(True), state="disabled")
        self.cancel.grid(row=0, column=4, sticky="ew")
        modes = (["first"] if self.first else []) + (["joint", "repair", "limit"] if self.joint or not self.first else [])
        self.mode = ttk.Combobox(control, values=modes, state="readonly", width=10)
        self.mode.current(0)
        self.mode.grid(row=1, column=2, sticky="ew")
        self.policy = ttk.Combobox(control, values=["portable", "upstream"], width=12, state="readonly")
        self.policy.set(args.policy or ("portable" if self.first else "upstream"))
        self.policy.grid(row=1, column=3, padx=5, sticky="ew")
        self.preview = action(control, "Preview", self.preview_action, style="Primary.TButton")
        self.preview.grid(row=1, column=4, sticky="ew")
        for combo in (self.mode, self.policy):
            combo.bind("<<ComboboxSelected>>", lambda _: self.unselect())
        ttk.Label(control, text="Permission").grid(row=2, column=0, sticky="w")
        self.scope = tk.StringVar(value="Proposed changes only")
        ttk.Label(control, textvariable=self.scope, style="Muted.TLabel", width=37).grid(
            row=2, column=1, sticky="w", padx=9)
        action(control, "Draw area", self.draw_mask).grid(row=2, column=2, sticky="ew")
        action(control, "Load TIFF...", self.choose_mask).grid(row=2, column=3, sticky="ew", padx=5)
        action(control, "Clear permission", self.reset_permission).grid(row=2, column=4, sticky="ew")
        self.summary_line = ttk.Label(body, textvariable=self.summary, style="Section.TLabel", wraplength=940)
        self.summary_line.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        ttk.Separator(body).grid(row=2, column=0, sticky="ew")
        self.view = Review(body, self.jump, getattr(args, "ct", None))
        self.view.hold.configure(command=self.hold)
        self.view.grid(row=3, column=0, sticky="nsew")
        self.progress = ttk.Progressbar(body, mode="indeterminate", style="Thin.Horizontal.TProgressbar")
        self.progress.grid(row=4, column=0, sticky="ew", pady=3)
        bar = ttk.Frame(body)
        bar.grid(row=5, column=0, sticky="ew", pady=(3, 0))
        bar.columnconfigure(0, weight=1)
        ttk.Label(bar, textvariable=self.status, style="Muted.TLabel", wraplength=440).grid(row=0, column=0, sticky="w")
        self.point = action(bar, "Point fit...", self.point_fit)
        self.discard = action(bar, "Discard preview", self.drop)
        self.undo = action(bar, "Undo repair", self.revert)
        self.save = action(bar, "Add candidate", self.add, style="Primary.TButton")
        for i, btn in enumerate((self.point, self.discard, self.undo, self.save), 1):
            btn.grid(row=0, column=i, padx=(5, 0))
        self.toggle()
        def initial():
            self.open_path(args.review.resolve())
            if getattr(args, "group", None) is not None:
                self.view.select_group(args.group)

        self.refresh(initial if args.review else None)
        window.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        if self.busy:
            messagebox.showinfo("Sentry", "Wait for the current operation before closing.")
            return
        self.pool.shutdown(wait=False)
        self.win.destroy()

    def toggle(self):
        editing_now = bool(self.edit)
        status = lifecycle.status(self.run) if self.run else "none"
        modern = self.run and (self.run / "preview.sha256").exists()
        try:
            current = read(self.run / "preview.json") if self.run else {}
            modern = modern and current.get("context") == self.context
            blocked = bool(current.get("blockers"))
        except (ValueError, OSError):
            modern = False
            blocked = True
            self.status.set("The preview has changed or is missing. Open a verified session.")
        can_hold = (modern and not editing_now and status in ("preview", "applied", "undone") and
                    current.get("changes", {}).get("unrequested", 0))
        for widget, enabled in ((self.new, not editing_now), (self.finish, editing_now),
                                (self.view.hold, can_hold),
                                (self.cancel, editing_now), (self.preview, not editing_now),
                                (self.point, self.first and not editing_now),
                                (self.discard, modern and status == "preview"),
                                (self.undo, modern and not editing_now and
                                 (status == "retiring" or (status == "applied" and self.applied_checked))),
                                (self.save, modern and status in ("preview", "undone", "applying")
                                 and not blocked and not editing_now)):
            widget.configure(state="normal" if enabled and not self.busy else "disabled")
        applied = "Added to VC3D" if self.applied_checked else "Saved snapshot"
        self.save.configure(text={"undone": "Redo repair", "applying": "Resume import",
                                  "applied": applied}.get(status, "Add candidate"))
        self.preview.configure(text="Stop preview" if self.stop else "Preview")
        if self.stop:
            self.preview.configure(state="normal")
        for widget in (self.source, self.target, self.mode, self.policy):
            widget.configure(state="disabled" if self.busy or editing_now else "readonly")

    def task(self, label, work, done, *, on_error=None):
        if self.busy:
            return
        self.busy = True
        self.toggle()
        self.win.configure(cursor="watch")
        self.progress.start(15)
        started = time.monotonic()

        async def execute():
            async with Session(self.args.socket) as vc:
                return await work(vc)

        future = self.pool.submit(asyncio.run, execute())

        def poll():
            if not future.done():
                self.status.set(f"{label}   {int(time.monotonic() - started)} s")
                self.win.after(150, poll)
                return
            self.busy = False
            self.stop = None
            self.progress.stop()
            self.win.configure(cursor="")
            try:
                done(future.result())
            except editing.NoChanges as exc:
                self.status.set(str(exc))
                self.summary.set(str(exc))
            except InterruptedError:
                self.status.set("Preview stopped. No surface was added.")
            except Exception as exc:
                if on_error:
                    on_error(exc)
                else:
                    self.status.set("Stopped. Check the project and review files.")
                    messagebox.showerror("Sentry", str(exc))
            finally:
                self.toggle()
        poll()

    def refresh(self, after=None):
        async def fetch(vc):
            state = await vc.call("state.get")
            return state, await vc.surfaces()

        def populate(result):
            state, rows = result
            original, proposal = self.ids.get(self.source.get()), self.ids.get(self.target.get())
            last = self.context
            try:
                self.context = Session.frame(state, editing=True)
            except ValueError:
                self.context = None
            self.ids = {}
            for uid, row in rows.items():
                if row["bound"]:
                    key = f"{row['name']}  ·  {uid[:8]}"
                    self.ids[key if key not in self.ids else key + uid[8:]] = uid
            self.source["values"] = list(self.ids)
            self.target["values"] = ["Repair within permission", *self.ids]
            self.source.set("")
            if self.ids:
                self.source.current(next((i for i, u in enumerate(self.ids.values()) if rows[u]["active"]), 0))
            self.target.current(0)
            project = Path((state.get("project") or {}).get("path", "No project")).name
            self.connection.set(f"{project}    ·    {len(self.ids)} bound surfaces")
            if self.edit or self.saved:
                edit = sealed((self.edit or self.saved) / "edit.json")
                self.inputs(edit["original"]["uuid"], edit["working"])
            elif self.run:
                data = read(self.run / "preview.json")
                self.inputs(*(data["sources"][k]["uuid"] for k in ("original", "proposal")))
            elif last == self.context and original in self.ids.values():
                self.inputs(original, proposal if proposal is not None else original)
            else:
                self.clear_mask()
            if after:
                after()
            elif self.run:
                self.load(self.run)
            elif not self.edit:
                self.status.set("Select a bound grid or open an existing session.")
        self.task("Reading VC3D", fetch, populate)

    def inputs(self, original, proposal):
        keys = {uid: name for name, uid in self.ids.items()}
        self.source.set(keys.get(original, ""))
        if proposal == original:
            self.target.current(0)
        else:
            self.target.set(keys.get(proposal, ""))

    def unselect(self):
        if self.run:
            self.run = None
            self.view.clear()
            self.summary_line.configure(style="Section.TLabel")
            self.summary.set("Inputs changed. The prior review is saved under Open session.")
            self.toggle()

    def selected(self, event):
        self.saved = None
        self.unselect()
        if event.widget is self.source:
            self.clear_mask()

    def preview_action(self):
        if self.stop:
            self.stop.set()
            self.preview.configure(state="disabled")
        elif not self.busy:
            self.prepare()

    def directory(self, label):
        return self.args.workspace.expanduser().resolve() / (label + "-" + uuid.uuid4().hex[:12])

    def begin(self):
        uid = self.ids.get(self.source.get())
        if not uid:
            return
        root = self.directory("edit")

        def started(data):
            self.unselect()
            self.edit, self.saved = root, None
            self.clear_mask()
            self.summary.set(f"Editing a copy   ·   {data['working'][:8]}   ·   Use VC3D tools, then Save edit.")
            self.status.set(str(root))
            self.refresh(lambda: self.status.set(str(root)))

        self.task("Creating a registered working copy", lambda vc: editing.begin(vc, root, uid), started)

    def end(self, cancel):
        if not self.edit:
            return
        folder = self.edit
        if cancel and not messagebox.askokcancel("Return to original",
                "Save your work separately, stop editing and return to the untouched original?"):
            return

        def saved(result):
            self.edit, self.saved = None, None if cancel else folder
            self.summary.set(f"Working copy saved   ·   {result['changed']} changed vertices")
            self.refresh(lambda: self.status.set("Original restored. The copy is retained." if cancel else
                                                "Preview the saved edit. Use a mask to allow extra repairs."))
        self.task("Saving changes in VC3D", lambda vc: editing.finish(vc, folder, cancel), saved)

    def reset_permission(self):
        if not self.busy and not self.edit:
            self.unselect()
            self.clear_mask()

    def clear_mask(self):
        self.max_extra = None
        self.mask.set("")
        self.drawn = None
        self.scope.set("Proposed changes only")

    def draw_mask(self):
        name = self.source.get()
        if name not in self.ids or self.busy or self.edit:
            return
        uid = self.ids[name]
        workspace = self.args.workspace.expanduser().resolve()

        def draw(result):
            snapshot, xyz = result

            def select(path):
                self.unselect()
                self.max_extra = None
                self.drawn = (path, snapshot)
                self.mask.set(str(path))
                self.scope.set("Drawn  ·  " + path.name)
                if self.mode.get() == "limit":
                    self.mode.set("joint")
                self.status.set("Only the selected vertices may move.")
            Region(self.win, name, xyz, workspace, select)
        self.task("Reading material grid", lambda vc: load_grid(vc, uid, workspace), draw)

    def choose_mask(self):
        if self.busy or self.edit:
            return
        path = filedialog.askopenfilename(title="Editable vertex mask", filetypes=[("TIFF", "*.tif *.tiff")])
        if path:
            self.unselect()
            self.drawn = self.max_extra = None
            self.mask.set(path)
            self.scope.set(Path(path).name)

    def point_fit(self):
        if not self.ids.get(self.target.get()):
            messagebox.showinfo("Point fit", "Select a registered guide in Proposal.")
            return
        uid = self.ids.get(self.source.get())
        if uid:
            PointDialog(self, uid, self.ids[self.target.get()])

    def prepare(self, mark=None):
        uid = self.ids.get(self.source.get())
        other = self.ids.get(self.target.get())
        mask = Path(self.mask.get()) if self.mask.get() else None
        if not uid or not self.target.get() or not (other or mask):
            messagebox.showinfo("Preview", "Choose a registered proposal or permit a local repair area.")
            return
        mode = "snaphook" if mark else self.mode.get()
        packet = self.joint if self.first and mode not in ("first", "snaphook") else self.args.packet
        policy = self.policy.get()
        saved = self.saved
        expected = self.drawn[1] if self.drawn and mask == self.drawn[0] else None
        if expected and uid != expected["uuid"]:
            messagebox.showerror("Sentry", "The permission belongs to another grid.")
            return
        details = ("SnapHook may adjust a 41 × 41 patch around the hint. Check the surrounding sheet."
                   if mark else "A permission mask also allows movement where no edit was requested."
                   if mask else "Only vertices changed in the proposal may move.")
        limit = None if mark else self.max_extra
        if limit is not None:
            details += f"\nExtra moves over {limit:g} voxels will block import."
        if not messagebox.askokcancel("Check material correspondence",
                f"Confirm the same row and column origins, grid pitch and voxel frame.\n{details}"):
            return
        root = self.directory("review")
        self.stop = Event()
        self.task("Preparing preview and exact contact audit",
                  lambda vc: preview(vc, root, packet, self.args.cache, uid, other, mask, mode, expected,
                                     mark=mark, policy=policy, edit=saved, cancel=self.stop, max_extra_limit=limit),
                  lambda _: self.load(root))

    def hold(self):
        if self.busy or self.edit or not self.run:
            return
        cell = self.view.cell
        box = tk.Toplevel(self.win)
        box.title("Lock unrequested moves")
        box.transient(self.win)
        box.grab_set()
        body = ttk.Frame(box, padding=14)
        body.pack()
        ttk.Label(body, text="Tighten permission for the next preview", style="Section.TLabel").pack(anchor="w")
        ttk.Label(body, text="Locked vertices keep their original XYZ. Recheck other moves after solving.").pack(
            anchor="w", pady=5)
        options = ttk.Frame(body)
        options.pack(fill="x", pady=6)
        text = tk.StringVar(value=str(self.max_extra if self.max_extra is not None else 5))
        cap = tk.BooleanVar(value=True)
        ttk.Checkbutton(body, text="Block import if the next preview has any extra move above this distance",
                        variable=cap).pack(anchor="w", pady=(2, 10))

        def create(single):
            try:
                limit = float(text.get()) if cap.get() or not single else None
                if limit is not None and not 0 <= limit < float("inf"):
                    raise ValueError("Enter a finite non-negative distance.")
                args = dict(cell=cell) if single else dict(over=limit)
                result = restrict_extras(self.run, self.directory("permission").with_suffix(".tif"), **args)
            except (ValueError, KeyError, OSError) as exc:
                messagebox.showerror("Lock extras", str(exc), parent=box)
                return
            box.destroy()
            self.unselect()
            path = Path(result["path"])
            self.drawn = (path, result["snapshot"])
            self.mask.set(str(path))
            self.max_extra = limit if cap.get() else None
            suffix = f"  ·  cap {limit:g} vox" if self.max_extra is not None else ""
            self.scope.set(f"{result['held']} locked  ·  {result['remaining']} editable" + suffix)
            self.summary.set("Permission tightened. Preview again to recheck the complete surface.")
            self.status.set("The prior review and its surfaces are unchanged.")
        ttk.Label(options, text="Extra moves over").pack(side="left")
        ttk.Entry(options, textvariable=text, width=7).pack(side="left", padx=6)
        ttk.Label(options, text="voxels").pack(side="left")
        action(options, "Lock by distance", lambda: create(False)).pack(side="right")
        action(body, f"Lock only row {cell[0]}, column {cell[1]}", lambda: create(True)).pack(anchor="e")
        action(body, "Cancel", box.destroy).pack(anchor="w")

    def open_review(self):
        if self.busy or self.edit:
            return
        path = filedialog.askopenfilename(title="Select preview.json or edit.json",
                                           initialdir=str(self.args.workspace.expanduser()),
                                           filetypes=[("Sentry session", "preview.json edit.json")])
        if path:
            try:
                self.open_path(Path(path))
            except Exception as exc:
                messagebox.showerror("Cannot open session", str(exc))

    def open_path(self, path):
        root = path if path.is_dir() else path.parent
        if (root / "edit.json").exists():
            data = sealed(root / "edit.json")
            if data["context"] != self.context:
                raise ValueError("Switch to this edit’s project, volume and store first.")
            self.unselect()
            finished = (root / "finished.json").exists()
            cancelled = finished and sealed(root / "finished.json")["cancelled"]
            self.edit, self.saved = (None, root if not cancelled else None) if finished else (root, None)
            self.clear_mask()
            self.inputs(data["original"]["uuid"], data["working"])
            self.status.set("Saved working copy." if finished else "Select the working copy in VC3D to save.")
            if cancelled:
                self.status.set("This edit was cancelled. The retained copy can be selected as a new proposal.")
                self.target.current(0)
            self.summary.set(f"Working copy   ·   {data['working'][:8]}")
            self.toggle()
        else:
            self.load(root)

    def load(self, root):
        position = self.view.position() if root == self.run else None
        data = self.view.load(root)
        if position:
            self.view.restore(position)
        self.run = root
        self.applied_checked = False
        self.saved = None
        self.inputs(*(data["sources"][k]["uuid"] for k in ("original", "proposal")))
        if data["mode"] in self.mode["values"]:
            self.mode.set(data["mode"])
        self.policy.set(data.get("policy", "upstream"))
        if data.get("mark"):
            self.m7 = Path(data["mark"]["m7"])
        self.clear_mask()
        if (root / "permission.tif").exists():
            self.mask.set(str(root / "permission.tif"))
            self.drawn = (root / "permission.tif", data["sources"]["original"])
            self.scope.set("Review mask   ·   " + root.name)
        self.max_extra = data.get("max_extra_limit")
        if self.max_extra is not None:
            self.scope.set(f"Extra moves capped at {self.max_extra:g} vox")
        exact, groups, changes = data["exact"], data["groups"], data["changes"]
        name = lifecycle.candidate_name(root, data)
        if len(name) > 44:
            name = name[:18] + "..." + name[-21:]
        text = (f"{exact['after']} crossing pairs left on full grid  ·  {exact['before']} on original"
                f"  ·  {exact['new']} added  /  {name}")
        if groups is not None:
            if self.view.contacts:
                text += (f"\n{len(self.view.contacts)} original groups"
                         f"  ·  {groups['separated']}/{groups['groups']} scored groups separated"
                         if groups["groups"] else f"\n{len(self.view.contacts)} original groups, none scored")
            text += f"  ·  {data.get('moved', '—')} moved  ·  {changes['unrequested']} extra"
            if changes.get("max_extra"):
                text += f" (max {changes['max_extra']:.2f} vox)"
        else:
            text += (f"  ·  mark {changes['before']:.2f} to {changes['after']:.2f} vox"
                     f"  ·  {changes['changed']} moved (max {changes['peak']:.2f} vox)")
        blocked = data.get("blockers", [])
        self.summary_line.configure(style="Warning.TLabel" if blocked or exact["after"] else "Section.TLabel")
        self.summary.set(("REVIEW ONLY   /   " if blocked else "") + text)
        self.status.set("Review only. " + " / ".join(blocked[:2]) if blocked else
                        f"{lifecycle.status(root).title()}   ·   {root.name}")
        if data.get("schema") == 2 and lifecycle.status(root) == "applied":
            self.summary.set("Saved snapshot   /   " + text)

            def verified(_):
                self.applied_checked = True
                self.status.set("Matched at last check. Refresh after native edits.")

            self.task("Checking saved surfaces", lambda vc: lifecycle.check_applied(vc, root),
                      verified, on_error=self.snapshot_only)
        self.toggle()

    def snapshot_only(self, exc):
        self.applied_checked = False
        self.summary_line.configure(style="Warning.TLabel")
        self.summary.set("SNAPSHOT ONLY   /   " + self.summary.get().removeprefix("Saved snapshot   /   "))
        self.status.set("Undo unavailable. Refresh or make a new preview. " + str(exc))

    def jump(self, role, cell, cut=False):
        if self.busy or not self.run or self.edit:
            return

        def focused(item):
            what = "Candidate XYZ on original" if item["preview_only"] else role.title()
            self.status.set(what + "    " + "    ".join(f"{v:.2f}" for v in item["focus"].values()))
        self.task("Centering in VC3D", lambda vc: locate(vc, self.run, role, cell=cell, cut=cut), focused)

    def drop(self):
        if messagebox.askokcancel("Discard", "Close this preview permanently? Both VC3D inputs will remain."):
            try:
                self.status.set(lifecycle.discard(self.run))
            except (ValueError, OSError) as exc:
                messagebox.showerror("Cannot discard", str(exc))
            self.toggle()

    def add(self):
        state = lifecycle.status(self.run)
        text = self.summary.get() + "\n\nI checked the affected regions and extra moves. Add a review copy?"
        if not messagebox.askokcancel(self.save["text"], text):
            return
        root = self.run
        async def apply(vc):
            if state == "preview":
                return await publish(vc, root)
            return await lifecycle.apply(vc, root, redo=state == "undone", resume=state == "applying")
        self.task("Adding and re-exporting the candidate", apply,
                  lambda _: self.refresh(lambda: self.load(root)))

    def revert(self):
        if not messagebox.askokcancel("Undo this repair",
                "Retire the active, unchanged repair and return to the original?\n"
                "The working copy stays available. Redo creates a fresh UUID."):
            return
        root = self.run
        def failed(exc):
            if lifecycle.status(root) == "applied":
                self.snapshot_only(exc)
            else:
                self.status.set("Undo interrupted. Check the project and refresh before retrying.")
            messagebox.showerror("Sentry", str(exc))

        self.task("Verifying and retiring the repair", lambda vc: lifecycle.undo(vc, root),
                  lambda _: self.refresh(lambda: self.load(root)), on_error=failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--joint", type=Path, help="Optional Sentry 0.3 runtime")
    parser.add_argument("--workspace", type=Path, default=Path.home() / "VC3D-repairs")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/vc3d-sentry")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--group", type=int, help="Preselect a group in --review")
    parser.add_argument("--ct", type=Path, help="Local CT root belonging to the active volume")
    parser.add_argument("--m7", type=Path, help="Default local binary M7 level 0 for point fits")
    parser.add_argument("--policy", choices=["upstream", "portable"])
    options = parser.parse_args()
    if options.group is not None and not options.review:
        parser.error("--group requires --review")
    root = tk.Tk()
    Panel(root, options)
    root.mainloop()
