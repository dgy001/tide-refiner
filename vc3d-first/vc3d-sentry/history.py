"""Local session picker keyed by project, volume and surface store."""
from datetime import datetime
from pathlib import Path

from audit import sealed
import lifecycle


def sessions(workspace, context):
    rows = []
    for filename in ("review-*/preview.json", "edit-*/edit.json"):
        for path in workspace.glob(filename):
            root = path.parent
            if path.is_symlink() or root.is_symlink():
                continue
            try:
                data = sealed(path)
                if data["context"] != context:
                    continue
                if path.name == "edit.json":
                    if (root / "finished.json").exists():
                        result = sealed(root / "finished.json")
                        state = "cancelled" if result["cancelled"] else "saved"
                        detail = f"{result['changed']} changed"
                    else:
                        state, detail = "editing", "working copy"
                    name = f"Edit of {data['original']['uuid'][:8]}"
                else:
                    name = lifecycle.candidate_name(root, data)
                    state = lifecycle.status(root)
                    if state == "preview" and data["blockers"]:
                        state = "review only"
                    exact = data["exact"]
                    detail = f"{exact['before']} to {exact['after']} crossings"
                # Sorting by creation avoids switching the ordering when a review is inspected.
                rows.append((path.stat().st_mtime, name, state, detail, root))
            except (ValueError, OSError, KeyError, TypeError):
                continue
    return sorted(rows, reverse=True)


def show(app):
    import tkinter as tk
    from tkinter import messagebox, ttk

    if app.busy or app.edit:
        return
    if not app.context:
        messagebox.showinfo("History", "Refresh with a local project open in VC3D.")
        return
    workspace = app.args.workspace.expanduser().resolve()
    rows = sessions(workspace, app.context)
    if not rows:
        messagebox.showinfo("History", "No saved sessions for this project in " + str(workspace))
        return
    win = tk.Toplevel(app.win)
    win.title("Repair history   /   " + Path(app.context["project"]).name)
    win.transient(app.win)
    win.grab_set()
    body = ttk.Frame(win, padding=12)
    body.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    table = ttk.Treeview(body, show="headings", selectmode="browse", height=11,
                         columns=("When", "Surface", "State", "Summary"))
    for title, width in zip(table["columns"], (130, 310, 110, 178)):
        table.heading(title, anchor="w", text=title)
        table.column(title, width=width, anchor="w")
    table.grid(row=0, column=0, sticky="nsew")
    bar = ttk.Scrollbar(body, command=table.yview)
    bar.grid(row=0, column=1, sticky="ns")
    table.configure(yscrollcommand=bar.set)
    for i, (when, name, state, detail, _) in enumerate(rows):
        table.insert("", "end", iid=str(i), values=(datetime.fromtimestamp(when).strftime("%m-%d   %H:%M"),
                                                    name, state, detail))
    selected = tk.StringVar()
    ttk.Label(body, textvariable=selected, wraplength=650).grid(row=1, column=0, sticky="w", pady=8)

    def pick(event=None):
        if not table.selection():
            return
        path = rows[int(table.selection()[0])][-1]
        try:
            app.open_path(path)
            win.destroy()
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showerror("History", str(exc), parent=win)

    def details(event=None):
        if table.selection():
            selected.set(str(rows[int(table.selection()[0])][-1]))

    ttk.Button(body, text="Open", command=pick).grid(row=1, column=0, sticky="e", pady=8)
    table.bind("<<TreeviewSelect>>", details)
    table.bind("<Double-Button-1>", pick)
    table.bind("<Return>", pick)
    table.selection_set("0")
    table.focus("0")
    table.focus_set()
