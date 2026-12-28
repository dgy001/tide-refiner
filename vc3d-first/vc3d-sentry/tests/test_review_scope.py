"""Regression cases for partial permissions and identity after redo."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import review_items, seal
import history
import lifecycle


class ReviewScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "review-one"
        self.root.mkdir()

    def test_unscored_components_are_still_open(self):
        (self.root / "contacts.csv").write_text(
            "state,kind,row1,col1,face1,row2,col2,face2\n"
            "remains,interior,0,0,2,1,1,3\n"
            "remains,interior,1,1,3,1,3,2\n"
            "removed,interior,5,5,2,6,6,3\n"
            "added,interior,9,9,2,10,10,3\n"
            "remains,touch,12,0,2,13,0,3\n")
        (self.root / "groups.csv").write_text(
            "kind,id,separated,cleared,remaining,count,sample_row,sample_column\n"
            "native,1,1,1,0,1,5,5\n")
        rows = review_items(self.root)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["label"], "Group 1 · separated · 0/1")
        self.assertEqual(rows[1], dict(label="Group 0 · unscored · 2/2", row=0, col=0))

    def test_redo_name_in_history_and_panel(self):
        ctx = {"project": "example"}
        data = dict(context=ctx, candidate=dict(name="First old"), exact=dict(before=223, after=202),
                    blockers=[], schema=2)
        seal(self.root / "preview.json", data)
        for i in (1, 2):
            active = self.root / f"redo-{i:04d}"
            active.mkdir()
            name = f"First new{i}"
            seal(active / "applying.json", dict(meta=dict(name=name, uuid=str(i))))
            seal(active / "verified.json", dict(uuid=str(i)))
            self.assertEqual(history.sessions(self.root.parent, ctx)[0][1], name)
            self.assertEqual(lifecycle.candidate_name(self.root, data), name)
        (active / "applying.json").write_text("{}")
        with self.assertRaises(ValueError):
            lifecycle.candidate_name(self.root, data)
