import csv
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo

from src.evo_loto.evaluation import adjust, null_distribution, walk_forward
from src.evo_loto.mathematics import LAYOUTS, lattice
from src.evo_loto.models import Model, generate, normalize
from src.evo_loto.prediction import line_notify, predict, settle
from src.evo_loto.research import evaluate_holdout, run, status
from src.evo_loto.storage import connect, history, ingest, validate_history


class EvoLotoTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = connect(Path(self.temp.name) / "research.sqlite3")
        self.addCleanup(self.db.close)
        self.rng = Random(129)

    def csv(self, first=1, size=64, last=None):
        day = (last or date(2020, 1, 1)) - timedelta(days=size - 1)
        path = Path(self.temp.name) / f"draws-{first}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["round", "date", *(f"n{i}" for i in range(1, 7)), "bonus"])
            for i in range(size):
                writer.writerow([first + i, day + timedelta(days=i), *self.rng.sample(range(1, 44), 7)])
        return path

    def test_ingest_quarantine_and_verify(self):
        path = self.csv()
        self.assertEqual(ingest(self.db, str(path), str(path))["inserted"], 64)
        self.assertEqual(ingest(self.db, str(path))["inserted"], 0)
        self.assertFalse(validate_history(history(self.db)))
        self.assertEqual(ingest(self.db, str(self.csv(64, 1)))["rejected"], 1)

    def test_lattice_and_ast(self):
        for width in range(2, 23):
            for layout in LAYOUTS:
                grid = lattice(width, layout)
                self.assertEqual(sorted(n for n in grid.values() if n), list(range(1, 44)))
                self.assertEqual(sum(n is None for n in grid.values()), (-43) % width)
        self.assertEqual(normalize(["add", "x", 1]), normalize(["add", 1., "x"]))
        with self.assertRaises(ValueError):
            normalize(["import", "os"])
        model = Model(generate(3, 4))
        self.assertEqual(Model.deserialize(model.serialize()).serialize(), model.serialize())

    def test_walk_forward_future_mutation(self):
        ingest(self.db, str(self.csv()))
        draws = history(self.db)
        model = Model(generate(4, 6))
        baseline = walk_forward(model, draws, 23, 30, 1, replicates=19)
        changed = draws[:30] + list(reversed(draws[30:]))
        self.assertEqual(walk_forward(model, changed, 23, 30, 1, replicates=19), baseline)
        null = null_distribution()
        self.assertAlmostEqual(sum(null), 1.)
        self.assertAlmostEqual(sum(i * p for i, p in enumerate(null)), 36 / 43)
        self.assertEqual(adjust([0.01, 0.04])["holm"], [0.02, 0.04])

    def test_resume_and_parallel(self):
        ingest(self.db, str(self.csv()))
        self.assertEqual(run(self.db, budget=2, workers=2)["cursor"], 2)
        self.assertEqual(run(self.db, budget=1)["cursor"], 3)
        self.assertEqual(status(self.db)["evaluated"], 3)
        self.db.execute("UPDATE trials SET seconds=61")
        self.db.commit()
        self.assertEqual(run(self.db, budget=1, monthly_minutes=1)["stop"], "resource_budget")

    def test_holdout_is_single_use(self):
        ingest(self.db, str(self.csv()))
        run(self.db, budget=3)
        result = evaluate_holdout(self.db)
        self.assertEqual(result["holdout"]["start_round"], 49)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            evaluate_holdout(self.db)
        with self.assertRaisesRegex(ValueError, "after the last used holdout"):
            run(self.db, budget=1)

    def test_immutable_and_prospective(self):
        tokyo = ZoneInfo("Asia/Tokyo")
        current = datetime.now(tokyo)
        cutoff = current.replace(hour=23, minute=59, second=59, microsecond=999999)
        ingest(self.db, str(self.csv(last=current.date() - timedelta(days=1))))
        payload = predict(self.db, cutoff.isoformat(), commit="fixture")
        self.assertEqual(len({tuple(ticket) for ticket in payload["tickets"]}), 5)
        self.assertEqual(predict(self.db, cutoff.isoformat(), seed=52), payload)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("DELETE FROM forecasts")
        self.db.rollback()
        ingest(self.db, str(self.csv(65, 1, current.date())))
        self.assertEqual(settle(self.db), 1)
        self.assertEqual(settle(self.db), 0)
        self.assertFalse(line_notify("disabled"))


if __name__ == "__main__":
    unittest.main()
