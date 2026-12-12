import csv
import json
import subprocess
import sys
import unittest
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression

from next_hvac_reading import data, learn, model, report, verify
from next_hvac_reading.io import InputError, save_json, staging


START = datetime(2021, 4, 1, 7, 0)
BASE_VALUES = (50.0, 0.0, 72.0, 0.0, 55.0, 0.0)


def constant(inputs, scores):
    return model.Linear((0.0,) * inputs, (1.0,) * inputs, ((0.0,) * inputs,) * len(scores), tuple(scores))


def demonstration_model():
    original = constant(6, (3, 0, 0, 0))
    diagnoses = (constant(8, (0, 3, 0, 0)), constant(8, (0, 0, 3, 0)), constant(8, (0, 0, 0, 3)))
    selectors = tuple(constant(5, (score,)) for score in (0.25, 0.25 + 1e-13, -0.5))
    return model.Model(original, diagnoses, selectors)


def csv_file(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.minutes = data.minutes(START)
        self.rows = [(stamp, ("1.0", "50", "72", "55", "58", "0", "0")) for stamp in self.minutes]

    def block(self, rows, name="example.csv", start=START):
        return data.assess_block(name, start, rows, data.SEASONS[0], 0, "", Counter())

    def test_numeric_occupancy_and_inactive_power(self):
        reason, item = self.block(self.rows)
        self.assertIsNone(reason)
        self.assertEqual(item.base, BASE_VALUES)
        self.assertEqual(item.extras, ((58.0, 0.0), (0.0, 0.0), (0.0, 0.0)))

    def test_percentiles_use_inclusive_linear_interpolation(self):
        self.assertEqual(data.features((range(30),)), (14.5, 14.5))

    def test_missing_duplicate_and_off_minute(self):
        self.assertEqual(self.block(self.rows[:-1])[0], "incomplete_or_misaligned_minutes")
        self.assertEqual(self.block(self.rows[:-1] + self.rows[-2:-1])[0], "duplicate_minute")
        entries = self.rows.copy()
        entries[-1] = self.minutes[-1].replace(second=1), self.rows[-1][1]
        self.assertEqual(self.block(entries)[0], "incomplete_or_misaligned_minutes")

    def test_bad_values_and_mode(self):
        for index, value, reason in (
            (0, "0.5", "invalid_occupancy_mode"),
            (3, "NaN", "incomplete_or_nonfinite_measurements"),
            (4, "inf", "incomplete_or_nonfinite_measurements"),
            (6, "", "incomplete_or_nonfinite_measurements"),
        ):
            with self.subTest(index=index):
                entries = self.rows.copy()
                raw = list(entries[0][1])
                raw[index] = value
                entries[0] = self.minutes[0], tuple(raw)
                self.assertEqual(self.block(entries)[0], reason)

    def test_zero_temperatures_only_flagged_interval_added_for_sensitivity(self):
        start = data.FLAGGED_MINUTE.replace(minute=30)
        entries = [(stamp, self.rows[0][1]) for stamp in data.minutes(start)]
        values = ("1", "0", "0", "-7.2", "58", "0", "0")
        entries[11] = data.FLAGGED_MINUTE, values
        self.assertEqual(self.block(entries, start=start)[0], "simultaneous_zero_temperatures")
        reason, item = self.block(entries, name=data.FLAGGED_FILE, start=start)
        self.assertEqual(reason, "flagged_zero_temperatures")
        self.assertIsNotNone(item)


class ModelTests(unittest.TestCase):
    def test_selection_occurs_before_any_extra_and_is_independent_of_label(self):
        trained = demonstration_model()
        for extra in ((100.0, 10.0), (-100.0, 0.0)):
            for label in (0, 2):
                calls = []
                item = data.Interval("demo", START, data.SEASONS[0], label, "", BASE_VALUES, (extra,) * 3)

                def reveal(index):
                    calls.append(index)
                    return item.extras[index]

                recommend = trained.recommend

                def select(_, base):
                    self.assertEqual(calls, [])
                    return recommend(base)

                with patch.object(model.Model, "recommend", autospec=True, side_effect=select):
                    result = learn.predict_case(trained, item.base, reveal, 1)
                self.assertEqual(calls, [0, 1, 2])
                self.assertEqual(result["adaptive_channel"], data.EXTRA[0])

    def test_current_logistic_parameter_matches_protocol_spelling(self):
        inputs = [(float(i), float(i % 3)) for i in range(24)]
        labels = [i % 4 for i in range(24)]
        options = dict(solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            specified = LogisticRegression(C=1.0, l1_ratio=0.0, **options).fit(inputs, labels)
        current = LogisticRegression(alpha=1.0, l1_ratio=0.0, **options).fit(inputs, labels)
        np.testing.assert_allclose(
            current.predict_proba(inputs), specified.predict_proba(inputs), atol=1e-10, rtol=0,
        )

    def test_independent_recalculation_gives_each_day_equal_weight(self):
        entries = [
            {"season": "A", "class": "one", "source": "a", "day": "first", "correct": 1},
            {"season": "A", "class": "one", "source": "a", "day": "first", "correct": 1},
            {"season": "A", "class": "one", "source": "a", "day": "first", "correct": 1},
            {"season": "A", "class": "one", "source": "b", "day": "second", "correct": 0},
        ]
        self.assertEqual(verify.quantify(entries, lambda row: row["correct"]), 0.5)

    def test_gain_and_loss_counts(self):
        rows = [
            {"class": "a", "baseline_class": "b", "adaptive_class": "a"},
            {"class": "b", "baseline_class": "b", "adaptive_class": "a"},
            {"class": "a", "baseline_class": "a", "adaptive_class": "a"},
        ]
        self.assertEqual(report.transitions(rows, "adaptive"), {"corrected": 1, "spoiled": 1})

    def test_season_splits_and_equal_day_weight(self):
        items = []
        for season in data.SEASONS:
            for label in range(4):
                for i in range(3):
                    name = f"{season}/{label}/{'day1' if i < 2 else 'day2'}"
                    items.append(data.Interval(name, START, season, label, "", BASE_VALUES, ((1, 1),) * 3))
        weights = learn.weights(items)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertEqual(weights[0] + weights[1], weights[2])
        for train, held in learn.group_splits(tuple(items)):
            self.assertEqual(len({item.season for item in train}), 3)
            self.assertTrue({item.season for item in train}.isdisjoint(item.season for item in held))

    def test_hypothesis_threshold(self):
        self.assertEqual(report.decision(0.05, [0.19, 0.03, 0.03, -0.05])["verdict"], "practical_support")
        self.assertEqual(report.decision(0, [0, 0, 0, 0])["verdict"], "negative")
        self.assertEqual(report.decision(0.04, [0.04] * 4)["verdict"], "inconclusive")


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parameters = self.root / "model.json"
        self.base = self.root / "base.csv"
        self.extra = self.root / "extra.csv"
        self.request = self.root / "request.json"
        self.diagnosis = self.root / "diagnosis.json"
        save_json(self.parameters, demonstration_model().json())
        csv_file(self.base, data.BASE_HEADER, [(t.isoformat(), 1, 50, 72, 55) for t in data.minutes(START)])
        csv_file(self.extra, ("Datetime", data.EXTRA[0]), [(t.isoformat(), 60) for t in data.minutes(START)])

    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "next_hvac_reading", *map(str, args)],
            capture_output=True, text=True, check=False,
        )

    def test_normal_command_path_and_refuse_overwrite(self):
        args = ("recommend", "--model", self.parameters, "--base", self.base, "--output", self.request)
        result = self.command(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        original = self.request.read_bytes()
        self.assertEqual(json.loads(original)["channel"], data.EXTRA[0])
        repeated = self.command(*args)
        self.assertNotEqual(repeated.returncode, 0)
        self.assertEqual(self.request.read_bytes(), original)
        result = self.command(
            "diagnose", "--model", self.parameters, "--base", self.base,
            "--request", self.request, "--extra", self.extra, "--output", self.diagnosis,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.diagnosis.read_bytes())["diagnosis"], data.CLASSES[1])

    def test_guards_against_mismatched_base_or_extra(self):
        save_json(self.request, model.recommend_file(self.parameters, self.base))
        csv_file(self.extra, ("Datetime", data.EXTRA[1]), [(t.isoformat(), 60) for t in data.minutes(START)])
        with self.assertRaisesRegex(InputError, "CSV header"):
            model.diagnose_file(self.parameters, self.base, self.request, self.extra)
        shifted = START.replace(minute=30)
        csv_file(self.extra, ("Datetime", data.EXTRA[0]), [(t.isoformat(), 60) for t in data.minutes(shifted)])
        with self.assertRaisesRegex(InputError, "minutes must match"):
            model.diagnose_file(self.parameters, self.base, self.request, self.extra)
        csv_file(self.base, data.BASE_HEADER, [(t.isoformat(), 1, 60, 72, 55) for t in data.minutes(START)])
        with self.assertRaisesRegex(InputError, "Request does not match"):
            model.diagnose_file(self.parameters, self.base, self.request, self.extra)

    def test_reject_invalid_model_and_preserve_partial_output(self):
        malformed = demonstration_model().json()
        malformed["original"]["scale"][0] = 0
        second = self.root / "bad.json"
        save_json(second, malformed)
        with self.assertRaisesRegex(InputError, "scale must be positive"):
            model.load_model(second)
        failed = self.root / "failed-run"
        with self.assertRaisesRegex(InputError, "simulated failure"):
            with staging(failed, directory=True) as staged:
                (staged / "part.txt").write_text("unfinished", encoding="utf-8")
                raise InputError("simulated failure")
        self.assertFalse(failed.exists())

    def test_wrong_archive_is_rejected(self):
        path = self.root / "wrong.zip"
        path.write_bytes(b"not the approved archive")
        with self.assertRaisesRegex(InputError, "SHA-256 mismatch"):
            data.read_archive(path)


if __name__ == "__main__":
    unittest.main()
