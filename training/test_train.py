import io
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train


class FakeModel:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "FakeModel":
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile([0.5, 0.5], (len(X), 1))


class GateTests(unittest.TestCase):
    @contextmanager
    def _main_patches(self, problems: list[str]):
        """Run train.main() on tiny fake data, with the gate returning the given problems."""
        starts = np.array(["2023-11-27", "2023-11-29", "2026-11-28"], dtype="datetime64[ns]")
        data = {
            "X": np.zeros((3, 2)),
            "up": np.array([0, 1, 1]),
            "vol": np.ones(3),
            "prev": {1: np.zeros(3), 4: np.zeros(3)},
            "start": starts,
            "label_end": starts + np.timedelta64(1, "D"),
            "clear": np.ones(3, dtype=bool),
            "df": None,
        }
        metrics = {
            "all": {
                "model": {"acc": 0.5, "ci95": 0.1},
                "always_up": {"acc": 0.5},
                "train_majority": {"acc": 0.5},
                "reversal_1": {"acc": 0.5},
            },
            "confident": {"coverage": 0.1, "model": {"acc": 0.5, "ci95": 0.1}, "reversal_1_biggest_moves": {"acc": 0.5}},
            "low_confidence": {"coverage": 0.9, "model": {"acc": 0.5, "ci95": 0.1}},
        }
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(train, "DATA", Path(temp)),
                patch.object(train, "WEB", Path(temp)),
                patch.object(train, "prepare", return_value=data),
                patch.object(train, "build_model", return_value=FakeModel()),
                patch.object(train, "evaluate", return_value=metrics),
                patch.object(train, "check_gate", return_value=problems),
                patch.object(train, "summary", return_value="summary"),
                patch.object(train, "record_history") as record_history,
                patch.object(train, "export_model") as export_model,
                patch.object(sys, "argv", ["train.py", "--interval", "1h", "--gate", "--export", "--record"]),
                redirect_stdout(io.StringIO()),
            ):
                yield record_history, export_model

    def test_failed_gate_records_result_without_exporting_model(self) -> None:
        with self._main_patches(problems=["failed gate"]) as (record_history, export_model):
            with self.assertRaises(SystemExit):
                train.main()
        record_history.assert_called_once()
        export_model.assert_not_called()

    def test_passing_gate_is_not_recorded_when_export_fails(self) -> None:
        with self._main_patches(problems=[]) as (record_history, export_model):
            export_model.side_effect = RuntimeError("export broke")
            with self.assertRaises(RuntimeError):
                train.main()
        record_history.assert_not_called()


class StaleDataTests(unittest.TestCase):
    def test_flags_data_older_than_the_live_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp) / "public" / "models"
            models.mkdir(parents=True)
            (models / "1h.json").write_text('{"trained_through": "2026-11-29T23:00:00Z"}')
            with patch.object(train, "WEB", Path(temp)):
                self.assertIn("missing", train.older_than_live("1h", train.pd.Timestamp("2026-10-31 22:00")))
                self.assertIsNone(train.older_than_live("1h", train.pd.Timestamp("2026-11-29 23:00")))
                self.assertIsNone(train.older_than_live("4h", train.pd.Timestamp("2026-10-31 22:00")))


if __name__ == "__main__":
    unittest.main()
