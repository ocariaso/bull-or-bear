import unittest
from datetime import datetime, timezone

import pandas as pd

from download import COLUMNS, clean


def candle_row(**updates: str) -> list[str]:
    row = {
        "open_time": str(int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)),
        "open": "100",
        "high": "110",
        "low": "90",
        "close": "105",
        "volume": "12",
        "close_time": "0",
        "quote_volume": "0",
        "num_trades": "5",
        "taker_base": "0",
        "taker_quote": "0",
        "ignore": "0",
    }
    row.update(updates)
    return [row[column] for column in COLUMNS]


class CleanTests(unittest.TestCase):
    def test_requires_archive_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "no candle archive data"):
            clean([], "1h")

    def test_rejects_non_finite_market_values(self) -> None:
        frame = pd.DataFrame([candle_row(open="nan")], columns=COLUMNS)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            clean([frame], "1h")

    def test_rejects_negative_volume(self) -> None:
        frame = pd.DataFrame([candle_row(volume="-1")], columns=COLUMNS)
        with self.assertRaisesRegex(ValueError, "negative volume"):
            clean([frame], "1h")


if __name__ == "__main__":
    unittest.main()
