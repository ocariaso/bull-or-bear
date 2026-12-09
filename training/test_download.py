import unittest
from datetime import date, datetime, timezone

import pandas as pd

from download import COLUMNS, archive_urls, clean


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


class ArchiveUrlTests(unittest.TestCase):
    def test_each_finished_month_has_daily_fallback(self) -> None:
        months = archive_urls("BTCUSDT", "1h", date(2026, 11, 1), date(2026, 12, 3))
        self.assertEqual(len(months), 2)
        monthly, daily = months[0]
        self.assertTrue(monthly.endswith("BTCUSDT-1h-2026-11.zip"))
        self.assertEqual(len(daily), 30)
        self.assertTrue(daily[-1].endswith("BTCUSDT-1h-2026-11-30.zip"))

    def test_current_month_uses_only_finished_days(self) -> None:
        monthly, daily = archive_urls("BTCUSDT", "1h", date(2026, 11, 1), date(2026, 12, 3))[-1]
        self.assertIsNone(monthly)
        self.assertEqual([url[-14:] for url in daily], ["2026-12-01.zip", "2026-12-02.zip"])


if __name__ == "__main__":
    unittest.main()
