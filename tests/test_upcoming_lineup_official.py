import sys
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from batch.batch_predict_and_update import _filter_upcoming
from predictor.data_fetcher import fetch_upcoming_lineup_rows


class FakeQuery:
    def __init__(self, rows):
        self.rows = rows
        self.selected = None
        self.filters = []

    def select(self, columns):
        self.selected = columns
        return self

    def is_(self, column, value):
        self.filters.append(("is", column, value))
        return self

    def gte(self, column, value):
        self.filters.append(("gte", column, value))
        return self

    def gt(self, column, value):
        self.filters.append(("gt", column, value))
        return self

    def lte(self, column, value):
        self.filters.append(("lte", column, value))
        return self

    def execute(self):
        return SimpleNamespace(data=list(self.rows))


class FakeSupabaseClient:
    def __init__(self, rows):
        self.query = FakeQuery(rows)
        self.tables = []

    def table(self, name):
        self.tables.append(name)
        return self.query


def _make_row(row_id, start_date, lineup_official=...):
    event = {
        "id": f"ev-{row_id}",
        "start_date": start_date,
        "competition": {"name": f"show_{row_id}"},
    }
    if lineup_official is not ...:
        event["lineup_official"] = lineup_official
    return {
        "id": row_id,
        "division_id": f"div-{row_id}",
        "athlete_id": f"ath-{row_id}",
        "created_at": "2027-01-10T12:00:00Z",
        "division": {
            "id": f"div-{row_id}",
            "event_id": f"ev-{row_id}",
            "event": event,
        },
    }


class TestUpcomingLineupOfficialGuard(unittest.TestCase):
    def test_fetch_upcoming_lineup_rows_selects_flag_and_skips_not_official(self):
        rows = [
            _make_row("unofficial", "2027-03-01", lineup_official=False),
            _make_row("official", "2027-03-01", lineup_official=True),
            _make_row("legacy", "2027-03-01"),
        ]
        client = FakeSupabaseClient(rows)

        result = fetch_upcoming_lineup_rows(supabase_client=client)

        self.assertEqual(client.tables, ["result"])
        self.assertIn("lineup_official", client.query.selected)
        self.assertEqual([r["id"] for r in result], ["official", "legacy"])

    def test_filter_upcoming_skips_not_official_and_past_events(self):
        today = date(2027, 2, 1)
        rows = [
            _make_row("unofficial-future", "2027-03-01", lineup_official=False),
            _make_row("official-future", "2027-03-01", lineup_official=True),
            _make_row("legacy-future", "2027-03-01"),
            _make_row("official-past", "2027-01-15", lineup_official=True),
        ]

        filtered = _filter_upcoming(rows, today)

        self.assertEqual(
            [r["id"] for r in filtered],
            ["official-future", "legacy-future"],
        )


if __name__ == "__main__":
    unittest.main()
