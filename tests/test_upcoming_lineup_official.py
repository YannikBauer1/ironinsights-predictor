import os
import sys
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from batch.batch_predict_and_update import (
    _filter_upcoming,
    _functions_backend_token,
    run_batch,
)
from predictor.data_fetcher import fetch_upcoming_lineup_rows


def _nested_get(row, dotted_key):
    cur = row
    for part in dotted_key.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


class FakeQuery:
    """In-memory PostgREST query simulator that records and evaluates filters + range."""

    def __init__(self, rows, *, evaluate_filters=True):
        self.rows = list(rows)
        self.evaluate_filters = evaluate_filters
        self.selected = None
        self.filters = []
        self.order_col = None
        self.range_bounds = None

    def select(self, columns):
        self.selected = columns
        return self

    def is_(self, column, value):
        self.filters.append(("is", column, value))
        return self

    def eq(self, column, value):
        self.filters.append(("eq", column, value))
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

    def order(self, column, desc=False):
        self.order_col = (column, desc)
        return self

    def range(self, start, end):
        self.range_bounds = (start, end)
        return self

    def _matches(self, row):
        for op, col, val in self.filters:
            actual = _nested_get(row, col)
            if op == "is":
                if val == "null" and actual is not None:
                    return False
            elif op == "eq":
                if actual != val:
                    return False
            elif op == "gte":
                if actual is None or actual < val:
                    return False
            elif op == "gt":
                if actual is None or actual <= val:
                    return False
            elif op == "lte":
                if actual is None or actual > val:
                    return False
        return True

    def execute(self):
        data = [r for r in self.rows if self._matches(r)] if self.evaluate_filters else list(self.rows)
        if self.order_col:
            col, desc = self.order_col
            data.sort(key=lambda r: _nested_get(r, col) or "", reverse=desc)
        if self.range_bounds is not None:
            start, end = self.range_bounds
            data = data[start : end + 1]
        return SimpleNamespace(data=data)


class FakeSupabaseClient:
    def __init__(self, rows, *, evaluate_filters=True):
        self.rows = list(rows)
        self.evaluate_filters = evaluate_filters
        self.tables = []
        self.queries = []

    def table(self, name):
        self.tables.append(name)
        q = FakeQuery(self.rows, evaluate_filters=self.evaluate_filters)
        self.queries.append(q)
        return q


def _make_row(
    row_id,
    start_date,
    lineup_official=...,
    *,
    created_at="2027-01-10T12:00:00Z",
    predicted_place=None,
    place=None,
    division_id=None,
):
    event = {
        "id": f"ev-{row_id}",
        "start_date": start_date,
        "competition": {"name": f"show_{row_id}"},
    }
    if lineup_official is not ...:
        event["lineup_official"] = lineup_official
    div_id = division_id or f"div-{row_id}"
    return {
        "id": row_id,
        "division_id": div_id,
        "athlete_id": f"ath-{row_id}",
        "created_at": created_at,
        "place": place,
        "predicted_place": predicted_place,
        "division": {
            "id": div_id,
            "event_id": f"ev-{row_id}",
            "event": event,
        },
    }


class TestUpcomingLineupOfficialGuard(unittest.TestCase):
    def test_fetch_uses_postgrest_inner_join_official_filter(self):
        rows = [
            _make_row("r1-unofficial", "2027-03-01", lineup_official=False),
            _make_row("r2-official", "2027-03-01", lineup_official=True),
            _make_row("r3-past-official", "2027-01-01", lineup_official=True),
        ]
        client = FakeSupabaseClient(rows, evaluate_filters=True)

        result = fetch_upcoming_lineup_rows(
            supabase_client=client,
            min_start_date_iso="2027-02-01",
        )

        self.assertEqual(client.tables, ["result"])
        self.assertEqual(len(client.queries), 1)
        q = client.queries[0]
        self.assertIn("division:division_id!inner(", q.selected)
        self.assertIn("event:event_id!inner(", q.selected)
        self.assertIn("lineup_official", q.selected)
        self.assertIn(("eq", "division.event.lineup_official", True), q.filters)
        self.assertIn(("gte", "division.event.start_date", "2027-02-01"), q.filters)
        self.assertEqual(q.order_col, ("id", False))
        self.assertEqual(q.range_bounds, (0, 999))
        self.assertEqual([r["id"] for r in result], ["r2-official"])

    def test_fetch_python_defense_still_skips_unofficial_if_returned(self):
        rows = [
            _make_row("unofficial", "2027-03-01", lineup_official=False),
            _make_row("official", "2027-03-01", lineup_official=True),
            _make_row("legacy", "2027-03-01"),
        ]
        client = FakeSupabaseClient(rows, evaluate_filters=False)

        result = fetch_upcoming_lineup_rows(supabase_client=client)

        self.assertEqual([r["id"] for r in result], ["legacy", "official"])

    def test_fetch_paginates_deterministically_across_multiple_pages(self):
        # 5 official rows with page_size=2 requires 3 pages: [0..1], [2..3], [4..5]
        rows = [
            _make_row(f"row-{i:03d}", "2027-04-01", lineup_official=True)
            for i in range(5)
        ]
        # Unofficial rows mixed in must not consume pages in DB
        rows.append(_make_row("row-unofficial", "2027-04-01", lineup_official=False))
        client = FakeSupabaseClient(rows, evaluate_filters=True)

        result = fetch_upcoming_lineup_rows(
            supabase_client=client,
            page_size=2,
        )

        self.assertEqual(len(client.queries), 3)
        self.assertEqual(
            [q.range_bounds for q in client.queries],
            [(0, 1), (2, 3), (4, 5)],
        )
        self.assertEqual(
            [r["id"] for r in result],
            ["row-000", "row-001", "row-002", "row-003", "row-004"],
        )

    def test_fetch_paginates_exact_page_multiple_until_short_page(self):
        # 4 rows with page_size=2 requires 3 pages: [0..1] (2), [2..3] (2), [4..5] (0)
        rows = [
            _make_row(f"row-{i:03d}", "2027-04-01", lineup_official=True)
            for i in range(4)
        ]
        client = FakeSupabaseClient(rows, evaluate_filters=True)

        result = fetch_upcoming_lineup_rows(supabase_client=client, page_size=2)

        self.assertEqual(len(client.queries), 3)
        self.assertEqual(
            [q.range_bounds for q in client.queries],
            [(0, 1), (2, 3), (4, 5)],
        )
        self.assertEqual(len(result), 4)

    def test_catchup_picks_up_old_confirmed_rows_after_official_flip(self):
        cursor = "2027-02-10T00:00:00Z"
        rows = [
            # Confirmed weeks earlier, event just flipped to lineup_official=True -> must be caught up!
            _make_row(
                "r1-flipped-old",
                "2027-03-15",
                lineup_official=True,
                created_at="2027-01-05T10:00:00Z",
                predicted_place=None,
            ),
            # Confirmed weeks earlier, still NOT official -> must stay skipped!
            _make_row(
                "r2-still-unofficial",
                "2027-03-15",
                lineup_official=False,
                created_at="2027-01-05T10:00:00Z",
                predicted_place=None,
            ),
            # Official and ALREADY predicted before cursor -> should NOT be refetched by cursor or catch-up!
            _make_row(
                "r3-already-predicted",
                "2027-03-15",
                lineup_official=True,
                created_at="2027-01-20T10:00:00Z",
                predicted_place=1,
            ),
            # Newly added after cursor on official event (unpredicted) -> picked up and deduplicated!
            _make_row(
                "r4-new-official",
                "2027-03-15",
                lineup_official=True,
                created_at="2027-02-11T08:00:00Z",
                predicted_place=None,
            ),
            # Newly added after cursor on official event (already predicted) -> picked up by window!
            _make_row(
                "r5-new-predicted",
                "2027-03-15",
                lineup_official=True,
                created_at="2027-02-11T09:00:00Z",
                predicted_place=2,
            ),
        ]
        client = FakeSupabaseClient(rows, evaluate_filters=True)

        result = fetch_upcoming_lineup_rows(
            supabase_client=client,
            created_since_iso=cursor,
            created_since_exclusive=True,
            min_start_date_iso="2027-02-10",
            include_unpredicted=True,
        )

        self.assertEqual(len(client.queries), 2)
        # Query 1: created_at window
        self.assertIn(("gt", "created_at", cursor), client.queries[0].filters)
        # Query 2: catch-up unpredicted official rows (no created_at filter)
        self.assertIn(("is", "predicted_place", "null"), client.queries[1].filters)
        self.assertIn(("eq", "division.event.lineup_official", True), client.queries[1].filters)
        self.assertFalse(
            any(col == "created_at" for _, col, _ in client.queries[1].filters)
        )
        # Deduplicated result has r4, r5 (from window) + r1 (from catch-up), NOT r2 or r3
        self.assertEqual(
            [r["id"] for r in result],
            ["r4-new-official", "r5-new-predicted", "r1-flipped-old"],
        )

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


class TestBatchBackendAuthAndCatchup(unittest.TestCase):
    def test_functions_backend_token_rejects_anon_key_fallback(self):
        env = {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_ANON_KEY": "anon-key-only",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                _functions_backend_token()
            self.assertIn("anonymous keys cannot write", str(ctx.exception))

    def test_functions_backend_token_uses_service_role_or_explicit_jwt(self):
        with mock.patch.dict(
            os.environ,
            {
                "SUPABASE_ANON_KEY": "anon-key",
                "SUPABASE_SERVICE_ROLE_KEY": "service-role-secret",
            },
            clear=True,
        ):
            self.assertEqual(_functions_backend_token(), "service-role-secret")

        with mock.patch.dict(
            os.environ,
            {
                "SUPABASE_ANON_KEY": "anon-key",
                "SUPABASE_SERVICE_ROLE_KEY": "service-role-secret",
                "SUPABASE_FUNCTIONS_JWT": "explicit-backend-token",
            },
            clear=True,
        ):
            self.assertEqual(_functions_backend_token(), "explicit-backend-token")

    def test_run_batch_non_dry_run_rejects_anon_only_credentials(self):
        env = {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_ANON_KEY": "anon-key-only",
        }
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("batch.batch_predict_and_update._load_dotenv_files"),
        ):
            code = run_batch(dry_run=False, minutes=30)
        self.assertEqual(code, 1)

    def test_run_batch_dry_run_allows_anon_key_and_catches_up_flipped_event(self):
        env = {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_ANON_KEY": "anon-key-only",
        }
        old_flipped_row = _make_row(
            "r-old-flipped",
            "2099-06-01",
            lineup_official=True,
            created_at="2020-01-01T00:00:00Z",
            predicted_place=None,
            division_id="div-open-1",
        )
        client = FakeSupabaseClient([old_flipped_row], evaluate_filters=True)
        predicted_divisions = []

        def fake_predict(div_id, supabase_client=None):
            predicted_divisions.append(div_id)
            pred = SimpleNamespace(
                athlete_id="ath-r-old-flipped",
                predicted_place=1,
                confidence=0.8,
                win_probability=0.55,
                tier="TIER_1",
            )
            return SimpleNamespace(enhancement="Open", age_category="Open"), [pred]

        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("batch.batch_predict_and_update._load_dotenv_files"),
            mock.patch("batch.batch_predict_and_update._create_supabase", return_value=client),
            mock.patch(
                "batch.batch_predict_and_update.get_competitors_for_division",
                return_value=[{"id": "r-old-flipped", "athlete_id": "ath-r-old-flipped"}],
            ),
            mock.patch("predictor.predict_division.predict_division_live", side_effect=fake_predict),
            mock.patch("batch.batch_run_state.load_last_run_at", return_value=None),
        ):
            code = run_batch(
                dry_run=True,
                minutes=30,
                since_last_run=True,
                open_only=False,
            )

        self.assertEqual(code, 0)
        self.assertEqual(predicted_divisions, ["div-open-1"])


if __name__ == "__main__":
    unittest.main()
