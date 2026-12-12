import os
import sys
import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batch.batch_predict_and_update as batch
import batch.batch_run_state as state


class BatchPredictionPayloadTests(unittest.TestCase):
    def test_multi_athlete_division_batches_into_single_post(self):
        with ExitStack() as stack:
            env = {
                "SUPABASE_URL": "https://backend.invalid",
                "SUPABASE_ANON_KEY": "public",
                "SUPABASE_SERVICE_ROLE_KEY": "backend",
            }
            stack.enter_context(patch.dict(os.environ, env, clear=True))
            for name in ["_load_dotenv_files", "_configure_logging"]:
                stack.enter_context(patch.object(batch, name))
            stack.enter_context(patch.object(batch, "_load_algorithm_version", return_value=(0, {})))
            stack.enter_context(patch.object(batch, "_create_supabase"))
            save = stack.enter_context(patch.object(state, "save_last_run_at"))
            stack.enter_context(patch.object(state, "load_last_run_at", return_value=None))
            send = stack.enter_context(
                patch.object(
                    batch,
                    "post_json",
                    return_value=(200, '{"success":true,"updated_count":2}'),
                )
            )
            stack.enter_context(
                patch.object(
                    batch,
                    "get_competitors_for_division",
                    return_value=[
                        {"id": "result-1", "athlete_id": "athlete-1"},
                        {"id": "result-2", "athlete_id": "athlete-2"},
                    ],
                )
            )
            lineup = [
                {
                    "division_id": "division-1",
                    "division": {
                        "event": {
                            "id": "event-1",
                            "start_date": datetime.now(timezone.utc).date().isoformat(),
                            "lineup_official": True,
                        }
                    },
                }
            ]
            fetch = SimpleNamespace(
                fetch_upcoming_lineup_rows=Mock(return_value=lineup),
                is_open_validation_division=Mock(return_value=True),
            )
            model = Mock(
                return_value=(
                    None,
                    [
                        SimpleNamespace(
                            athlete_id="athlete-1",
                            tier="TIER_1",
                            predicted_place=1,
                            confidence=0.9,
                            win_probability=0.6,
                        ),
                        SimpleNamespace(
                            athlete_id="athlete-2",
                            tier="TIER_2",
                            predicted_place=2,
                            confidence=0.8,
                            win_probability=0.4,
                        ),
                    ],
                )
            )
            stack.enter_context(
                patch.dict(
                    sys.modules,
                    {
                        "predictor.data_fetcher": fetch,
                        "predictor.predict_division": SimpleNamespace(predict_division_live=model),
                    },
                )
            )
            result = batch.run_batch(False, 30, since_last_run=True, open_only=False)
            self.assertEqual(result, 0)
            send.assert_called_once()
            payload = send.call_args.args[2]
            self.assertIn("items", payload)
            self.assertEqual(len(payload["items"]), 2)
            self.assertEqual(payload["items"][0]["result_id"], "result-1")
            self.assertEqual(payload["items"][1]["result_id"], "result-2")
            save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
