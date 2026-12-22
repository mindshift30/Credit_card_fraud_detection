from __future__ import annotations

import asyncio
import unittest
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException
from starlette.datastructures import UploadFile

from api.main import TransactionRequest, score_csv, score_transaction


ROOT = Path(__file__).resolve().parent.parent


class ScoringApiTests(unittest.TestCase):
    def test_transaction_score_is_a_percentage(self) -> None:
        transaction = TransactionRequest(
            trans_date_trans_time="2020-12-13T17:03:34",
            category="health_fitness",
            amt=73.94,
            city_pop=1360,
            customer_age=36,
            lat=43.4987,
            long=-90.2796,
            merch_lat=42.572109,
            merch_long=-91.219828,
        )

        result = score_transaction(transaction)

        self.assertGreaterEqual(result["risk_score"], 0)
        self.assertLessEqual(result["risk_score"], 100)

    def test_csv_scores_rows_without_returning_identifiers(self) -> None:
        content = (ROOT / "sample_queue.csv").read_bytes()
        upload = UploadFile(file=BytesIO(content), filename="sample_queue.csv")

        result = asyncio.run(score_csv(upload))

        self.assertEqual(len(result["rows"]), 500)
        self.assertIn("risk_score", result["rows"][0])
        self.assertNotIn("cc_num", result["rows"][0])
        self.assertNotIn("trans_num", result["rows"][0])

    def test_empty_csv_is_reported_as_client_error(self) -> None:
        upload = UploadFile(file=BytesIO(b""), filename="empty.csv")

        with self.assertRaises(HTTPException) as caught:
            asyncio.run(score_csv(upload))

        self.assertEqual(caught.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
