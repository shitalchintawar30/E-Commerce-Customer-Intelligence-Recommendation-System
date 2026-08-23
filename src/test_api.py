"""
API Unit Test Script for verifying FastAPI Endpoints synchronously.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_all_endpoints():
    print("Testing /health endpoint...")
    res_h = client.get("/health")
    assert res_h.status_code == 200
    print("Health response:", res_h.json())

    print("\nTesting /predict/segment...")
    res_seg = client.post("/predict/segment", json={"recency": 25.0, "frequency": 3.0, "monetary": 350.0})
    assert res_seg.status_code == 200
    print("Segment response:", res_seg.json())

    print("\nTesting /predict/churn...")
    res_churn = client.post("/predict/churn", json={"recency": 110.0, "frequency": 1.0, "monetary": 65.0, "tenure_days": 90.0})
    assert res_churn.status_code == 200
    print("Churn response:", res_churn.json())

    print("\nTesting /recommend...")
    res_rec = client.post("/recommend", json={"top_n": 3})
    assert res_rec.status_code == 200
    print("Recommend response:", res_rec.json())

    print("\nTesting /forecast/sales...")
    res_fc = client.post("/forecast/sales", json={"days": 5})
    assert res_fc.status_code == 200
    print("Forecast response:", res_fc.json())

    print("\nTesting /analyze/sentiment...")
    res_sent = client.post("/analyze/sentiment", json={"comment_text": "Excelente produto!", "rating": 5.0})
    assert res_sent.status_code == 200
    print("Sentiment response:", res_sent.json())

    print("\nTesting /predict/clv...")
    res_clv = client.post("/predict/clv", json={"recency": 15.0, "frequency": 4.0, "monetary": 520.0})
    assert res_clv.status_code == 200
    print("CLV response:", res_clv.json())

    print("\nTesting /analytics/summary...")
    res_sum = client.get("/analytics/summary")
    assert res_sum.status_code == 200
    print("Summary response:", res_sum.json())

    print("\n[SUCCESS] ALL 8 REST API ENDPOINTS PASSED PERFECTLY!")


if __name__ == "__main__":
    test_all_endpoints()
