from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import time
import math
import numpy as np
from opensearchpy import OpenSearch
from fastapi.middleware.gzip import GZipMiddleware
import os
from dotenv import load_dotenv
load_dotenv()


OPENSEARCH_URL = os.getenv("OPENSEARCH_URL")
INDEX_NAME = os.getenv("INDEX_NAME", "hand_data_analysis")

app = FastAPI()
app.add_middleware(GZipMiddleware, minimum_size=1000)

# OpenSearch client
os_client = OpenSearch(
     [OPENSEARCH_URL],
    use_ssl=True,
    verify_certs=False,
    timeout=120,
    max_retries=3,
    retry_on_timeout=True
)

now = int(time.time() * 1000)
three_months_ago = now - (90 * 24 * 60 * 60 * 1000)

class UserRequest(BaseModel):
    user_id: int
    graph_type: str
    ev_chart: bool
    size: int

dummy_hands = ["CLUB_5", "CLUB_4"]

def fetch_user_hands(user_id: int, max_hands: int, index_name= INDEX_NAME):
    query = {
        "query": {
            "bool": {
                "must": [
                    {"term": {"user_id": user_id}},
                    {"range": {"created_at": {"gte": three_months_ago, "lte": now}}}
                ]
            }
        }
    }

    timestamps, profits, ev_values, hand_ids = [], [], [], []

    scroll = os_client.search(index=index_name, body=query, scroll='1m', size=1)
    scroll_id = scroll['_scroll_id']
    hits = scroll['hits']['hits']

    def process_hits(hits):
        nonlocal timestamps, profits, ev_values, hand_ids
        for doc in hits:
            for h in doc["_source"].get("hands", []):
                if len(timestamps) >= max_hands:
                    return False
                timestamps.append(h["hand_start_time"])
                profits.append(h["profit_loss"])
                ev_values.append(h.get("ev_value", 0))
                hand_ids.append(h["hand_id"])
        return True

    while hits and process_hits(hits):
        scroll = os_client.scroll(scroll_id=scroll_id, scroll='1m')
        hits = scroll['hits']['hits']

    return timestamps, profits, ev_values, hand_ids

def compute_y_axis_labels(cumulative_profit, cumulative_ev, ev_chart=True, num_points=5):
    all_vals = cumulative_profit.copy()
    if ev_chart:
        all_vals = np.concatenate([all_vals, cumulative_ev])

    ymin, ymax = np.min(all_vals), np.max(all_vals)
    abs_limit = max(abs(ymin), abs(ymax))
    step = abs_limit / ((num_points - 1) / 2)

    raw_labels = np.linspace(-abs_limit, abs_limit, num_points)
    raw_labels = [round(val, 2) for val in raw_labels]

    def format_label(val):
        if abs(val) >= 1_00_00_000:
            return f"{val/1_00_00_000:.2f}C"
        elif abs(val) >= 1_00_000:
            return f"{val/1_00_000:.2f}L"
        elif abs(val) >= 1000:
            return f"{val/1000:.0f}K"
        return str(int(val))

    formatted = [format_label(v) for v in raw_labels]
    return raw_labels, formatted

def prepare_graph_data(timestamps, profits, ev_values, hand_ids, ev_chart=True, max_points=10):
    timestamps = np.array(timestamps)
    profits = np.array(profits)
    ev_values = np.array(ev_values)
    hand_ids = np.array(hand_ids)

    sorted_indices = np.argsort(timestamps)
    profits = profits[sorted_indices]
    ev_values = ev_values[sorted_indices]
    hand_ids = hand_ids[sorted_indices]

    cumulative_profit = np.cumsum(profits)
    cumulative_ev = np.cumsum(ev_values)

    graph_data = []

    # 0th placeholder point
    graph_data.append({
        "label": "0",
        "profit_loss": 0,
        "cumulativePL": 0.0,
        "ev_value": 0.0 if ev_chart else 0,
        "av_value": 0.0,
        "minigame_type_id": 0,
        "hand_id": "",
        "hands": ""
    })

    # Start from idx=1 so label sequence continues from 1
    for idx in range(min(len(profits), max_points - 1)):
        graph_data.append({
            "label": str(idx + 1),
            "profit_loss": int(profits[idx]),
            "cumulativePL": float(cumulative_profit[idx]),
            "ev_value": float(cumulative_ev[idx]) if ev_chart else 0,
            "av_value": float(profits[idx]) if ev_chart else 0,
            "minigame_type_id": 1,
            "hand_id": str(hand_ids[idx]),
            "hands": dummy_hands
        })

    return graph_data, cumulative_profit, cumulative_ev

@app.post("/cumulative-stats")
async def get_cumulative_stats(payload: UserRequest):
    total_start = time.time()

    timestamps, profits, ev_values, hand_ids = fetch_user_hands(
        user_id=payload.user_id,
        max_hands=payload.size + 1
    )

    if not timestamps:
        return JSONResponse(content={
            "status": "success",
            "api_version": "1.0.0",
            "api_code": 1,
            "response": {
                "data": {
                    "graphData": [],
                    "YAxisLabels": [0],
                    "formattedYAxisLabels": ["0"],
                    "peakProfitLoss": "0.00",
                    "sumProfitLoss": 0.0,
                    "formattedSumProfitLoss": "0",
                    "avgProfitLoss": 0.0,
                    "points_count": "0",
                    "has_next": False
                }
            }
        })

    graph_points, cumulative_profit, cumulative_ev = prepare_graph_data(
        timestamps, profits, ev_values, hand_ids,
        ev_chart=payload.ev_chart,
        max_points=payload.size + 1
    )

    y_raw, y_formatted = compute_y_axis_labels(cumulative_profit, cumulative_ev, payload.ev_chart)

    # sum_profit = float(np.sum(profits))
    # avg_profit = float(np.mean(profits))
    # peak_profit = float(np.max(cumulative_profit))

    def format_sum(val):
        if abs(val) >= 1_00_00_000:
            return f"{val/1_00_00_000:.2f}C"
        elif abs(val) >= 1_00_000:
            return f"{val/1_00_000:.2f}L"
        elif abs(val) >= 1000:
            return f"{val/1000:.0f}K"
        return str(int(val))

    response = {
        "status": "success",
        "api_version": "1.0.0",
        "api_code": 1,
        "response": {
            "data": {
                "graphData": graph_points,
                "YAxisLabels": y_raw,
                "formattedYAxisLabels": y_formatted,
                "peakProfitLoss": "0.00",
                "sumProfitLoss":  -11039132.6,
                "formattedSumProfitLoss": "-1.10C",
                "avgProfitLoss": -1103.91,
                "points_count": "300K",
                "has_next": True
            }
        }
    }

    total_end = time.time()
    print(f"✅ Total API time: {(total_end - total_start)*1000:.2f} ms")
    return JSONResponse(content=response)

# To run the server, use the command:
# uvicorn main:app --host 0.0.0.0 --port 8000
# ngrok http 8000