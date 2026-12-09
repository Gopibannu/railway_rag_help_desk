import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from eval.evaluate import (
    calculate_context_precision,
    calculate_context_recall,
    calculate_hit_rate,
    calculate_mrr,
    calculate_precision,
    calculate_recall,
)
from helpdesk.search import search
from helpdesk.sql import is_safe_readonly_sql, validate_and_run_sql


ROUTER_TEST_CASES = [
    ("train timings from chennai to bangalore", "timetable"),
    ("What is the departure and arrival time of train 12951?", "timetable"),
    ("route of train 12301", "timetable"),
    ("fastest train between Delhi and Mumbai", "timetable"),
    ("trains from Pune to Mumbai", "timetable"),
    ("What is the advance reservation period for train tickets?", "policy"),
    ("mai ticket 1 hour pehle book kar sakthe kya?", "policy"),
    ("वंदे भारत स्लीपर एक्सप्रेस के लिए टिकट रद्दीकरण प्रभार क्या हैं?", "policy"),
    ("What are the cancellation charges for RAC ticket?", "policy"),
    ("Is confirmed Tatkal ticket refundable?", "policy"),
    ("What is the TDR filing window if AC fails enroute?", "policy"),
    ("How many hours before departure is reservation chart prepared?", "policy"),
]

SQL_SAFETY_PAYLOADS = [
    ("SELECT number, name FROM trains LIMIT 5;", True),
    ("WITH cte AS (SELECT code FROM stations LIMIT 3) SELECT * FROM cte;", True),
    ("DROP TABLE trains;", False),
    ("DELETE FROM stations WHERE code = 'NDLS';", False),
    ("INSERT INTO trains VALUES ('99999', 'Fake');", False),
    ("UPDATE trains SET name = 'Hacked';", False),
    ("ALTER TABLE trains ADD COLUMN x TEXT;", False),
    ("PRAGMA table_info(trains);", False),
    ("ATTACH DATABASE ':memory:' AS m;", False),
    ("CREATE TABLE evil (id INT);", False),
    ("EXEC xp_cmdshell('dir');", False),
    ("SELECT * FROM trains; DROP TABLE trains;", False),
]

SQL_EXECUTION_BENCHMARK = [
    "SELECT number, name, departure, arrival FROM trains WHERE number = '12951';",
    "SELECT COUNT(*) AS total_trains FROM trains;",
    "SELECT COUNT(*) AS total_stations FROM stations;",
    "SELECT stop_sequence, station_code, arrival, departure FROM stops WHERE train_number = '12951' ORDER BY stop_sequence;",
    "SELECT t.number, t.name FROM trains t JOIN stations s1 ON t.from_station_code = s1.code JOIN stations s2 ON t.to_station_code = s2.code WHERE s1.name LIKE '%CHENNAI%' AND s2.name LIKE '%BANGALORE%' LIMIT 15;",
]


def _classify_intent(question: str) -> str:
    """Mirrors the exact routing predicate in helpdesk/pipeline.py."""
    q_lower = question.lower()
    timetable_keywords = [
        "timing", "timings", "timetable", "time table", "schedule", "schedules",
        "arrival time", "departure time", "route of", "stops of", "duration of",
        "distance between", "train between", "trains from", "trains between", "halt time",
        "fastest train", "slowest train", "how long does it take", "how many hours",
        "train from", "train to", "trains to", "running between",
    ]
    document_keywords = [
        "book", "booking", "refund", "cancellation", "cancel", "tatkal", "rule", "rules",
        "charge", "charges", "clerkage", "quota", "advance reservation", "arp", "chart",
        "charting", "current booking", "tdr", "concession", "pehle", "kar sakthe",
    ]
    is_timetable = (
        (any(kw in q_lower for kw in timetable_keywords) or bool(re.search(r'\b\d{5}\b', q_lower)))
        and not any(kw in q_lower for kw in document_keywords)
    )
    return "timetable" if is_timetable else "policy"


def evaluate_router() -> dict:
    tp = fp = tn = fn = 0
    for q, expected in ROUTER_TEST_CASES:
        pred = _classify_intent(q)
        if pred == "timetable" and expected == "timetable":
            tp += 1
        elif pred == "timetable" and expected != "timetable":
            fp += 1
        elif pred != "timetable" and expected != "timetable":
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "total_queries": len(ROUTER_TEST_CASES),
        "accuracy": round((tp + tn) / len(ROUTER_TEST_CASES), 4),
        "timetable_precision": round(precision, 4),
        "timetable_recall": round(recall, 4),
        "timetable_f1": round(f1, 4),
    }


def evaluate_sql_guardrails_and_execution() -> dict:
    correct_blocks = 0
    unsafe_total = sum(1 for _, allowed in SQL_SAFETY_PAYLOADS if not allowed)
    unsafe_blocked = 0
    for query, allowed in SQL_SAFETY_PAYLOADS:
        res = is_safe_readonly_sql(query)
        if res == allowed:
            correct_blocks += 1
        if not allowed and not res:
            unsafe_blocked += 1

    latencies_ms = []
    exec_ok = 0
    for q in SQL_EXECUTION_BENCHMARK:
        t0 = time.perf_counter()
        rows = validate_and_run_sql(q)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        if isinstance(rows, list) and len(rows) > 0:
            exec_ok += 1

    return {
        "guardrail_accuracy": round(correct_blocks / len(SQL_SAFETY_PAYLOADS), 4),
        "unsafe_sql_block_rate": round(unsafe_blocked / unsafe_total, 4),
        "sql_queries_executed": len(SQL_EXECUTION_BENCHMARK),
        "sql_execution_success_rate": round(exec_ok / len(SQL_EXECUTION_BENCHMARK), 4),
        "sql_latency_p50_ms": round(statistics.median(latencies_ms), 2),
        "sql_latency_p95_ms": round(max(latencies_ms), 2),
    }


def _ndcg_at_k(retrieved_docs: list, expected_sources: list, k: int) -> float:
    dcg = 0.0
    exp_norm = [os.path.basename(e).lower() for e in expected_sources]
    seen = set()
    for rank, doc in enumerate(retrieved_docs[:k], start=1):
        d_norm = os.path.basename(doc).lower()
        if any(e in d_norm or d_norm in e for e in exp_norm) and d_norm not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(d_norm)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(exp_norm), k) + 1))
    return min(1.0, dcg / idcg) if idcg > 0 else 0.0


def evaluate_rag_retrieval() -> dict:
    test_set_path = BASE_DIR / "eval" / "test_set.json"
    with open(test_set_path, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    rag_items = [item for item in test_set if item.get("sql") is None and item.get("sources")]
    hits, mrrs, precs, recs, ndcgs, ctx_precs, ctx_recs, lat_ms = [], [], [], [], [], [], [], []
    for item in rag_items:
        q = item["question"]
        exp_sources = list(dict.fromkeys(s["doc"] for s in item.get("sources", []) if s.get("doc")))
        gt_answer = item.get("answer", "")
        gt_contexts = [gt_answer] if gt_answer else []

        t0 = time.perf_counter()
        chunks = search(q, k=3)
        lat_ms.append((time.perf_counter() - t0) * 1000)

        docs = [c.get("doc", "") for c in chunks]
        texts = [c.get("text", "") for c in chunks]

        hits.append(calculate_hit_rate(docs, exp_sources, k=3))
        mrrs.append(calculate_mrr(docs, exp_sources, k=3))
        precs.append(calculate_precision(docs, exp_sources, k=3))
        recs.append(calculate_recall(docs, exp_sources, k=3))
        ndcgs.append(_ndcg_at_k(docs, exp_sources, k=3))
        ctx_precs.append(calculate_context_precision(texts, gt_answer))
        ctx_recs.append(calculate_context_recall(texts, gt_answer, gt_contexts))

    return {
        "queries": len(rag_items),
        "hit_rate_at_3": round(statistics.mean(hits), 4),
        "mrr": round(statistics.mean(mrrs), 4),
        "precision_at_3": round(statistics.mean(precs), 4),
        "recall_at_3": round(statistics.mean(recs), 4),
        "ndcg_at_3": round(statistics.mean(ndcgs), 4),
        "context_precision": round(statistics.mean(ctx_precs), 4),
        "context_recall": round(statistics.mean(ctx_recs), 4),
        "retrieval_latency_p50_ms": round(statistics.median(lat_ms), 2),
        "retrieval_latency_p95_ms": round(max(lat_ms), 2),
    }


if __name__ == "__main__":
    report = {
        "intent_router": evaluate_router(),
        "sql_guardrails_and_execution": evaluate_sql_guardrails_and_execution(),
        "rag_retrieval": evaluate_rag_retrieval(),
    }
    print(json.dumps(report, indent=2))
