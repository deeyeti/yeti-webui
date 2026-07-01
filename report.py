"""
report.py — summarize metrics.db into a plain-text observability report.

Usage:
    python report.py
    python report.py --hours 24     # only last 24h
"""

import sqlite3
import argparse
import time
import json
import os

from metrics import DB_PATH


def summarize(hours=None):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    where = ""
    params = ()
    if hours:
        cutoff = time.time() - hours * 3600
        where = "WHERE timestamp >= ?"
        params = (cutoff,)

    rows = conn.execute(f"SELECT * FROM calls {where}", params).fetchall()
    conn.close()

    if not rows:
        print("No calls logged yet.")
        return

    total = len(rows)
    errors = [r for r in rows if r["status"] == "error"]
    successes = [r for r in rows if r["status"] == "success"]

    avg_latency = sum(r["latency_ms"] for r in rows) / total
    avg_tokens = sum(r["total_tokens"] or 0 for r in rows) / total
    total_tokens = sum(r["total_tokens"] or 0 for r in rows)

    by_mode = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    print("=" * 50)
    print("Yeti WebUI — Observability Report")
    print("=" * 50)
    print(f"Total calls:        {total}")
    print(f"Success rate:       {len(successes)/total*100:.1f}%")
    print(f"Error rate:         {len(errors)/total*100:.1f}%")
    print(f"Avg latency:        {avg_latency:.0f} ms")
    print(f"Avg tokens/call:    {avg_tokens:.0f}")
    print(f"Total tokens:       {total_tokens}")
    print()
    print("By mode:")
    for mode, calls in by_mode.items():
        avg_lat = sum(c["latency_ms"] for c in calls) / len(calls)
        err_rate = sum(1 for c in calls if c["status"] == "error") / len(calls) * 100
        print(f"  {mode:12s} n={len(calls):4d}  avg_latency={avg_lat:7.0f}ms  error_rate={err_rate:5.1f}%")

    if errors:
        print("\nRecent errors:")
        for e in errors[-5:]:
            print(f"  [{e['mode']}] {e['error_message']}")

    if os.path.exists("eval_results.json"):
        with open("eval_results.json") as f:
            eval_data = json.load(f)
        print(f"\nLast eval run: {eval_data['pass_rate']*100:.0f}% pass rate "
              f"({eval_data['model']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=None)
    args = parser.parse_args()
    summarize(hours=args.hours)
