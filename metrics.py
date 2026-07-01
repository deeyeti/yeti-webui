"""
metrics.py — lightweight observability layer for Yeti WebUI.

Wraps ollama.chat() calls to record latency, token counts, and errors
to a local SQLite DB, so you can answer:
  - How slow are responses, and does that change by model/mode?
  - How many tokens are we generating (cost/resource proxy)?
  - What's our error/failure rate?

Usage in app.py:
    from metrics import tracked_ollama_chat

    # Replace: stream = ollama.chat(**kwargs)
    # With:    stream = tracked_ollama_chat(session_id=session_id, mode="chat", **kwargs)

Works with both streaming and non-streaming ollama.chat() calls.
"""

import time
import sqlite3
import functools
import threading
from contextlib import contextmanager

DB_PATH = "metrics.db"
_lock = threading.Lock()


def init_db(path: str = DB_PATH):
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            session_id TEXT,
            mode TEXT,           -- e.g. "chat", "vision", "continue", "char_gen"
            model TEXT,
            latency_ms REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            status TEXT,         -- "success" | "error"
            error_message TEXT
        )
    """)
    conn.commit()
    conn.close()


def _log_call(session_id, mode, model, latency_ms, prompt_tokens,
              completion_tokens, status, error_message=None, path: str = DB_PATH):
    with _lock:
        conn = sqlite3.connect(path)
        conn.execute(
            """INSERT INTO calls
               (timestamp, session_id, mode, model, latency_ms,
                prompt_tokens, completion_tokens, total_tokens, status, error_message)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                time.time(), session_id, mode, model, latency_ms,
                prompt_tokens, completion_tokens,
                (prompt_tokens or 0) + (completion_tokens or 0),
                status, error_message,
            ),
        )
        conn.commit()
        conn.close()


@contextmanager
def track_call(session_id: str, mode: str, model: str):
    """
    Context manager for wrapping a single call. Use this when you need
    fine control (e.g. inside a streaming generator where you accumulate
    tokens chunk by chunk).

    Example:
        with track_call(session_id, "chat", model) as t:
            for chunk in stream:
                t.add_tokens(completion=1)   # or count real tokens
                ...
            t.ok()
    """
    start = time.perf_counter()
    state = {"prompt_tokens": 0, "completion_tokens": 0}

    class _Tracker:
        def add_tokens(self, prompt=0, completion=0):
            state["prompt_tokens"] += prompt
            state["completion_tokens"] += completion

        def ok(self):
            latency_ms = (time.perf_counter() - start) * 1000
            _log_call(session_id, mode, model, latency_ms,
                      state["prompt_tokens"], state["completion_tokens"], "success")

        def fail(self, err: Exception):
            latency_ms = (time.perf_counter() - start) * 1000
            _log_call(session_id, mode, model, latency_ms,
                      state["prompt_tokens"], state["completion_tokens"],
                      "error", str(err))

    tracker = _Tracker()
    try:
        yield tracker
    except Exception as e:
        tracker.fail(e)
        raise


def tracked_ollama_chat(session_id: str, mode: str, **kwargs):
    """
    Drop-in wrapper for a non-streaming ollama.chat() call.
    For streaming calls, use track_call() directly in your generator loop
    (see app_integration_example.py).
    """
    import ollama
    model = kwargs.get("model", "unknown")
    start = time.perf_counter()
    try:
        response = ollama.chat(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000
        usage = response.get("eval_count", 0), response.get("prompt_eval_count", 0)
        completion_tokens, prompt_tokens = usage
        _log_call(session_id, mode, model, latency_ms,
                  prompt_tokens, completion_tokens, "success")
        return response
    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000
        _log_call(session_id, mode, model, latency_ms, 0, 0, "error", str(e))
        raise


if __name__ == "__main__":
    init_db()
    print(f"Initialized metrics DB at {DB_PATH}")
