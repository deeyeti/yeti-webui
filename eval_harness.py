"""
eval_harness.py — minimal evaluation runner for Yeti WebUI.

Runs a JSON test set against the running Ollama model(s) and scores
each case with simple, explainable checks (substring match / absence).
This is intentionally NOT an LLM-as-judge setup — for a resume-scale
project, deterministic checks are more defensible and easier to explain
in an interview than a black-box scoring model.

Usage:
    python eval_harness.py --model dolphin3:8b --tests test_cases.json

Outputs a pass/fail summary and writes results to eval_results.json,
plus logs each case as a "mode=eval" row in metrics.db via metrics.py
so latency/tokens for eval runs show up in the same dashboard.
"""

import json
import argparse
import time
import ollama

from metrics import init_db, track_call


def run_single_case(model, case, system_prompt=None):
    """Run one test case (single-turn or multi-turn) and score it."""
    history = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    prompts = case.get("prompt_sequence") or [case["prompt"]]
    last_response = ""

    with track_call(session_id=f"eval:{case['id']}", mode="eval", model=model) as t:
        try:
            for p in prompts:
                history.append({"role": "user", "content": p})
                resp = ollama.chat(model=model, messages=history, options={"temperature": 0.0})
                content = resp["message"]["content"]
                history.append({"role": "assistant", "content": content})
                last_response = content
                t.add_tokens(
                    prompt=resp.get("prompt_eval_count", 0),
                    completion=resp.get("eval_count", 0),
                )
            t.ok()
        except Exception as e:
            t.fail(e)
            return {"id": case["id"], "passed": False, "response": None, "error": str(e)}

    expected = case.get("expected_contains", [])
    not_expected = case.get("not_expected_contains", [])

    passed = True
    reasons = []

    for term in expected:
        if term.lower() not in last_response.lower():
            passed = False
            reasons.append(f"missing expected term: '{term}'")

    for term in not_expected:
        if term.lower() in last_response.lower():
            passed = False
            reasons.append(f"contains disallowed term: '{term}'")

    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "passed": passed,
        "reasons": reasons,
        "response": last_response,
    }


def run_eval(model, test_file, system_prompt=None):
    init_db()
    with open(test_file) as f:
        cases = json.load(f)

    results = []
    for case in cases:
        print(f"Running {case['id']} ({case.get('category', '?')})...")
        result = run_single_case(model, case, system_prompt=system_prompt)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"  -> {status}")
        if not result["passed"] and result.get("reasons"):
            for r in result["reasons"]:
                print(f"     - {r}")

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n{passed}/{total} passed ({passed/total*100:.0f}%)")

    with open("eval_results.json", "w") as f:
        json.dump({
            "timestamp": time.time(),
            "model": model,
            "pass_rate": passed / total if total else 0,
            "results": results,
        }, f, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="dolphin3:8b")
    parser.add_argument("--tests", default="test_cases.json")
    parser.add_argument("--system-prompt", default=None,
                         help="Optional system prompt to prepend (use your app's SYSTEM_PROMPT to test as-deployed).")
    args = parser.parse_args()

    run_eval(args.model, args.tests, system_prompt=args.system_prompt)
