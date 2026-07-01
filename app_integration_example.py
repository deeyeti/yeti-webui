"""
app_integration_example.py

This shows the MINIMAL diff to wire metrics.py into your existing
/api/chat route in app.py. Streaming responses need the context-manager
form (track_call) since tokens arrive incrementally.

--- BEFORE (current app.py /api/chat generate()) ---

    def generate():
        full_response = ""
        try:
            stream = pipeline_stream(
                user_message, history if not is_temporary else [],
                image=image_base64, options=custom_options,
                system_prompt=custom_system, chat_params=custom_chat_params,
                model=custom_model,
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                ...
                full_response += token
                yield f"data: {json.dumps(evt)}\n\n"
            ...
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

--- AFTER (with observability) ---
"""

import json
from metrics import track_call

# add near top of app.py:
#   from metrics import track_call, init_db
#   init_db()   # call once at startup


def generate_with_metrics(session_id, model_name, pipeline_stream_fn, *args, **kwargs):
    """Reusable pattern: wrap any streaming ollama pipeline call."""
    full_response = ""
    with track_call(session_id, mode="chat", model=model_name) as t:
        try:
            stream = pipeline_stream_fn(*args, **kwargs)
            for chunk in stream:
                token = chunk["message"]["content"]
                full_response += token
                # rough token proxy: count word-ish splits per chunk.
                # For exact counts, use chunk.get("eval_count") on the
                # FINAL chunk of an ollama stream, which reports totals.
                t.add_tokens(completion=1)
                yield f"data: {json.dumps({'token': token})}\n\n"

                if chunk.get("done") and "eval_count" in chunk:
                    # Ollama's last streamed chunk carries real counts —
                    # overwrite the rough proxy with real numbers.
                    t.state = {
                        "prompt_tokens": chunk.get("prompt_eval_count", 0),
                        "completion_tokens": chunk.get("eval_count", 0),
                    }

            t.ok()
            yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"
        except Exception as e:
            t.fail(e)
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

# That's it — three additions to app.py:
#   1. import + init_db() at startup
#   2. wrap the model name being used (custom_model or ROLEPLAY_MODEL) into track_call(...)
#   3. call t.ok() / t.fail(e) at the natural success/error points you already have
