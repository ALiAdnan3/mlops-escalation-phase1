"""Reply builder (template + optional LLM). Owner: B (this file is C's STUB; B replaces it whole).

Signature is fixed by docs/contracts.md section 4. Must never raise.
"""
from __future__ import annotations


def build_reply(prediction: dict, fields: dict, tool: dict | None, redis, llm=None) -> dict:
    """STUB -> {"reply": str, "reply_path": "template"|"llm", "fallback_reason": str|None}."""
    if prediction.get("escalate"):
        text = "STUB reply: I am handing this over to a human agent."
    elif prediction.get("matches"):
        text = "STUB reply: " + prediction["matches"][0]["text"]
    else:
        text = "STUB reply."
    return {"reply": text, "reply_path": "template", "fallback_reason": "llm_disabled"}
