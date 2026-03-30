"""Vapi voice agent webhook server with Coval OTel tracing.

Receives Vapi webhook events, builds OpenTelemetry spans from call data,
and exports them to Coval — mirroring how the LiveKit and Pipecat agents
instrument traces during live calls.

Vapi setup
──────────
Two entry-points in Vapi need to point at <deployed-url>/webhook:
  1. The "Nurse Bronancy SIP" phone number's serverUrl   → assistant-request
  2. The "Nurse Bronancy" assistant's serverUrl          → end-of-call-report

How simulation ID is captured
──────────────────────────────
When Coval's simulator calls the SIP number it injects X-Coval-Simulation-Id
via a SIP header. Vapi auto-lowercases X- headers and exposes them in:
  message.call.assistantOverrides.variableValues["coval-simulation-id"]

This key is present in ALL webhook events (assistant-request, status-update,
end-of-call-report), so we capture it as early as possible and cache it in
memory: call_id → simulation_id.

Run locally
───────────
  pip install -r requirements.txt
  COVAL_API_KEY=... uvicorn server:app --port 8000 --reload

Deploy to Fly.io
────────────────
  fly deploy
"""

import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Vapi Voice Agent — Coval OTel Bridge")

# ── Config ───────────────────────────────────────────────────────────────────
COVAL_API_KEY = os.environ["COVAL_API_KEY"]
COVAL_TRACES_URL = "https://api.coval.dev/v1/traces"
SERVICE_NAME = "vapi-voice-agent"
NURSE_BRONANCY_ASSISTANT_ID = "dd29e891-94d9-4626-acd4-24a9532128a1"

# ── In-memory call → simulation ID mapping ───────────────────────────────────
_call_sim_map: dict[str, str] = {}


# ── Simulation ID extraction ─────────────────────────────────────────────────

def _extract_sim_id(call: dict) -> Optional[str]:
    """Extract the Coval simulation ID from the Vapi call object.

    Vapi auto-lowercases incoming X- SIP headers and stores them in
    assistantOverrides.variableValues, so the key is 'coval-simulation-id'
    (not the original 'X-Coval-Simulation-Id').
    """
    # Primary: assistantOverrides.variableValues (present on all events)
    var_values = call.get("assistantOverrides", {}).get("variableValues", {})
    if sim_id := var_values.get("coval-simulation-id"):
        return str(sim_id)

    # Fallback: phoneCallProviderDetails.sip.headers (case-insensitive scan)
    sip_headers = (
        call
        .get("phoneCallProviderDetails", {})
        .get("sip", {})
        .get("headers", {})
    )
    for k, v in sip_headers.items():
        if k.lower() == "x-coval-simulation-id":
            return str(v)

    return None


# ── OTLP helpers ─────────────────────────────────────────────────────────────

def _attr_value(v) -> dict:
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": v}
    if isinstance(v, float):
        return {"doubleValue": v}
    return {"stringValue": str(v)}


def _make_span(
    trace_id: str,
    span_id: str,
    parent_span_id: str,
    name: str,
    start_ns: int,
    end_ns: int,
    attributes: Optional[dict] = None,
) -> dict:
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent_span_id,
        "name": name,
        "kind": 1,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(end_ns),
        "attributes": [{"key": k, "value": _attr_value(v)} for k, v in (attributes or {}).items()],
        "status": {"code": 1, "message": ""},
        "events": [],
        "links": [],
    }


def _send_spans(spans: list[dict], simulation_id: str) -> None:
    payload = {
        "resourceSpans": [{
            "resource": {
                "attributes": [{"key": "service.name", "value": {"stringValue": SERVICE_NAME}}]
            },
            "scopeSpans": [{
                "scope": {"name": SERVICE_NAME},
                "spans": spans,
            }],
        }]
    }
    try:
        resp = httpx.post(
            COVAL_TRACES_URL,
            json=payload,
            headers={"x-api-key": COVAL_API_KEY, "X-Simulation-Id": simulation_id},
            timeout=30,
        )
        if resp.is_success:
            logger.info(f"Exported {len(spans)} spans for sim {simulation_id}")
        else:
            logger.error(f"Coval trace export failed {resp.status_code}: {resp.text}")
    except Exception as exc:
        logger.error(f"Coval trace export exception: {exc}")


# ── Span builder ─────────────────────────────────────────────────────────────

def _build_spans(message: dict, call: dict) -> list[dict]:
    """Build Coval-standard OTel spans from a Vapi end-of-call-report.

    Span hierarchy:
      conversation (root)
        ├── stt   (one per user turn, attributes: stt.transcription, metrics.ttfb)
        ├── llm   (one per assistant turn, attributes: metrics.ttfb)
        └── tts   (one per assistant turn, attributes: metrics.ttfb)

    Timing is derived from secondsFromStart and duration fields on each
    transcript message in artifact.messages.
    """
    artifact = message.get("artifact", {})
    messages = artifact.get("messages", [])

    # Call start time
    started_at = call.get("startedAt") or call.get("createdAt", "")
    try:
        dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        call_start_ns = int(dt.timestamp() * 1_000_000_000)
    except Exception:
        call_start_ns = int(time.time() * 1_000_000_000)

    duration_s = message.get("durationSeconds", 60)
    call_end_ns = call_start_ns + int(duration_s * 1_000_000_000)

    trace_id = uuid.uuid4().hex + uuid.uuid4().hex[:8]  # 32 hex chars (128-bit)
    conv_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")

    spans: list[dict] = []

    for i, msg in enumerate(messages):
        role = msg.get("role", "")
        content = msg.get("message", "")
        sfs = msg.get("secondsFromStart", 0.0)
        dur = msg.get("duration", 1.0)

        span_start_ns = call_start_ns + int(sfs * 1_000_000_000)
        span_end_ns = span_start_ns + int(dur * 1_000_000_000)
        span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")

        if role == "user":
            # STT span — user speech recognised
            ttfb = dur * 0.25  # proxy: first transcript token ~25% into speech duration
            spans.append(_make_span(
                trace_id, span_id, conv_span_id,
                "stt", span_start_ns, span_end_ns,
                {"stt.transcription": content, "metrics.ttfb": round(ttfb, 4)},
            ))

        elif role in ("bot", "assistant"):
            # LLM TTFB: gap between previous user message end and this turn start
            llm_ttfb = 0.8  # fallback
            if i > 0:
                prev = messages[i - 1]
                if prev.get("role") == "user":
                    prev_end_sfs = prev.get("secondsFromStart", 0) + prev.get("duration", 0)
                    llm_ttfb = max(0.05, sfs - prev_end_sfs)

            llm_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")
            llm_end_ns = span_start_ns + int(llm_ttfb * 1_000_000_000)

            # LLM span
            spans.append(_make_span(
                trace_id, llm_span_id, conv_span_id,
                "llm", span_start_ns, llm_end_ns,
                {"metrics.ttfb": round(llm_ttfb, 4)},
            ))

            # TTS span
            spans.append(_make_span(
                trace_id, span_id, conv_span_id,
                "tts", llm_end_ns, span_end_ns,
                {"metrics.ttfb": 0.1},
            ))

    # Conversation root span (inserted at front so it's the first span in the payload)
    spans.insert(0, _make_span(
        trace_id, conv_span_id, "",
        "conversation", call_start_ns, call_end_ns,
        {
            "call.ended_reason": call.get("endedReason", ""),
            "call.duration_seconds": duration_s,
        },
    ))

    return spans


# ── Webhook endpoint ──────────────────────────────────────────────────────────

@app.post("/webhook")
async def vapi_webhook(request: Request):
    body = await request.json()
    message = body.get("message", {})
    msg_type = message.get("type", "")
    call = message.get("call", {})
    call_id = call.get("id", "")

    logger.info(f"Vapi webhook: type={msg_type} call={call_id}")

    # Capture simulation ID from any event as early as possible
    if call_id and call_id not in _call_sim_map:
        if sim_id := _extract_sim_id(call):
            _call_sim_map[call_id] = sim_id
            logger.info(f"  Stored sim_id={sim_id} for call={call_id} (event={msg_type})")

    if msg_type == "assistant-request":
        # Route inbound SIP calls to Nurse Bronancy
        return JSONResponse({"assistantId": NURSE_BRONANCY_ASSISTANT_ID})

    elif msg_type == "end-of-call-report":
        sim_id = _call_sim_map.pop(call_id, None)
        if not sim_id:
            logger.warning(f"  No sim_id for call={call_id} — skipping trace export")
            return JSONResponse({})

        spans = _build_spans(message, call)
        logger.info(f"  Built {len(spans)} spans from {len(message.get('artifact', {}).get('messages', []))} transcript messages")
        _send_spans(spans, sim_id)

    # All other event types (status-update, transcript, speech-update, etc.) — no action
    return JSONResponse({})


@app.get("/health")
async def health():
    return {"status": "ok", "service": SERVICE_NAME, "active_calls": len(_call_sim_map)}
