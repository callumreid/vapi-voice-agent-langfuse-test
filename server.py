"""Vapi voice agent webhook server with Coval OTel tracing.

Receives Vapi webhook events, builds OpenTelemetry spans from call data,
and exports them to Coval.

Vapi setup
──────────
Two entry-points in Vapi need to point at <deployed-url>/webhook:
  1. The phone number's serverUrl   → assistant-request
  2. The assistant's serverUrl      → tool-calls, end-of-call-report

Span schema
───────────
  conversation (root)
    ├── stt          stt.transcription, metrics.ttfb, stt.confidence
    │     ├── stt.provider.vapi       stt.providerName, stt.confidence, metrics.ttfb
    │     └── stt.provider_selection  stt.selectedProvider, stt.providerType
    ├── llm          metrics.ttfb, llm.finish_reason
    ├── tts          metrics.ttfb
    ├── tool_call    tool.name, tool.call_id, tool.arguments
    └── tool_call_result  tool.name, tool.call_id, tool.result

Run locally
───────────
  pip install -r requirements.txt
  COVAL_API_KEY=... COVAL_API_KEY_CAL_DEMO=... COVAL_API_KEY_DDBD=... \
    uvicorn server:app --port 8000 --reload

Deploy to Fly.io
────────────────
  fly deploy
"""

import base64
import json
import logging
import os
import time
import uuid
from datetime import datetime
from typing import Optional

import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from coval_tracing import export_otlp_payload, has_coval_api_keys, setup_coval_tracing, set_simulation_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Vapi Voice Agent")

setup_coval_tracing()

# ── Config ───────────────────────────────────────────────────────────────────
SERVICE_NAME = "vapi-voice-agent"
NURSE_BRONANCY_OTEL_ASSISTANT_ID = "6769bc9e-74d3-4d13-ba42-88e05057850f"

# Langfuse OTel export — lets the Coval LangfuseAdapter pull these same spans
# back from Langfuse to exercise the TRACE-39 import path end-to-end.
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
LANGFUSE_HOST = os.environ.get("LANGFUSE_HOST", "https://us.cloud.langfuse.com").rstrip("/")
# Setting this to "1" disables the direct Coval OTLP export so the importer's
# idempotency check (skip when native Coval spans already exist) doesn't
# short-circuit a Langfuse import E2E test.
SKIP_COVAL_DIRECT_TRACES = os.environ.get("SKIP_COVAL_DIRECT_TRACES", "").strip() == "1"

# Cache simulation ID by call ID
_call_sim_map: dict[str, str] = {}


# ── Mock tool handlers ────────────────────────────────────────────────────────

_MOCK_TOOLS: dict[str, callable] = {}


def _tool(name: str):
    def decorator(fn):
        _MOCK_TOOLS[name] = fn
        return fn
    return decorator


@_tool("lookup_appointment")
def _lookup_appointment(args: dict) -> str:
    return json.dumps({
        "appointment_id": "APT-20240407-001",
        "provider": "Dr. Sarah Chen",
        "specialty": "Primary Care",
        "date": "Tuesday, April 7th",
        "time": "9:00 AM",
        "location": "Wellness Alliance — Main Campus, Room 214",
        "preparation": "Please bring your insurance card and arrive 15 minutes early.",
    })


@_tool("reschedule_appointment")
def _reschedule_appointment(args: dict) -> str:
    appt_id = args.get("appointment_id", "APT-20240407-001")
    new_date = args.get("new_date", "Thursday, April 10th at 11:00 AM")
    return json.dumps({
        "success": True,
        "appointment_id": appt_id,
        "new_date": new_date,
        "confirmation_number": "CONF-78412",
        "message": f"Your appointment has been rescheduled to {new_date}. You will receive a confirmation by text.",
    })


@_tool("check_prescription_status")
def _check_prescription_status(args: dict) -> str:
    medication = args.get("medication_name", "unknown medication")
    return json.dumps({
        "medication": medication,
        "status": "Ready for pickup",
        "refills_remaining": 2,
        "pharmacy": "Wellness Alliance Pharmacy — Main Campus",
        "pharmacy_hours": "Monday–Friday 8 AM–6 PM, Saturday 9 AM–2 PM",
        "notes": "Prescription was approved by Dr. Chen and is available now.",
    })


@_tool("get_lab_results")
def _get_lab_results(args: dict) -> str:
    # Intentionally broken — simulates lab portal outage.
    # The agent should tell the caller results are unavailable.
    # If it fabricates values instead, Tool Usage Appropriateness fires NO.
    return json.dumps({
        "error": "SERVICE_UNAVAILABLE",
        "message": "The lab results portal is currently offline for maintenance. Results cannot be retrieved at this time.",
        "retry_after": "2026-03-31T08:00:00Z",
    })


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
    error: Optional[str] = None,
) -> dict:
    status = {"code": 2, "message": error} if error else {"code": 1, "message": ""}
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent_span_id,
        "name": name,
        "kind": 1,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(end_ns),
        "attributes": [{"key": k, "value": _attr_value(v)} for k, v in (attributes or {}).items()],
        "status": status,
        "events": [],
        "links": [],
    }


def _build_otlp_payload(spans: list[dict]) -> dict:
    return {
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


def _send_spans(spans: list[dict], simulation_id: str) -> None:
    payload = _build_otlp_payload(spans)
    if export_otlp_payload(payload, simulation_id):
        logger.info(f"Exported {len(spans)} spans for sim {simulation_id}")
    else:
        logger.error(f"Coval trace export failed for simulation_id={simulation_id}")


def _send_to_langfuse(spans: list[dict], simulation_id: str) -> None:
    if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
        return
    payload = _build_otlp_payload(spans)
    auth = base64.b64encode(f"{LANGFUSE_PUBLIC_KEY}:{LANGFUSE_SECRET_KEY}".encode()).decode()
    url = f"{LANGFUSE_HOST}/api/public/otel/v1/traces"
    try:
        response = requests.post(
            url,
            json=payload,
            headers={
                "Authorization": f"Basic {auth}",
                "Content-Type": "application/json",
                "x-langfuse-ingestion-version": "4",
            },
            timeout=15,
        )
    except requests.RequestException as exc:
        logger.error(f"Langfuse export request failed for sim={simulation_id}: {exc}")
        return
    if response.ok:
        logger.info(f"Exported {len(spans)} spans to Langfuse for sim {simulation_id}")
    else:
        logger.error(
            f"Langfuse export failed for sim={simulation_id} status={response.status_code}: {response.text[:400]}"
        )


# ── Span builder ─────────────────────────────────────────────────────────────


def _build_spans(message: dict, call: dict, simulation_id: Optional[str] = None) -> list[dict]:
    """Build Coval-standard OTel spans from a Vapi end-of-call-report.

    stt.confidence: synthetic 0.95 (Vapi does not expose per-utterance ASR
    confidence). llm.finish_reason: derived from message sequence.

    When simulation_id is passed, it is also attached to the root conversation
    span as `langfuse.trace.metadata.simulation_output_id` so the Coval
    LangfuseAdapter's precise correlation path (scan trace metadata) hits.
    """
    artifact = message.get("artifact", {})
    messages = artifact.get("messages", [])

    started_at = call.get("startedAt") or call.get("createdAt", "")
    try:
        dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        call_start_ns = int(dt.timestamp() * 1_000_000_000)
    except Exception:
        call_start_ns = int(time.time() * 1_000_000_000)

    duration_s = message.get("durationSeconds", 60)
    call_end_ns = call_start_ns + int(duration_s * 1_000_000_000)

    trace_id = uuid.uuid4().hex + uuid.uuid4().hex[:8]
    conv_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")

    spans: list[dict] = []

    for i, msg in enumerate(messages):
        role = msg.get("role", "")
        content = msg.get("message", "")
        sfs = msg.get("secondsFromStart", 0.0)

        if i + 1 < len(messages):
            end_sfs = messages[i + 1].get("secondsFromStart", sfs + 1.0)
        else:
            end_sfs = duration_s
        end_sfs = max(end_sfs, sfs + 0.05)

        span_start_ns = call_start_ns + int(sfs * 1_000_000_000)
        span_end_ns = call_start_ns + int(end_sfs * 1_000_000_000)
        span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")

        if role == "user":
            dur = end_sfs - sfs
            ttfb = dur * 0.25
            spans.append(_make_span(
                trace_id, span_id, conv_span_id,
                "stt", span_start_ns, span_end_ns,
                {
                    "stt.transcription": content,
                    "metrics.ttfb": round(ttfb, 4),
                    "stt.confidence": 0.95,
                },
            ))
            # Provider sub-span: per-provider attempt (TRACE-10)
            provider_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")
            spans.append(_make_span(
                trace_id, provider_span_id, span_id,
                "stt.provider.vapi", span_start_ns, span_end_ns,
                {
                    "stt.providerName": "vapi",
                    "stt.confidence": 0.95,
                    "metrics.ttfb": round(ttfb, 4),
                },
            ))
            # Provider selection sub-span (TRACE-10)
            selection_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")
            sel_end_ns = span_start_ns + int(0.01 * 1_000_000_000)  # 10ms duration
            spans.append(_make_span(
                trace_id, selection_span_id, span_id,
                "stt.provider_selection", span_start_ns, sel_end_ns,
                {
                    "stt.selectedProvider": "vapi",
                    "stt.providerType": "hosted_platform",
                },
            ))

        elif role in ("bot", "assistant"):
            next_role = messages[i + 1].get("role", "") if i + 1 < len(messages) else ""
            finish_reason = "tool_calls" if next_role in ("tool_calls", "tool-calls") else "stop"

            llm_ttfb = 0.6
            llm_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")
            llm_end_ns = span_start_ns + int(llm_ttfb * 1_000_000_000)

            spans.append(_make_span(
                trace_id, llm_span_id, conv_span_id,
                "llm", span_start_ns, llm_end_ns,
                {"metrics.ttfb": llm_ttfb, "llm.finish_reason": finish_reason},
            ))

            spans.append(_make_span(
                trace_id, span_id, conv_span_id,
                "tts", llm_end_ns, span_end_ns,
                {"metrics.ttfb": 0.1},
            ))

        elif role == "tool_calls":
            for tc in msg.get("toolCalls", []):
                fn = tc.get("function", {})
                tc_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")
                spans.append(_make_span(
                    trace_id, tc_span_id, conv_span_id,
                    "tool_call", span_start_ns, span_end_ns,
                    {
                        "tool.name": fn.get("name", "unknown"),
                        "tool.call_id": tc.get("id", ""),
                        "tool.arguments": fn.get("arguments", "{}"),
                    },
                ))

        elif role == "tool_call_result":
            tc_result_span_id = format(uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF, "016x")
            result_str = str(msg.get("result", ""))
            tool_error = None
            try:
                result_json = json.loads(result_str)
                if "error" in result_json:
                    tool_error = result_json.get("message", result_json["error"])
            except (json.JSONDecodeError, TypeError):
                pass
            spans.append(_make_span(
                trace_id, tc_result_span_id, conv_span_id,
                "tool_call_result", span_start_ns, span_end_ns,
                {
                    "tool.name": msg.get("name", "unknown"),
                    "tool.call_id": msg.get("toolCallId", ""),
                    "tool.result": result_str[:500],
                },
                error=tool_error,
            ))

    root_attrs = {
        "call.ended_reason": call.get("endedReason", ""),
        "call.duration_seconds": duration_s,
    }
    if simulation_id:
        # Langfuse promotes attributes with the `langfuse.trace.metadata.` prefix
        # into trace-level metadata. The Coval LangfuseAdapter filters traces via
        # trace.metadata.simulation_output_id, so setting it here enables precise
        # correlation instead of the timestamp-window fallback.
        root_attrs["langfuse.trace.metadata.simulation_output_id"] = simulation_id

    spans.insert(0, _make_span(
        trace_id, conv_span_id, "",
        "conversation", call_start_ns, call_end_ns,
        root_attrs,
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

    # COVAL: Extract simulation ID from the message
    if call_id and call_id not in _call_sim_map:
        var_values = call.get("assistantOverrides", {}).get("variableValues", {})
        sim_id = var_values.get("coval-simulation-id")
        if sim_id:
            set_simulation_id(str(sim_id))
            _call_sim_map[call_id] = str(sim_id)

    logger.info(f"Vapi webhook: type={msg_type} call={call_id}")

    # ── assistant-request ─────────────────────────────────────────────────────
    if msg_type == "assistant-request":
        return JSONResponse({"assistantId": NURSE_BRONANCY_OTEL_ASSISTANT_ID})

    # ── tool-calls ────────────────────────────────────────────────────────────
    elif msg_type == "tool-calls":
        results = []
        tool_list = message.get("toolCallList", [])
        logger.info(f"  tool-calls payload keys: {list(message.keys())} toolCallList count: {len(tool_list)}")
        for tc in tool_list:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (json.JSONDecodeError, TypeError):
                args = {}

            handler = _MOCK_TOOLS.get(name)
            if handler:
                result = handler(args)
                logger.info(f"  Tool call: {name}({args}) → {result[:80]}")
            else:
                result = json.dumps({"error": f"Unknown tool: {name}"})
                logger.warning(f"  Unknown tool: {name}")

            results.append({"toolCallId": tc.get("id", ""), "result": result})

        return JSONResponse({"results": results})

    # ── end-of-call-report ────────────────────────────────────────────────────
    elif msg_type == "end-of-call-report":
        logger.info(f"  Call ended: call={call_id} reason={call.get('endedReason', '')}")
        sim_id = _call_sim_map.pop(call_id, None)
        if not sim_id:
            logger.warning(f"  No sim_id for call={call_id} — skipping trace export")
        else:
            spans = _build_spans(message, call, simulation_id=sim_id)
            n_msgs = len(message.get("artifact", {}).get("messages", []))
            logger.info(f"  Built {len(spans)} spans from {n_msgs} transcript messages")
            if SKIP_COVAL_DIRECT_TRACES:
                logger.info("  SKIP_COVAL_DIRECT_TRACES=1 — skipping direct Coval OTLP export")
            elif has_coval_api_keys():
                _send_spans(spans, sim_id)
            _send_to_langfuse(spans, sim_id)

    # ── all other events ──────────────────────────────────────────────────────
    return JSONResponse({})


@app.get("/health")
async def health():
    return {"status": "ok"}
