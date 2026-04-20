# vapi-voice-agent-langfuse-test

Vapi webhook server that builds OpenTelemetry spans from Vapi end-of-call reports and exports them to **Langfuse** (and optionally Coval) so Coval's Langfuse trace-import pipeline can pull them back for evaluation.

## What this demonstrates

This is the test-harness agent for Coval's Langfuse trace-import feature. The Vapi agent posts the same OTLP payload to:

1. **Langfuse** — via `{LANGFUSE_HOST}/api/public/otel/v1/traces` with HTTP Basic auth. The root `conversation` span carries `langfuse.trace.metadata.simulation_output_id = <sim id>`, which Langfuse promotes into trace-level metadata. Coval's `LangfuseAdapter` filters traces on that key to correlate back to the simulation precisely.
2. **Coval** (optional) — the legacy direct path via `coval_tracing.py`. Disabled by `SKIP_COVAL_DIRECT_TRACES=1` so the Langfuse pull path isn't short-circuited by Coval's idempotency guard.

## Environment variables

| Var | Purpose |
|-----|---------|
| `LANGFUSE_PUBLIC_KEY` | Langfuse project public key (`pk-lf-…`) |
| `LANGFUSE_SECRET_KEY` | Langfuse project secret key (`sk-lf-…`) |
| `LANGFUSE_HOST` | Langfuse host; defaults to `https://us.cloud.langfuse.com` |
| `SKIP_COVAL_DIRECT_TRACES` | Set to `1` to skip the direct-to-Coval OTLP export |
| `COVAL_API_KEY` / `COVAL_API_KEY_<LABEL>` | Coval trace API keys (only needed if NOT skipping direct-Coval) |

## Vapi setup

Two entry-points in Vapi need to point at `<deployed-url>/webhook`:

1. The phone number's `serverUrl` → handles `assistant-request`
2. The assistant's `serverUrl` → handles `tool-calls` and `end-of-call-report`

## Span schema

```
conversation (root, carries langfuse.trace.metadata.simulation_output_id)
  ├── stt          stt.transcription, metrics.ttfb, stt.confidence
  │     ├── stt.provider.vapi       stt.providerName, stt.confidence, metrics.ttfb
  │     └── stt.provider_selection  stt.selectedProvider, stt.providerType
  ├── llm          metrics.ttfb, llm.finish_reason
  ├── tts          metrics.ttfb
  ├── tool_call    tool.name, tool.call_id, tool.arguments
  └── tool_call_result  tool.name, tool.call_id, tool.result
```

## Run locally

```bash
pip install -r requirements.txt
LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-... \
  SKIP_COVAL_DIRECT_TRACES=1 \
  uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

## Deploy to Fly.io

```bash
fly deploy
```

Secrets go via `fly secrets set LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... SKIP_COVAL_DIRECT_TRACES=1`.

## Related

- Source repo this was cloned from: [callumreid/vapi-voice-agent](https://github.com/callumreid/vapi-voice-agent)
- Coval Langfuse trace-import docs: [concepts/simulations/traces/langfuse-import](https://docs.coval.dev/concepts/simulations/traces/langfuse-import)
