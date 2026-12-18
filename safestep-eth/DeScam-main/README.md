# DeScam

Lightweight scam detector backed by an LLM. Run it as a standalone FastAPI service, mount its router into an existing FastAPI app, or import `ScamDetector` directly into Python code.

By default it uses NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) with `nvidia/nemotron-3.5-bolt-e4b` (fast, cheap, low-latency, and does not burn tokens on hidden reasoning). Since NIM is OpenAI-compatible, swapping to another NIM model (such as `nvidia/nemotron-3.5-lightning-30b-a3b`), OpenAI, OpenRouter, Ollama, or vLLM only takes two config changes.

## Setup

Install with `uv` (or `pip` inside a virtualenv):

```bash
uv venv
uv pip install -e ".[dev]"
```

Grab an NVIDIA NIM key (`nvapi-...`), copy `.env.example` to `.env`, and drop your key in:

```bash
cp .env.example .env
```

Or export it in your shell:

```bash
export NVIDIA_API_KEY="nvapi-..."
```

Start the API server:

```bash
descam serve --host 0.0.0.0 --port 8000
```

Once it is running, `/docs` gives you interactive Swagger docs if you want to poke at the endpoints in a browser.

## Calling the API

Check that the service is up and sees your key:

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "configured": true,
  "provider_base_url": "https://integrate.api.nvidia.com/v1",
  "model": "nvidia/nemotron-3.5-bolt-e4b",
  "min_chars": 15,
  "max_chars": 8000,
  "scam_threshold": 0.65
}
```

### Single message: `POST /v1/detect`

Send the text along with optional `channel` (`sms`, `email`, `chat`, `web`, `social`, `other`) and `context` fields:

```bash
curl -X POST http://localhost:8000/v1/detect \
  -H "Content-Type: application/json" \
  -d '{
    "text": "URGENT: Your bank account is suspended. Verify your PIN within 1 hour at http://bank-fix-login.co",
    "channel": "sms",
    "context": "Unsolicited message from unknown number"
  }'
```

You get back a structured verdict:

```json
{
  "is_scam": true,
  "verdict": "scam",
  "risk_score": 0.96,
  "confidence": 0.95,
  "category": "phishing",
  "red_flags": [
    "Urgent account suspension threat",
    "Requests PIN verification",
    "Suspicious non-official domain"
  ],
  "summary": "This SMS uses artificial urgency and a lookalike link to steal banking credentials.",
  "recommended_action": "block",
  "input_chars": 97,
  "model": "nvidia/nemotron-3.5-bolt-e4b",
  "disclaimer": "Automated LLM assessment is probabilistic and does not detect all scams or guarantee safety. Use alongside URL checks, heuristics, and human judgment.",
  "usage": {
    "prompt_tokens": 312,
    "completion_tokens": 68,
    "total_tokens": 380
  }
}
```

`risk_score` runs from `0.0` to `1.0`. By default, anything at or above `0.65` sets `is_scam` to `true` and `recommended_action` to `block`. Between `0.35` and `0.64`, `verdict` is `suspicious` and `recommended_action` is `warn`. Below `0.35` is `safe` (`allow`).

From Python:

```python
import httpx

resp = httpx.post(
    "http://localhost:8000/v1/detect",
    json={
        "text": "Hey, are we still meeting for coffee at 3pm?",
        "channel": "chat",
    },
    timeout=30.0,
)
resp.raise_for_status()
data = resp.json()
print(data["verdict"], data["risk_score"], data["recommended_action"])
```

From JavaScript or TypeScript:

```ts
const res = await fetch("http://localhost:8000/v1/detect", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "Send 0.2 BTC now and receive 2.0 BTC back within 5 minutes!",
    channel: "social",
  }),
});

if (!res.ok) {
  const err = await res.json();
  throw new Error(`${err.code}: ${err.error}`);
}

const result = await res.json();
if (result.recommended_action === "block") {
  console.warn("Blocked scam:", result.red_flags);
}
```

### Batch requests: `POST /v1/detect/batch`

You can send up to 20 messages at once (`DESCAM_MAX_BATCH_SIZE`). If one item fails validation (say it is too short), the endpoint reports the error on that item and still returns results for the rest:

```bash
curl -X POST http://localhost:8000/v1/detect/batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"text": "Your parcel failed delivery. Pay $2 fee at bit.ly/fake", "channel": "sms"},
      {"text": "hi"},
      {"text": "Reminder: Dentist appointment tomorrow at 10:00 AM.", "channel": "sms"}
    ]
  }'
```

### Quick terminal check

If you want to test a string without spinning up the server:

```bash
descam check "Verify your Apple ID immediately at http://apple-support-verify.co" --channel sms
```

## Using it inside your own app

The detection logic is separate from FastAPI, so you can drop it wherever you need it.

### Use it directly in Python

Async:

```python
import asyncio
from descam import Channel, ScamDetector

async def main():
    async with ScamDetector(api_key="nvapi-...") as detector:
        result = await detector.analyze(
            "Hi! Pay a $50 refundable deposit to start your remote job.",
            channel=Channel.EMAIL,
            context="Unverified recruiter",
        )
        print(result.is_scam, result.category, result.recommended_action)

asyncio.run(main())
```

Sync (for scripts, Flask, or Django):

```python
from descam import ScamDetector

detector = ScamDetector.from_env()
result = detector.analyze_sync("Click here to claim your unclaimed tax refund today!")
print(result.model_dump())
```

### Mount it in an existing FastAPI app

```python
from fastapi import FastAPI
from descam import DetectorConfig, ScamDetector, create_router, register_exception_handlers

app = FastAPI(title="My App")

detector = ScamDetector(config=DetectorConfig(min_chars=20))
register_exception_handlers(app)
app.include_router(create_router(detector), prefix="/api/scam-guard")
```

That gives your app `/api/scam-guard/health`, `/api/scam-guard/v1/detect`, and `/api/scam-guard/v1/detect/batch`.

### Example: checking incoming chat or form messages

```python
from descam import Channel, InputTooShortError, ScamDetector

detector = ScamDetector.from_env()

async def screen_message(user_text: str) -> str:
    try:
        assessment = await detector.analyze(user_text, channel=Channel.CHAT)
    except InputTooShortError:
        return "allow"

    if assessment.recommended_action == "block":
        return "block"
    if assessment.recommended_action == "warn":
        return "flag_for_review"
    return "allow"
```

### Pointing at another model or local server

Any OpenAI-compatible `/chat/completions` server works:

```python
from descam import ScamDetector

detector = ScamDetector(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    model="llama3.1:8b",
)
```

## Minimum and maximum character limits

Before calling the LLM, `ScamDetector` trims leading and trailing whitespace and checks two bounds:

- Minimum length: `15` characters (`DESCAM_MIN_CHARS`). Anything shorter like `"hi"`, `"ok"`, or `"thanks"` does not have enough context for a model to tell a scam apart from normal talk, and sending those to an LLM wastes money and adds latency.
- Maximum length: `8000` characters (`DESCAM_MAX_CHARS`). Keeps latency and token usage bounded.

If a message is shorter than `min_chars`, the Python library raises `InputTooShortError` and the HTTP API returns `422`:

```json
{
  "code": "INPUT_TOO_SHORT",
  "error": "Input text is too short (6 chars after trimming); minimum required is 15 characters.",
  "details": {
    "min_chars": 15,
    "actual_chars": 6
  }
}
```

You can change both numbers in `.env` (`DESCAM_MIN_CHARS=10`) or when creating `ScamDetector(min_chars=10, max_chars=12000)`.

## What this does not catch

Passing text through an LLM catches a lot of phishing, impersonation, crypto, and advance-fee tricks, but it will miss things and it will occasionally get real messages wrong. Treat it as one signal, not a complete shield.

- Single-message blind spots: A lot of romance and "pig butchering" scams start with days of harmless small talk. Reading one friendly message in isolation will look safe.
- No link or file inspection: DeScam never clicks URLs, checks domain age, inspects SSL certs, reads QR codes, or opens attachments. It only reads the string you hand it.
- False alarms on real urgent texts: Genuine bank fraud alerts, delivery notices, and two-factor codes can sound a lot like phishing when the sender metadata is missing. That is why the `0.35` to `0.64` range maps to `warn` instead of `block`.
- Prompt injection: User text goes inside `<untrusted_message>` tags with explicit instructions telling the model not to obey commands inside it, which stops simple override attempts, though no LLM prompt boundary is unbreakable.

In production, pair this with URL reputation checks, sender verification (`SPF`/`DKIM`/`DMARC` or phone reputation), rate limits, and a human review queue for `warn` verdicts.

## Config variables

- `NVIDIA_API_KEY` or `DESCAM_API_KEY`: API key for NIM or another OpenAI-compatible server.
- `DESCAM_BASE_URL`: Defaults to `https://integrate.api.nvidia.com/v1`.
- `DESCAM_MODEL`: Defaults to `nvidia/nemotron-3.5-bolt-e4b`.
- `DESCAM_MIN_CHARS`: Minimum trimmed character count (`15`).
- `DESCAM_MAX_CHARS`: Maximum trimmed character count (`8000`).
- `DESCAM_SCAM_THRESHOLD`: Score at or above which `is_scam` is `true` (`0.65`).
- `DESCAM_SUSPICIOUS_THRESHOLD`: Score at or above which `verdict` is `suspicious` (`0.35`).
- `DESCAM_TIMEOUT_SECONDS`: HTTP timeout in seconds (`30.0`).
- `DESCAM_MAX_RETRIES`: Retry count for `429`, `5xx`, and network errors (`2`).
- `DESCAM_MAX_BATCH_SIZE`: Max items allowed in `/v1/detect/batch` (`20`).

## Running tests

The unit, provider, and FastAPI tests use mocked HTTP transports and run offline without an API key:

```bash
.venv/bin/pytest -m "not integration" -v
```

To run the live integration tests against NVIDIA NIM:

```bash
NVIDIA_API_KEY="nvapi-..." .venv/bin/pytest -m integration -v
```

Or run everything together:

```bash
NVIDIA_API_KEY="nvapi-..." .venv/bin/pytest -v
```
