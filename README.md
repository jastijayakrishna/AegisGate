# AegisGate — AI Security & Governance Gateway

AegisGate is a reverse-proxy gateway that sits between any application and any AI provider, providing comprehensive AI traffic governance, security scanning, and compliance evidence generation.

## What It Does

AegisGate intercepts all AI API traffic and provides seven core capabilities:

1. **AI Traffic Proxy** — Transparent reverse proxy for OpenAI, Anthropic, and more
2. **AI Usage Logging** — Every interaction logged with full metadata
3. **PII Detection & Redaction** — Sensitive data caught before it leaves (Microsoft Presidio)
4. **Prompt Classification** — Every prompt categorized by data type (source code, financial, medical, etc.)
5. **Policy Enforcement** — Model allowlists, token limits, content filters, injection detection
6. **Shadow AI Discovery** — Detect unauthorized AI tool usage
7. **AI System Inventory** — Auto-generated registry for EU AI Act / ISO 42001 / NIST AI RMF compliance

## Quick Start

### 1. Install

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_lg
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your provider API keys
```

### 3. Run

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8080
```

### 4. Use

Change your AI client's base URL — that's it:

```python
# Before (direct to OpenAI)
client = OpenAI(base_url="https://api.openai.com/v1")

# After (through AegisGate)
client = OpenAI(base_url="http://localhost:8080/proxy/openai/v1")
```

## Docker

```bash
docker compose up --build
```

## API Endpoints

### Proxy
- `POST /proxy/openai/v1/chat/completions` — Proxy to OpenAI
- `POST /proxy/anthropic/v1/messages` — Proxy to Anthropic

### Dashboard
- `GET /health` — Health check
- `GET /dashboard/stats` — Aggregate statistics

### Inventory
- `GET /inventory/systems` — List all discovered AI systems
- `GET /inventory/systems/export?format=eu_ai_act` — Regulatory export
- `GET /inventory/data-flow` — Data category flow map

### Audit
- `GET /audit/interactions` — Interaction logs with filtering
- `GET /audit/evidence/export?days=30` — Compliance evidence export
- `GET /audit/policies` — List governance policies
- `POST /audit/policies` — Create a policy

### API Keys
- `POST /api-keys` — Create a new API key
- `GET /api-keys` — List API keys

## Seed Default Policies

```bash
python -m scripts.seed_policies
```

## Generate an API Key

```bash
python -m scripts.generate_api_key --name "My App" --scopes proxy,audit
```

## Run Tests

```bash
pytest tests/ -v
```

## Architecture

```
Client App → AegisGate Proxy → Request Pipeline → Provider Router → AI Provider
                                    ↓
                              1. Rate Limiter
                              2. Injection Detector
                              3. PII Scanner
                              4. Prompt Classifier
                              5. Policy Engine
                              6. Shadow AI Detector
                              7. Logger
```

## Configuration

All settings via environment variables (prefix: `AEGISGATE_`). See `.env.example` for full reference.

## License

MIT
