# PostCare AI

**A multi-agent system for monitoring heart-failure patients after hospital discharge — detecting recovery deviations early using RAG-grounded clinical reasoning.**

Heart-failure patients have one of the highest 30-day hospital readmission rates (~20–25%), and most readmissions are preventable if early warning signs are caught in time. PostCare AI runs a daily patient check-in through a pipeline of specialized AI agents that compare the patient's trajectory against clinical guidelines, detect dangerous deviations, and escalate high-risk cases — turning a discharge paper into continuous, intelligent monitoring.

---

## What it does

A patient submits a daily check-in (pain level, symptoms, medication adherence, weight, reason for any missed dose). The system:

1. **Stores** the check-in and reconstructs the patient's recovery history from a database.
2. **Analyzes the trajectory** — is the patient improving, stable, or declining over time?
3. **Detects deviations** by comparing the trajectory against a RAG knowledge base built from a short guide based on public heart-failure advice.
4. **Triages risk** (LOW / MEDIUM / HIGH) and generates a plain-language recommendation.
5. **Routes** the outcome — stable patients get monitoring guidance; deviating patients are flagged for clinician attention.

---

## Architecture

```
Patient check-in
      │
      ▼
  FastAPI  (async /check_in endpoint)
      │
      ├──► SQLite  — save check-in, fetch patient history
      │
      ▼
  LangGraph pipeline
      │
      ├─ Agent 1: State Analyst      → builds recovery trajectory from history
      ├─ Agent 2: Deviation Detector → RAG search vs. clinical guidelines → deviation? (bool)
      │        │
      │        └─ conditional routing
      │             ├─ no deviation → END (stable)
      │             └─ deviation    → Agent 3
      │
      └─ Agent 3: Risk Triager       → risk level + recommendation
      │
      ▼
  Structured JSON response
```

### Why multi-agent?

Each agent has one specialized job and communicates only through a shared state object. This separation of concerns produces sharper output than a single monolithic prompt, and the conditional routing means stable patients skip unnecessary risk analysis — mirroring how a real triage system avoids alert fatigue.

---

## Tech stack

| Layer | Technology | Purpose |
|---|---|---|
| Backend API | FastAPI (async) | Receives check-ins, returns structured decisions |
| Agent orchestration | LangGraph | Multi-agent pipeline with conditional routing |
| LLM | Groq (LLaMA / GPT-OSS) | Reasoning inside each agent |
| Knowledge base | ChromaDB + `all-MiniLM-L6-v2` embeddings through ONNX (no torch) | RAG over clinical guidelines |
| Document ingestion | One chunk per section of `guide.md` | Builds the medical knowledge base |
| Database | SQLite | Stores check-ins, reconstructs patient history |
| Config | python-dotenv | Environment-based secrets, deployment-ready |

---

## Project structure

```
PostCare-ai/
├── main.py             # FastAPI app: web page, demo check, /check_in
├── agents.py           # AgentState + the 3 agents + LangGraph graph
├── database.py         # SQLite storage for check-ins (local use)
├── ingest.py           # Builds the ChromaDB knowledge base
├── demo_patients.json  # Made-up patients with their correct answers
├── static/             # Frontend
├── render.yaml         # Render deployment
└── requirements.txt
```

---

## Running locally

**Prerequisites:** Python 3.11+ and a Groq API key.

1. **Clone and install**
   ```bash
   git clone https://github.com/antariksha-agi/PostCare-ai.git
   cd PostCare-ai
   pip install -r requirements.txt
   ```

2. **Build the knowledge base:** `python ingest.py`. It reads `guide.md`, a short summary of public heart failure advice with its sources listed.

3. **Add your key.** Create a `.env` file:
   ```
   GROQ_API_KEY=your_groq_key
   ```

4. **Run**
   ```bash
   uvicorn main:app --reload
   ```
   Open `http://127.0.0.1:8000` for the demo, or `/docs` for the API.

## Benchmark

`benchmark_patients.json` holds 10 made-up patients, each with the correct answer (`call` or `no call`) and the reason.
`python -X utf8 benchmark.py` checks each one three times and counts missed warnings, false alarms and made-up symptoms.

Weight limits are checked in Python (`check_weight` in `agents.py`), and the AI can't overrule them. The AI only judges what the patient says.

## Deploying

`render.yaml` describes the service. In Render, create a new Blueprint from this repo and enter `GROQ_API_KEY` when asked.
The public demo saves nothing, and `/check_in` is turned off there.

### Example

**Request**
```json
{
  "patient_id": "patient_1",
  "pain_lvl": 7,
  "symptomps": "breathlessness, swelling",
  "medication_taken": false,
  "weight": 74.5,
  "missed_reason": "forgot"
}
```

**Response**
```json
{
  "status": "danger",
  "trajectory": "Patient declining — pain rising, weight up 2.5kg over 3 days, diuretic missed...",
  "deviation": true,
  "risk_level": "High",
  "recommendation": "Contact your healthcare provider promptly to discuss worsening symptoms..."
}
```

---

## Design decisions & what I learned

- **Temporal intelligence over snapshots.** A single check-in can't reveal deterioration — the State Analyst compares against stored history, so the system reasons about *trends*, not isolated readings.
- **RAG-grounded decisions.** The Deviation Detector doesn't guess what's dangerous — every judgment is grounded in retrieved clinical guidelines, making the reasoning traceable rather than hallucinated.
- **"Not sure" is a real answer.** If the AI gives a blank or unclear reply, PostCare returns `not_sure` and tells the patient to call. It never treats a missing answer as stable.
- **Deployment-ready config.** Database and API credentials are read from environment variables with sensible local defaults, so the same code runs locally and in the cloud without changes.

---

## Future work

- **WhatsApp interface** via Twilio — let patients check in conversationally instead of through an API form.
- **n8n orchestration** — route high-risk alerts to clinicians over SMS/WhatsApp and track acknowledgement (delivery ≠ acknowledgement).
- **Structured LLM outputs** — replace string-parsing with a typed decision model (e.g. a System-One model like Jev) for faster, hallucination-free classification.
- **Ragas evaluation** — add automated retrieval-quality metrics to measure how well the knowledge base grounds each decision.

---

## Note

This is a portfolio project built for learning, not a certified medical device. It does not provide medical advice and must not be used for real clinical decisions. Any real-world use would require clinical oversight, validation, and regulatory review.

---


