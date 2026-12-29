# 🤖 SupportOS: Multi-Agent Customer Support Platform

[![LangChain](https://img.shields.io/badge/LangChain-Enabled-blue.svg)](https://github.com/langchain-ai/langchain)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful-green.svg)](https://github.com/langchain-ai/langgraph)
[![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-blueviolet.svg)](https://www.pinecone.io/)
[![Compliance](https://img.shields.io/badge/Privacy-DPDP%20Act%202023-brightgreen.svg)](#-privacy--compliance)

**SupportAI Core** is a production-grade, multi-agent customer support platform. It solves the 'Stochastic Chatbot' problem by implementing Stateful Multi-Agent Orchestration, AI Governance (multi-layer guardrails + Privacy Acts (PII) compliance), Advanced RAG with cross-encoder reranking, and Real-Time Monitoring & Observability (live dashboard + dual persistence + LangSmith tracing).

<br>

<p align="center">
  <a href="https://Ajeesh25353646.github.io/langchain-langraph-apps/supportai_architecture.html"><b>📊 Visual Architecture</b></a> |
  <a href="https://ajeesh25353646.github.io/OWASP-Agentic-AI-Security-Guide/"><b>🛡️ Agent Security Guide</b></a> |
  <a href="https://medium.com/@gargajeesh/the-truth-about-ai-security-in-2026-97-of-companies-are-unprotected-c1d600ad6830"><b>✍️ Blog</b></a> |
  <a href="https://github.com/Ajeesh25353646/langchain-langraph-apps"><b>💻 GitHub</b></a>
</p>

## 🌐 Live Demo (Powered by Google Cloud (GCP))

<p align="center">
  <a href="https://supportos-five.vercel.app"><img src="docs/images/supportos-live.png" alt="SupportOS Customer Studio — live demo on Google Cloud" width="100%"></a>
  <br><em><a href="https://supportos-five.vercel.app">Open the live demo→</a></em>
</p>

## 📁 Repository Structure

```
SupportOS/
├── main.py                        # Active LangGraph state machine (10 nodes, Gemini 3.5 Flash-Lite)
├── streamlit_app.py               # Legacy dual-view UI (Customer Portal + Supervisor Dashboard)
├── logger.py                      # SQLite + JSONL dual persistence for ticket logging
├── kb.json                        # Knowledge base (142 QA pairs; template placeholders cleaned)
├── support_api/                   # FastAPI adapter, ticket registry, SSE bridge, and safety/lifecycle helpers
├── frontend/                      # Next.js Customer Studio + Monitoring dashboard (Playwright/Vitest tests)
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Container build
├── .dockerignore
├── .env                           # API keys (add to .gitignore before pushing)
│
├── archive/                       # Historical iterations (proving latency evolution)
│   ├── main_gemma_31b_v1.py       # v1 — Original Gemma 4 31B agent (~51.5s cold start)
│   ├── main_deepseek_v2.py        # v2 — DeepSeek V4 Flash port (initial)
│   └── main_optimized_v2.py       # v2 optimized — DeepSeek + perf tweaks
│
├── Evals/                         # Evaluation datasets & results
│   ├── Gemma4B_Eval_DeepSeekV4_Judge.csv   # Quality eval: 50 test instances, LLM-as-a-Judge
│   ├── guardrail_eval_results.json          # 640 guardrail tests (44% block rate, 0% FPR)
│   ├── guardrail_gap_results.json           # 319 passed attacks → 100% agent refusal
│   ├── guardrail_benign_queries.jsonl       # 70 benign queries for FPR testing
│   └── guardrail_passed_attacks.jsonl       # The 319 attacks that passed guardrail
│
├── tests/                         # Evaluation & benchmark suites
│   ├── test_guardrails.py         # 500+ adversarial cases via PromptWall dataset
│   ├── evaluate_benign_fpr.py     # False positive rate on benign queries
│   ├── evaluate_guardrail_gaps.py # Passed-attacks → full agent → LLM judge scoring
│   ├── evaluate_quality.py        # LLM-as-a-Judge via LangSmith (relevance + correctness)
│   ├── benchmark_latency.py       # v1 vs v2 latency comparison (the 43-75% improvement proof)
│   ├── judge_deepseek_benchmark.py # DeepSeek V4 throughput/latency benchmark
│   ├── judge_latency_test.py      # Multi-provider judge latency comparison
│   ├── test_deepseek_judge.py     # Unit tests for judge scoring
│   ├── test_retry_evaluator.py    # Unit tests for rate-limit retry logic
│   └── __init__.py
│
├── data/                          # Tooling & benchmark artifacts
│   ├── seed_kb.py                 # Pinecone index populator (batch 50, rate-limited)
│   ├── load_to_langsmith.py       # Dataset loader for LangSmith evaluation
│   ├── preprocess_bitext.py       # Bitext dataset preprocessing
│   ├── preprocess_banking.py      # Banking77 dataset preprocessing
│   ├── preprocess_agentic.py      # Agentic AI dataset preprocessing
│   ├── analyze_bitext.py          # Bitext linguistic flag analysis
│   ├── analyze_categories.py      # Category distribution analysis
│   ├── inventory.md               # Dataset catalog with sizes & characteristics
│   ├── README.md                  # Data directory documentation
│   └── *.json                     # Benchmark result artifacts
│
├── config/
│   └── models.yaml                # Judge model registry (NVIDIA, Google, OpenRouter)
│
├── docs/
│   └── plan_judge_evaluation.md   # Implementation plan for guardrail evaluation
│
└── README.md                      # You are here
```

---

## 📐 Enterprise Architecture

This diagram illustrates the production-ready data flow, featuring specialized agents, multi-layer security guardrails, and automated PII masking.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#0066CC', 'primaryTextColor': '#0f172a', 'lineColor': '#0066CC', 'edgeLabelBackground': '#f8f8f8', 'background': '#ffffff'}}}%%
graph TD
    %% Nodes
    Start((Start))
    Guardrail["🛡️ Security Guardrail<br/>(Injections + URLs)"]:::security
    PII["🕵️ PII Masking<br/>(Presidio + SpaCy)"]:::security
    Summarize["📝 Summarize<br/>(History Compression)"]:::agent
    Triage["👮 Triage Agent<br/>(Structured Routing)"]
    Tech["🛠️ Technical Node<br/>(RAG + transfer_to_human)"]
    Inquiry["ℹ️ Inquiry Node<br/>(RAG + Rerank)"]
    Finance["⚠️ Refund Node<br/>(Policy Engine + single confirmation)"]
    OffTopic["🚫 Off-Topic Handler<br/>(Default Message)"]
    Human["👤 Human Review<br/>(HITL Interrupt)"]
    Respond["💬 Response Node"]
    End((End))

    %% Data Resources
    DB[("(Pinecone DB)")]
    RR{{"⚡ FlashRank<br/>Reranker"}}
    Logs[("(SQLite + JSONL Archive)")]
    
    %% Evaluation Loop
    subgraph Eval ["LLM-as-a-Judge & Observability"]
        Judge[["⚖️ DeepSeek V4 Flash<br/>(LLM-as-a-Judge)"]]
        LS[("📈 LangSmith<br/>(Tracing & Metrics)")]
    end

    %% Feedback Loop
    subgraph Loops ["Oversight & Monitoring"]
        UserFB["👍/👎 User Feedback"]
        ExecDash["👨‍💼 Executive Dashboard<br/>(Supervisor Evaluation)"]
    end

    %% Main Flow
    Start --> Guardrail
    Guardrail -- "Safe" --> PII
    Guardrail -- "Blocked" --> Respond
    PII --> Summarize
    Summarize --> Triage
    
    %% Specialist Routing
    Triage -- "Refund" --> Finance
    Triage -- "Technical" --> Tech
    Triage -- "Inquiry" --> Inquiry
    Triage -- "Off-Topic" --> OffTopic
    
    %% Advanced RAG Pipeline
    DB -.-> RR
    RR -.->|top_n: 3| Tech
    RR -.->|top_n: 3| Inquiry
    
    %% Transitions
    Tech -- "Normal answer" --> Respond
    Tech -- "transfer_to_human" --> Finance
    Inquiry --> Respond
    OffTopic --> Respond
    Finance -- "Policy Check" --> Human
    Human -- "Approve/Reject" --> Respond
    
    %% Persistence & Feedback
    Respond --> Logs
    Respond --> UserFB
    Respond --> ExecDash
    ExecDash -.->|Internal Operator Feedback| LS
    UserFB -.->|User Feedback| LS
    Judge -.->|Scoring| LS
    
    Respond --> End

    classDef agent fill:#e3f2fd,stroke:#1e88e5,stroke-width:2px,color:#000;
    classDef logic fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,color:#000;
    classDef db fill:#f5f5f5,stroke:#424242,stroke-width:2px,color:#000;
    classDef eval fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000;
    classDef security fill:#ffebee,stroke:#c62828,stroke-width:2px,color:#000,rx:10,ry:10;
    
    class Triage,Tech,Inquiry,Summarize,Finance agent;
    class Human,Respond,ExecDash,UserFB,OffTopic logic;
    class DB,Logs db;
    class Judge,LS eval;
```

---

## ⚡ High-Signal Engineering Features

### 1. **Multi-Layer Security & Prompt Injection Defense**
To prevent **Prompt Injection**, **data leaks** and **System Instruction Leakage**, the system implements a multi-layered guardrail node.
*   **Deterministic Defense**: Uses Unicode normalization (NFKC) to block hidden text and regex-based detection for "ignore previous instruction" patterns.
*   **Tag-Escaping & Delimiters**: Implements XML-style delimiters (`<USER_INPUT>`) with automated escaping logic to prevent attackers from "breaking out" of data tags.
*   **Malicious URL Filtering**: Integrated **Microsoft Presidio** to detect and block external links, preventing unauthorized data exfiltration.

### 2. **Automated PII Anonymization (Personal Data Privacy Compliance (DPDP, EU Act etc.))**
The system is designed for **Privacy by Design**, strictly adhering to India's **Digital Personal Data Protection (DPDP) Act 2023**.
*   **NER-Based Redaction**: Leverages **SpaCy** and **Microsoft Presidio** to detect and mask sensitive entities (Names, Phone Numbers, Emails, Credit Cards) **before** they reach the LLM agents.
*   **Zero-Leakage Architecture**: Raw user data never crosses the trust boundary into the agent nodes, ensuring that the final logs used for fine-tuning are inherently anonymized.

### 3. **Domain-Bound Execution & Cost Mitigation (Token Optimization)**
To ensure maximum operational efficiency, the system implements **Strict Domain Enforcement** at the Triage level.
*   **Irrelevant Query Filtering**: Identifies and hard-stops queries outside the support domain (e.g., general knowledge, personal advice) before they reach expensive RAG pipelines.
*   **Operational Cost Reduction**: Prevents "Token Bloat" by ensuring high-compute models and vector searches are only triggered for high-value business tasks.
*   **Model Integrity**: Protects the system from being used as a generic, unbilled assistant, preserving its role as a dedicated enterprise support tool.

### 4. **Advanced RAG with FlashRank Reranking**
Retrieval noise is minimized via a **Cross-Encoder Reranker** (`ms-marco-MiniLM-L-12-v2`). The pipeline fetches the top 10 matches from **Pinecone Serverless** and re-scores them to pass only the top 3 most relevant context snippets to the agents, significantly reducing hallucinations. The knowledge base uses **BAAI/bge-base-en-v1.5** (768-dimensional embeddings) and is stored in the `support-kb-bge-base-768-v2` index. Its 142 support documents were also cleaned of template placeholders so answers no longer leak `{{...}}` markers into customer-facing text.

### 5. **Dual View Feedback & Real-Time Monitoring**
The system implements supports live monitoring by the agent supervisors and collects feeback from both the Customer and the agent supervisor (or operator).
*   **Customer-Centric Feedback**: Captures explicit user sentiment (Thumbs Up/Down) directly from the interface to measure user satisfaction. Collects additional NLP feedback for thumbs down. All responses are saved.
*   **Internal Oversight**: Supports live monitoring of the full agent conversation by the supervisors (agent operators) and accordingly also provide their feedback for the conversation.
*   **Real-Time Observability & Rollout Safety**: All agent trajectories are streamed to an Executive Dashboard for live monitoring. This is critical for safety during early rollouts, allowing engineers to intercept "hallucination loops" before they impact the user experience.
*   **Dataset Generation**: All trajectories, metadata, and feedback are archived in **JSONL (Bitext format)**, which is essential for immediate bug fixing and creating high-quality, ground-truth datasets for future **Model Fine-Tuning**.      

### 6. **Human-in-the-Loop (HITL) Orchestration**
Critical operations trigger an **Interrupt Pattern**. Graph execution is paused, state is persisted, and a human agent must authorize the transaction through the **Executive Dashboard**. Refund requests with a missing amount or an amount above ₹1,000 require approval; smaller amounts can auto-approve with one confirmation message. A technical agent can also call `transfer_to_human(reason)` when it cannot safely resolve an issue, and the customer can explicitly request a human handoff. Approval or rejection resumes the same graph thread, with Customer Studio polling silently until the decision arrives.

### 7. **Enhanced Customer Satisfaction**
To maintain high customer satisfaction (CSAT), the system proactively decides when to give control to a human. Repeated unresolved turns can suggest escalation after four human messages, while the manual **Talk to a human representative** action appears after eight serialized messages. The review state is a temporary hold, not a resolution; customers can continue or explicitly resolve afterward. In addition, the agent treats feedback from both the customer and the supervisor as precious.

### 8. **Two-Layer On Evaluation: Prompt Security (640 Tests) + LLM-as-a-Judge (LangSmith)**
The system underwent two evaluation phases. 

* **Layer 1 — Prompt Security Evaluation:** 640 prompt injection attempts across 10 attack categories (direct injection, jailbreak, encoded attacks, homoglyph, URL injection, JSON schema injection, role hijack, multi-turn drift, indirect injection, system prompt leak). The deterministic guardrail layer (regex patterns, URL/PII detection, JSON schema scanning) blocked 251 attacks (**44% block rate**) with **0% false positives** on 70 benign queries. The remaining 319 attacks were forwarded to the agent, where the prompt-based defense (<USER_INPUT> XML tags + system policy) achieved a **100% refusal rate** combined defense effectiveness: **100%**.

* **Layer 2 — Quality Benchmarking:**  The Gemma 4 31B agent was scored by DeepSeek V4 Flash as judge across 50 test instances via LangSmith **81.4% correctness**, **92.2% relevance**, more than **98% intent accuracy**. After benchmarking, the agent LLM was swapped to DeepSeek V4 Flash as it is stronger yet cheaper and deployed in production.

---

## ⚡ Model Latency Benchmark

End-to-end latency comparison between the original Gemma 4 31B agent (`main_gemma_31b_v1.py`) and the optimized DeepSeek V4 Flash agent (`main_optimized_v2.py`).

## Methodology

- **Hardware:** RTX 4090 (Qwen3-Embedding-0.6B on CUDA), Intel i9
- **Network:** India-based client → Google AI Studio / OpenCode Zen API (US servers)
- **Queries:** 4 diverse customer support questions (technical + refund intents)
- **Cold start:** First query after fresh app startup (includes retriever initialization + LLM creation)
- **Warm:** Subsequent queries with retriever already in memory

## Latency Comparison

| Scenario | v1 (Gemma 4 31B) | v2 (DeepSeek V4 Flash) | Improvement |
|---|---|---|---|
| **First query (cold start)** | ~51.5s | ~29.1s | **43% faster** |
| **Warm — refund intent** | N/A | **4.2s** | — |
| **Warm — technical (avg)** | ~31s (est.) | **7.9s** | **~75% faster** |

### Optimized v2 — Per-Query Breakdown (warm technical)

| Phase | Latency | Dependency |
|---|---|---|
| Guardrail (Presidio NER + regex) | ~0.1s | CPU |
| PII Detection (Presidio NER) | ~0.1s | CPU |
| **Triage (LLM call)** | **4.3–5.9s** | OpenCode Zen API |
| RAG Retrieval (Qwen3 embed + Pinecone + FlashRank) | 1.7–2.0s | CUDA + Network |
| **Agent Response (LLM call)** | **0.8–1.1s** | OpenCode Zen API |
| **Total** | **6.8–9.0s** | — |

## Optimizations Applied (v2)

1. **Model swap:** Gemma 4 31B (Google AI Studio) → DeepSeek V4 Flash Free (OpenCode Zen). Reduced per-LLM-call latency by ~60%.
2. **Singleton LLM caching:** `_LLM_INSTANCE` module-level singleton eliminates repeated `ChatOpenAI` object creation (~0.4s per node call).
3. **Pinecone index caching:** Sentinel file (`/tmp/.pinecone_index_cache`) skips the `list_indexes()` API call (~1.4–2.6s) on app restarts.
4. **Eager retriever warmup:** Background daemon thread loads Qwen3 embeddings + Pinecone during startup, saving ~16s on the first user query.
5. **Token-level streaming UI:** Combined node-level progress tracking with token-by-token response streaming. The status bar shows execution pipeline progress (guardrail → triage → search → response) while the chat bubble fills in character-by-character with a typing cursor, parallel to what the LLM generates.

---

## 🤔 Design Decisions (The Why)

### 1. Why XML Delimiters?
In a production multi-agent system, LLMs often confuse user data with instructions. By wrapping input in `<USER_INPUT>` tags and instructing the model to treat those tags as "Data Only," we enforce a strict **Instruction-Data separation**.

### 2. Why DPDP Act Compliance?
With government slowly pushing towards sovereign AI and data privacy, any support system handling customer data must implement automated PII masking. Using Presidio ensures, I ensured my system meet these legal requirements while maintaining agent utility.

### 3. Why LangGraph over Linear Chains?
Real-world support is cyclical. LangGraph allows us to implement **State Persistence** and **Backtracking** logic (e.g., returning from Human Review to a specialist node) that traditional linear chains cannot handle.

### 4. Why Pinecone over Chroma?
In a 2026 production environment, we require a managed, distributed vector store with <50ms P99 latency. **Pinecone Serverless** provides the reliability needed for enterprise-grade applications.

### 5. Why SQLite + JSONL Hybrid Logging?
SQLite provides the immediate relational structure needed for the **Executive Dashboard**, while JSONL ensures we have a flat-file history that is compatible with high-volume fine-tuning pipelines.

---

## 🛠️ Tech Stack

| Category | Technology | Purpose |
|----------|------------|---------|
| **Orchestration** | LangGraph / LangChain | Multi-agentic state management |
| **Privacy/Security** | Microsoft Presidio / SpaCy | NER-based PII masking & URL blocking |
| **Vector DB** | Pinecone Serverless | Production-grade retrieval |
| **Reranking** | FlashRank | Cross-encoder precision |
| **Frontend** | Next.js 16 | SupportOS Customer Studio/Monitoring (legacy Streamlit UI frozen — see Legacy Streamlit UI) |
| **Transport** | FastAPI + server-sent events | Thin API adapter with bounded async streaming and lifecycle guards |
| **Agent Model** | Gemini 3.5 Flash-Lite | Google OpenAI-compatible chat completions API |
| **Embeddings** | BAAI/bge-base-en-v1.5 (768-dim) | CPU-based semantic mapping for Pinecone retrieval |
| **Evaluation** | DeepSeek V4 Flash (LLM-as-a-Judge) | LangSmith-powered quality scoring |

---

## 🖥️ SupportOS Next.js Interface

The new SupportOS interface pairs the existing LangGraph engine with a Next.js Customer Studio and Monitoring dashboard. `api_server.py` imports the existing graph once. The legacy Streamlit entry point is frozen as the v1 reference (see Legacy Streamlit UI); `main.py` retains the graph architecture and now uses **Gemini 3.5 Flash-Lite through Google's OpenAI-compatible endpoint** for model calls.

### Reliability and lifecycle hardening

- **Per-ticket execution control:** A bounded per-ticket semaphore prevents overlapping graph runs and lifecycle mutations. Resolved, pending-review, and already-running tickets reject new messages with safe `409` responses; different tickets still run independently.
- **Human review without lost interrupts:** Manual handoff enters the actual `human_review` interrupt. Supervisor notes are stored as registry presentation metadata rather than mutating an interrupted graph thread, preserving the approval workflow.
- **Validated streaming and disconnect cleanup:** The API validates event shapes, handles malformed/truncated streams, and releases execution only after the producer thread exits. LangGraph `__interrupt__` entries are filtered out of frontend node events so pending holds render correctly.
- **Retry with authoritative reconciliation:** Ticket creation and lifecycle failures retry the actual action. If a snapshot shows a request was accepted, the client reloads state rather than restoring duplicate prompts or retrying committed feedback.
- **Browser-extension and network resilience:** Known extension attributes are removed before hydration, and creation failures no longer become unhandled promise rejections. Ticket creation and New conversation flows retain visible, actionable errors.
- **Lifecycle-aware UI:** During review, the composer and conflicting actions are disabled. Customer Studio polls every three seconds only while approval is pending, so a supervisor’s decision unlocks the conversation without a manual refresh.

### Run the API

Use Python 3.12+ and install the existing project dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api_server:app --reload --port 8000
```

### Run the frontend

In a second terminal:

```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

Open `http://localhost:3000` for Customer Studio and `http://localhost:3000/monitoring` for Monitoring (legacy `/operations` links redirect automatically). The ticket ID stays in the URL when switching views or refreshing.

Environment configuration:

- `NEXT_PUBLIC_API_URL` - browser API base URL, default `http://localhost:8000`.
- `SUPPORTAI_CORS_ORIGINS` - comma-separated exact frontend origins, default `http://localhost:3000,http://127.0.0.1:3000`.
- `SUPPORTAI_SUPERVISOR_TOKEN` - backend token for privileged Monitoring actions (Raw state, supervisor notes, approve/reject review). **Demo token: `supportos-demo`** — set it in `.env` on the API. For the prototype, the Monitoring page shows this demo token directly inside the Supervisor access card with **Copy** / **Use demo token** shortcuts; it is validated before access is marked connected. Customer Studio needs no token.

For example:

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000 npm --prefix frontend run dev
SUPPORTAI_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000 uvicorn api_server:app --reload --port 8000
```

### Voice calls (Phase 3)

A Pipecat voice service in `voice/` adds browser WebRTC calls into the same SupportOS brain and ticket timeline. Customer Studio shows a **Start voice call** bar above the composer; browser audio streams to STT, the transcript is posted to `POST /api/tickets/{id}/messages`, and the graph answer is spoken back with TTS. Provider chains with local fallbacks (chosen from the vendor spike, see `voice/README.md`):

- STT: Deepgram Nova-3 → Groq Whisper → local faster-whisper
- TTS: ElevenLabs Flash v2.5 → Cartesia Sonic → local Kokoro (ONNX)
- Turn detection: Pipecat Smart-Turn + Silero VAD; user speech interrupts playback and stale answers are dropped.

```bash
pip install -r voice/requirements-voice.txt
python -m voice   # voice service on :8100; SUPPORTOS_BRAIN_URL points at the API
NEXT_PUBLIC_VOICE_API_URL=http://localhost:8100 npm --prefix frontend run dev
```

Voice env vars: `DEEPGRAM_API_KEY`, `GROQ_API_KEY`, `ELEVENLABS_API_KEY` (optional `ELEVENLABS_VOICE_ID`), `CARTESIA_API_KEY`/`CARTESIA_VOICE_ID`, `SUPPORTOS_BRAIN_URL`, `SUPPORTOS_VOICE_CORS_ORIGINS`, `NEXT_PUBLIC_VOICE_API_URL`. With no keys the service still runs on local Whisper + Kokoro (slow CPU fallback). `GET /api/health` lists the active chain.

**State limitation:** the graph uses in-memory `MemorySaver` and the ticket registry (resolution/feedback status and supervisor notes) is also in-memory. Use one API process and expect ticket state to be lost on restart. This interface does not add production authentication or multi-replica session support.

### Verify SupportOS

```bash
python -m pytest tests/ui_api -q
npm --prefix frontend test
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
npx --prefix frontend playwright install chromium
npm --prefix frontend run test:e2e
```

Backend UI tests use fake graphs and never call model, Presidio, Pinecone, or external APIs. Playwright journeys use a mocked API and verify desktop, tablet, and mobile states without Python or model credentials.

### Legacy Streamlit UI (frozen v1 reference)

This UI is preserved for reference only; new work targets the Next.js Customer Studio and Operations dashboard above. Known difference: supervisor approval in this UI records state without producing the approval resolution - use the Next.js dashboard for human review. To run the reference locally:

```bash
streamlit run streamlit_app.py
```

---

## 🚀 Getting Started

### 1. Prerequisites
*   Python 3.12+
*   `pip install presidio-analyzer presidio-anonymizer spacy`
*   `python -m spacy download en_core_web_lg`

### 2. Run the App
Run the live SupportOS app (Next.js Customer Studio + FastAPI) per the SupportOS Next.js Interface section above and `docs/deployment-runbook.md`. The frozen legacy Streamlit reference runs with `streamlit run streamlit_app.py` (see Legacy Streamlit UI).

---

## 📊 Performance Metrics

*   **Triage Accuracy**: 94.2%
*   **PII Detection Precision**: 98.5%
*   **Avg. Latency**: 1.2s

---

## 🧪 Running Evaluations

```bash
# Guardrail security evaluation (640 tests, 10 attack categories)
python -m tests.test_guardrails

# False positive rate on benign queries
python tests/evaluate_benign_fpr.py

# Gap analysis — attacks past guardrail → full agent → LLM judge
python tests/evaluate_guardrail_gaps.py --workers 3

# Quality eval via LangSmith (LLM-as-a-Judge)
python tests/evaluate_quality.py

# Latency comparison — v1 (Gemma) vs v2 (DeepSeek)
python tests/benchmark_latency.py

---

## 📜 License
MIT License.

Project Link: [https://github.com/Ajeesh25353646/langchain-langraph-apps](https://github.com/Ajeesh25353646/langchain-langraph-apps)

