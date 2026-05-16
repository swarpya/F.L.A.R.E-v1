# F.L.A.R.E v1 — Fast Lightweight Agentic Reasoning Engine

## Abstract

F.L.A.R.E is a proof-of-concept agentic orchestration system that demonstrates the feasibility of using a 1-bit Large Language Model (BitNet b1.58), running entirely on CPU, as the reasoning core for tool routing and parameter extraction. This work challenges the assumption that cloud-scale, full-precision LLMs are necessary for agentic tool-calling pipelines, showing that extreme quantization combined with retrieval-augmented generation (RAG) can achieve accurate intent classification and structured output extraction on consumer hardware.

---

## 1. Motivation

Modern agentic AI systems rely heavily on large, cloud-hosted LLMs to interpret user intent and dispatch the correct tools. This dependency introduces latency, cost, privacy concerns, and infrastructure complexity. As on-device AI becomes increasingly relevant, a key research question emerges:

> **Can a 1-bit LLM running on a CPU serve as the reasoning engine for an agentic tool-calling system?**

BitNet b1.58 (Microsoft Research, 2024) demonstrated that ternary-weight models ({-1, 0, +1}) trained from scratch can match the performance of full-precision models at equivalent scale, while drastically reducing memory and compute requirements. F.L.A.R.E applies this insight to the agentic domain, using BitNet as a local inference engine for routing user queries to the correct tool and extracting the relevant parameters — without any internet or cloud dependency.

---

## 2. System Architecture

The system is composed of three layers:

**Layer 1 — Semantic Retrieval (Sentence Transformers)**
User queries are embedded using `all-MiniLM-L6-v2`. Cosine similarity search over a curated dataset of labeled examples retrieves the top-k most relevant few-shot demonstrations.

**Layer 2 — Local LLM Inference (BitNet b1.58)**
The retrieved examples are assembled into a few-shot prompt and passed to BitNet's `run_inference.py`, which runs the 1-bit model entirely on CPU. The model predicts either the target tool (router mode) or the parameter string (extractor mode).

**Layer 3 — Orchestration (Windmill)**
Windmill manages the multi-step flow: router → extractor → tool executor. Each step is a script node that calls the Flask agent server (`agent_server.py`) and passes results downstream.

```
User Query
    │
    ▼
Flask /predict (agent_server.py)
    │
    ├── Embed query (MiniLM)
    ├── Semantic search over dataset.json
    ├── Majority vote shortcut (2/3 fast path)
    │       └── If confident → return tool immediately
    └── Few-shot prompt → BitNet CPU inference
            └── Parse output → return tool / parameters
    │
    ▼
Windmill Flow
    ├── Step A: Router   → identifies tool
    ├── Step B: Extractor → extracts parameters
    └── Step C: Executor  → runs the tool
```

---

## 3. Dataset

`dataset.json` contains ~110 labeled examples across three tool categories:

| Tool | Examples | Sample Queries |
|---|---|---|
| Calculator | 30 | "square root of 81", "calculate BMI for 70kg 175cm" |
| Web Search | 50 | "who won the cricket world cup", "weather in Toronto today" |
| Email | 30 | "send resignation letter", "draft a follow up email" |

Each entry includes the natural language query, the target tool, and the expected parameter string. This dataset serves as the few-shot knowledge base for both majority voting and prompt construction.

---

## 4. Approach

### 4.1 Two-Stage Inference with Fast Path

A key design decision is the majority voting shortcut. Before invoking the LLM, the top-3 semantically similar examples are checked — if 2 or more agree on the same tool, the result is returned immediately without running inference. This significantly reduces latency for common, unambiguous queries.

Only ambiguous queries that fail the majority vote threshold are escalated to BitNet inference, making the system computationally efficient in practice.

### 4.2 Dual Modes

The agent server operates in two modes:
- **Router mode**: Given a query, predict the correct tool name.
- **Extractor mode**: Given a query and a known tool, predict the structured parameters.

This separation mirrors the two-stage reasoning pattern in modern function-calling APIs, adapted here for a 1-bit local model.

### 4.3 Subprocess-Based Inference

BitNet inference is invoked via Python `subprocess`, calling `run_inference.py` directly with the assembled prompt. This keeps the Flask server decoupled from the model runtime and matches the exact command used during manual testing, ensuring reproducibility.

---

## 5. Results

F.L.A.R.E successfully demonstrates that a 1-bit LLM running on CPU can:

- **Correctly route** user queries to the appropriate tool (Calculator, Web Search, Email) using few-shot prompting
- **Extract structured parameters** from natural language in the format expected by tool executors
- **Fast-path common queries** via majority voting, avoiding unnecessary LLM calls
- **Run entirely offline** on commodity hardware with no GPU or cloud dependency

The proof-of-concept validates the core hypothesis: a ternary-weight model, when augmented with semantic retrieval and few-shot examples, is capable of powering the reasoning layer of an agentic pipeline.

---

## 6. Limitations

**Tool execution is not fully implemented.** Only the routing and extraction layers are complete. Actual tool executors (web search, email dispatch) are referenced in the Windmill flow but not implemented in this repository. The scope of v1 is intentionally limited to proving the routing and extraction capability.

**Dataset is small and manually curated.** The ~110 examples cover common cases but will not generalize to edge cases or ambiguous multi-tool queries without expansion.

**Windmill flow is partially hardcoded.** The current flow terminates at a calculator executor. A dynamic dispatcher that routes to the correct executor based on the router output is a planned improvement.

**No Dockerfile for the agent server.** The Flask server must be run manually outside Docker. Full containerization is pending.

**Model path is hardcoded.** `MODEL_PATH` in `agent_server.py` points to `/tmp/models/...` and must be updated per deployment environment.

**Output parsing is fragile.** The LLM output is parsed by string matching on prompt markers. A more robust structured output format (e.g., JSON mode) would improve reliability.

---

## 7. Stack

| Component | Technology |
|---|---|
| Local LLM | BitNet b1.58 (1-bit, CPU inference) |
| Embeddings | sentence-transformers / all-MiniLM-L6-v2 |
| Agent Server | Python / Flask |
| Orchestration | Windmill |
| Database | PostgreSQL 14 |
| Containerization | Docker Compose |

---

## 8. Future Work

- Implement full tool executors (web search, email, calculator)
- Dynamic Windmill dispatcher based on router output
- Expand dataset with more tools and edge cases
- Containerize the Flask agent server
- Explore structured output prompting for more reliable parameter extraction
- Benchmark routing accuracy against a cloud LLM baseline

---

## Citation

BitNet b1.58: Ma et al., "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits", Microsoft Research, 2024.
Windmill: https://windmill.dev
Sentence Transformers: https://sbert.net
