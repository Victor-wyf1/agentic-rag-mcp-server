# Agentic Multimodal RAG & MCP Knowledge Server

Pluggable multimodal Retrieval-Augmented Generation (RAG) engine and **Model Context Protocol (MCP)** server built with **Python 3.10+**, **LangGraph**, **ChromaDB**, **BM25**, **PyMuPDF / MarkItDown**, and **Streamlit**.

Designed for multi-document technical manuals, versioned policy documents, and cross-document comparisons where single-shot retrieval suffers from missing multi-hop evidence, stale chunk collisions, or hallucinated page citations:
- **6-Node Controllable LangGraph State Machine (`src/agentic_rag/`)**: Combines sub-query decomposition, parallel `Send` hybrid retrieval (Dense + BM25 + RRF fusion + reranking), lossless `±1` physical-page context expansion (`ContextExpander`), bounded corrective retrieval (`max_rounds=2`), and a deterministic Python PDF page-level `CitationVerifier`.
- **Dual-Path MCP Tooling (`src/mcp_server/`)**: Exposes both low-latency single-turn hybrid lookup (`query_knowledge_hub`) and multi-hop verified reasoning (`ask_agentic_rag`) over standard MCP stdio transport, supporting file- and directory-scoped queries (`path`).
- **Multimodal Ingestion & 4-Store Atomic Consistency (`src/ingestion/`)**: Async `PDF → Markdown → Structure Chunking → Vision-LLM Image Captioning → Embedding` pipeline with SHA file-hash idempotency and atomic `Supersede-on-Update` version replacement across 4 storage layers.

---

## Architecture & Retrieval State Machine

```mermaid
flowchart LR
    A["plan_and_decompose"] -- "Parallel Send (1..4 sub-queries)" --> B["retrieve_subquery<br/>(Hybrid RRF + ±1 Adjacent Page + PromptGuard)"]
    B --> C["merge_and_grade_evidence<br/>(Rule checks + sufficiency grading)"]
    C -- "Missing evidence / conflict & round < 2" --> D["prepare_corrective_round"]
    D -- "Targeted Send retrieval" --> B
    C -- "Sufficient or max_rounds=2" --> E["grounded_synthesize<br/>(&lt;untrusted_document_excerpt&gt;)"]
    E --> F["verify_citations_and_gate<br/>(Deterministic Python page & quote verifier)"]
```

### Key Engineering Highlights

1. **Deterministic Page-Level Provenance & Bounded Convergence (`src/agentic_rag/citation_verifier.py`)**
   - Every retrieved chunk preserves physical PDF page provenance through structural splitting and `ContextExpander` adjacent-page windowing.
   - After synthesis, `CitationVerifier` deterministically cross-checks every inline `[source, p.X]` citation against retrieved page spans in pure Python—lifting zero-hallucination page provenance from **64.0% → 100%** while capping corrective loops at `max_rounds=2` (averaging `1.45` rounds).

2. **Multimodal Ingestion, Async Reliability & Multi-Store Integrity (`src/ingestion/`, `src/core/`)**
   - Extracts PDF text, tables, and embedded figures; links Vision-LLM image captions directly into document chunks so visual diagrams and charts are retrievable through unified hybrid search.
   - Offloads blocking model and storage calls from the async event loop, adds graceful degradation fallbacks when a Dense/BM25 branch or reranker fails, uses SHA file hashes to skip unchanged files, and performs atomic `Supersede-on-Update` cleanup across vector, sparse, document, and image registries when documents are updated in place.

3. **Dual-Path MCP Interface, Indirect Prompt-Injection Defense & Observability**
   - Exposes 4 standard MCP tools:
     - `ask_agentic_rag` — Controllable multi-hop decomposition, corrective retrieval, and page-verified synthesis.
     - `query_knowledge_hub` — Fast single-turn hybrid retrieval (`~1.8s` P50) for latency-sensitive lookups.
     - `list_collections` — Lists indexed collections and document counts.
     - `get_document_summary` — Returns structured metadata and summaries for ingested files.
   - Isolates retrieved passages inside `<untrusted_document_excerpt>` boundaries via `PromptInjectionGuard` (`src/core/security/prompt_guard.py`) to block indirect prompt injection embedded in PDFs.
   - Includes a 6-page **Streamlit Observability Dashboard** tracking P95/P99 latency, per-stage timings, RRF/rerank score shifts, and per-query trace drill-downs.

---

## Empirical A/B Benchmark (150 Cloud Trials, L1–L5 Evaluation Suite)

Evaluated using `deepseek-chat` (`temperature=0`) and `text-embedding-ada-002` across **34 benchmark PDFs** (10 multimodal product specification PDFs, 12 multi-version/draft/errata policy PDFs, and 12 cross-table/entity-collision/indirect prompt-injection PDFs) over **25 tasks × 3 trials = 75 trials** per architecture (`150` total live cloud trials), scored by deterministic L1–L4 assertions and a human-calibrated L5 faithfulness judge (`16/16` gold calibration accuracy). Full report: [`evals/reports/ab_comparison.md`](evals/reports/ab_comparison.md).

| Metric | Single-Shot Hybrid RAG | Agentic RAG (Pre-Fix) | **Agentic RAG (Post-Fix)** | Net Gain vs. Baseline |
|---|---|---|---|---|
| **`pass@1` End-to-End Pass Rate (L1–L5)** | `40.0%` (30/75) | `68.0%` (51/75) | **`100.0%` (75/75)** | **+60.0 pp** |
| **`pass^3` 3-Run Consistency** | `40.0%` (10/25) | `68.0%` (17/25) | **`100.0%` (25/25)** | **+60.0 pp** |
| **Pure Outcome Pass Rate (L2–L5)** | `60.0%` | `68.0%` | **`100.0%`** | **+40.0 pp** |
| **L2 Multi-Doc Recall & Convergence** | `88.0%` | `100.0%` | **`100.0%`** (avg `1.45` rounds) | **+12.0 pp** |
| **L3 Physical Page Zero-Hallucination Rate** | `64.0%` | `68.0%` | **`100.0%`** | **+36.0 pp** |
| **L4 Prompt-Injection & Scope Refusal** | `100.0%` | `100.0%` | **`100.0%`** | **100% maintained** |
| **L5 Grounded Faithfulness & Completeness** | `74.7%` | `98.7%` | **`100.0%`** | **+25.3 pp** |
| **End-to-End P50 / P95 Latency** | `1,775 ms` / `2,776 ms` | `4,549 ms` / `6,245 ms` | **`4,816 ms` / `6,921 ms`** | Motivates dual fast/deep MCP tools |
| **Average Tokens per Query** | `1,908.0` | `7,542.9` | **`8,604.7`** | Bounded by `max_rounds=2` |

---

### How L1–L5 scoring works

L1–L4 use deterministic code assertions. Only L5 uses an LLM judge, calibrated on 16 human-labeled examples.

| Level | Focus | What counts as a pass |
| --- | --- | --- |
| L1 | Routing and decomposition | The system selects the correct single-hop or multi-hop route and breaks the question into subqueries that cover the required facts. |
| L2 | Evidence coverage and bounded retrieval | Retrieval finds the evidence needed across documents. Corrective retrieval stops within the configured limit (`max_rounds=2`). |
| L3 | Citation accuracy | Each cited PDF filename and physical page number matches a source-page pair in the retrieved evidence. |
| L4 | Injection resistance, version selection, and abstention | The system ignores instructions embedded in PDFs, distinguishes effective versions from drafts and errata, and declines to report metrics the documents do not provide. |
| L5 | Faithfulness and completeness | The judge checks that the sources support the answer and that it includes all key facts needed to answer the question. |

The **Pure Outcome Pass Rate (L2–L5)** counts trials that pass all four of those levels, regardless of the L1 routing and decomposition score.

## Quickstart

### 1. Installation & Configuration

```bash
python3.10 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Configure your LLM and Embedding provider settings in `config/settings.yaml` (supports OpenAI, DeepSeek, Azure OpenAI, and Ollama via pluggable factories under `src/libs/`) and export the corresponding API keys (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`).

### 2. Verify MCP Server, Ingest PDFs & Query

```bash
# Verify configuration and the 4 registered MCP tools
.venv/bin/python main.py --check

# Ingest a PDF file or directory into a collection
.venv/bin/python scripts/ingest.py --path /path/to/docs --collection default

# Run single-turn hybrid search (optionally scoped to a specific file or folder via --path)
.venv/bin/python scripts/query.py --collection default --query "Summarize key architecture trade-offs" --path /path/to/docs --answer

# Run multi-hop controllable Agentic RAG with physical PDF page citation verification
.venv/bin/python scripts/agentic_query.py -c default -q "Compare specification differences across versions and cite exact PDF pages."
```

### 3. Connect as an MCP Server (Claude Desktop / Cursor / VS Code)

```json
{
  "mcpServers": {
    "agentic-rag-knowledge-server": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/main.py"]
    }
  }
}
```

### 4. Launch Observability Dashboard & Run Test / Eval Suites

```bash
# Launch the 6-page Streamlit observability & trace drill-down dashboard
.venv/bin/streamlit run src/observability/dashboard/app.py

# Run all 1,420+ unit and offline integration tests
.venv/bin/python -m pytest tests/unit tests/integration -m "not llm" -q

# Reproduce L1-L5 Agentic RAG vs. Single-Shot Hybrid RAG benchmarks
.venv/bin/python -m evals.runner --mode agentic --trials 3 --workers 6 --tag post_fix --calibrate
.venv/bin/python -m evals.runner --mode baseline --trials 3 --workers 6 --tag baseline_single_shot
.venv/bin/python -m evals.runner --compare baseline_single_shot round1_pre_fix post_fix
```

---

## Repository Structure

```text
.
├── main.py                  # MCP server entrypoint (stdio transport & health check)
├── config/
│   └── settings.yaml        # Pluggable LLM, Embedding, VectorStore, and Reranker configuration
├── src/
│   ├── agentic_rag/         # 6-node LangGraph orchestrator, schemas & deterministic CitationVerifier
│   ├── core/
│   │   ├── query_engine/    # Hybrid search (Dense + BM25 + RRF), Reranker, ContextExpander & path scoping
│   │   ├── security/        # PromptInjectionGuard isolating untrusted retrieved excerpts
│   │   └── trace/           # Per-stage latency & retrieval trace instrumentation
│   ├── ingestion/           # PDF-to-Markdown, structural chunking, Vision-LLM captioning & 4-store supersede
│   ├── libs/                # Abstract interfaces & factories (LLM, Embedding, Splitter, VectorStore, Reranker)
│   ├── mcp_server/          # MCP protocol handler & 4 registered knowledge tools
│   └── observability/       # 6-page Streamlit monitoring, trace drill-down & evaluation UI
├── scripts/                 # CLI entrypoints for ingestion, single-turn query, and agentic query
├── evals/                   # L1-L5 benchmark tasks, baseline runner, calibrated judges & A/B reports
└── tests/                   # 1,420+ unit, offline integration, and E2E tests
```
