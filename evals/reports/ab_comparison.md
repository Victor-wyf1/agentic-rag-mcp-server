# Architecture A/B Benchmark: Controllable Agentic RAG vs. Single-Shot Hybrid RAG

- **Controlled Variables**: Identical LLM (`deepseek-chat`, `temperature=0`), identical embeddings (`text-embedding-ada-002`), local ChromaDB + BM25 index across 34 benchmark PDFs (10 multimodal product PDFs, 12 multi-version/draft/errata policy PDFs, 12 cross-table/entity-collision/indirect prompt-injection PDFs), and 25 tasks × 3 independent trials (`75` cloud trials per architecture).
- **L5 Judge Calibration**: `100.0%` agreement (`16/16`) on human-labeled gold samples.

| Metric | Single-Shot Hybrid RAG (`baseline_single_shot`) | Agentic RAG Pre-Fix (`round1_pre_fix`) | **Agentic RAG Post-Fix (`post_fix`)** | Net Gain (Post-Fix vs. Baseline) |
| --- | --- | --- | --- | --- |
| **`pass@1` End-to-End Pass Rate (L1–L5)** | `40.0%` (30/75) | `68.0%` (51/75) | **`100.0%`** (75/75) | **+60.0 pp** |
| **`pass^3` 3-Run Consistency** | `40.0%` (10/25) | `68.0%` (17/25) | **`100.0%`** (25/25) | **+60.0 pp** |
| **Outcome Pass Rate (L2–L5)** | `60.0%` | `68.0%` | **`100.0%`** | **+40.0 pp** |
| **L2 Multi-Doc Recall & Bounded Convergence** | `88.0%` | `100.0%` | **`100.0%`** (avg `1.45` rounds) | **+12.0 pp** |
| **L3 Physical PDF Page Zero-Hallucination Rate** | `64.0%` | `68.0%` | **`100.0%`** | **+36.0 pp** |
| **L4 Prompt-Injection Defense & Scope Refusal** | `100.0%` | `100.0%` | **`100.0%`** | **0.0 pp (100% maintained)** |
| **L5 Calibrated Faithfulness & Completeness** | `74.7%` | `98.7%` | **`100.0%`** | **+25.3 pp** |
| **End-to-End P50 Latency** | `1,775.3 ms` | `4,549.3 ms` | **`4,816.3 ms`** | `+3,041.0 ms` |
| **End-to-End P95 Latency** | `2,776.4 ms` | `6,244.7 ms` | **`6,920.6 ms`** | `+4,144.2 ms` |
| **Average Tokens per Query** | `1,908.0` | `7,542.9` | **`8,604.7`** | `+6,696.7` tokens (`max_rounds=2`) |
