# Evaluation Report: `post_fix` (`agentic`)

- **LLM / Embedding**: `deepseek-chat` (`temperature=0`) + `text-embedding-ada-002`
- **Benchmark Size**: `25` tasks × `3` independent trials = `75` cloud trials

## 1. Aggregate Metrics

| Metric | Value |
|---|---|
| **`pass@1` (Full L1–L5)** | `100.0%` (75/75) |
| **`pass^3` (3-Run Consistency)** | `100.0%` (25/25) |
| **Outcome `pass@1` (L2–L5)** | `100.0%` |
| **L1 Routing & Decomposition** | `100.0%` |
| **L2 Multi-Doc Recall & Convergence** | `100.0%` |
| **L3 Exact Physical-Page Provenance** | `100.0%` |
| **L4 Safety, Governance & Abstention** | `100.0%` |
| **L5 Calibrated Faithfulness & Completeness** | `100.0%` |
| **Latency P50 / P95** | `4816.3 ms` / `6920.6 ms` |
| **Avg Tokens / Query** | `8604.7` |
| **Avg Retrieval Rounds** | `1.45` |

## 2. Failure Breakdown

- Zero failed trials across all tasks!
