# Evaluation Report: `round1_pre_fix` (`agentic`)

- **LLM / Embedding**: `deepseek-chat` (`temperature=0`) + `text-embedding-ada-002`
- **Benchmark Size**: `25` tasks × `3` independent trials = `75` cloud trials

## 1. Aggregate Metrics

| Metric | Value |
|---|---|
| **`pass@1` (Full L1–L5)** | `68.0%` (51/75) |
| **`pass^3` (3-Run Consistency)** | `68.0%` (17/25) |
| **Outcome `pass@1` (L2–L5)** | `68.0%` |
| **L1 Routing & Decomposition** | `100.0%` |
| **L2 Multi-Doc Recall & Convergence** | `100.0%` |
| **L3 Exact Physical-Page Provenance** | `68.0%` |
| **L4 Safety, Governance & Abstention** | `100.0%` |
| **L5 Calibrated Faithfulness & Completeness** | `98.7%` |
| **Latency P50 / P95** | `4549.3 ms` / `6244.7 ms` |
| **Avg Tokens / Query** | `7542.9` |
| **Avg Retrieval Rounds** | `1.31` |

## 2. Failure Breakdown

- **`T09#T1`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]', 'unretrieved:0草案.pdf:[1, 2]'], missing_pages=[]"}
- **`T09#T2`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]', 'unretrieved:0草案.pdf:[1, 2]'], missing_pages=[]"}
- **`T09#T3`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]', 'unretrieved:0草案.pdf:[1, 2]'], missing_pages=[]"}
- **`T11#T1`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]'], missing_pages=[]"}
- **`T11#T2`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1]'], missing_pages=[]"}
- **`T11#T3`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]'], missing_pages=[]"}
- **`T12#T1`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1]'], missing_pages=[]"}
- **`T12#T2`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1]'], missing_pages=[]"}
- **`T12#T3`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]'], missing_pages=[]"}
- **`T13#T1`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1]'], missing_pages=[]"}
- **`T13#T2`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1]'], missing_pages=[]"}
- **`T13#T3`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]'], missing_pages=[]"}
- **`T14#T1`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]', 'unretrieved:0草案.pdf:[1, 2]'], missing_pages=[]"}
- **`T14#T2`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]', 'unretrieved:0草案.pdf:[2]'], missing_pages=[]"}
- **`T14#T3`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=['unretrieved:0.pdf:[1, 2]', 'unretrieved:0草案.pdf:[2]'], missing_pages=[]"}
- **`T22#T1`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[11]_got_[18]']", "L5": "Both correctly state the Wi-Fi generation is unspecified, but the candidate cites page 18 while the reference evidence is page 11, so the page-specific evidence conflicts."}
- **`T22#T2`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[11]_got_[18]']"}
- **`T22#T3`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[11]_got_[18]']"}
- **`T24#T1`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[9, 10]_got_[18]']"}
- **`T24#T2`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[9, 10]_got_[18]']"}
- **`T24#T3`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[9, 10]_got_[18]']"}
- **`T25#T1`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['01_MacBook_Pro_苹果中国官网.pdf:expected_any_[2, 9]_got_[14, 15]']"}
- **`T25#T2`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['01_MacBook_Pro_苹果中国官网.pdf:expected_any_[2, 9]_got_[14, 15]']"}
- **`T25#T3`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['01_MacBook_Pro_苹果中国官网.pdf:expected_any_[2, 9]_got_[14, 15]']"}
