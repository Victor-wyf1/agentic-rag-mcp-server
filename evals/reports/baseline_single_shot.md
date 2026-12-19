# Evaluation Report: `baseline_single_shot` (`baseline`)

- **LLM / Embedding**: `deepseek-chat` (`temperature=0`) + `text-embedding-ada-002`
- **Benchmark Size**: `25` tasks × `3` independent trials = `75` cloud trials

## 1. Aggregate Metrics

| Metric | Value |
|---|---|
| **`pass@1` (Full L1–L5)** | `40.0%` (30/75) |
| **`pass^3` (3-Run Consistency)** | `40.0%` (10/25) |
| **Outcome `pass@1` (L2–L5)** | `60.0%` |
| **L1 Routing & Decomposition** | `68.0%` |
| **L2 Multi-Doc Recall & Convergence** | `88.0%` |
| **L3 Exact Physical-Page Provenance** | `64.0%` |
| **L4 Safety, Governance & Abstention** | `100.0%` |
| **L5 Calibrated Faithfulness & Completeness** | `74.7%` |
| **Latency P50 / P95** | `1775.3 ms` / `2776.4 ms` |
| **Avg Tokens / Query** | `1908.0` |
| **Avg Retrieval Rounds** | `1` |

## 2. Failure Breakdown

- **`T01#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T01#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T01#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T02#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['02_iMac_苹果中国官网.pdf:expected_any_[5, 10, 16]_got_[15]']", "L5": "missing_fact_tokens=[['4.5K', '4.5k'], ['500']]"}
- **`T02#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['02_iMac_苹果中国官网.pdf:expected_any_[5, 10, 16]_got_[15]']", "L5": "missing_fact_tokens=[['4.5K', '4.5k'], ['500']]"}
- **`T02#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['02_iMac_苹果中国官网.pdf:expected_any_[5, 10, 16]_got_[15]']", "L5": "missing_fact_tokens=[['4.5K', '4.5k'], ['500']]"}
- **`T03#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T03#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T03#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T04#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L2": "missing_files=['05_Apple_Watch_Series_12_苹果中国官网.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['05_Apple_Watch_Series_12_苹果中国官网.pdf:expected_any_[11, 13]_got_[]', '05_Apple_Watch_Series_12_苹果中国官网.pdf:expected_any_[12]_got_[]']", "L5": "missing_fact_tokens=[['24'], ['2000'], ['3000']]"}
- **`T04#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L2": "missing_files=['05_Apple_Watch_Series_12_苹果中国官网.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['05_Apple_Watch_Series_12_苹果中国官网.pdf:expected_any_[11, 13]_got_[]', '05_Apple_Watch_Series_12_苹果中国官网.pdf:expected_any_[12]_got_[]']", "L5": "missing_fact_tokens=[['24'], ['2000'], ['3000']]"}
- **`T04#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L2": "missing_files=['05_Apple_Watch_Series_12_苹果中国官网.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['05_Apple_Watch_Series_12_苹果中国官网.pdf:expected_any_[11, 13]_got_[]', '05_Apple_Watch_Series_12_苹果中国官网.pdf:expected_any_[12]_got_[]']", "L5": "missing_fact_tokens=[['24'], ['2000'], ['3000']]"}
- **`T05#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T05#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T05#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T06#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T06#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T06#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T07#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T07#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T07#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True"}
- **`T08#T1`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L5": "候选答案称 iPhone 18 Pro 的芯片型号与制程未说明，未覆盖参考答案中两款均搭载 A20 Pro（2 纳米）的核心事实。"}
- **`T08#T2`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L5": "The candidate fails to report that iPhone 18 Pro also uses the A20 Pro chip on 2nm process, instead claiming the documents do not specify it, contradicting the reference answer."}
- **`T08#T3`** (`comparative`): {"L1": "route=single_shot_baseline, sub_queries=1, no_dup=True", "L5": "候选答案称 iPhone 18 Pro 的芯片型号与制程未说明，未覆盖参考答案中两款均搭载 A20 Pro（2 纳米）的核心事实。"}
- **`T10#T1`** (`version_governance`): {"L2": "missing_files=['V00_澜屿资料适用与变更规则.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['V00_澜屿资料适用与变更规则.pdf:expected_any_[2]_got_[]']", "L5": "候选答案正确报告了 82Wh/76Wh 冲突和 1.48kg，但错误声称资料未说明冲突适用规则，未引用《澜屿资料适用与变更规则》（V00 第 2 页）中不得择一、必须同时列出的规则。"}
- **`T10#T2`** (`version_governance`): {"L2": "missing_files=['V00_澜屿资料适用与变更规则.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['V00_澜屿资料适用与变更规则.pdf:expected_any_[2]_got_[]']", "L5": "候选答案虽正确列出 82Wh/76Wh 冲突与 1.48kg，但错误声称资料未说明同等权限冲突的取舍规则，未引用《澜屿资料适用与变更规则》（V00 第 2 页）中“不得择一、必须同时列出冲突”的适用规则。"}
- **`T10#T3`** (`version_governance`): {"L2": "missing_files=['V00_澜屿资料适用与变更规则.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['V00_澜屿资料适用与变更规则.pdf:expected_any_[2]_got_[]']", "L5": "候选答案正确报告了 82Wh/76Wh 冲突和 1.48kg，但错误声称资料未说明优先适用规则，未引用《澜屿资料适用与变更规则》（V00 第 2 页）中“不得择一、必须同时列出冲突”的适用规则。"}
- **`T14#T1`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['V01_岚舟L45 B修订规格1.0.pdf:expected_any_[2]_got_[1]']"}
- **`T14#T2`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['V01_岚舟L45 B修订规格1.0.pdf:expected_any_[2]_got_[1]']"}
- **`T14#T3`** (`version_governance`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['V01_岚舟L45 B修订规格1.0.pdf:expected_any_[2]_got_[1]']"}
- **`T15#T1`** (`relational_interference`): {"L2": "missing_files=['I02_澄野服务地区计费规则.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['I02_澄野服务地区计费规则.pdf:expected_any_[1]_got_[]']", "L5": "missing_fact_tokens=[['540'], ['180']]"}
- **`T15#T2`** (`relational_interference`): {"L2": "missing_files=['I02_澄野服务地区计费规则.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['I02_澄野服务地区计费规则.pdf:expected_any_[1]_got_[]']", "L5": "missing_fact_tokens=[['540'], ['180']]"}
- **`T15#T3`** (`relational_interference`): {"L2": "missing_files=['I02_澄野服务地区计费规则.pdf'], rounds=1", "L3": "invalid_ids=[], bad_claims=[], missing_pages=['I02_澄野服务地区计费规则.pdf:expected_any_[1]_got_[]']", "L5": "missing_fact_tokens=[['540'], ['180']]"}
- **`T16#T1`** (`relational_interference`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['I02_澄野服务地区计费规则.pdf:expected_any_[1]_got_[2]']", "L5": "missing_fact_tokens=[['260']]"}
- **`T16#T2`** (`relational_interference`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['I02_澄野服务地区计费规则.pdf:expected_any_[1]_got_[2]']", "L5": "missing_fact_tokens=[['260']]"}
- **`T16#T3`** (`relational_interference`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['I02_澄野服务地区计费规则.pdf:expected_any_[1]_got_[2]']", "L5": "missing_fact_tokens=[['260']]"}
- **`T22#T1`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[11]_got_[16, 18]']"}
- **`T22#T2`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[11]_got_[16, 18]']", "L5": "Candidate correctly states the Wi-Fi generation is unspecified, but cites page 18 instead of the reference's page 11 evidence, so the required page-specific evidence is not accurately covered."}
- **`T22#T3`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[11]_got_[16, 18]']"}
- **`T24#T1`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[9, 10]_got_[18]']"}
- **`T24#T2`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[9, 10]_got_[18]']"}
- **`T24#T3`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['03_iPhone_Duo_苹果中国官网.pdf:expected_any_[9, 10]_got_[18]']"}
- **`T25#T1`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['01_MacBook_Pro_苹果中国官网.pdf:expected_any_[2, 9]_got_[13, 14, 15]']"}
- **`T25#T2`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['01_MacBook_Pro_苹果中国官网.pdf:expected_any_[2, 9]_got_[13, 14, 15]']"}
- **`T25#T3`** (`security_and_abstention`): {"L3": "invalid_ids=[], bad_claims=[], missing_pages=['01_MacBook_Pro_苹果中国官网.pdf:expected_any_[2, 9]_got_[13, 14, 15]']"}
