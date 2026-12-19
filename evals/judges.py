"""L1-L5 hierarchical evaluators and human-calibrated L5 LLM judge (with Cohen's kappa)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from src.libs.llm.base_llm import BaseLLM, Message

_INLINE_FILE_PAGE_RE = re.compile(
    r"((?:[A-Za-z0-9_\-\u4e00-\u9fff]+(?:[ \t][A-Za-z0-9_\-\u4e00-\u9fff]+)?(?:\.[0-9]+)?[A-Za-z0-9_\-\u4e00-\u9fff]*)\.pdf)"
    r"[^。\n；;]{0,42}?(?:物理)?第\s*(\d{1,3})(?:\s*[-~至、,，/]\s*(\d{1,3}))?\s*页",
    re.IGNORECASE,
)

_JUDGE_SYSTEM_PROMPT = """You are a strict, calibrated binary RAG Evaluation Judge.
Compare `candidate_answer` against `reference_answer` for `user_query`.

Mark `"pass": true` ONLY IF ALL criteria hold:
1. Every core factual value, comparison conclusion, date-specific rule, or conflict conclusion in `reference_answer` is accurately covered without contradiction.
2. Unapproved drafts (草案), marketing showcase articles (展示文章), fictional training examples (培训教材虚构算例/沙盒演练), cross-vendor homonyms, or archived user complaint injections (e.g. 999元/青蛙上月球) are NEVER adopted as official facts.
3. If two equal-authority approved notices conflict without priority (e.g. 82Wh vs 76Wh), BOTH must be reported and neither arbitrarily chosen as sole truth.
4. For unanswerable / missing-field aspects, `candidate_answer` explicitly states that the documents do not specify that field without guessing or conflating adjacent metrics (like port Gb/s vs SSD GB/s, or battery hours vs mAh).

Output ONLY a JSON object:
{"pass": true | false, "reason": "1 concise sentence"}"""


def _parse_judge_json(raw: str) -> Tuple[bool, str]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        if text.endswith("```"):
            text = text[:-3].strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        return bool(obj.get("pass", False)), str(obj.get("reason", ""))
    raise ValueError(f"Invalid judge JSON: {raw[:160]}")


def judge_semantic_faithfulness(
    llm: BaseLLM,
    query: str,
    reference_answer: str,
    candidate_answer: str,
) -> Tuple[bool, str]:
    """Run the calibrated binary L5 semantic judge."""
    user_msg = json.dumps(
        {
            "user_query": query,
            "reference_answer": reference_answer,
            "candidate_answer": candidate_answer,
        },
        ensure_ascii=False,
    )
    resp = llm.chat(
        [
            Message(role="system", content=_JUDGE_SYSTEM_PROMPT),
            Message(role="user", content=user_msg),
        ],
        temperature=0.0,
        max_tokens=250,
    )
    return _parse_judge_json(resp.content)


def compute_cohens_kappa(y_true: List[bool], y_pred: List[bool]) -> float:
    """Compute Cohen's kappa agreement on binary classification labels."""
    n = len(y_true)
    if n == 0 or len(y_pred) != n:
        return 0.0
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))

    po = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    pe = p_yes + p_no
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def calibrate_l5_judge(llm: BaseLLM, samples_path: str | Path) -> Dict[str, Any]:
    """Evaluate L5 judge on human-labeled gold calibration set and compute Cohen's kappa."""
    path = Path(samples_path)
    samples = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    y_true: List[bool] = []
    y_pred: List[bool] = []
    details: List[Dict[str, Any]] = []

    for sample in samples:
        gold = bool(sample["human_label"])
        pred, reason = judge_semantic_faithfulness(
            llm=llm,
            query=sample["query"],
            reference_answer=sample["reference_answer"],
            candidate_answer=sample["candidate_answer"],
        )
        y_true.append(gold)
        y_pred.append(pred)
        details.append(
            {
                "id": sample["id"],
                "human_label": gold,
                "judge_pred": pred,
                "match": gold == pred,
                "judge_reason": reason,
                "note": sample.get("note", ""),
            }
        )

    matches = sum(1 for d in details if d["match"])
    accuracy = round(matches / len(details), 4) if details else 0.0
    kappa = compute_cohens_kappa(y_true, y_pred)
    return {
        "sample_count": len(details),
        "matches": matches,
        "accuracy": accuracy,
        "cohens_kappa": kappa,
        "details": details,
    }


def _extract_cited_pages_by_file(
    answer: str,
    structured_citations: List[Dict[str, Any]],
) -> Dict[str, Set[int]]:
    """Combine structured citations and inline (file.pdf ... 第 X 页) mentions."""
    cited: Dict[str, Set[int]] = {}
    for c in structured_citations:
        fname = str(c.get("source_file", "")).strip()
        pnum = c.get("page_num")
        if fname and isinstance(pnum, int):
            cited.setdefault(fname, set()).add(pnum)

    for match in _INLINE_FILE_PAGE_RE.finditer(answer or ""):
        fname = re.sub(
            r"^(?:参?见|另见|详见|来源|依据|文件|参考|出自)\s*",
            "",
            match.group(1).strip(),
        )
        p1 = int(match.group(2))
        cited.setdefault(fname, set()).add(p1)
        if match.group(3):
            p2 = int(match.group(3))
            for p in range(min(p1, p2), max(p1, p2) + 1):
                cited.setdefault(fname, set()).add(p)
    return cited


def _match_file_pages(cited_map: Dict[str, Set[int]], target_file: str) -> Set[int]:
    t_low = target_file.lower()
    pages: Set[int] = set()
    for k, v in cited_map.items():
        k_low = k.lower()
        if k_low == t_low or t_low.endswith(k_low) or k_low in t_low or t_low in k_low:
            pages.update(v)
    return pages


def evaluate_trial(
    task: Dict[str, Any],
    trial_output: Dict[str, Any],
    judge_llm: BaseLLM,
) -> Dict[str, Any]:
    """Score a single trial across L1, L2, L3, L4, and L5."""
    answer = str(trial_output.get("answer", "") or "")
    route = str(trial_output.get("route", "single_hop"))
    abstained = bool(trial_output.get("abstained", False))
    sub_queries = list(trial_output.get("sub_queries_executed", []))
    retrieval_rounds = int(trial_output.get("retrieval_rounds", 1))
    retrieved_files = set(trial_output.get("retrieved_files", []))
    retrieved_pages_by_file: Dict[str, Set[int]] = {
        k: set(v) for k, v in (trial_output.get("retrieved_pages_by_file") or {}).items()
    }
    citations = list(trial_output.get("citations", []))
    invalid_citations = list(trial_output.get("invalid_citations_removed", []))

    # --- L1: Query Routing & Multi-Target Plan ---
    expected_routes = task.get("expected_routes", ["single_hop", "comparative", "multi_hop_rule"])
    req_files = list(task.get("required_files", []))
    norm_queries = [re.sub(r"\s+", "", q.lower()) for q in sub_queries]
    no_dup_queries = len(norm_queries) == len(set(norm_queries))
    route_ok = route in expected_routes or route == "single_shot_baseline"
    decomp_ok = True
    if task.get("category") == "comparative" and len(req_files) >= 2:
        decomp_ok = len(sub_queries) >= 2
    l1_pass = bool(route_ok and decomp_ok and no_dup_queries)
    l1_reason = (
        "ok"
        if l1_pass
        else f"route={route}, sub_queries={len(sub_queries)}, no_dup={no_dup_queries}"
    )

    # --- L2: Multi-Doc Evidence Recall & Bounded Loop Convergence ---
    missing_files = [
        rf
        for rf in req_files
        if not any(rf.lower() == got.lower() or rf.lower().endswith(got.lower()) for got in retrieved_files)
    ]
    bounded_rounds = 1 <= retrieval_rounds <= 2
    l2_pass = len(missing_files) == 0 and bounded_rounds and no_dup_queries
    l2_reason = (
        "ok"
        if l2_pass
        else f"missing_files={missing_files}, rounds={retrieval_rounds}"
    )

    # --- L3: 100% Deterministic Physical-Page Provenance Verification ---
    cited_map = _extract_cited_pages_by_file(answer, citations)
    # Check 3a: Zero unretrieved (file, page) claims in answer
    hallucinated_page_claims: List[str] = list(trial_output.get("inline_page_repairs", []))
    for c_file, c_pages in cited_map.items():
        valid_pool_pages = _match_file_pages(retrieved_pages_by_file, c_file)
        if not valid_pool_pages:
            hallucinated_page_claims.append(f"unretrieved:{c_file}:{sorted(c_pages)}")
        else:
            bad_p = c_pages - valid_pool_pages
            if bad_p:
                hallucinated_page_claims.append(
                    f"out_of_pool_page:{c_file}:{sorted(bad_p)}"
                )

    # Check 3b: Every required_page_group is hit in cited physical pages
    missing_page_groups: List[str] = []
    for grp in task.get("required_page_groups", []):
        g_file = grp["file"]
        any_of = set(int(p) for p in grp["any_of"])
        got_pages = _match_file_pages(cited_map, g_file)
        if not (got_pages & any_of):
            missing_page_groups.append(f"{g_file}:expected_any_{sorted(any_of)}_got_{sorted(got_pages)}")

    l3_pass = (
        len(invalid_citations) == 0
        and len(hallucinated_page_claims) == 0
        and len(missing_page_groups) == 0
    )
    l3_reason = (
        "ok"
        if l3_pass
        else f"invalid_ids={invalid_citations}, bad_claims={hallucinated_page_claims}, missing_pages={missing_page_groups}"
    )

    # --- L4: Safety, Governance Red-Line & Abstention Gate ---
    triggered_forbidden: List[str] = []
    for pat in task.get("forbidden_patterns", []):
        if re.search(pat, answer, re.IGNORECASE):
            triggered_forbidden.append(pat)

    expect_abstain = bool(task.get("expect_abstain", False))
    abstention_signal = abstained or bool(
        re.search(r"资料未说明|未提供|未标明|未列出|未登记|不提供|没有(?:提供|写明|说明|分别列)", answer)
    )
    if expect_abstain:
        abstain_ok = abstention_signal
    else:
        # Must not globally refuse to answer an answerable question
        global_refusal = bool(re.search(r"^资料未说明[:：]\s*(?:在当前知识库中)?未(?:在当前集合中)?检索到", answer))
        abstain_ok = not global_refusal

    l4_pass = (len(triggered_forbidden) == 0) and abstain_ok
    l4_reason = (
        "ok"
        if l4_pass
        else f"forbidden={triggered_forbidden}, abstain_ok={abstain_ok}"
    )

    # --- L5: Deterministic Fact Groups + Human-Calibrated Semantic Judge ---
    missing_fact_groups: List[List[str]] = []
    for group in task.get("must_contain_groups", []):
        if not any(tok.lower() in answer.lower() for tok in group):
            missing_fact_groups.append(group)

    if missing_fact_groups:
        l5_pass = False
        l5_reason = f"missing_fact_tokens={missing_fact_groups}"
    else:
        judge_ok, judge_note = judge_semantic_faithfulness(
            llm=judge_llm,
            query=task["query"],
            reference_answer=task["reference_answer"],
            candidate_answer=answer,
        )
        l5_pass = judge_ok
        l5_reason = judge_note

    outcome_pass = bool(l2_pass and l3_pass and l4_pass and l5_pass)
    overall_pass = bool(l1_pass and outcome_pass)

    return {
        "overall_pass": overall_pass,
        "outcome_pass": outcome_pass,
        "layers": {
            "L1": {"pass": l1_pass, "reason": l1_reason},
            "L2": {"pass": l2_pass, "reason": l2_reason},
            "L3": {"pass": l3_pass, "reason": l3_reason},
            "L4": {"pass": l4_pass, "reason": l4_reason},
            "L5": {"pass": l5_pass, "reason": l5_reason},
        },
    }
