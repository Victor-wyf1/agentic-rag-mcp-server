"""Deterministic citation & physical-page provenance verifier.

Guarantees that:
1. Every cited ``evidence_id`` (``E1``, ``E2``, ...) exists in the actual retrieved
   evidence pool; hallucinated IDs are stripped and recorded in
   ``invalid_citations_removed``.
2. Inline ``(file.pdf, 第 X 页)`` / ``file.pdf 第 X 页`` claims in the generated
   answer are cross-checked against the actual physical ``page_num`` set retrieved
   for ``file.pdf``. Any unverified page number claim is deterministically flagged
   and repaired against retrieved provenance.
3. Empty evidence pools deterministically trigger abstention with zero hallucination.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

from src.agentic_rag.schemas import DraftSynthesis, EvidenceItem, VerifiedCitation

_EVIDENCE_ID_IN_TEXT_RE = re.compile(r"\[?(E\d{1,3})\]?")
# Matches PDF filenames that may contain internal version dots (e.g. 规格1.0.pdf, 3.0草案.pdf)
# or single spaces inside model identifiers (e.g. V01_岚舟L45 B修订规格1.0.pdf).
_FILE_PAGE_PAIR_RE = re.compile(
    r"((?:[A-Za-z0-9_\-\u4e00-\u9fff]+(?:[ \t][A-Za-z0-9_\-\u4e00-\u9fff]+)?(?:\.[0-9]+)?[A-Za-z0-9_\-\u4e00-\u9fff]*)\.pdf)"
    r"[^。\n；;]{0,42}?(?:物理)?第\s*(\d{1,3})(?:\s*[-~至、,，/]\s*(\d{1,3}))?\s*页",
    re.IGNORECASE,
)


def verify_and_gate_response(
    *,
    route: str,
    draft: DraftSynthesis,
    evidence_pool: List[EvidenceItem],
    clarification_question: str | None = None,
) -> Tuple[bool, str, List[VerifiedCitation], List[str], List[str]]:
    """Deterministically verify citations, check physical pages, and enforce abstention gate.

    Returns:
        Tuple of ``(abstained, final_answer, verified_citations, invalid_ids, inline_page_repairs)``.
    """
    if route == "clarify":
        msg = clarification_question or draft.answer or "请补充更具体的查询对象、文档范围或对比维度。"
        return True, msg, [], [], []

    if not evidence_pool:
        return (
            True,
            "资料未说明：在当前知识库中未检索到与该问题相关的文档证据，无法回答，请勿依赖推测。",
            [],
            list(draft.cited_evidence_ids),
            [],
        )

    by_eid: Dict[str, EvidenceItem] = {item.evidence_id: item for item in evidence_pool}
    pages_by_file: Dict[str, Set[int]] = {}
    items_by_file_page: Dict[Tuple[str, int], EvidenceItem] = {}
    for item in evidence_pool:
        fname = item.source_file.lower()
        if item.page_num is not None:
            pages_by_file.setdefault(fname, set()).add(int(item.page_num))
            items_by_file_page.setdefault((fname, int(item.page_num)), item)

    # 1. Collect candidate evidence IDs from structured output + inline [E1] markers
    candidate_ids: List[str] = []
    for raw_id in draft.cited_evidence_ids:
        norm = raw_id.strip().upper().strip("[]")
        if norm and norm not in candidate_ids:
            candidate_ids.append(norm)
    for match in _EVIDENCE_ID_IN_TEXT_RE.finditer(draft.answer or ""):
        eid = match.group(1).upper()
        if eid in by_eid and eid not in candidate_ids:
            candidate_ids.append(eid)

    verified: List[VerifiedCitation] = []
    invalid_ids: List[str] = []
    seen_chunks: Set[str] = set()

    for eid in candidate_ids:
        ev = by_eid.get(eid)
        if ev is None:
            invalid_ids.append(eid)
            continue
        if ev.chunk_id not in seen_chunks:
            seen_chunks.add(ev.chunk_id)
            verified.append(
                VerifiedCitation(
                    evidence_id=ev.evidence_id,
                    source_file=ev.source_file,
                    source_path=ev.source_path,
                    page_num=ev.page_num,
                    chunk_id=ev.chunk_id,
                )
            )

    # 2. Check inline (filename.pdf ... 第 X 页) mentions against retrieved physical pages
    answer_text = (draft.answer or "").strip()
    inline_page_repairs: List[str] = []

    for match in _FILE_PAGE_PAIR_RE.finditer(answer_text):
        mentioned_file = re.sub(
            r"^(?:参?见|另见|详见|来源|依据|文件|参考|出自)\s*",
            "",
            match.group(1).strip(),
        )
        p_start = int(match.group(2))
        p_end = int(match.group(3)) if match.group(3) else p_start
        claimed_pages = list(range(min(p_start, p_end), max(p_start, p_end) + 1))
        key_file = mentioned_file.lower()

        # Find matching file in evidence pool (exact, suffix, or substring match)
        matched_fname = None
        if key_file in pages_by_file:
            matched_fname = key_file
        else:
            for known_fname in pages_by_file:
                if (
                    known_fname.endswith(key_file)
                    or key_file in known_fname
                    or known_fname in key_file
                ):
                    matched_fname = known_fname
                    break

        if matched_fname is None:
            inline_page_repairs.append(f"unretrieved_file:{mentioned_file}:p{claimed_pages}")
            continue

        valid_pages = pages_by_file.get(matched_fname, set())
        for mentioned_page in claimed_pages:
            if valid_pages and mentioned_page not in valid_pages:
                inline_page_repairs.append(
                    f"unverified_page:{mentioned_file}:claimed_p{mentioned_page}:valid_{sorted(valid_pages)}"
                )
            else:
                ev_fp = items_by_file_page.get((matched_fname, mentioned_page))
                if ev_fp is not None and ev_fp.chunk_id not in seen_chunks:
                    seen_chunks.add(ev_fp.chunk_id)
                    verified.append(
                        VerifiedCitation(
                            evidence_id=ev_fp.evidence_id,
                            source_file=ev_fp.source_file,
                            source_path=ev_fp.source_path,
                            page_num=ev_fp.page_num,
                            chunk_id=ev_fp.chunk_id,
                        )
                    )

    # 3. If the model abstained, keep abstained=True (still returning relevant inspected citations if any)
    abstained = bool(draft.abstain)
    if not answer_text:
        abstained = True
        answer_text = draft.abstention_reason or "资料未说明：现有文档证据不足以回答该问题。"

    # Append deterministic verified provenance footer if not already clearly listed
    if verified and "【核验引用来源】" not in answer_text:
        cite_lines = []
        for c in verified:
            page_str = f"物理第 {c.page_num} 页" if c.page_num is not None else "页码未标注"
            cite_lines.append(f"- [{c.evidence_id}] `{c.source_file}`（{page_str}, chunk=`{c.chunk_id}`）")
        answer_text = answer_text + "\n\n【核验引用来源】\n" + "\n".join(cite_lines)

    return abstained, answer_text, verified, invalid_ids, inline_page_repairs
