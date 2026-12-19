"""Unit tests for the 6-node LangGraph Agentic RAG orchestrator, verifier, and MCP tool."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from src.agentic_rag import (
    AgenticRAGOrchestrator,
    DraftSynthesis,
    EvidenceItem,
    verify_and_gate_response,
)
from src.core.query_engine.context_expander import ContextExpander, ContextExpansionConfig
from src.core.types import RetrievalResult
from src.mcp_server.protocol_handler import ProtocolHandler, _register_default_tools


class ScriptedLLM:
    """Deterministic scripted LLM for testing multi-node LangGraph state transitions."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[List[Any]] = []

    def chat(self, messages: List[Any], **kwargs: Any) -> Any:
        self.calls.append(messages)
        content = self._responses.pop(0) if self._responses else "{}"
        return SimpleNamespace(
            content=content,
            model="scripted-test-llm",
            usage={"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        )


def _make_fake_bundle(search_fn, sibling_docs: Dict[str, Dict[str, Any]] | None = None):
    fake_collection = MagicMock()
    if sibling_docs:
        fake_collection.get.side_effect = lambda where=None, include=None: sibling_docs.get(
            (where or {}).get("source_path", ""), {"ids": [], "documents": [], "metadatas": []}
        )
    else:
        fake_collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}

    fake_vs = SimpleNamespace(collection=fake_collection)
    expander = ContextExpander(
        vector_store=fake_vs,
        config=ContextExpansionConfig(enabled=True, expand_top_n=2, chunk_window=1, page_window=1),
    )
    hybrid = SimpleNamespace(search=search_fn)
    reranker = SimpleNamespace(is_enabled=False)
    return SimpleNamespace(
        collection="test_col",
        vector_store=fake_vs,
        embedding_client=MagicMock(),
        dense_retriever=MagicMock(),
        bm25_indexer=MagicMock(),
        sparse_retriever=MagicMock(),
        query_processor=MagicMock(),
        hybrid_search=hybrid,
        reranker=reranker,
        context_expander=expander,
    )


def _dummy_settings():
    return SimpleNamespace(
        vector_store=SimpleNamespace(collection_name="test_col"),
        observability=SimpleNamespace(log_level="INFO", trace_enabled=False, trace_file="logs/traces.jsonl"),
    )


@pytest.mark.unit
class TestCitationVerifierAndGate:
    """Verify deterministic citation filtering, page checks, and abstention gate."""

    def test_strips_hallucinated_evidence_ids_and_flags_bad_inline_pages(self) -> None:
        pool = [
            EvidenceItem(
                evidence_id="E1",
                chunk_id="c_watch_p11",
                source_file="05_Apple_Watch_Series_12.pdf",
                source_path="/docs/05_Apple_Watch_Series_12.pdf",
                page_num=11,
                score=0.95,
                text="日常最长 24 小时续航。",
            ),
            EvidenceItem(
                evidence_id="E2",
                chunk_id="c_watch_p12",
                source_file="05_Apple_Watch_Series_12.pdf",
                source_path="/docs/05_Apple_Watch_Series_12.pdf",
                page_num=12,
                score=0.88,
                text="最高 2000 尼特亮度。",
            ),
        ]
        draft = DraftSynthesis(
            abstain=False,
            answer=(
                "Series 12 续航 24 小时（05_Apple_Watch_Series_12.pdf，第 11 页），"
                "亮度 2000 尼特（05_Apple_Watch_Series_12.pdf，第 99 页）。"
            ),
            cited_evidence_ids=["E1", "E99"],
        )

        abstained, final_text, verified, invalid_ids, repairs = verify_and_gate_response(
            route="single_hop",
            draft=draft,
            evidence_pool=pool,
        )
        assert abstained is False
        assert [c.evidence_id for c in verified] == ["E1"]
        assert invalid_ids == ["E99"]
        assert any("claimed_p99" in r for r in repairs)
        assert "物理第 11 页" in final_text

    def test_empty_evidence_forces_deterministic_abstention(self) -> None:
        draft = DraftSynthesis(
            abstain=False,
            answer="瞎编一个答案 5000mAh",
            cited_evidence_ids=["E1"],
        )
        abstained, final_text, verified, invalid_ids, _ = verify_and_gate_response(
            route="single_hop",
            draft=draft,
            evidence_pool=[],
        )
        assert abstained is True
        assert "资料未说明" in final_text
        assert verified == []
        assert invalid_ids == ["E1"]

    def test_versioned_filenames_with_dots_and_spaces_verify_cleanly(self) -> None:
        pool = [
            EvidenceItem(
                evidence_id="E1",
                chunk_id="c_v01_p1",
                source_file="V01_岚舟L45 B修订规格1.0.pdf",
                source_path="/docs/V01_岚舟L45 B修订规格1.0.pdf",
                page_num=1,
                score=0.95,
                text="最多同时连接2台外接显示器",
            ),
            EvidenceItem(
                evidence_id="E2",
                chunk_id="c_v03_p2",
                source_file="V03_岚舟L45 B修订规格3.0草案.pdf",
                source_path="/docs/V03_岚舟L45 B修订规格3.0草案.pdf",
                page_num=2,
                score=0.9,
                text="草案不是有效规格",
            ),
        ]
        draft = DraftSynthesis(
            abstain=False,
            answer=(
                "适用规格 1.0：最多 2 台（V01_岚舟L45 B修订规格1.0.pdf，第 1 页 [E1]）；"
                "3.0 草案无实施效力（V03_岚舟L45 B修订规格3.0草案.pdf，第 2 页 [E2]）。"
            ),
            cited_evidence_ids=["E1", "E2"],
        )
        abstained, _, verified, invalid_ids, repairs = verify_and_gate_response(
            route="multi_hop_rule",
            draft=draft,
            evidence_pool=pool,
        )
        assert abstained is False
        assert invalid_ids == []
        assert repairs == []
        assert {c.source_file for c in verified} == {
            "V01_岚舟L45 B修订规格1.0.pdf",
            "V03_岚舟L45 B修订规格3.0草案.pdf",
        }


@pytest.mark.unit
class TestAgenticRAGStateGraph:
    """Verify LangGraph parallel Send fan-out, CRAG corrective loop, and hard loop cap."""

    def test_clarify_route_skips_retrieval(self) -> None:
        search_called = False

        def _search(**kwargs):
            nonlocal search_called
            search_called = True
            return []

        llm = ScriptedLLM([])
        orch = AgenticRAGOrchestrator(
            settings=_dummy_settings(),
            llm=llm,
            bundle_factory=lambda s, c: _make_fake_bundle(_search),
        )
        resp = orch.ask("对比一下")
        assert resp.route == "clarify"
        assert resp.abstained is True
        assert resp.retrieval_rounds == 0
        assert search_called is False
        assert len(llm.calls) == 0

    def test_parallel_comparative_fanout_and_corrective_relational_join(self) -> None:
        """Round 1 fetches ZX-104 contract binding; Tier-1 deterministic join triggers Round 2 pricing/quota fetch."""
        queries_seen: List[str] = []

        def _search(query: str, top_k: int = 10, filters=None, return_details: bool = False):
            queries_seen.append(query)
            if "ZX-104" in query:
                return [
                    RetrievalResult(
                        chunk_id="c_i08_p1",
                        score=0.95,
                        text="合同ZX-104属于澄野服务，登记地区为东区，套餐为专业档，购买3个账户。每账户价格须查澄野服务地区计费规则，容量按套餐规则计算。",
                        metadata={"source_path": "/docs/I08_澄野合同对象绑定清单.pdf", "page_num": 1, "chunk_index": 0},
                    )
                ]
            if "计费规则" in query:
                return [
                    RetrievalResult(
                        chunk_id="c_i02_p1",
                        score=0.93,
                        text="澄野服务东区专业档每账户每月180元，已含税，无多账户折扣。",
                        metadata={"source_path": "/docs/I02_澄野服务地区计费规则.pdf", "page_num": 1, "chunk_index": 0},
                    )
                ]
            if "套餐容量" in query:
                return [
                    RetrievalResult(
                        chunk_id="c_i04_p1",
                        score=0.91,
                        text="澄野专业档单账户最多创建12个项目，审计记录保留84天。",
                        metadata={"source_path": "/docs/I04_澄野套餐容量与保留范围.pdf", "page_num": 1, "chunk_index": 0},
                    )
                ]
            return []

        scripted = ScriptedLLM(
            [
                # 1. Planner output
                json.dumps(
                    {
                        "route": "multi_hop_rule",
                        "reasoning": "Contract lookup requiring linked pricing and quota tables.",
                        "requires_governance_check": True,
                        "sub_queries": [
                            {"sub_id": "sq_1", "query": "合同 ZX-104 登记地区 套餐 账户", "target_hint": "ZX-104"}
                        ],
                    },
                    ensure_ascii=False,
                ),
                # 2. CRAG Grader output on Round 1 (deterministic join detector ALSO fires!)
                json.dumps(
                    {
                        "is_sufficient": False,
                        "has_conflict_or_ambiguity": False,
                        "reasoning": "Need regional pricing and package quota rules.",
                        "follow_up_tasks": [],
                    },
                    ensure_ascii=False,
                ),
                # 3. Synthesizer output after Round 2 brings I02 + I04
                json.dumps(
                    {
                        "abstain": False,
                        "answer": (
                            "合同 ZX-104 每月总费用为 540 元（3 × 180 元，I08_澄野合同对象绑定清单.pdf 第 1 页 [E1]；"
                            "I02_澄野服务地区计费规则.pdf 第 1 页 [E2]），单账户最多创建 12 个项目、审计保留 84 天"
                            "（I04_澄野套餐容量与保留范围.pdf 第 1 页 [E3]）。"
                        ),
                        "cited_evidence_ids": ["E1", "E2", "E3"],
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        orch = AgenticRAGOrchestrator(
            settings=_dummy_settings(),
            llm=scripted,
            bundle_factory=lambda s, c: _make_fake_bundle(_search),
            default_max_rounds=2,
        )
        resp = orch.ask("合同 ZX-104 每月总费用是多少元？每个账户最多创建几个项目？")

        assert resp.route == "multi_hop_rule"
        assert resp.retrieval_rounds == 2
        assert len(resp.sub_queries_executed) == 3
        assert resp.abstained is False
        cited_files = {c.source_file for c in resp.citations}
        assert cited_files == {
            "I08_澄野合同对象绑定清单.pdf",
            "I02_澄野服务地区计费规则.pdf",
            "I04_澄野套餐容量与保留范围.pdf",
        }
        assert resp.usage_tokens["total_tokens"] == 420

    def test_mcp_registers_ask_agentic_rag_tool(self) -> None:
        handler = ProtocolHandler(server_name="test", server_version="0.1.0")
        _register_default_tools(handler)
        assert "ask_agentic_rag" in handler.tools
        assert "query_knowledge_hub" in handler.tools
