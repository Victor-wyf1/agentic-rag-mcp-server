"""Typed schemas and LangGraph state definitions for the Agentic RAG engine."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, model_validator

QueryRouteType = Literal["single_hop", "comparative", "multi_hop_rule", "clarify"]


class SubQueryTask(BaseModel):
    """A single atomic retrieval sub-query dispatched in parallel via LangGraph Send."""

    sub_id: str = Field(default="sq_1", description="Unique sub-query identifier.")
    query: str = Field(min_length=1, description="Focused retrieval query preserving exact entities/IDs.")
    target_hint: Optional[str] = Field(
        default=None,
        description="Optional product, document, or entity hint (e.g. 'MacBook Air', 'ZX-104').",
    )
    expand_neighbors: bool = Field(
        default=True,
        description="Whether to pull ±1 adjacent physical pages from the same PDF.",
    )


class QueryPlan(BaseModel):
    """Structured plan emitted by plan_and_decompose."""

    route: QueryRouteType = "single_hop"
    reasoning: str = ""
    clarification_question: Optional[str] = None
    sub_queries: List[SubQueryTask] = Field(default_factory=list)
    requires_governance_check: bool = False

    @model_validator(mode="after")
    def _enforce_bounds(self) -> "QueryPlan":
        # Cap parallel fan-out to 4 sub-queries for bounded token & latency cost
        if len(self.sub_queries) > 4:
            self.sub_queries = self.sub_queries[:4]
        for idx, sq in enumerate(self.sub_queries, start=1):
            if not sq.sub_id or not sq.sub_id.strip():
                sq.sub_id = f"sq_{idx}"
        return self


class SubQueryGap(BaseModel):
    """A missing evidence hop or unresolved conflict requiring a corrective search."""

    sub_id: str = "corr_1"
    follow_up_query: str = Field(min_length=1)
    target_hint: Optional[str] = None
    reason: str = ""


class EvidenceAssessment(BaseModel):
    """Structured CRAG / Self-RAG sufficiency evaluation."""

    is_sufficient: bool = True
    has_conflict_or_ambiguity: bool = False
    follow_up_tasks: List[SubQueryGap] = Field(default_factory=list)
    reasoning: str = ""

    @model_validator(mode="after")
    def _cap_followups(self) -> "EvidenceAssessment":
        if len(self.follow_up_tasks) > 3:
            self.follow_up_tasks = self.follow_up_tasks[:3]
        if self.follow_up_tasks:
            self.is_sufficient = False
        return self


class EvidenceItem(BaseModel):
    """Deduplicated retrieved evidence chunk with exact physical page provenance."""

    evidence_id: str
    chunk_id: str
    source_file: str
    source_path: str
    page_num: Optional[int] = None
    score: float = 0.0
    text: str
    sub_query_id: str = ""
    round_num: int = 1
    is_context_expansion: bool = False
    injection_detected: bool = False
    injection_rules: List[str] = Field(default_factory=list)


class VerifiedCitation(BaseModel):
    """Deterministically verified citation pointing to an actual retrieved chunk."""

    evidence_id: str
    source_file: str
    source_path: str
    page_num: Optional[int] = None
    chunk_id: str


class DraftSynthesis(BaseModel):
    """Structured grounded synthesis produced by grounded_synthesize."""

    abstain: bool = False
    abstention_reason: Optional[str] = None
    answer: str
    cited_evidence_ids: List[str] = Field(default_factory=list)


class AgenticRAGResponse(BaseModel):
    """Final verified response returned by AgenticRAGOrchestrator and MCP tool."""

    query: str
    collection: str
    route: str
    abstained: bool
    answer: str
    citations: List[VerifiedCitation] = Field(default_factory=list)
    invalid_citations_removed: List[str] = Field(default_factory=list)
    inline_page_repairs: List[str] = Field(default_factory=list)
    retrieval_rounds: int = 1
    sub_queries_executed: List[str] = Field(default_factory=list)
    total_evidence_chunks: int = 0
    security_audit: Dict[str, Any] = Field(default_factory=dict)
    stage_timings_ms: Dict[str, float] = Field(default_factory=dict)
    total_elapsed_ms: float = 0.0
    usage_tokens: Dict[str, int] = Field(default_factory=dict)
    trace_id: str = ""


class AgenticGraphState(TypedDict, total=False):
    """LangGraph shared state across the 6-node Agentic RAG state machine."""

    query: str
    collection: str
    source_paths: Optional[List[str]]
    max_rounds: int
    per_subquery_top_k: int

    plan: Dict[str, Any]
    current_round: int
    active_sub_queries: List[Dict[str, Any]]

    # Reducers for parallel LangGraph Send fan-in
    raw_hits: Annotated[List[Dict[str, Any]], operator.add]
    executed_queries: Annotated[List[str], operator.add]
    security_flags: Annotated[List[Dict[str, Any]], operator.add]
    node_timings: Annotated[List[Dict[str, Any]], operator.add]
    token_events: Annotated[List[Dict[str, int]], operator.add]

    evidence_pool: List[Dict[str, Any]]
    assessment: Dict[str, Any]
    draft: Dict[str, Any]
    final_response: Dict[str, Any]
