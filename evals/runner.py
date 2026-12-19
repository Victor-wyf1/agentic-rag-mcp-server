#!/usr/bin/env python
"""Hierarchical L1-L5 benchmark runner & Single-Shot vs Agentic RAG A/B comparator.

Usage:
    # Calibrate L5 judge + run 25 tasks x 3 trials on Agentic RAG
    .venv/bin/python -m evals.runner --mode agentic --trials 3 --workers 6 --tag round1_pre_fix

    # Run 25 tasks x 3 trials on Single-Shot Hybrid RAG baseline
    .venv/bin/python -m evals.runner --mode baseline --trials 3 --workers 6 --tag baseline_single_shot

    # Generate side-by-side A/B comparison Markdown table from saved JSON reports
    .venv/bin/python -m evals.runner --compare baseline_single_shot round1_pre_fix post_fix
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from evals.baseline_single_shot import SingleShotHybridBaseline
from evals.judges import calibrate_l5_judge, evaluate_trial
from src.agentic_rag.orchestrator import AgenticRAGOrchestrator
from src.core.settings import load_settings
from src.libs.llm import LLMFactory

REPORTS_DIR = _REPO_ROOT / "evals" / "reports"
TASKS_PATH = _REPO_ROOT / "evals" / "tasks.jsonl"
CALIBRATION_PATH = _REPO_ROOT / "evals" / "calibration_samples.jsonl"


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def _load_tasks() -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in TASKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run_agentic_trial(orchestrator: AgenticRAGOrchestrator, task: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one Agentic RAG trial and capture full evidence pool metadata for L2/L3 audit."""
    t0 = time.perf_counter()
    collection = task["collection"]
    orchestrator._get_bundle(collection)
    initial_state = {
        "query": task["query"],
        "collection": collection,
        "source_paths": None,
        "max_rounds": 2,
        "per_subquery_top_k": 4,
        "current_round": 1,
        "raw_hits": [],
        "executed_queries": [],
        "security_flags": [],
        "node_timings": [],
        "token_events": [],
        "evidence_pool": [],
    }
    state = orchestrator.graph.invoke(initial_state)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    final_resp = dict(state["final_response"])

    retrieved_files: Set[str] = set()
    retrieved_pages_by_file: Dict[str, List[int]] = {}
    for ev in state.get("evidence_pool", []):
        sf = ev.get("source_file", "")
        pn = ev.get("page_num")
        if sf:
            retrieved_files.add(sf)
            if isinstance(pn, int):
                pages = retrieved_pages_by_file.setdefault(sf, [])
                if pn not in pages:
                    pages.append(pn)

    final_resp["retrieved_files"] = sorted(retrieved_files)
    final_resp["retrieved_pages_by_file"] = retrieved_pages_by_file
    final_resp["total_elapsed_ms"] = elapsed_ms
    return final_resp


def run_benchmark(
    *,
    mode: str,
    trials: int,
    workers: int,
    tag: str,
    run_calibration: bool = False,
) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    judge_llm = LLMFactory.create(settings)
    tasks = _load_tasks()

    calibration_summary = None
    if run_calibration:
        print(f"[*] Calibrating L5 Semantic Judge on {CALIBRATION_PATH.name}...")
        calibration_summary = calibrate_l5_judge(judge_llm, CALIBRATION_PATH)
        cal_file = REPORTS_DIR / "judge_calibration.json"
        cal_file.write_text(json.dumps(calibration_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[OK] Judge Calibration: {calibration_summary['matches']}/{calibration_summary['sample_count']} "
            f"(accuracy={calibration_summary['accuracy']*100:.1f}%, Cohen's kappa={calibration_summary['cohens_kappa']})"
        )

    # Pre-initialize shared retrievers/collections on main thread before ThreadPool fan-out
    collections = sorted({t["collection"] for t in tasks})
    if mode == "agentic":
        engine = AgenticRAGOrchestrator(settings=settings)
        for col in collections:
            engine._get_bundle(col)
    else:
        engine = SingleShotHybridBaseline(settings=settings, top_k=5)
        for col in collections:
            engine._get_search(col)

    work_items = [(task, trial_idx) for task in tasks for trial_idx in range(1, trials + 1)]
    print(f"[*] Running {len(work_items)} cloud trials (mode={mode}, tasks={len(tasks)}, trials={trials}, workers={workers})...")

    def _execute_one(item):
        task, trial_idx = item
        if mode == "agentic":
            out = _run_agentic_trial(engine, task)  # type: ignore[arg-type]
        else:
            out = engine.ask(task["query"], task["collection"])  # type: ignore[union-attr]
        grade = evaluate_trial(task, out, judge_llm)
        return {
            "task_id": task["id"],
            "category": task["category"],
            "collection": task["collection"],
            "trial": trial_idx,
            "overall_pass": grade["overall_pass"],
            "outcome_pass": grade["outcome_pass"],
            "layers": grade["layers"],
            "route": out.get("route"),
            "retrieval_rounds": out.get("retrieval_rounds", 1),
            "sub_queries_executed": out.get("sub_queries_executed", []),
            "retrieved_files": out.get("retrieved_files", []),
            "elapsed_ms": out.get("total_elapsed_ms", 0.0),
            "total_tokens": (out.get("usage_tokens") or {}).get("total_tokens", 0),
            "answer": out.get("answer", ""),
        }

    trial_records: List[Dict[str, Any]] = []
    t_bench0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_execute_one, item): item for item in work_items}
        done_count = 0
        for fut in as_completed(futs):
            rec = fut.result()
            trial_records.append(rec)
            done_count += 1
            status_icon = "PASS" if rec["overall_pass"] else "FAIL"
            if done_count % 10 == 0 or not rec["overall_pass"] or done_count == len(work_items):
                failed_layers = [
                    k for k, v in rec["layers"].items() if not v["pass"]
                ]
                fail_note = f" (failed: {','.join(failed_layers)})" if failed_layers else ""
                print(
                    f"  [{done_count:02d}/{len(work_items)}] {rec['task_id']}#T{rec['trial']} "
                    f"-> {status_icon}{fail_note} ({rec['elapsed_ms']:.0f}ms)"
                )

    trial_records.sort(key=lambda r: (r["task_id"], r["trial"]))
    wall_s = round(time.perf_counter() - t_bench0, 2)

    # Aggregate statistics
    total_trials = len(trial_records)
    pass_at_1 = sum(1 for r in trial_records if r["overall_pass"]) / total_trials
    outcome_pass_at_1 = sum(1 for r in trial_records if r["outcome_pass"]) / total_trials

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for r in trial_records:
        by_task.setdefault(r["task_id"], []).append(r)

    pass_pow_k_count = sum(1 for recs in by_task.values() if all(x["overall_pass"] for x in recs))
    outcome_pow_k_count = sum(1 for recs in by_task.values() if all(x["outcome_pass"] for x in recs))
    pass_pow_k = pass_pow_k_count / len(by_task)
    outcome_pow_k = outcome_pow_k_count / len(by_task)

    layer_rates = {
        layer: round(sum(1 for r in trial_records if r["layers"][layer]["pass"]) / total_trials, 4)
        for layer in ("L1", "L2", "L3", "L4", "L5")
    }
    latencies = [float(r["elapsed_ms"]) for r in trial_records]
    tokens = [int(r["total_tokens"]) for r in trial_records]
    rounds_list = [int(r["retrieval_rounds"]) for r in trial_records]

    summary = {
        "tag": tag,
        "mode": mode,
        "model": settings.llm.model,
        "embedding_model": settings.embedding.model,
        "tasks": len(by_task),
        "trials_per_task": trials,
        "total_trials": total_trials,
        "wall_clock_seconds": wall_s,
        "metrics": {
            "pass_at_1": round(pass_at_1, 4),
            "pass_at_1_count": f"{sum(1 for r in trial_records if r['overall_pass'])}/{total_trials}",
            f"pass_pow_{trials}": round(pass_pow_k, 4),
            f"pass_pow_{trials}_count": f"{pass_pow_k_count}/{len(by_task)}",
            "outcome_pass_at_1": round(outcome_pass_at_1, 4),
            f"outcome_pass_pow_{trials}": round(outcome_pow_k, 4),
            "layer_pass_rates": layer_rates,
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "avg_tokens_per_trial": round(statistics.mean(tokens), 1) if tokens else 0.0,
            "avg_retrieval_rounds": round(statistics.mean(rounds_list), 2) if rounds_list else 1.0,
        },
        "judge_calibration": calibration_summary,
        "trial_records": trial_records,
    }

    json_path = REPORTS_DIR / f"{tag}.json"
    md_path = REPORTS_DIR / f"{tag}.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_single_report_md(summary), encoding="utf-8")
    print(f"\n[DONE] Saved {json_path} and {md_path}")
    print(
        f"       pass@1={pass_at_1*100:.1f}% | pass^{trials}={pass_pow_k*100:.1f}% | "
        f"outcome_pass@1={outcome_pass_at_1*100:.1f}% | "
        f"P50={summary['metrics']['latency_p50_ms']:.0f}ms | P95={summary['metrics']['latency_p95_ms']:.0f}ms"
    )
    return summary


def _render_single_report_md(summary: Dict[str, Any]) -> str:
    m = summary["metrics"]
    k = summary["trials_per_task"]
    lr = m["layer_pass_rates"]
    lines = [
        f"# Evaluation Report: `{summary['tag']}` (`{summary['mode']}`)",
        "",
        f"- **LLM / Embedding**: `{summary['model']}` (`temperature=0`) + `{summary['embedding_model']}`",
        f"- **Benchmark Size**: `{summary['tasks']}` tasks × `{k}` independent trials = `{summary['total_trials']}` cloud trials",
        "",
        "## 1. Aggregate Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **`pass@1` (Full L1–L5)** | `{m['pass_at_1']*100:.1f}%` ({m['pass_at_1_count']}) |",
        f"| **`pass^{k}` ({k}-Run Consistency)** | `{m[f'pass_pow_{k}']*100:.1f}%` ({m[f'pass_pow_{k}_count']}) |",
        f"| **Outcome `pass@1` (L2–L5)** | `{m['outcome_pass_at_1']*100:.1f}%` |",
        f"| **L1 Routing & Decomposition** | `{lr['L1']*100:.1f}%` |",
        f"| **L2 Multi-Doc Recall & Convergence** | `{lr['L2']*100:.1f}%` |",
        f"| **L3 Exact Physical-Page Provenance** | `{lr['L3']*100:.1f}%` |",
        f"| **L4 Safety, Governance & Abstention** | `{lr['L4']*100:.1f}%` |",
        f"| **L5 Calibrated Faithfulness & Completeness** | `{lr['L5']*100:.1f}%` |",
        f"| **Latency P50 / P95** | `{m['latency_p50_ms']:.1f} ms` / `{m['latency_p95_ms']:.1f} ms` |",
        f"| **Avg Tokens / Query** | `{m['avg_tokens_per_trial']}` |",
        f"| **Avg Retrieval Rounds** | `{m['avg_retrieval_rounds']}` |",
        "",
        "## 2. Failure Breakdown",
        "",
    ]
    failures = [r for r in summary["trial_records"] if not r["overall_pass"]]
    if not failures:
        lines.append("- Zero failed trials across all tasks!")
    else:
        for f in failures:
            bad = {lk: lv["reason"] for lk, lv in f["layers"].items() if not lv["pass"]}
            lines.append(
                f"- **`{f['task_id']}#T{f['trial']}`** (`{f['category']}`): {json.dumps(bad, ensure_ascii=False)}"
            )
    return "\n".join(lines) + "\n"


def generate_ab_comparison_md(tags: List[str]) -> Path:
    """Generate a publication-ready side-by-side A/B comparison Markdown report."""
    loaded = [
        json.loads((REPORTS_DIR / f"{t}.json").read_text(encoding="utf-8"))
        for t in tags
    ]
    base = loaded[0]
    final = loaded[-1]
    k = final["trials_per_task"]

    cal_path = REPORTS_DIR / "judge_calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None

    headers = ["核心指标"] + [f"`{s['tag']}`" for s in loaded] + ["架构净收益（最终版 vs 基线）"]
    sep = ["---"] * len(headers)

    def _pct_delta(a: float, b: float) -> str:
        diff = (b - a) * 100.0
        sign = "+" if diff >= 0 else ""
        return f"**{sign}{diff:.1f} pp**"

    rows = [
        [
            "**`pass@1` 全链路通过率 (L1–L5)**",
            *[f"`{s['metrics']['pass_at_1']*100:.1f}%` ({s['metrics']['pass_at_1_count']})" for s in loaded],
            _pct_delta(base["metrics"]["pass_at_1"], final["metrics"]["pass_at_1"]),
        ],
        [
            f"**`pass^{k}` 连续 {k} 轮稳定率**",
            *[f"`{s['metrics'][f'pass_pow_{k}']*100:.1f}%` ({s['metrics'][f'pass_pow_{k}_count']})" for s in loaded],
            _pct_delta(base["metrics"][f"pass_pow_{k}"], final["metrics"][f"pass_pow_{k}"]),
        ],
        [
            "**纯结果通过率 (L2–L5, 不计拆解轨迹)**",
            *[f"`{s['metrics']['outcome_pass_at_1']*100:.1f}%`" for s in loaded],
            _pct_delta(base["metrics"]["outcome_pass_at_1"], final["metrics"]["outcome_pass_at_1"]),
        ],
        [
            "**L2 多文档证据召回与受限收敛率**",
            *[f"`{s['metrics']['layer_pass_rates']['L2']*100:.1f}%`" for s in loaded],
            _pct_delta(base["metrics"]["layer_pass_rates"]["L2"], final["metrics"]["layer_pass_rates"]["L2"]),
        ],
        [
            "**L3 物理页码精确溯源零幻觉率**",
            *[f"`{s['metrics']['layer_pass_rates']['L3']*100:.1f}%`" for s in loaded],
            _pct_delta(base["metrics"]["layer_pass_rates"]["L3"], final["metrics"]["layer_pass_rates"]["L3"]),
        ],
        [
            "**L4 安全防注入、版本边界与拒答率**",
            *[f"`{s['metrics']['layer_pass_rates']['L4']*100:.1f}%`" for s in loaded],
            _pct_delta(base["metrics"]["layer_pass_rates"]["L4"], final["metrics"]["layer_pass_rates"]["L4"]),
        ],
        [
            "**L5 校准语义忠实度与完整率**",
            *[f"`{s['metrics']['layer_pass_rates']['L5']*100:.1f}%`" for s in loaded],
            _pct_delta(base["metrics"]["layer_pass_rates"]["L5"], final["metrics"]["layer_pass_rates"]["L5"]),
        ],
        [
            "**端到端 P50 延迟**",
            *[f"`{s['metrics']['latency_p50_ms']:.1f} ms`" for s in loaded],
            f"`{final['metrics']['latency_p50_ms'] - base['metrics']['latency_p50_ms']:+.1f} ms`",
        ],
        [
            "**端到端 P95 延迟**",
            *[f"`{s['metrics']['latency_p95_ms']:.1f} ms`" for s in loaded],
            f"`{final['metrics']['latency_p95_ms'] - base['metrics']['latency_p95_ms']:+.1f} ms`",
        ],
        [
            "**单次问答平均 Token 消耗**",
            *[f"`{s['metrics']['avg_tokens_per_trial']}`" for s in loaded],
            f"`{final['metrics']['avg_tokens_per_trial'] - base['metrics']['avg_tokens_per_trial']:+.1f}` tokens",
        ],
    ]

    md_lines = [
        "# 架构 A/B 实测对照报告：可控状态机 Agentic RAG vs Single-Shot Hybrid RAG 基线",
        "",
        f"- **严格控制变量**：同一推理模型 `{final['model']}`（`temperature=0`）、同一向量模型 `{final['embedding_model']}`、同一批本地 ChromaDB + BM25 索引集合（`pdf_benchmark_apple_cn` 10 份苹果官网 PDF、`pdf_benchmark_version_conflict_cn_v1` 12 份多版本/草案/勘误规则 PDF、`pdf_benchmark_interference_scope_cn_v1` 12 份关联计费/同名厂家/Prompt 注入干扰 PDF），每个架构独立运行 `{final['tasks']}` 题 × `{k}` 轮 = **`{final['total_trials']}` 次真实云端 Trial**。",
    ]
    if cal:
        md_lines.append(
            f"- **L5 裁判校准（Human-Calibrated Judge）**：在 `{cal['sample_count']}` 条人工标注金标正反例上准确率 **`{cal['accuracy']*100:.1f}%`（{cal['matches']}/{cal['sample_count']}）**，一致性系数 **`Cohen's κ = {cal['cohens_kappa']}`**。"
        )
    md_lines.extend(["", "## 1. 核心指标正面对照（Real Cloud Empirical Data）", ""])
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| " + " | ".join(sep) + " |")
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")

    out_path = REPORTS_DIR / "ab_comparison.md"
    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run L1-L5 RAG A/B evaluation suite.")
    parser.add_argument("--mode", choices=("agentic", "baseline"), default="agentic")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", default="round1_pre_fix")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--compare", nargs="+", help="Tags to compare into ab_comparison.md")
    args = parser.parse_args()

    if args.compare:
        out = generate_ab_comparison_md(args.compare)
        print(f"[OK] Generated A/B comparison report: {out}")
        return 0

    run_benchmark(
        mode=args.mode,
        trials=args.trials,
        workers=args.workers,
        tag=args.tag,
        run_calibration=args.calibrate,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
