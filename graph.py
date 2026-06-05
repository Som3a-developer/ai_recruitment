"""
graph.py
--------
LangGraph workflow — updated to use Pinecone retrieval and SQLite persistence.

Graph topology
--------------
START → router_node → retrieve_node → [conditional_edge]
  rank      → llm_evaluation_node → ranking_node → report_node → memory_update_node → END
  report    → report_node → memory_update_node → END
  shortlist → shortlist_node → memory_update_node → END
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import logging
from typing import Literal

from langgraph.graph import StateGraph, START, END

from state import RecruitmentState
from rag import retrieve_candidates
from tools import score_candidate, shortlist_candidates, generate_hr_feedback
from database import save_request
import config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# NODES
# ═══════════════════════════════════════════════════════════════════════════════

def router_node(state: RecruitmentState) -> RecruitmentState:
    """Validate and echo the chosen route."""
    logger.info("[Router] route=%s  task='%s'", state["route"], state["task"])
    if state["route"] not in config.ROUTE_OPTIONS:
        return {**state, "route": "rank"}
    return state


def retrieve_node(state: RecruitmentState) -> RecruitmentState:
    """Query Pinecone with the job description and populate retrieved_candidates."""
    logger.info("[Retrieve] top_k=%d  threshold=%.2f",
                state["top_k"], state["similarity_threshold"])

    candidates = retrieve_candidates(
        job_description      = state["job_description"],
        top_k                = state["top_k"],
        similarity_threshold = state["similarity_threshold"],
    )

    if not candidates:
        return {
            **state,
            "error": (
                "No candidates met the similarity threshold. "
                "Try lowering the threshold or uploading more resumes."
            ),
        }

    logger.info("[Retrieve] %d candidates retrieved.", len(candidates))
    return {**state, "retrieved_candidates": candidates, "error": None}


def llm_evaluation_node(state: RecruitmentState) -> RecruitmentState:
    """Call score_candidate tool for each retrieved candidate."""
    logger.info("[LLM Eval] Scoring %d candidates.", len(state["retrieved_candidates"]))

    evaluated = []
    for c in state["retrieved_candidates"]:
        scores_json = score_candidate.invoke({
            "candidate_text" : c["text"],
            "job_description": state["job_description"],
        })
        try:
            scores = json.loads(scores_json)
        except Exception:
            scores = {"final_score": 0, "explanation": "Parse error."}
        evaluated.append({**c, "scores": scores})

    return {**state, "retrieved_candidates": evaluated}


def ranking_node(state: RecruitmentState) -> RecruitmentState:
    """Sort evaluated candidates by final_score and attach rank numbers."""
    ranked = sorted(
        state["retrieved_candidates"],
        key=lambda c: c.get("scores", {}).get("final_score", 0),
        reverse=True,
    )
    for i, c in enumerate(ranked, start=1):
        c["rank"] = i
    return {**state, "rankings": ranked}


def report_node(state: RecruitmentState) -> RecruitmentState:
    """Generate HR feedback for each ranked (or retrieved) candidate."""
    source = state["rankings"] if state["rankings"] else state["retrieved_candidates"]
    logger.info("[Report] Generating for %d candidates.", len(source))

    reports = []
    for c in source:
        feedback_json = generate_hr_feedback.invoke({
            "candidate_text" : c["text"],
            "job_description": state["job_description"],
            "scores_json"    : json.dumps(c.get("scores", {})),
        })
        try:
            feedback = json.loads(feedback_json)
        except Exception:
            feedback = {
                "summary": feedback_json, "strengths": [],
                "gaps": [], "recommendation": "Neutral",
                "interview_questions": [],
            }
        reports.append({
            "name"       : c["name"],
            "rank"       : c.get("rank", "—"),
            "final_score": c.get("scores", {}).get("final_score", 0),
            "report"     : feedback,
        })

    return {**state, "reports": reports}


def shortlist_node(state: RecruitmentState) -> RecruitmentState:
    """Score, filter by threshold, then report only for shortlisted candidates."""
    candidates = state["retrieved_candidates"]

    # Score if not already done
    if candidates and "scores" not in candidates[0]:
        evaluated = []
        for c in candidates:
            scores_json = score_candidate.invoke({
                "candidate_text" : c["text"],
                "job_description": state["job_description"],
            })
            try:
                scores = json.loads(scores_json)
            except Exception:
                scores = {"final_score": 0}
            evaluated.append({**c, "scores": scores})
        candidates = evaluated

    # Shortlist
    rankings_for_tool = [
        {"name": c["name"], "final_score": c.get("scores", {}).get("final_score", 0)}
        for c in candidates
    ]
    shortlisted_json = shortlist_candidates.invoke({
        "rankings_json": json.dumps(rankings_for_tool),
        "threshold"    : 50.0,
    })
    try:
        shortlisted = json.loads(shortlisted_json)
    except Exception:
        shortlisted = []

    # Reports only for shortlisted
    reports = []
    for c in [x for x in candidates if x["name"] in shortlisted]:
        feedback_json = generate_hr_feedback.invoke({
            "candidate_text" : c["text"],
            "job_description": state["job_description"],
            "scores_json"    : json.dumps(c.get("scores", {})),
        })
        try:
            feedback = json.loads(feedback_json)
        except Exception:
            feedback = {
                "summary": feedback_json, "strengths": [],
                "gaps": [], "recommendation": "Neutral",
                "interview_questions": [],
            }
        reports.append({
            "name"       : c["name"],
            "final_score": c.get("scores", {}).get("final_score", 0),
            "report"     : feedback,
        })

    return {
        **state,
        "retrieved_candidates": candidates,
        "shortlisted"         : shortlisted,
        "reports"             : reports,
    }


def memory_update_node(state: RecruitmentState) -> RecruitmentState:
    """
    Persist run summary to SQLite and append to in-memory history.
    This node always runs last, regardless of route.
    """
    # Save to SQLite
    try:
        request_id = save_request(state)
        logger.info("[Memory] Saved to SQLite as request_id=%d.", request_id)
    except Exception as exc:
        logger.warning("[Memory] SQLite save failed: %s", exc)
        request_id = None

    # In-memory history entry
    summary = {
        "request_id" : request_id,
        "task"       : state["task"],
        "route"      : state["route"],
        "top_k"      : state["top_k"],
        "retrieved"  : len(state["retrieved_candidates"]),
        "ranked"     : len(state["rankings"]),
        "shortlisted": len(state["shortlisted"]),
        "reports"    : len(state["reports"]),
    }
    return {**state, "history": state["history"] + [summary]}


# ═══════════════════════════════════════════════════════════════════════════════
# CONDITIONAL EDGE
# ═══════════════════════════════════════════════════════════════════════════════

def route_decision(state: RecruitmentState) -> Literal["rank_path", "report_path", "shortlist_path"]:
    """
    Read state["route"] and return the branch key for add_conditional_edges.
    If retrieval failed, fall through to rank_path (memory_update handles error).
    """
    if state.get("error"):
        return "rank_path"
    return {
        "rank"     : "rank_path",
        "report"   : "report_path",
        "shortlist": "shortlist_path",
    }.get(state["route"], "rank_path")


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def build_graph():
    graph = StateGraph(RecruitmentState)

    # ── Nodes ──────────────────────────────────────────────────────────────────
    graph.add_node("router_node",         router_node)
    graph.add_node("retrieve_node",       retrieve_node)
    graph.add_node("llm_evaluation_node", llm_evaluation_node)
    graph.add_node("ranking_node",        ranking_node)
    graph.add_node("report_node",         report_node)
    graph.add_node("shortlist_node",      shortlist_node)
    graph.add_node("memory_update_node",  memory_update_node)

    # ── Linear edges ───────────────────────────────────────────────────────────
    graph.add_edge(START,         "router_node")
    graph.add_edge("router_node", "retrieve_node")

    # ── Conditional edge (the key branching point) ─────────────────────────────
    graph.add_conditional_edges(
        "retrieve_node",
        route_decision,
        {
            "rank_path"     : "llm_evaluation_node",
            "report_path"   : "report_node",
            "shortlist_path": "shortlist_node",
        },
    )

    # ── Rank path ──────────────────────────────────────────────────────────────
    graph.add_edge("llm_evaluation_node", "ranking_node")
    graph.add_edge("ranking_node",        "report_node")
    graph.add_edge("report_node",         "memory_update_node")

    # ── Shortlist path ─────────────────────────────────────────────────────────
    graph.add_edge("shortlist_node",      "memory_update_node")

    # ── End ────────────────────────────────────────────────────────────────────
    graph.add_edge("memory_update_node",  END)

    return graph.compile()


recruitment_graph = build_graph()
