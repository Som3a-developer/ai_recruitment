"""
state.py
--------
TypedDict state schema for the LangGraph workflow.
Every node reads from and writes to this shared object.
"""

from typing import TypedDict, List, Dict, Any, Optional


class RecruitmentState(TypedDict):
    task                 : str
    job_description      : str
    resumes              : List[Dict[str, Any]]   # parsed PDF dicts
    retrieved_candidates : List[Dict[str, Any]]   # from Pinecone
    rankings             : List[Dict[str, Any]]   # scored + sorted
    reports              : List[Dict[str, Any]]   # HR feedback
    history              : List[Dict[str, Any]]   # in-memory run log
    top_k                : int
    similarity_threshold : float
    route                : str                    # rank | report | shortlist
    shortlisted          : List[str]
    error                : Optional[str]


def initial_state() -> RecruitmentState:
    from config import DEFAULT_TOP_K, DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_ROUTE
    return RecruitmentState(
        task                 = "",
        job_description      = "",
        resumes              = [],
        retrieved_candidates = [],
        rankings             = [],
        reports              = [],
        history              = [],
        top_k                = DEFAULT_TOP_K,
        similarity_threshold = DEFAULT_SIMILARITY_THRESHOLD,
        route                = DEFAULT_ROUTE,
        shortlisted          = [],
        error                = None,
    )
