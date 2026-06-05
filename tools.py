"""
tools.py
--------
LangChain @tool decorated functions using Gemini 2.5-flash via rag.get_llm().
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import logging
from langchain_core.tools import tool
import config

logger = logging.getLogger(__name__)


def _get_llm():
    from rag import get_llm
    return get_llm()


# ── Tool 1: score_candidate ───────────────────────────────────────────────────

@tool
def score_candidate(candidate_text: str, job_description: str) -> str:
    """
    Score a candidate resume against a job description across 5 dimensions.
    Returns a JSON string with integer scores (0-10) and a final weighted score.
    """
    weights = config.SCORING_WEIGHTS
    prompt  = f"""
You are an expert technical recruiter. Evaluate the candidate resume against
the job description below.

Score each dimension 0-10 (integers only):
- skill_match       : How well do skills match the JD?
- experience        : Relevance and seniority of work experience?
- education         : Relevance of educational background?
- certifications    : Relevant certifications or credentials?
- keyword_relevance : Presence of domain-specific terms from the JD?

Return ONLY a valid JSON object with those 5 keys (integer values 0-10)
plus an "explanation" key with one sentence per dimension.
No markdown, no backticks, no extra text.

JOB DESCRIPTION:
{job_description[:1500]}

CANDIDATE RESUME:
{candidate_text[:2000]}
"""
    llm      = _get_llm()
    response = llm.invoke(prompt)
    raw      = response.content.strip()

    # Strip markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
    raw = raw.strip()

    try:
        scores = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("score_candidate: JSON parse error, defaulting to zeros.")
        scores = {k: 0 for k in weights}
        scores["explanation"] = "Parse error — defaulted to 0."

    final = sum(scores.get(d, 0) * w * 10 for d, w in weights.items())
    scores["final_score"] = round(final, 1)
    return json.dumps(scores)


# ── Tool 2: shortlist_candidates ─────────────────────────────────────────────

@tool
def shortlist_candidates(rankings_json: str, threshold: float = 60.0) -> str:
    """
    Filter ranked candidates and return those above the score threshold.

    Parameters
    ----------
    rankings_json : JSON string — list of dicts with "name" and "final_score"
    threshold     : minimum final_score (0-100) required for shortlisting

    Returns JSON list of shortlisted candidate names.
    """
    try:
        rankings = json.loads(rankings_json)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid rankings JSON."})

    shortlisted = [
        r["name"] for r in rankings
        if r.get("final_score", 0) >= threshold
    ]
    logger.info("Shortlisted %d / %d candidates (threshold=%.1f).",
                len(shortlisted), len(rankings), threshold)
    return json.dumps(shortlisted)


# ── Tool 3: generate_hr_feedback ─────────────────────────────────────────────

@tool
def generate_hr_feedback(candidate_text: str, job_description: str, scores_json: str) -> str:
    """
    Generate a structured HR feedback report for a candidate using Gemini.

    Returns JSON with: summary, strengths, gaps, recommendation, interview_questions.
    """
    try:
        scores = json.loads(scores_json)
    except json.JSONDecodeError:
        scores = {}

    prompt = f"""
You are a senior HR consultant writing a structured candidate evaluation report.

Return ONLY a valid JSON object with these exact keys (no markdown, no backticks):
- "summary"             : 2-3 sentence overall assessment
- "strengths"           : list of 3 key strengths (strings)
- "gaps"                : list of up to 3 skill or experience gaps (strings)
- "recommendation"      : exactly one of:
                          "Strongly Recommend" | "Recommend" | "Neutral" | "Not Recommended"
- "interview_questions" : list of 3 tailored interview questions (strings)

SCORES: {json.dumps(scores)}

JOB DESCRIPTION:
{job_description[:1000]}

CANDIDATE RESUME:
{candidate_text[:1500]}
"""
    llm      = _get_llm()
    response = llm.invoke(prompt)
    raw      = response.content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
    raw = raw.strip()

    try:
        report = json.loads(raw)
    except json.JSONDecodeError:
        report = {
            "summary"            : raw[:300],
            "strengths"          : [],
            "gaps"               : [],
            "recommendation"     : "Neutral",
            "interview_questions": [],
        }

    return json.dumps(report)
