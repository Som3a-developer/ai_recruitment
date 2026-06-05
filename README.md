# AI-Based Recruitment System using LangGraph + RAG

> Academic project demonstrating LangGraph state machines, RAG pipelines,
> FAISS vector search, and OpenAI-powered candidate evaluation.

---

## Quick Start

```bash
# 1. Clone / extract the project
cd ai_recruitment

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your OpenAI API key
export OPENAI_API_KEY="sk-..."     # Linux / macOS
set OPENAI_API_KEY=sk-...          # Windows CMD

# 4. Run the app
streamlit run app.py
```

---

## Project Architecture

```
ai_recruitment/
│
├── app.py          ← Streamlit 8-page frontend
├── graph.py        ← LangGraph workflow (nodes + edges)
├── rag.py          ← FAISS vector store + RAG retrieval
├── tools.py        ← LangChain @tool decorators (3 tools)
├── state.py        ← TypedDict state schema
├── config.py       ← Central configuration
├── requirements.txt
├── README.md
│
├── resumes/        ← Uploaded PDF resumes saved here
└── faiss_index/    ← Persisted FAISS index files
    ├── index.faiss
    └── index.pkl
```

---

## LangGraph Nodes

| Node | Responsibility |
|------|---------------|
| `router_node` | Validates state, echoes route |
| `retrieve_node` | Runs RAG query against FAISS |
| `llm_evaluation_node` | Calls `score_candidate` tool for each candidate |
| `ranking_node` | Sorts candidates by `final_score` |
| `report_node` | Calls `generate_hr_feedback` for each candidate |
| `shortlist_node` | Filters + reports only passing candidates |
| `memory_update_node` | Appends run summary to `state["history"]` |

---

## Routing Logic

The `route_decision()` function reads `state["route"]` and returns a branch key:

```python
def route_decision(state) -> Literal["rank_path", "report_path", "shortlist_path"]:
    route_map = {"rank": "rank_path", "report": "report_path", "shortlist": "shortlist_path"}
    return route_map.get(state["route"], "rank_path")
```

`add_conditional_edges` maps each branch key to a different node:

```python
graph.add_conditional_edges(
    "retrieve_node",
    route_decision,
    {
        "rank_path"     : "llm_evaluation_node",
        "report_path"   : "report_node",
        "shortlist_path": "shortlist_node",
    },
)
```

**To change the route live** → Page C → Retrieval Settings → Route dropdown.

---

## State Flow

```
initial_state()
    │
    ├── task, job_description       ← set on Page B
    ├── top_k, similarity_threshold ← set on Page C
    ├── route                       ← set on Page C
    │
    ▼  graph.invoke(state)
    │
    ├── resumes                     ← uploaded on Page A
    ├── retrieved_candidates        ← populated by retrieve_node
    ├── rankings                    ← populated by ranking_node (rank route)
    ├── shortlisted                 ← populated by shortlist_node
    ├── reports                     ← populated by report_node
    └── history                     ← appended by memory_update_node
```

---

## RAG Retrieval Tuning

| Parameter | Default | Effect |
|-----------|---------|--------|
| `top_k` | 3 | More = retrieve more candidates before filtering |
| `similarity_threshold` | 0.30 | Lower = stricter semantic match required |

**Demonstration tip:** Change `top_k` from 2 → 5 on Page C and re-run to show different candidate sets are retrieved.

**Under the hood:**
1. Job description text → OpenAI `text-embedding-3-small` → query vector
2. FAISS performs L2 nearest-neighbour search
3. L2 distance converted to similarity score: `score = 1 / (1 + distance)`
4. Candidates with `distance > threshold` are discarded

---

## LangChain Tools

```python
@tool
def score_candidate(candidate_text, job_description) -> str:
    """Weighted LLM scoring across 5 dimensions → JSON"""

@tool
def shortlist_candidates(rankings_json, threshold=60.0) -> str:
    """Filter candidates above score threshold → JSON list"""

@tool
def generate_hr_feedback(candidate_text, job_description, scores_json) -> str:
    """Structured HR report with strengths, gaps, questions → JSON"""
```

---

## Scoring Weights

Configured in `config.py`:

```python
SCORING_WEIGHTS = {
    "skill_match":       0.35,
    "experience":        0.25,
    "education":         0.20,
    "certifications":    0.10,
    "keyword_relevance": 0.10,
}
```

Final score = Σ(dimension_score × weight × 10), range 0–100.

---

## How to Modify Routing Live (Viva Demo)

1. Open **Page C — Retrieval Settings**
2. Change the **Route** dropdown to `rank`, `report`, or `shortlist`
3. Click **Apply Settings**
4. Go to **Page D** and click **Run LangGraph Analysis**
5. Observe different outputs on Pages E, F

This directly triggers a different conditional edge branch in `graph.py`.

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | OpenAI API key for embeddings + LLM |

---

## Academic Notes

- **LangGraph** provides a directed acyclic graph (DAG) over a shared `TypedDict` state
- **RAG** decouples the retrieval (semantic similarity) from the evaluation (LLM reasoning)
- **FAISS** replaces hosted vector DBs (Pinecone, Weaviate) for fully offline operation
- **TypedDict state** makes all data-flow explicit — ideal for academic explanation
- **Conditional edges** demonstrate dynamic routing without hard-coded if/else chains
