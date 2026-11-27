<p align="center"><img src="assets/header.svg" alt="AI Recruitment" width="100%"></p>


Academic project that ranks and reports on candidate resumes against a job description. A LangGraph workflow runs retrieval (RAG) and LLM scoring behind a Streamlit interface.

## Stack

- LangGraph for the workflow (retrieve, evaluate, rank, report, shortlist, save history)
- Gemini for embeddings and scoring (`gemini-embedding-001`, `gemini-2.5-flash`, see `config.py`)
- Pinecone as the vector store
- SQLite for run history (`database.py`)
- Streamlit UI (`app.py`), PDF resume parsing with pypdf

## How it works

1. Upload PDF resumes.
2. Enter the job description and choose `top_k`, the similarity threshold and a route (`rank`, `report` or `shortlist`).
3. Run the analysis. Candidates are retrieved from the vector store, scored on five weighted dimensions (skills 0.35, experience 0.25, education 0.20, certifications 0.10, keywords 0.10), then ranked, reported or shortlisted depending on the route.
4. Review rankings, reports, the graph, the state and request history on the app pages.

## Run it

```bash
pip install -r requirements.txt
```

Set `GEMINI_API_KEY` and `PINECONE_API_KEY` (and optionally `PINECONE_INDEX_NAME`) as environment variables or in a `.env` file, then:

```bash
streamlit run app.py
```

## Files

| File | Role |
|------|------|
| `app.py` | Streamlit pages |
| `graph.py` | LangGraph nodes and routing |
| `rag.py` | Embeddings and Pinecone retrieval |
| `tools.py` | LangChain tools for scoring, shortlist and HR feedback |
| `state.py` | Shared state schema |
| `database.py` | SQLite persistence |
| `config.py` | Models, weights and settings |
