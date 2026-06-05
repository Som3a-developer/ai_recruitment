import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.chdir(_HERE)

"""
app.py  —  Streamlit frontend for AI Recruitment System
Pages:
  A · Upload Resumes        D · Run Analysis      G · Graph Visualization
  B · Job Description       E · Rankings Table    H · State Inspector
  C · Retrieval Settings    F · Candidate Reports I · Request History (SQLite)
"""

import io
import json
import logging
from pathlib import Path

import streamlit as st
import pandas as pd
from pypdf import PdfReader

import config
from state import initial_state, RecruitmentState
from database import load_requests, load_results, load_history_snapshot, delete_request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Recruitment System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html,body,[class*="css"]{font-family:'Space Grotesk',sans-serif;}
.stApp{background:#0d0f14;}
section[data-testid="stSidebar"]{background:#13161e!important;border-right:1px solid #1e2333;}
.rec-card{background:#13161e;border:1px solid #1e2333;border-radius:12px;padding:20px 24px;margin-bottom:16px;}
.rec-card h3{color:#e0e6f0;margin:0 0 8px 0;font-size:1.1rem;}
.rec-card p{color:#7a8499;margin:0;font-size:.9rem;}
.metric-box{background:#13161e;border:1px solid #1e2333;border-radius:10px;padding:16px;text-align:center;}
.metric-box .value{font-size:2rem;font-weight:700;color:#5b8dee;}
.metric-box .label{font-size:.8rem;color:#7a8499;margin-top:4px;}
.score-row{display:flex;align-items:center;gap:12px;margin-bottom:8px;}
.score-bar-wrap{flex:1;background:#1e2333;border-radius:4px;height:8px;}
.score-bar-fill{height:8px;border-radius:4px;background:linear-gradient(90deg,#5b8dee,#7c6fcd);}
.score-label{font-size:.8rem;color:#7a8499;width:130px;}
.score-value{font-size:.85rem;color:#e0e6f0;width:40px;text-align:right;font-family:'JetBrains Mono';}
.badge{display:inline-block;padding:3px 10px;border-radius:20px;font-size:.78rem;font-weight:600;}
.badge-green{background:#1a3a2a;color:#4ade80;border:1px solid #2d6a4a;}
.badge-yellow{background:#3a3010;color:#fbbf24;border:1px solid #6a5020;}
.badge-red{background:#3a1010;color:#f87171;border:1px solid #6a2020;}
.badge-blue{background:#10203a;color:#60a5fa;border:1px solid #2050a0;}
.section-title{font-size:1.4rem;font-weight:700;color:#e0e6f0;margin-bottom:4px;}
.section-sub{font-size:.9rem;color:#7a8499;margin-bottom:24px;}
.state-json{background:#0a0c10;border:1px solid #1e2333;border-radius:8px;padding:16px;font-family:'JetBrains Mono';font-size:.78rem;color:#a8b5cc;overflow-x:auto;white-space:pre;}
.stButton>button{background:linear-gradient(135deg,#5b8dee,#7c6fcd);color:white;border:none;border-radius:8px;font-weight:600;padding:10px 24px;font-family:'Space Grotesk';}
.stButton>button:hover{opacity:.9;}
h1,h2,h3{color:#e0e6f0!important;}
p,li,.stMarkdown{color:#a8b5cc;}
div[data-testid="stMetric"] label{color:#7a8499!important;}
div[data-testid="stMetric"] div[data-testid="stMetricValue"]{color:#5b8dee!important;}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "recruitment_state" not in st.session_state:
    st.session_state.recruitment_state = initial_state()
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "pinecone_ready" not in st.session_state:
    try:
        from rag import index_has_vectors
        st.session_state.pinecone_ready = index_has_vectors()
    except Exception:
        st.session_state.pinecone_ready = False

def get_state(): return st.session_state.recruitment_state
def set_state(u): st.session_state.recruitment_state = {**get_state(), **u}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:16px 0 24px 0;'>
        <div style='font-size:1.5rem;font-weight:700;color:#e0e6f0;'>🤖 AI Recruiter</div>
        <div style='font-size:.8rem;color:#7a8499;margin-top:4px;'>Gemini 2.5-flash · Pinecone · SQLite</div>
    </div>""", unsafe_allow_html=True)

    page = st.radio("Navigation", options=[
        "A · Upload Resumes","B · Job Description","C · Retrieval Settings",
        "D · Run Analysis","E · Rankings Table","F · Candidate Reports",
        "G · Graph Visualization","H · State Inspector","I · Request History",
    ], label_visibility="collapsed")

    st.markdown("---")
    state = get_state()
    def status(ok, label):
        icon, color = ("✅","#4ade80") if ok else ("⬜","#7a8499")
        st.markdown(f"<div style='color:{color};font-size:.85rem;margin:4px 0;'>{icon} {label}</div>", unsafe_allow_html=True)

    status(len(state.get("resumes",[])) > 0,    f"Resumes loaded ({len(state.get('resumes',[]))})")
    status(st.session_state.pinecone_ready,       "Pinecone indexed")
    status(bool(state.get("job_description","")), "Job description set")
    status(st.session_state.analysis_done,        "Analysis complete")
    st.markdown("---")
    st.markdown(f"<div style='font-size:.78rem;color:#7a8499;'>Route: <b style='color:#5b8dee;'>{state.get('route','rank')}</b></div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:.78rem;color:#7a8499;'>Top-K: <b style='color:#5b8dee;'>{state.get('top_k',3)}</b></div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:.78rem;color:#7a8499;'>Model: <b style='color:#5b8dee;'>gemini-2.5-flash</b></div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:.78rem;color:#7a8499;'>History: <b style='color:#5b8dee;'>{len(state.get('history',[]))} runs</b></div>", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# PAGE A — UPLOAD RESUMES
# ════════════════════════════════════════════════════════════════════════════════
if page == "A · Upload Resumes":
    st.markdown('<div class="section-title">📄 Upload Resumes</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Upload PDF resumes → extract text → embed into Pinecone.</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader("Drop PDF files here", type=["pdf"], accept_multiple_files=True)

    if uploaded_files:
        if st.button("📥 Extract & Index into Pinecone"):
            parsed, progress = [], st.progress(0)
            for i, f in enumerate(uploaded_files):
                try:
                    reader = PdfReader(io.BytesIO(f.read()))
                    text   = "\n".join(p.extract_text() or "" for p in reader.pages)
                    dest   = config.RESUME_DIR / f.name
                    f.seek(0)
                    dest.write_bytes(f.read())
                    parsed.append({"name": Path(f.name).stem, "text": text, "path": str(dest)})
                except Exception as exc:
                    st.warning(f"Could not parse {f.name}: {exc}")
                progress.progress((i+1)/len(uploaded_files))

            set_state({"resumes": parsed})
            st.success(f"✅ {len(parsed)} resumes extracted.")

            if parsed:
                with st.spinner("Uploading embeddings to Pinecone …"):
                    try:
                        from rag import upsert_resumes
                        n = upsert_resumes(parsed)
                        st.session_state.pinecone_ready = True
                        st.success(f"🌲 {n} vectors upserted into Pinecone index **{config.PINECONE_INDEX_NAME}**.")
                    except Exception as exc:
                        st.error(f"Pinecone indexing failed: {exc}")

    state = get_state()
    if state["resumes"]:
        st.markdown("### Loaded Resumes")
        for r in state["resumes"]:
            with st.expander(f"📋 {r['name']}"):
                st.text_area("Preview", r["text"][:800]+"…", height=150, disabled=True, key=f"p_{r['name']}")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE B — JOB DESCRIPTION
# ════════════════════════════════════════════════════════════════════════════════
elif page == "B · Job Description":
    st.markdown('<div class="section-title">📝 Job Description</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Enter the job details used for Pinecone retrieval and LLM evaluation.</div>', unsafe_allow_html=True)

    state    = get_state()
    task     = st.text_input("Job Title", value=state.get("task",""), placeholder="e.g. Senior ML Engineer")
    jd_text  = st.text_area("Job Description", value=state.get("job_description",""), height=300, placeholder="Paste job description here…")

    if st.button("💾 Save"):
        if not jd_text.strip():
            st.error("Please enter a job description.")
        else:
            set_state({"task": task, "job_description": jd_text})
            st.success("Saved.")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE C — RETRIEVAL SETTINGS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "C · Retrieval Settings":
    st.markdown('<div class="section-title">⚙️ Retrieval Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Tune Pinecone retrieval and select the LangGraph route.</div>', unsafe_allow_html=True)

    state = get_state()
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🔢 Top-K")
        top_k = st.slider("Candidates to retrieve", 1, 20, state.get("top_k", config.DEFAULT_TOP_K))
        st.markdown(f"<div class='rec-card'><h3>top_k = {top_k}</h3><p>Pinecone returns the <b>{top_k}</b> closest vectors before threshold filtering.</p></div>", unsafe_allow_html=True)

    with col2:
        st.markdown("#### 📏 Similarity Threshold")
        threshold = st.slider("Minimum cosine similarity (0-1)", 0.0, 1.0,
                              state.get("similarity_threshold", config.DEFAULT_SIMILARITY_THRESHOLD), step=0.05)
        st.markdown(f"<div class='rec-card'><h3>threshold = {threshold:.2f}</h3><p>Candidates with cosine similarity < <b>{threshold:.2f}</b> are excluded.</p></div>", unsafe_allow_html=True)

    st.markdown("#### 🔀 Routing Mode")
    route = st.selectbox("Select route (change for live demo)",
                         config.ROUTE_OPTIONS,
                         index=config.ROUTE_OPTIONS.index(state.get("route", config.DEFAULT_ROUTE)))
    st.markdown("""
    <div class='rec-card'><h3>Route Explanation</h3>
    <p><b>rank</b> → Full pipeline: Retrieve → Evaluate → Score → Rank → Report → SQLite<br>
    <b>report</b> → Skip ranking, generate reports directly<br>
    <b>shortlist</b> → Score, filter by threshold, report only passing candidates</p></div>
    """, unsafe_allow_html=True)

    if st.button("💾 Apply Settings"):
        set_state({"top_k": top_k, "similarity_threshold": threshold, "route": route})
        st.success(f"Applied: top_k={top_k}, threshold={threshold:.2f}, route={route}")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE D — RUN ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "D · Run Analysis":
    st.markdown('<div class="section-title">🚀 Run Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Execute the LangGraph workflow. Results are saved to SQLite automatically.</div>', unsafe_allow_html=True)

    state = get_state()
    checks = {
        "Pinecone index ready"   : st.session_state.pinecone_ready,
        "Job description set"    : bool(state.get("job_description","").strip()),
        "Gemini API key set"     : bool(config.GEMINI_API_KEY) and config.GEMINI_API_KEY != "AIza...",
        "Pinecone API key set"   : bool(config.PINECONE_API_KEY) and config.PINECONE_API_KEY != "pcsk_...",
    }
    all_ok = all(checks.values())
    for label, ok in checks.items():
        st.markdown(f"{'✅' if ok else '❌'} {label}")

    if not all_ok:
        st.warning("Resolve the checks above before running.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Route", state["route"])
        col2.metric("Top-K", state["top_k"])
        col3.metric("Threshold", f"{state['similarity_threshold']:.2f}")

        if st.button("▶️ Run LangGraph Analysis", use_container_width=True):
            from graph import recruitment_graph
            with st.spinner("Running LangGraph workflow …"):
                try:
                    result = recruitment_graph.invoke(state)
                    st.session_state.recruitment_state = result
                    st.session_state.analysis_done = True
                    if result.get("error"):
                        st.error(f"Workflow error: {result['error']}")
                    else:
                        st.success("✅ Analysis complete — saved to SQLite!")
                        c1,c2,c3,c4 = st.columns(4)
                        c1.metric("Retrieved",  len(result.get("retrieved_candidates",[])))
                        c2.metric("Ranked",     len(result.get("rankings",[])))
                        c3.metric("Shortlisted",len(result.get("shortlisted",[])))
                        c4.metric("Reports",    len(result.get("reports",[])))
                except Exception as exc:
                    st.error(f"Error: {exc}")
                    logger.exception("Graph execution failed.")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE E — RANKINGS TABLE
# ════════════════════════════════════════════════════════════════════════════════
elif page == "E · Rankings Table":
    st.markdown('<div class="section-title">🏆 Candidate Rankings</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Ranked candidates with explainable sub-scores from Gemini 2.5-flash.</div>', unsafe_allow_html=True)

    state  = get_state()
    source = state.get("rankings") or state.get("retrieved_candidates", [])

    if not source:
        st.info("No rankings yet. Run analysis first (Page D).")
    else:
        rows = []
        for c in source:
            sc = c.get("scores", {})
            rows.append({
                "Rank": c.get("rank","—"), "Candidate": c["name"],
                "Final Score": sc.get("final_score","—"),
                "Skill Match": sc.get("skill_match","—"),
                "Experience": sc.get("experience","—"),
                "Education": sc.get("education","—"),
                "Certs": sc.get("certifications","—"),
                "Keywords": sc.get("keyword_relevance","—"),
                "Pinecone Sim": f"{c.get('score',0):.3f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        weight_labels = {
            "skill_match":("Skill Match",0.35),"experience":("Experience",0.25),
            "education":("Education",0.20),"certifications":("Certifications",0.10),
            "keyword_relevance":("Keywords",0.10),
        }
        st.markdown("### Score Cards")
        for c in source:
            sc    = c.get("scores", {})
            final = sc.get("final_score", 0)
            badge = "badge-green" if final>=70 else "badge-yellow" if final>=50 else "badge-red"
            txt   = "Strong" if final>=70 else "Average" if final>=50 else "Weak"
            with st.expander(f"#{c.get('rank','—')} — {c['name']}  |  {final}/100"):
                col1, col2 = st.columns([2,1])
                with col1:
                    for key,(label,weight) in weight_labels.items():
                        val = sc.get(key,0)
                        st.markdown(f"""
                        <div class="score-row">
                            <div class="score-label">{label} ({int(weight*100)}%)</div>
                            <div class="score-bar-wrap"><div class="score-bar-fill" style="width:{val*10}%;"></div></div>
                            <div class="score-value">{val}/10</div>
                        </div>""", unsafe_allow_html=True)
                with col2:
                    st.markdown(f"<div class='metric-box'><div class='value'>{final}</div><div class='label'>Final /100</div></div>", unsafe_allow_html=True)
                    st.markdown(f"<br><span class='badge {badge}'>{txt}</span>", unsafe_allow_html=True)
                if sc.get("explanation"):
                    st.caption(str(sc["explanation"]))

# ════════════════════════════════════════════════════════════════════════════════
# PAGE F — CANDIDATE REPORTS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "F · Candidate Reports":
    st.markdown('<div class="section-title">📊 HR Candidate Reports</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Structured HR feedback generated by Gemini 2.5-flash.</div>', unsafe_allow_html=True)

    state       = get_state()
    reports     = state.get("reports", [])
    shortlisted = state.get("shortlisted", [])

    if not reports:
        st.info("No reports yet. Run analysis first (Page D).")
    else:
        for rpt in reports:
            name   = rpt.get("name","Unknown")
            score  = rpt.get("final_score","—")
            report = rpt.get("report", {})
            rec    = report.get("recommendation","Neutral")
            rb     = {"Strongly Recommend":"badge-green","Recommend":"badge-blue",
                      "Neutral":"badge-yellow","Not Recommended":"badge-red"}.get(rec,"badge-yellow")
            sl     = f"<span class='badge badge-green'>Shortlisted ✓</span>" if name in shortlisted else ""

            with st.expander(f"📋 {name}  |  Score: {score}  |  {rec}"):
                st.markdown(f"<span class='badge {rb}'>{rec}</span> {sl}", unsafe_allow_html=True)
                st.markdown("**Summary**")
                st.write(report.get("summary","—"))
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**✅ Strengths**")
                    for s in report.get("strengths",[]): st.markdown(f"- {s}")
                with col2:
                    st.markdown("**⚠️ Gaps**")
                    for g in report.get("gaps",[]): st.markdown(f"- {g}")
                st.markdown("**🎤 Interview Questions**")
                for q in report.get("interview_questions",[]): st.markdown(f"1. {q}")

        if shortlisted:
            st.markdown(f"---\n**🎯 Shortlisted:** {', '.join(shortlisted)}")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE G — GRAPH VISUALIZATION
# ════════════════════════════════════════════════════════════════════════════════
elif page == "G · Graph Visualization":
    st.markdown('<div class="section-title">🔀 LangGraph Workflow</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Visual representation of the state machine. Active route highlighted in green.</div>', unsafe_allow_html=True)

    state        = get_state()
    active_route = state.get("route","rank")

    def node_box(label, active=False, cond=False):
        bg    = "#1a2a4a" if active else "#13161e"
        bdr   = "#5b8dee" if active else "#1e2333"
        color = "#5b8dee" if cond else "#e0e6f0"
        style = "border-style:dashed;" if cond else ""
        return f"<div style='background:{bg};border:2px solid {bdr};{style}border-radius:8px;padding:10px 20px;text-align:center;color:{color};font-family:JetBrains Mono,monospace;font-size:.85rem;margin:2px auto;max-width:280px;'>{label}</div>"

    def arrow(lbl=""):
        return f"<div style='text-align:center;color:#5b8dee;font-size:1.1rem;margin:2px 0;'>│<br><span style='font-size:.75rem;color:#7a8499;'>{lbl}</span></div>"

    col_main, col_side = st.columns([3,2])
    with col_main:
        st.markdown(node_box("START",active=True), unsafe_allow_html=True)
        st.markdown(arrow(), unsafe_allow_html=True)
        st.markdown(node_box("router_node"), unsafe_allow_html=True)
        st.markdown(arrow(), unsafe_allow_html=True)
        st.markdown(node_box("retrieve_node  [Pinecone]"), unsafe_allow_html=True)
        st.markdown(arrow("conditional_edge"), unsafe_allow_html=True)
        st.markdown(arrow("route_decision()"), unsafe_allow_html=True)
        st.markdown(node_box("[ route_decision() ]", cond=True), unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3)
        rc = {"rank":"#4ade80","report":"#60a5fa","shortlist":"#fbbf24"}
        with c1:
            active = active_route=="rank"
            st.markdown(f"<div style='text-align:center;color:{rc['rank'] if active else '#7a8499'};font-size:.8rem;'>{'▶ ' if active else ''}rank</div>", unsafe_allow_html=True)
            for n in ["llm_evaluation_node","ranking_node","report_node"]:
                st.markdown(node_box(n, active=active), unsafe_allow_html=True)
                st.markdown(arrow(), unsafe_allow_html=True)
        with c2:
            active = active_route=="report"
            st.markdown(f"<div style='text-align:center;color:{rc['report'] if active else '#7a8499'};font-size:.8rem;'>{'▶ ' if active else ''}report</div>", unsafe_allow_html=True)
            st.markdown(node_box("report_node (direct)", active=active), unsafe_allow_html=True)
            st.markdown(arrow(), unsafe_allow_html=True)
        with c3:
            active = active_route=="shortlist"
            st.markdown(f"<div style='text-align:center;color:{rc['shortlist'] if active else '#7a8499'};font-size:.8rem;'>{'▶ ' if active else ''}shortlist</div>", unsafe_allow_html=True)
            st.markdown(node_box("shortlist_node", active=active), unsafe_allow_html=True)
            st.markdown(arrow(), unsafe_allow_html=True)

        st.markdown(node_box("memory_update_node  [→ SQLite]"), unsafe_allow_html=True)
        st.markdown(arrow(), unsafe_allow_html=True)
        st.markdown(node_box("END", active=True), unsafe_allow_html=True)

    with col_side:
        st.markdown("#### Active Route")
        color_val = rc.get(active_route, "#e0e6f0")
        st.markdown(f"<div style='font-size:2rem;font-weight:700;color:{color_val};'>{active_route.upper()}</div>", unsafe_allow_html=True)
        st.markdown("#### Tech Stack per Node")
        items = [
            ("retrieve_node",       "Pinecone cosine similarity"),
            ("llm_evaluation_node", "Gemini 2.5-flash scoring"),
            ("ranking_node",        "Python sort by final_score"),
            ("report_node",         "Gemini 2.5-flash HR report"),
            ("shortlist_node",      "threshold filter + Gemini"),
            ("memory_update_node",  "SQLite persistence"),
        ]
        for node, desc in items:
            st.markdown(f"<div style='margin-bottom:6px;'><code style='font-size:.78rem;color:#5b8dee;'>{node}</code><br><span style='font-size:.78rem;color:#7a8499;'>{desc}</span></div>", unsafe_allow_html=True)
        st.markdown("#### LangGraph APIs")
        for api in ["StateGraph","add_node","add_edge","add_conditional_edges","START","END","TypedDict"]:
            st.markdown(f"`{api}`")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE H — STATE INSPECTOR
# ════════════════════════════════════════════════════════════════════════════════
elif page == "H · State Inspector":
    st.markdown('<div class="section-title">🔍 State Inspector</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Live view of the RecruitmentState TypedDict in memory.</div>', unsafe_allow_html=True)

    state = get_state()
    cols  = st.columns(4)
    cols[0].metric("Resumes",   len(state.get("resumes",[])))
    cols[1].metric("Retrieved", len(state.get("retrieved_candidates",[])))
    cols[2].metric("Rankings",  len(state.get("rankings",[])))
    cols[3].metric("History",   len(state.get("history",[])))

    tab1,tab2,tab3,tab4,tab5 = st.tabs(["📋 Core","🏆 Rankings","📊 Reports","📜 History","🔎 JSON"])
    with tab1:
        st.markdown(f"**Task:** {state.get('task','—')}  \n**Route:** `{state.get('route','—')}`  \n**Top-K:** `{state.get('top_k','—')}`  \n**Threshold:** `{state.get('similarity_threshold','—')}`  \n**Shortlisted:** {state.get('shortlisted',[])}")
        if state.get("error"): st.error(state["error"])
    with tab2:
        rankings = state.get("rankings",[])
        if rankings:
            for r in rankings: st.json({k:v for k,v in r.items() if k!="text"})
        else: st.info("No rankings.")
    with tab3:
        reports = state.get("reports",[])
        if reports:
            for r in reports: st.json(r)
        else: st.info("No reports.")
    with tab4:
        history = state.get("history",[])
        if history: st.dataframe(pd.DataFrame(history), use_container_width=True)
        else: st.info("No history yet.")
    with tab5:
        safe = {}
        for k,v in state.items():
            if k=="resumes": safe[k]=[{"name":r["name"],"len":len(r.get("text",""))} for r in v]
            elif k=="retrieved_candidates": safe[k]=[{kk:vv for kk,vv in c.items() if kk!="text"} for c in v]
            else: safe[k]=v
        st.markdown(f"<div class='state-json'>{json.dumps(safe,indent=2,default=str)}</div>", unsafe_allow_html=True)

    if st.button("🗑️ Reset State"):
        st.session_state.recruitment_state = initial_state()
        st.session_state.analysis_done = False
        st.success("State reset.")
        st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
# PAGE I — REQUEST HISTORY (SQLite)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "I · Request History":
    st.markdown('<div class="section-title">🗄️ Request History</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">All past analysis runs persisted in SQLite. Browse, inspect, or delete.</div>', unsafe_allow_html=True)

    requests = load_requests(limit=100)

    if not requests:
        st.info("No requests saved yet. Run at least one analysis (Page D).")
    else:
        # Summary table
        df = pd.DataFrame(requests)[["id","task","route","top_k","threshold",
                                      "n_retrieved","n_ranked","n_reports","created_at"]]
        df.columns = ["ID","Task","Route","Top-K","Threshold",
                      "Retrieved","Ranked","Reports","Timestamp"]
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### Inspect a Request")

        req_ids = [r["id"] for r in requests]
        sel_id  = st.selectbox("Select Request ID", req_ids,
                               format_func=lambda x: f"#{x} — {next(r['task'] for r in requests if r['id']==x)}")

        if sel_id:
            tab_res, tab_snap, tab_del = st.tabs(["📋 Candidate Results","🔎 State Snapshot","🗑️ Delete"])

            with tab_res:
                results = load_results(sel_id)
                if results:
                    st.dataframe(pd.DataFrame(results)[[
                        "candidate","rank","final_score","skill_match","experience",
                        "education","certifications","keyword_relevance","recommendation"
                    ]], use_container_width=True, hide_index=True)
                else:
                    st.info("No candidate results for this request.")

            with tab_snap:
                snap = load_history_snapshot(sel_id)
                if snap:
                    safe_snap = {k:v for k,v in snap.items()
                                 if k not in ("resumes","retrieved_candidates")}
                    st.markdown(f"<div class='state-json'>{json.dumps(safe_snap,indent=2,default=str)}</div>",
                                unsafe_allow_html=True)
                else:
                    st.info("No snapshot saved for this request.")

            with tab_del:
                st.warning(f"This will permanently delete request #{sel_id} and all linked results.")
                if st.button(f"🗑️ Delete Request #{sel_id}"):
                    delete_request(sel_id)
                    st.success(f"Deleted request #{sel_id}.")
                    st.rerun()
