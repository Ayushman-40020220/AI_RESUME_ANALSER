"""Streamlit Frontend Dashboard for AI Resume Analyzer & Job Matcher.

Run with:
    streamlit run frontend/dashboard.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure imports work regardless of current working directory
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from frontend.components.api_client import APIClient, DEFAULT_BACKEND_URL  # noqa: E402
from frontend.components.charts import (  # noqa: E402
    alignment_gauge,
    component_scores_bar,
    history_trend_chart,
    multi_job_comparison_chart,
    skill_gap_donut,
    skills_by_category_bar,
)
from frontend.components.styles import (  # noqa: E402
    inject_custom_css,
    render_disclaimer,
    render_evidence_box,
    render_hero,
    render_kpi_card,
    render_skill_badges,
)


st.set_page_config(
    page_title="AI Resume Analyzer & Job Matcher",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def _init_session_state() -> None:
    defaults = {
        "api_url": DEFAULT_BACKEND_URL,
        "auth_token": None,
        "user_info": None,
        "active_match": None,
        "batch_results": None,
        "auth_enabled": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


def _get_client() -> APIClient:
    return APIClient(base_url=st.session_state.api_url, token=st.session_state.auth_token)


def _render_auth_sidebar(client: APIClient) -> bool:
    """Render backend status and Login/Register form in the sidebar."""
    with st.sidebar:
        st.markdown("### ⚡ NeuralMatch Studio")
        st.caption("Explainable AI Resume Analyzer")

        with st.expander("Backend Connection", expanded=False):
            new_url = st.text_input("FastAPI URL", value=st.session_state.api_url)
            if new_url != st.session_state.api_url:
                st.session_state.api_url = new_url.rstrip("/")
                st.rerun()

        try:
            health = client.health()
            st.session_state.auth_enabled = bool(health.get("auth_enabled", True))
            st.success(f"API Online · {health.get('embedding_backend', 'local').split(':')[0]}")
            st.caption(
                f"Vector Index: `{health.get('vector_index_backend')}` | "
                f"OCR: `{'ON' if health.get('ocr_available') else 'OFF'}` | "
                f"Retention: `{health.get('data_retention_days')}d`"
            )
        except Exception as exc:
            st.error("Backend unreachable")
            st.caption(str(exc)[:140])
            return False

        st.divider()

        if st.session_state.auth_enabled:
            if st.session_state.user_info:
                user = st.session_state.user_info
                st.markdown(f"**Signed in as:** `{user['name']}`")
                st.caption(user["email"])
                if st.button("Sign Out", use_container_width=True):
                    st.session_state.auth_token = None
                    st.session_state.user_info = None
                    st.session_state.active_match = None
                    st.rerun()
            else:
                auth_tab_login, auth_tab_reg = st.tabs(["Sign In", "Register"])
                with auth_tab_login:
                    with st.form("login_form"):
                        email = st.text_input("Email")
                        password = st.text_input("Password", type="password")
                        submit = st.form_submit_button("Login", use_container_width=True)
                    if submit:
                        try:
                            data = client.login(email, password)
                            st.session_state.auth_token = data["access_token"]
                            st.session_state.user_info = data["user"]
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

                with auth_tab_reg:
                    with st.form("register_form"):
                        name = st.text_input("Full Name")
                        reg_email = st.text_input("Email", key="reg_email")
                        reg_pw = st.text_input("Password (min 8 chars)", type="password", key="reg_pw")
                        reg_submit = st.form_submit_button("Create Account", use_container_width=True)
                    if reg_submit:
                        try:
                            data = client.register(name, reg_email, reg_pw)
                            st.session_state.auth_token = data["access_token"]
                            st.session_state.user_info = data["user"]
                            st.success("Account created!")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
                return False
        else:
            st.info("Local dev mode (`AUTH_ENABLED=false`)")

    return True


def _render_navigation() -> str:
    with st.sidebar:
        st.divider()
        section = st.radio(
            "Dashboard Sections",
            [
                "Overview",
                "Upload Resume",
                "Resume Analysis",
                "Job Description",
                "Job Matching",
                "Skill Gap Analysis",
                "Match History",
                "Download Reports",
            ],
            label_visibility="visible",
        )
        st.divider()
        st.caption(
            "Privacy Notice: Your resumes are never sent to external AI services "
            "without explicit consent and can be deleted permanently at any time."
        )
    return section


# ---------------------------------------------------------------------------
# Section Views
# ---------------------------------------------------------------------------
def view_overview(client: APIClient) -> None:
    render_hero(
        "AI Resume Analyzer & Job Matcher",
        "Semantic embeddings, explainable skill alignment, gap diagnostics, and actionable learning roadmaps.",
    )
    try:
        resumes = client.list_resumes()
        jobs = client.list_jobs()
        matches = client.list_matches()
    except Exception as exc:
        st.error(str(exc))
        return

    avg_score = round(sum(m["overall_score"] for m in matches) / len(matches), 1) if matches else 0.0
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Resumes Analyzed", str(len(resumes)), "PDF / DOCX / TXT")
    with col2:
        render_kpi_card("Job Descriptions", str(len(jobs)), "Structured & indexed")
    with col3:
        render_kpi_card("Average Alignment", f"{avg_score:.1f}%", f"{len(matches)} evaluations")
    with col4:
        best = max((m["overall_score"] for m in matches), default=0.0)
        render_kpi_card("Top Alignment", f"{best:.1f}%", "Highest recorded match")

    st.markdown("")
    left, right = st.columns([1.25, 1])
    with left:
        if matches:
            st.plotly_chart(history_trend_chart(matches[:15]), use_container_width=True)
        else:
            st.markdown(
                """
                <div class="glass-card">
                    <h4>Welcome to Your AI Career Intelligence Workspace</h4>
                    <p style="color:#94A3B8;">Start by uploading a resume in <b>Upload Resume</b>,
                    add one or more target roles in <b>Job Description</b>, and run an explainable match
                    in <b>Job Matching</b>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("#### Recent Analysis Results")
        if matches:
            df = pd.DataFrame(
                [
                    {
                        "ID": m["id"],
                        "Resume": m["resume_filename"][:22],
                        "Job Role": m["job_title"][:24],
                        "Overall %": round(m["overall_score"], 1),
                        "Skills %": round(m["skill_score"], 1),
                    }
                    for m in matches[:8]
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.caption("No analyses yet.")

    render_disclaimer(
        "Alignment scores are informational heuristics for self-review — not hiring probabilities "
        "or automated candidate-ranking decisions."
    )


def view_upload_resume(client: APIClient) -> None:
    render_hero(
        "Upload & Parse Resume",
        "Supports PDF (with OCR fallback for scanned pages), DOCX (paragraphs & tables), and TXT files.",
    )
    uploaded = st.file_uploader(
        "Choose a resume file (max 10 MB)",
        type=["pdf", "docx", "txt"],
        help="File extension, size, and actual binary signatures are validated before parsing.",
    )
    consent_note = st.checkbox(
        "I understand my resume will be parsed locally by this backend and stored privately under my account.",
        value=True,
    )

    if uploaded is not None:
        st.markdown(
            f'<div class="glass-card"><b>Selected file:</b> `{uploaded.name}` &nbsp;|&nbsp; '
            f'<b>Size:</b> {uploaded.size / 1024:.1f} KB</div>',
            unsafe_allow_html=True,
        )
        if st.button("Analyze & Save Resume", disabled=not consent_note):
            with st.spinner("Extracting text, identifying sections, and running context-aware NLP skill extraction..."):
                try:
                    result = client.upload_resume(
                        filename=uploaded.name,
                        file_bytes=uploaded.getvalue(),
                        content_type=uploaded.type or "application/octet-stream",
                    )
                    st.success(
                        f"Parsed **{result['filename']}** via `{result['extraction_method']}` "
                        f"— detected **{len(result['skills'])}** normalized skill(s)!"
                    )
                    c1, c2 = st.columns([1, 1.2])
                    with c1:
                        st.markdown("#### Contact Information")
                        contact = result.get("contact_information", {})
                        st.json(contact)
                    with c2:
                        st.markdown("#### Extracted Skills")
                        render_skill_badges([s["skill_name"] for s in result["skills"]], variant="neutral")
                    if result.get("skills_by_category"):
                        st.plotly_chart(skills_by_category_bar(result["skills_by_category"]), use_container_width=True)
                except Exception as exc:
                    st.error(str(exc))


def view_resume_analysis(client: APIClient) -> None:
    render_hero(
        "Resume Analysis Inspector",
        "Explore parsed sections, normalized skill categories, supporting evidence sentences, and deletion controls.",
    )
    try:
        resumes = client.list_resumes()
    except Exception as exc:
        st.error(str(exc))
        return

    if not resumes:
        st.info("No resumes uploaded yet. Go to **Upload Resume** to get started.")
        return

    options = {f"#{r['id']} · {r['filename']} ({r['skill_count']} skills)": r["id"] for r in resumes}
    choice = st.selectbox("Select Resume", list(options.keys()))
    resume_id = options[choice]

    try:
        detail = client.get_resume(resume_id)
    except Exception as exc:
        st.error(str(exc))
        return

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.caption(f"Extraction method: `{detail['extraction_method']}` | Uploaded: `{detail['upload_date'][:19]}`")
    with top_r:
        if st.button("Delete Resume Permanently", type="secondary"):
            try:
                client.delete_resume(resume_id)
                st.success("Resume and linked records deleted.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    tabs = st.tabs(["Skills & Evidence", "Parsed Sections", "Category Chart", "Cleaned Text"])
    with tabs[0]:
        for cat, skill_list in detail.get("skills_by_category", {}).items():
            st.markdown(f"**{cat}** ({len(skill_list)})")
            render_skill_badges(skill_list, variant="neutral")
        st.markdown("#### Supporting Evidence Sentences")
        for s in detail.get("skills", []):
            render_evidence_box(
                f"{s['skill_name']} · {s['category']} · conf {s['confidence']:.2f}",
                s.get("evidence_text", ""),
            )

    with tabs[1]:
        secs = detail.get("sections", {})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Education")
            for item in secs.get("education", []) or ["No education entries detected."]:
                st.markdown(f"- {item}")
            st.markdown("#### Certifications")
            for item in secs.get("certifications", []) or ["No certifications detected."]:
                st.markdown(f"- {item}")
        with c2:
            st.markdown("#### Experience")
            for item in secs.get("experience", []) or ["No experience entries detected."]:
                st.markdown(f"- {item}")
            st.markdown("#### Projects")
            for item in secs.get("projects", []) or ["No project entries detected."]:
                st.markdown(f"- {item}")

    with tabs[2]:
        if detail.get("skills_by_category"):
            st.plotly_chart(skills_by_category_bar(detail["skills_by_category"]), use_container_width=True)
        else:
            st.caption("No skills detected for chart rendering.")

    with tabs[3]:
        st.text_area("Extracted & Cleaned Resume Text", value=detail["extracted_text"], height=360)


def view_job_description(client: APIClient) -> None:
    render_hero(
        "Job Description Analyzer",
        "Paste or upload job descriptions to extract required/preferred skills, responsibilities, and structured JSON.",
    )
    tab_add, tab_saved = st.tabs(["Add & Analyze Job", "Saved Job Descriptions"])

    with tab_add:
        jd_file = st.file_uploader("Optional: Upload JD (.txt)", type=["txt"])
        default_text = jd_file.getvalue().decode("utf-8", errors="ignore") if jd_file else ""
        with st.form("job_form"):
            c1, c2 = st.columns(2)
            with c1:
                title = st.text_input("Job Title (optional — auto-inferred if blank)", placeholder="e.g. ML Engineer")
            with c2:
                company = st.text_input("Company (optional)", placeholder="e.g. Acme AI Labs")
            description = st.text_area(
                "Job Description Text",
                value=default_text,
                height=260,
                placeholder="Paste responsibilities, required skills, preferred qualifications, education & experience...",
            )
            submitted = st.form_submit_button("Analyze & Save Job Description", use_container_width=True)

        if submitted:
            try:
                job = client.create_job(title=title, company=company, description=description)
                st.success(f"Saved **{job['title']}** ({len(job['skills'])} extracted skills).")
                req = [s["skill_name"] for s in job["skills"] if s["importance"] == "required"]
                pref = [s["skill_name"] for s in job["skills"] if s["importance"] == "preferred"]
                sc1, sc2 = st.columns(2)
                with sc1:
                    st.markdown("**Required Skills**")
                    render_skill_badges(req, variant="miss-req")
                with sc2:
                    st.markdown("**Preferred Skills**")
                    render_skill_badges(pref, variant="miss-pref")
                with st.expander("View Structured JSON Representation", expanded=False):
                    st.json(job.get("structured_data", {}))
            except Exception as exc:
                st.error(str(exc))

    with tab_saved:
        try:
            jobs = client.list_jobs()
        except Exception as exc:
            st.error(str(exc))
            return
        if not jobs:
            st.info("No saved job descriptions yet.")
            return
        for j in jobs:
            with st.expander(f"#{j['id']} · {j['title']} — {j['company'] or 'Unspecified'} ({j['required_skill_count']} req / {j['preferred_skill_count']} pref)"):
                try:
                    jd = client.get_job(j["id"])
                    req = [s["skill_name"] for s in jd["skills"] if s["importance"] == "required"]
                    pref = [s["skill_name"] for s in jd["skills"] if s["importance"] == "preferred"]
                    st.markdown("**Required:**")
                    render_skill_badges(req, variant="neutral")
                    st.markdown("**Preferred:**")
                    render_skill_badges(pref, variant="related")
                    st.json(jd.get("structured_data", {}))
                    if st.button(f"Delete Job #{j['id']}", key=f"del_job_{j['id']}"):
                        client.delete_job(j["id"])
                        st.rerun()
                except Exception as exc:
                    st.error(str(exc))


def view_job_matching(client: APIClient) -> None:
    render_hero(
        "Explainable Semantic Matching Engine",
        "Configure scoring weights, compare one resume against one or multiple roles, or run FAISS semantic search.",
    )
    try:
        resumes = client.list_resumes()
        jobs = client.list_jobs()
    except Exception as exc:
        st.error(str(exc))
        return

    if not resumes or not jobs:
        st.warning("Upload at least one resume and save at least one job description to run matching.")
        return

    r_opts = {f"#{r['id']} · {r['filename']}": r["id"] for r in resumes}
    j_opts = {f"#{j['id']} · {j['title']} ({j['company'] or 'N/A'})": j["id"] for j in jobs}

    with st.expander("Configurable Scoring Weights (auto-normalized to 100%)", expanded=True):
        wc1, wc2, wc3, wc4 = st.columns(4)
        w_sem = wc1.slider("Semantic Similarity", 0.0, 1.0, 0.35, 0.05)
        w_sk = wc2.slider("Skill Coverage", 0.0, 1.0, 0.40, 0.05)
        w_pr = wc3.slider("Project Evidence", 0.0, 1.0, 0.15, 0.05)
        w_ex = wc4.slider("Experience Evidence", 0.0, 1.0, 0.10, 0.05)
    weights = {"semantic": w_sem, "skills": w_sk, "projects": w_pr, "experience": w_ex}

    tab_single, tab_multi, tab_faiss = st.tabs(["Single Match", "Compare Multiple Roles", "FAISS Vector Search"])

    with tab_single:
        c1, c2 = st.columns(2)
        sel_r = c1.selectbox("Resume", list(r_opts.keys()), key="single_r")
        sel_j = c2.selectbox("Job Description", list(j_opts.keys()), key="single_j")
        if st.button("Run Explainable Match", use_container_width=True):
            with st.spinner("Encoding embeddings and generating explainable alignment report..."):
                try:
                    match = client.match(r_opts[sel_r], j_opts[sel_j], weights=weights)
                    st.session_state.active_match = match
                except Exception as exc:
                    st.error(str(exc))

        active = st.session_state.active_match
        if active:
            exp = active.get("explanation", {})
            st.markdown(f"### Alignment Report — `{active['job_title']}` vs `{active['resume_filename']}`")
            g1, g2 = st.columns([1, 1.45])
            with g1:
                st.plotly_chart(alignment_gauge(active["overall_score"]), use_container_width=True)
            with g2:
                st.plotly_chart(
                    component_scores_bar(
                        active["semantic_score"],
                        active["skill_score"],
                        active["project_score"],
                        active["experience_score"],
                        exp.get("weights", weights),
                    ),
                    use_container_width=True,
                )

            st.caption(
                f"**Formula:** `{exp.get('formula')}` | **Raw Cosine:** `{exp.get('raw_cosine_similarity')}` | "
                f"**Backend:** `{exp.get('embedding_backend')}`"
            )

            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("#### Recognized Matching Skills")
                render_skill_badges([m["skill_name"] for m in exp.get("matching_skills", [])], variant="match")
            with sc2:
                st.markdown("#### Skills Not Detected")
                render_skill_badges([m["skill_name"] for m in exp.get("missing_required_skills", [])], variant="miss-req")
                render_skill_badges([m["skill_name"] for m in exp.get("missing_preferred_skills", [])], variant="miss-pref")

            st.markdown("#### Evidence Extracted from Resume")
            for ev in exp.get("relevant_evidence", [])[:8]:
                render_evidence_box(ev.get("source", "Resume"), ev.get("quote", ""))

            render_disclaimer(exp.get("disclaimer", ""))

    with tab_multi:
        sel_r_m = st.selectbox("Resume to Benchmark", list(r_opts.keys()), key="multi_r")
        sel_js = st.multiselect("Select Job Descriptions (2+ recommended)", list(j_opts.keys()), default=list(j_opts.keys())[:4])
        if st.button("Compare Across Selected Roles", disabled=len(sel_js) == 0):
            with st.spinner("Running batch semantic and skill comparisons..."):
                try:
                    batch = client.batch_match(r_opts[sel_r_m], [j_opts[k] for k in sel_js], weights=weights)
                    st.session_state.batch_results = batch
                except Exception as exc:
                    st.error(str(exc))

        batch = st.session_state.batch_results
        if batch and batch.get("results"):
            st.plotly_chart(multi_job_comparison_chart(batch["results"]), use_container_width=True)
            df = pd.DataFrame(
                [
                    {
                        "Match ID": m["id"],
                        "Job Title": m["job_title"],
                        "Company": m["job_company"],
                        "Overall %": m["overall_score"],
                        "Semantic %": m["semantic_score"],
                        "Skill %": m["skill_score"],
                        "Project %": m["project_score"],
                        "Experience %": m["experience_score"],
                    }
                    for m in batch["results"]
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

    with tab_faiss:
        sel_r_f = st.selectbox("Resume for Vector Search", list(r_opts.keys()), key="faiss_r")
        top_k = st.slider("Top-K Closest Roles", 1, min(10, len(jobs)), min(5, len(jobs)))
        if st.button("Search Similar Job Descriptions"):
            with st.spinner("Querying vector similarity index..."):
                try:
                    res = client.semantic_search_jobs(r_opts[sel_r_f], top_k=top_k)
                    st.caption(f"Index: `{res.get('vector_index_backend')}` | Embeddings: `{res.get('embedding_backend')}`")
                    hits = res.get("hits", [])
                    if hits:
                        df = pd.DataFrame(
                            [
                                {
                                    "Job ID": h["metadata"]["job_id"],
                                    "Job Title": h["metadata"]["title"],
                                    "Company": h["metadata"]["company"],
                                    "Cosine Similarity": h["score"],
                                }
                                for h in hits
                            ]
                        )
                        st.dataframe(df, use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(str(exc))


def view_skill_gap_analysis(client: APIClient) -> None:
    render_hero(
        "Skill Gap Analysis & Learning Roadmap",
        "Four-bucket skill categorization paired with honest study topics, project ideas, and portfolio tips.",
    )
    try:
        matches = client.list_matches()
    except Exception as exc:
        st.error(str(exc))
        return

    if not matches:
        st.info("Run at least one match in **Job Matching** to unlock skill-gap diagnostics.")
        return

    m_opts = {f"#{m['id']} · {m['resume_filename']} → {m['job_title']} ({m['overall_score']:.1f}%)": m["id"] for m in matches}
    chosen = st.selectbox("Select Analysis", list(m_opts.keys()))
    detail = client.get_match(m_opts[chosen])
    exp = detail.get("explanation", {})

    matched = exp.get("matching_skills", [])
    miss_req = exp.get("missing_required_skills", [])
    miss_pref = exp.get("missing_preferred_skills", [])
    related = exp.get("related_skills_to_verify", [])

    c_chart, c_sum = st.columns([1, 1.3])
    with c_chart:
        st.plotly_chart(skill_gap_donut(len(matched), len(miss_req), len(miss_pref), len(related)), use_container_width=True)
    with c_sum:
        st.markdown("#### 1. Matching Skills")
        render_skill_badges([x["skill_name"] for x in matched], variant="match")
        st.markdown("#### 2. Required Skills Not Detected")
        render_skill_badges([x["skill_name"] for x in miss_req], variant="miss-req")
        st.markdown("#### 3. Preferred Skills Not Detected")
        render_skill_badges([x["skill_name"] for x in miss_pref], variant="miss-pref")
        st.markdown("#### 4. Related Skills to Verify")
        for r in related:
            render_evidence_box(
                f"Target: {r['target_skill']} ({r['importance']})",
                r["note"],
            )
        if not related:
            st.caption("No adjacent skills requiring verification.")

    recs = exp.get("recommendations", {})
    st.divider()
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown("### 📚 Topics to Study")
        for topic in recs.get("study_topics", []) or []:
            st.markdown(f"- **{topic['skill']}** (`{topic['priority']}`): {topic['guidance']}")
        st.markdown("### 🔭 Technologies to Explore")
        for tech in recs.get("technologies_to_explore", []) or []:
            st.markdown(f"- {tech}")
    with rc2:
        st.markdown("### 🛠️ Suggested Practical Projects")
        for proj in recs.get("suggested_projects", []) or []:
            st.markdown(f"- {proj}")
        st.markdown("### ✨ Portfolio Improvements")
        for tip in recs.get("portfolio_improvements", []) or []:
            st.markdown(f"- {tip}")

    if recs.get("integrity_note"):
        render_disclaimer(recs["integrity_note"])


def view_match_history(client: APIClient) -> None:
    render_hero(
        "Match History & Audit Trail",
        "Review past resume-to-job alignment evaluations and inspect full scoring breakdowns.",
    )
    try:
        matches = client.list_matches()
    except Exception as exc:
        st.error(str(exc))
        return

    if not matches:
        st.info("No historical analyses found.")
        return

    st.plotly_chart(history_trend_chart(matches), use_container_width=True)
    df = pd.DataFrame(
        [
            {
                "ID": m["id"],
                "Resume": m["resume_filename"],
                "Job Title": m["job_title"],
                "Company": m["job_company"],
                "Overall %": m["overall_score"],
                "Semantic %": m["semantic_score"],
                "Skills %": m["skill_score"],
                "Projects %": m["project_score"],
                "Experience %": m["experience_score"],
                "Date": m["created_at"][:19].replace("T", " "),
            }
            for m in matches
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    pick = st.selectbox("Inspect Match Details", [m["id"] for m in matches])
    if pick:
        detail = client.get_match(int(pick))
        with st.expander(f"Full Explainability JSON for Match #{pick}", expanded=False):
            st.json(detail)


def view_download_reports(client: APIClient) -> None:
    render_hero(
        "Download Analysis Reports",
        "Export formatted ReportLab PDF alignment reports or raw structured JSON payloads.",
    )
    try:
        matches = client.list_matches()
    except Exception as exc:
        st.error(str(exc))
        return

    if not matches:
        st.info("Run an analysis first to generate downloadable reports.")
        return

    m_opts = {f"#{m['id']} · {m['resume_filename']} → {m['job_title']} ({m['overall_score']:.1f}%)": m["id"] for m in matches}
    chosen = st.selectbox("Choose Evaluation Report", list(m_opts.keys()))
    match_id = m_opts[chosen]

    detail = client.get_match(match_id)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Prepare PDF Report", use_container_width=True):
            with st.spinner("Rendering ReportLab PDF..."):
                try:
                    pdf_bytes = client.download_pdf_report(match_id)
                    st.download_button(
                        label="⬇️ Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"alignment_report_match_{match_id}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(str(exc))
    with col2:
        st.download_button(
            label="⬇️ Download JSON Report",
            data=json.dumps(detail, indent=2),
            file_name=f"alignment_report_match_{match_id}.json",
            mime="application/json",
            use_container_width=True,
        )

    render_disclaimer(detail.get("explanation", {}).get("disclaimer", ""))


def main() -> None:
    client = _get_client()
    ready = _render_auth_sidebar(client)
    if not ready:
        render_hero(
            "AI Resume Analyzer & Job Matcher",
            "Sign in or create an account in the left sidebar to securely upload resumes, analyze roles, and store your match history.",
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            render_kpi_card("Document Intelligence", "PDF · DOCX · TXT", "PyMuPDF + Tesseract OCR")
        with col2:
            render_kpi_card("Semantic Matching", "MiniLM + FAISS", "Configurable, explainable weights")
        with col3:
            render_kpi_card("Privacy First", "JWT + Bcrypt", "Strict per-user ownership & deletion")
        return

    section = _render_navigation()
    dispatch = {
        "Overview": view_overview,
        "Upload Resume": view_upload_resume,
        "Resume Analysis": view_resume_analysis,
        "Job Description": view_job_description,
        "Job Matching": view_job_matching,
        "Skill Gap Analysis": view_skill_gap_analysis,
        "Match History": view_match_history,
        "Download Reports": view_download_reports,
    }
    dispatch[section](client)


if __name__ == "__main__":
    main()
