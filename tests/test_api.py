"""End-to-end API integration tests covering auth, uploads, jobs, matching, security, and PDF export."""

import pymupdf as fitz


def _build_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((45, 55), text, fontsize=9.5)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "healthy"


def test_unauthenticated_access_blocked(client):
    assert client.get("/api/resumes").status_code == 401
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/matches").status_code == 401


def test_invalid_file_uploads_rejected(client, auth_headers):
    # Unsupported extension
    r_ext = client.post(
        "/api/resumes/upload",
        headers=auth_headers,
        files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert r_ext.status_code == 415

    # Spoofed PDF magic header
    r_pdf = client.post(
        "/api/resumes/upload",
        headers=auth_headers,
        files={"file": ("fake.pdf", b"not really a pdf document", "application/pdf")},
    )
    assert r_pdf.status_code == 400

    # Empty file
    r_empty = client.post(
        "/api/resumes/upload",
        headers=auth_headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert r_empty.status_code == 400


def test_full_workflow_upload_job_match_pdf_and_ownership(
    client,
    auth_headers,
    second_user_headers,
    sample_ml_resume_text,
    sample_ml_jd_text,
    sample_backend_jd_text,
):
    # 1. Upload PDF resume
    pdf_bytes = _build_pdf(sample_ml_resume_text)
    up_resp = client.post(
        "/api/resumes/upload",
        headers=auth_headers,
        files={"file": ("aarav_resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 201
    resume_data = up_resp.json()
    resume_id = resume_data["id"]
    assert len(resume_data["skills"]) >= 10

    # 2. Unauthorized user cannot read or delete another user's resume
    assert client.get(f"/api/resumes/{resume_id}", headers=second_user_headers).status_code == 403
    assert client.delete(f"/api/resumes/{resume_id}", headers=second_user_headers).status_code == 403

    # 3. Create two job descriptions
    j1_resp = client.post(
        "/api/jobs",
        headers=auth_headers,
        json={"description": sample_ml_jd_text},
    )
    j2_resp = client.post(
        "/api/jobs",
        headers=auth_headers,
        json={"description": sample_backend_jd_text},
    )
    assert j1_resp.status_code == 201
    assert j2_resp.status_code == 201
    ml_job_id = j1_resp.json()["id"]
    be_job_id = j2_resp.json()["id"]

    # 4. Run single match
    m_resp = client.post(
        "/api/match",
        headers=auth_headers,
        json={
            "resume_id": resume_id,
            "job_id": ml_job_id,
            "weights": {"semantic": 0.35, "skills": 0.40, "projects": 0.15, "experience": 0.10},
        },
    )
    assert m_resp.status_code == 201
    match_data = m_resp.json()
    match_id = match_data["id"]
    assert match_data["overall_score"] > 0

    # 5. Unauthorized user cannot view match or PDF
    assert client.get(f"/api/matches/{match_id}", headers=second_user_headers).status_code == 403
    assert client.get(f"/api/matches/{match_id}/report/pdf", headers=second_user_headers).status_code == 403

    # 6. Batch match compares ML resume vs both JDs
    batch_resp = client.post(
        "/api/match/batch",
        headers=auth_headers,
        json={"resume_id": resume_id, "job_ids": [ml_job_id, be_job_id]},
    )
    assert batch_resp.status_code == 201
    results = batch_resp.json()["results"]
    assert len(results) == 2
    assert results[0]["job_id"] == ml_job_id  # ML resume aligns better with ML Engineer JD

    # 7. Semantic search endpoint
    ss_resp = client.get(f"/api/match/semantic-search/{resume_id}?top_k=2", headers=auth_headers)
    assert ss_resp.status_code == 200
    assert len(ss_resp.json()["hits"]) == 2

    # 8. Download PDF report
    pdf_resp = client.get(f"/api/matches/{match_id}/report/pdf", headers=auth_headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    # 9. Verify listing endpoints
    assert len(client.get("/api/resumes", headers=auth_headers).json()) == 1
    assert len(client.get("/api/jobs", headers=auth_headers).json()) == 2
    assert len(client.get("/api/matches", headers=auth_headers).json()) == 3

    # 10. Delete resume cascades matches
    del_resp = client.delete(f"/api/resumes/{resume_id}", headers=auth_headers)
    assert del_resp.status_code == 200
    assert client.get(f"/api/resumes/{resume_id}", headers=auth_headers).status_code == 404
    assert len(client.get("/api/matches", headers=auth_headers).json()) == 0
