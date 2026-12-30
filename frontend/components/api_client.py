"""REST API client connecting the Streamlit frontend to the FastAPI backend."""

import os
from typing import Any, Dict, List, Optional

import requests


DEFAULT_BACKEND_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000").rstrip("/")


class APIClient:
    """Thin HTTP client wrapping all FastAPI endpoints with Bearer JWT support."""

    def __init__(self, base_url: str = DEFAULT_BACKEND_URL, token: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    @property
    def headers(self) -> Dict[str, str]:
        hdrs: Dict[str, str] = {}
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
        return hdrs

    def _handle(self, resp: requests.Response) -> Any:
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        if resp.headers.get("content-type", "").startswith("application/json"):
            return resp.json()
        return resp.content

    def health(self) -> Dict[str, Any]:
        return self._handle(requests.get(f"{self.base_url}/api/health", timeout=8))

    # Auth
    def register(self, name: str, email: str, password: str) -> Dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/api/auth/register",
            json={"name": name, "email": email, "password": password},
            timeout=15,
        )
        return self._handle(resp)

    def login(self, email: str, password: str) -> Dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/api/auth/login",
            json={"email": email, "password": password},
            timeout=15,
        )
        return self._handle(resp)

    def me(self) -> Dict[str, Any]:
        return self._handle(requests.get(f"{self.base_url}/api/auth/me", headers=self.headers, timeout=10))

    # Resumes
    def upload_resume(self, filename: str, file_bytes: bytes, content_type: str = "application/octet-stream") -> Dict[str, Any]:
        files = {"file": (filename, file_bytes, content_type)}
        resp = requests.post(
            f"{self.base_url}/api/resumes/upload",
            headers=self.headers,
            files=files,
            timeout=60,
        )
        return self._handle(resp)

    def list_resumes(self) -> List[Dict[str, Any]]:
        return self._handle(requests.get(f"{self.base_url}/api/resumes", headers=self.headers, timeout=15))

    def get_resume(self, resume_id: int) -> Dict[str, Any]:
        return self._handle(requests.get(f"{self.base_url}/api/resumes/{resume_id}", headers=self.headers, timeout=15))

    def delete_resume(self, resume_id: int) -> Dict[str, Any]:
        return self._handle(requests.delete(f"{self.base_url}/api/resumes/{resume_id}", headers=self.headers, timeout=15))

    # Jobs
    def create_job(self, title: Optional[str], company: str, description: str) -> Dict[str, Any]:
        payload = {"title": title or None, "company": company, "description": description}
        resp = requests.post(f"{self.base_url}/api/jobs", headers=self.headers, json=payload, timeout=30)
        return self._handle(resp)

    def list_jobs(self) -> List[Dict[str, Any]]:
        return self._handle(requests.get(f"{self.base_url}/api/jobs", headers=self.headers, timeout=15))

    def get_job(self, job_id: int) -> Dict[str, Any]:
        return self._handle(requests.get(f"{self.base_url}/api/jobs/{job_id}", headers=self.headers, timeout=15))

    def delete_job(self, job_id: int) -> Dict[str, Any]:
        return self._handle(requests.delete(f"{self.base_url}/api/jobs/{job_id}", headers=self.headers, timeout=15))

    # Matching & Reports
    def match(self, resume_id: int, job_id: int, weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"resume_id": resume_id, "job_id": job_id}
        if weights:
            payload["weights"] = weights
        resp = requests.post(f"{self.base_url}/api/match", headers=self.headers, json=payload, timeout=60)
        return self._handle(resp)

    def batch_match(self, resume_id: int, job_ids: List[int], weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"resume_id": resume_id, "job_ids": job_ids}
        if weights:
            payload["weights"] = weights
        resp = requests.post(f"{self.base_url}/api/match/batch", headers=self.headers, json=payload, timeout=90)
        return self._handle(resp)

    def semantic_search_jobs(self, resume_id: int, top_k: int = 5) -> Dict[str, Any]:
        resp = requests.get(
            f"{self.base_url}/api/match/semantic-search/{resume_id}",
            headers=self.headers,
            params={"top_k": top_k},
            timeout=60,
        )
        return self._handle(resp)

    def list_matches(self) -> List[Dict[str, Any]]:
        return self._handle(requests.get(f"{self.base_url}/api/matches", headers=self.headers, timeout=15))

    def get_match(self, match_id: int) -> Dict[str, Any]:
        return self._handle(requests.get(f"{self.base_url}/api/matches/{match_id}", headers=self.headers, timeout=15))

    def download_pdf_report(self, match_id: int) -> bytes:
        resp = requests.get(
            f"{self.base_url}/api/matches/{match_id}/report/pdf",
            headers=self.headers,
            timeout=45,
        )
        return self._handle(resp)
