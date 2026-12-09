import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.database import Base, get_db
from app.llm_provider import DeterministicMockProvider, LlmTimeoutError, LlmUpstreamError
from app.main import app, get_provider

TEST_DB_URL = "sqlite:///./test_suite.db"
engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def reset_db_and_provider():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_provider] = lambda: DeterministicMockProvider()
    yield
    app.dependency_overrides.clear()


client = TestClient(app)


def test_full_crud_task_toggle_and_sql_stats():
    create_res = client.post(
        "/api/analyses",
        json={
            "title": "Backend Release Plan",
            "category": "Engineering",
            "raw_text": "Urgent: fix database migration script. Write integration tests for REST API.",
        },
    )
    assert create_res.status_code == 201
    data = create_res.json()
    doc_id = data["id"]
    assert data["status"] == "COMPLETED"
    assert len(data["tasks"]) == 2
    task_id = data["tasks"][0]["id"]

    toggle_res = client.patch(f"/api/tasks/{task_id}", json={"is_done": True})
    assert toggle_res.status_code == 200
    assert toggle_res.json()["is_done"] is True

    patch_res = client.patch(f"/api/analyses/{doc_id}", json={"summary": "Edited summary text"})
    assert patch_res.status_code == 200
    assert patch_res.json()["summary"] == "Edited summary text"

    stats_res = client.get("/api/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert stats["total_documents"] == 1
    assert stats["completed_tasks"] == 1
    assert stats["by_category"][0]["category"] == "ENGINEERING"

    del_res = client.delete(f"/api/analyses/{doc_id}")
    assert del_res.status_code == 204
    assert client.get(f"/api/analyses/{doc_id}").status_code == 404


def test_validation_error_422():
    res = client.post("/api/analyses", json={"title": "A", "raw_text": "short"})
    assert res.status_code == 422


def test_upstream_timeout_504_and_failed_status_persisted():
    class TimeoutProvider:
        async def analyze_document(self, text: str):
            raise LlmTimeoutError("Simulated timeout")

    app.dependency_overrides[get_provider] = lambda: TimeoutProvider()
    res = client.post(
        "/api/analyses",
        json={"title": "Timeout Test", "category": "OPS", "raw_text": "Valid length document text here."},
    )
    assert res.status_code == 504

    list_res = client.get("/api/analyses?status=FAILED")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1
    assert list_res.json()[0]["status"] == "FAILED"


def test_upstream_error_502():
    class BrokenProvider:
        async def analyze_document(self, text: str):
            raise LlmUpstreamError("Invalid JSON after retries")

    app.dependency_overrides[get_provider] = lambda: BrokenProvider()
    res = client.post(
        "/api/analyses",
        json={"title": "Broken JSON", "category": "OPS", "raw_text": "Valid length document text here."},
    )
    assert res.status_code == 502