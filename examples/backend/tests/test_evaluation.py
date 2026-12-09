import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.llm_provider import DeterministicMockProvider
from app.main import app, get_provider

TEST_EVAL_DB_URL = "sqlite:///./test_evaluation_suite.db"
engine = create_engine(TEST_EVAL_DB_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def reset_eval_state():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_provider] = lambda: DeterministicMockProvider(simulated_delay_s=0.0)
    yield
    app.dependency_overrides.clear()


client = TestClient(app)


def test_run_and_list_evaluations():
    run_res = client.post("/api/evaluations/run")
    assert run_res.status_code == 201
    body = run_res.json()
    assert body["total_cases"] == 4
    assert body["passed_cases"] == 4
    assert body["schema_pass_rate"] == 100.0
    assert len(body["results"]) == 4

    list_res = client.get("/api/evaluations")
    assert list_res.status_code == 200
    runs = list_res.json()
    assert len(runs) == 1
    assert runs[0]["id"] == body["id"]