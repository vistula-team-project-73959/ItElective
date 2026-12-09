from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.config import settings
from app.database import Base, engine, get_db
from app.evaluator import run_evaluation_benchmark, serialize_evaluation_run
from app.llm_provider import LlmOutputFormatError, LlmProvider, LlmUpstreamError, build_llm_provider
from app.models import ActionTask, DocumentAnalysis, EvaluationRun
from app.schemas import (
    AnalysisCreateRequest,
    AnalysisResponse,
    EvaluationRunResponse,
    StatsResponse,
    TaskResponse,
    TaskUpdateRequest,
)
from app.service import compute_stats, create_and_analyze_document, serialize_analysis, update_task


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Structured LLM document analysis, action task management, and benchmark evaluation API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_default_provider: LlmProvider = build_llm_provider()


def get_provider() -> LlmProvider:
    return _default_provider


@app.get("/health")
def health_check(provider: LlmProvider = Depends(get_provider)) -> dict:
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "provider": getattr(provider, "provider_name", "unknown"),
        "model": getattr(provider, "model_name", "unknown"),
    }


@app.get("/api/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)) -> StatsResponse:
    return compute_stats(db)


@app.post("/api/analyses", response_model=AnalysisResponse, status_code=status.HTTP_201_CREATED)
async def create_analysis(
    payload: AnalysisCreateRequest,
    db: Session = Depends(get_db),
    provider: LlmProvider = Depends(get_provider),
):
    try:
        record = await create_and_analyze_document(db=db, payload=payload, provider=provider)
        return serialize_analysis(record)
    except LlmUpstreamError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream LLM error: {exc}",
        ) from exc
    except LlmOutputFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Structured output validation failed: {exc}",
        ) from exc


@app.get("/api/analyses", response_model=list[AnalysisResponse])
def list_analyses(
    status_filter: str | None = Query(default=None, alias="status"),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    query = db.query(DocumentAnalysis)
    if status_filter:
        query = query.filter(DocumentAnalysis.status == status_filter.strip().upper())
    if category:
        query = query.filter(DocumentAnalysis.category == category.strip().upper())

    records = query.order_by(DocumentAnalysis.id.desc()).all()
    return [serialize_analysis(rec) for rec in records]


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(analysis_id: int, db: Session = Depends(get_db)):
    record = db.query(DocumentAnalysis).filter(DocumentAnalysis.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    return serialize_analysis(record)


@app.delete("/api/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(analysis_id: int, db: Session = Depends(get_db)):
    record = db.query(DocumentAnalysis).filter(DocumentAnalysis.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    db.delete(record)
    db.commit()
    return None


@app.patch("/api/tasks/{task_id}", response_model=TaskResponse)
def patch_task(task_id: int, payload: TaskUpdateRequest, db: Session = Depends(get_db)):
    task = db.query(ActionTask).filter(ActionTask.id == task_id).first()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    return update_task(db=db, task=task, updates=payload)


@app.delete("/api/tasks/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_task(task_id: int, db: Session = Depends(get_db)):
    task = db.query(ActionTask).filter(ActionTask.id == task_id).first()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    db.delete(task)
    db.commit()
    return None


@app.post("/api/evaluations/run", response_model=EvaluationRunResponse, status_code=status.HTTP_201_CREATED)
async def trigger_evaluation_run(
    db: Session = Depends(get_db),
    provider: LlmProvider = Depends(get_provider),
):
    return await run_evaluation_benchmark(db=db, provider=provider)


@app.get("/api/evaluations", response_model=list[EvaluationRunResponse])
def list_evaluation_runs(db: Session = Depends(get_db)):
    runs = db.query(EvaluationRun).order_by(EvaluationRun.id.desc()).all()
    return [serialize_evaluation_run(run) for run in runs]