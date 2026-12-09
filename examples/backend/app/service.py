import json
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.llm_provider import (
    LlmOutputFormatError,
    LlmProvider,
    LlmProviderError,
    LlmUpstreamError,
)
from app.models import ActionTask, DocumentAnalysis
from app.schemas import AnalysisCreateRequest, StatsResponse, StructuredAnalysisPayload, TaskUpdateRequest


def serialize_analysis(analysis: DocumentAnalysis) -> dict:
    key_points: list[str] = []
    if analysis.key_points_json:
        try:
            parsed = json.loads(analysis.key_points_json)
            if isinstance(parsed, list):
                key_points = [str(item) for item in parsed]
        except json.JSONDecodeError:
            key_points = []

    return {
        "id": analysis.id,
        "title": analysis.title,
        "category": analysis.category,
        "raw_text": analysis.raw_text,
        "status": analysis.status,
        "summary": analysis.summary,
        "sentiment": analysis.sentiment,
        "urgency": analysis.urgency,
        "key_points": key_points,
        "provider_used": analysis.provider_used,
        "model_used": analysis.model_used,
        "retry_count": analysis.retry_count,
        "latency_ms": analysis.latency_ms,
        "error_message": analysis.error_message,
        "created_at": analysis.created_at,
        "updated_at": analysis.updated_at,
        "tasks": analysis.tasks,
    }


async def run_structured_extraction_with_retry(
    provider: LlmProvider,
    text: str,
    max_retries: int | None = None,
) -> tuple[StructuredAnalysisPayload, float, int]:
    retries_limit = max_retries if max_retries is not None else settings.llm_max_retries
    repair_hint: str | None = None
    total_latency_ms = 0.0
    retries_used = 0
    last_error: Exception | None = None

    for attempt in range(retries_limit + 1):
        try:
            raw_json, call_latency, _ = await provider.analyze_document(text, repair_hint=repair_hint)
            total_latency_ms += call_latency
            payload = StructuredAnalysisPayload.model_validate_json(raw_json)
            return payload, round(total_latency_ms, 2), retries_used
        except LlmUpstreamError:
            raise
        except (LlmOutputFormatError, ValueError, LlmProviderError) as exc:
            last_error = exc
            if attempt < retries_limit:
                retries_used += 1
                repair_hint = (
                    f"Validation/JSON error on attempt {attempt + 1}: {exc}. "
                    "Ensure valid JSON matching summary, sentiment, urgency, key_points, and tasks."
                )
            else:
                break

    raise LlmOutputFormatError(f"Failed to produce valid structured output after retries: {last_error}")


async def create_and_analyze_document(
    db: Session,
    payload: AnalysisCreateRequest,
    provider: LlmProvider,
) -> DocumentAnalysis:
    record = DocumentAnalysis(
        title=payload.title.strip(),
        category=payload.category.strip().upper(),
        raw_text=payload.raw_text.strip(),
        status="PENDING",
        provider_used=getattr(provider, "provider_name", "unknown"),
        model_used=getattr(provider, "model_name", "unknown"),
        retry_count=0,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    try:
        extracted, total_latency_ms, retries_used = await run_structured_extraction_with_retry(
            provider=provider,
            text=record.raw_text,
        )
    except LlmUpstreamError as exc:
        record.status = "FAILED"
        record.error_message = str(exc)
        db.commit()
        db.refresh(record)
        raise
    except Exception as exc:
        record.status = "FAILED"
        record.error_message = str(exc)
        db.commit()
        db.refresh(record)
        raise LlmOutputFormatError(str(exc)) from exc

    record.status = "COMPLETED"
    record.summary = extracted.summary
    record.sentiment = extracted.sentiment
    record.urgency = extracted.urgency
    record.key_points_json = json.dumps(extracted.key_points)
    record.retry_count = retries_used
    record.latency_ms = total_latency_ms
    record.error_message = None

    for item in extracted.tasks:
        db.add(
            ActionTask(
                analysis_id=record.id,
                title=item.title,
                priority=item.priority,
                due_hint=item.due_hint,
                is_completed=False,
            )
        )

    db.commit()
    db.refresh(record)
    return record


def update_task(db: Session, task: ActionTask, updates: TaskUpdateRequest) -> ActionTask:
    if updates.title is not None:
        task.title = updates.title.strip()
    if updates.priority is not None:
        task.priority = updates.priority
    if updates.due_hint is not None:
        task.due_hint = updates.due_hint
    if updates.is_completed is not None:
        task.is_completed = updates.is_completed

    db.commit()
    db.refresh(task)
    return task


def compute_stats(db: Session) -> StatsResponse:
    total_analyses = db.query(func.count(DocumentAnalysis.id)).scalar() or 0
    completed_analyses = (
        db.query(func.count(DocumentAnalysis.id))
        .filter(DocumentAnalysis.status == "COMPLETED")
        .scalar()
        or 0
    )
    failed_analyses = (
        db.query(func.count(DocumentAnalysis.id))
        .filter(DocumentAnalysis.status == "FAILED")
        .scalar()
        or 0
    )
    total_tasks = db.query(func.count(ActionTask.id)).scalar() or 0
    completed_tasks = (
        db.query(func.count(ActionTask.id))
        .filter(ActionTask.is_completed.is_(True))
        .scalar()
        or 0
    )
    open_tasks = max(0, total_tasks - completed_tasks)
    avg_latency = (
        db.query(func.avg(DocumentAnalysis.latency_ms))
        .filter(DocumentAnalysis.latency_ms.is_not(None))
        .scalar()
    )

    return StatsResponse(
        total_analyses=total_analyses,
        completed_analyses=completed_analyses,
        failed_analyses=failed_analyses,
        total_tasks=total_tasks,
        open_tasks=open_tasks,
        completed_tasks=completed_tasks,
        avg_latency_ms=round(float(avg_latency or 0.0), 2),
    )