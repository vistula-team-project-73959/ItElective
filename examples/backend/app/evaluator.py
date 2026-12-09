import json
from dataclasses import dataclass
from sqlalchemy.orm import Session

from app.llm_provider import LlmProvider, LlmProviderError
from app.models import EvaluationRunRecord
from app.schemas import EvalCaseResult, EvaluationRunResponse
from app.service import run_structured_extraction_with_retry


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    category: str
    text: str
    expected_sentiment: str
    expected_urgency: str
    min_tasks: int


BENCHMARK_DATASET: list[BenchmarkCase] = [
    BenchmarkCase(
        case_id="INC-01",
        category="INCIDENT",
        text=(
            "Critical production outage detected in EU payment gateway at 02:15 UTC. "
            "Checkout failures reached 34% and customer support queue is spiking. "
            "Immediate rollback and incident bridge activation are required."
        ),
        expected_sentiment="NEGATIVE",
        expected_urgency="CRITICAL",
        min_tasks=1,
    ),
    BenchmarkCase(
        case_id="RISK-02",
        category="PROJECT",
        text=(
            "Vendor security audit revealed two medium-severity dependency warnings and a 3-day delay "
            "in migrating the reporting worker. Please review patch schedule before Friday."
        ),
        expected_sentiment="NEGATIVE",
        expected_urgency="HIGH",
        min_tasks=1,
    ),
    BenchmarkCase(
        case_id="POS-03",
        category="RELEASE",
        text=(
            "Q4 analytics pipeline migration completed ahead of schedule with zero data loss. "
            "Query latency improved by 42% and stakeholders approved the rollout."
        ),
        expected_sentiment="POSITIVE",
        expected_urgency="LOW",
        min_tasks=1,
    ),
    BenchmarkCase(
        case_id="OPS-04",
        category="OPERATIONS",
        text=(
            "Routine weekly infrastructure note: database backups ran on schedule and documentation "
            "for onboarding new engineers was updated in the team handbook."
        ),
        expected_sentiment="NEUTRAL",
        expected_urgency="MEDIUM",
        min_tasks=1,
    ),
]


async def run_evaluation_benchmark(db: Session, provider: LlmProvider) -> EvaluationRunResponse:
    case_results: list[EvalCaseResult] = []
    passed_count = 0
    total_latency = 0.0
    total_accuracy = 0.0

    for case in BENCHMARK_DATASET:
        try:
            payload, latency_ms, retries_used = await run_structured_extraction_with_retry(
                provider=provider,
                text=case.text,
            )
            schema_valid = True
            score = 0.4

            if payload.sentiment == case.expected_sentiment:
                score += 0.25
            if payload.urgency == case.expected_urgency:
                score += 0.25
            if len(payload.tasks) >= case.min_tasks and len(payload.key_points) >= 1:
                score += 0.10

            score = round(min(1.0, score), 4)
            is_passed = schema_valid and score >= 0.65
            if is_passed:
                passed_count += 1

            notes = (
                f"sentiment={payload.sentiment} (exp {case.expected_sentiment}), "
                f"urgency={payload.urgency} (exp {case.expected_urgency}), tasks={len(payload.tasks)}"
            )
        except LlmProviderError as exc:
            schema_valid = False
            score = 0.0
            latency_ms = 0.0
            retries_used = 0
            notes = f"Failed validation/provider call: {exc}"

        total_latency += latency_ms
        total_accuracy += score
        case_results.append(
            EvalCaseResult(
                case_id=case.case_id,
                category=case.category,
                schema_valid=schema_valid,
                accuracy_score=score,
                latency_ms=latency_ms,
                retries_used=retries_used,
                notes=notes,
            )
        )

    total_cases = len(BENCHMARK_DATASET)
    schema_pass_count = sum(1 for r in case_results if r.schema_valid)
    schema_pass_rate = round((schema_pass_count / total_cases) * 100, 2) if total_cases else 0.0
    avg_accuracy = round(total_accuracy / total_cases, 4) if total_cases else 0.0
    avg_latency = round(total_latency / total_cases, 2) if total_cases else 0.0

    db_run = EvaluationRunRecord(
        provider=getattr(provider, "provider_name", "unknown"),
        model_name=getattr(provider, "model_name", "unknown"),
        total_cases=total_cases,
        passed_cases=passed_count,
        schema_pass_rate=schema_pass_rate,
        avg_accuracy_score=avg_accuracy,
        avg_latency_ms=avg_latency,
        details_json=json.dumps([r.model_dump() for r in case_results]),
    )
    db.add(db_run)
    db.commit()
    db.refresh(db_run)

    return EvaluationRunResponse(
        id=db_run.id,
        provider=db_run.provider,
        model_name=db_run.model_name,
        total_cases=db_run.total_cases,
        passed_cases=db_run.passed_cases,
        schema_pass_rate=db_run.schema_pass_rate,
        avg_accuracy_score=db_run.avg_accuracy_score,
        avg_latency_ms=db_run.avg_latency_ms,
        results=case_results,
        created_at=db_run.created_at,
    )


def serialize_evaluation_run(run: EvaluationRunRecord) -> EvaluationRunResponse:
    parsed_results: list[EvalCaseResult] = []
    try:
        raw_list = json.loads(run.details_json)
        if isinstance(raw_list, list):
            parsed_results = [EvalCaseResult.model_validate(item) for item in raw_list]
    except (json.JSONDecodeError, ValueError):
        parsed_results = []

    return EvaluationRunResponse(
        id=run.id,
        provider=run.provider,
        model_name=run.model_name,
        total_cases=run.total_cases,
        passed_cases=run.passed_cases,
        schema_pass_rate=run.schema_pass_rate,
        avg_accuracy_score=run.avg_accuracy_score,
        avg_latency_ms=run.avg_latency_ms,
        results=parsed_results,
        created_at=run.created_at,
    )