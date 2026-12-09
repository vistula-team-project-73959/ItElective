from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


SentimentType = Literal["POSITIVE", "NEUTRAL", "NEGATIVE"]
UrgencyType = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
PriorityType = Literal["LOW", "MEDIUM", "HIGH"]
AnalysisStatusType = Literal["PENDING", "COMPLETED", "FAILED"]


class ExtractedTaskItem(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    priority: PriorityType = "MEDIUM"
    due_hint: str | None = Field(default=None, max_length=128)


class StructuredAnalysisPayload(BaseModel):
    summary: str = Field(..., min_length=10, max_length=1500)
    sentiment: SentimentType
    urgency: UrgencyType
    key_points: list[str] = Field(..., min_length=1, max_length=8)
    tasks: list[ExtractedTaskItem] = Field(default_factory=list, max_length=10)


class AnalysisCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    category: str = Field(default="GENERAL", min_length=2, max_length=64)
    raw_text: str = Field(..., min_length=15, max_length=25000)


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    analysis_id: int
    title: str
    priority: str
    due_hint: str | None
    is_completed: bool
    created_at: datetime


class TaskUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=2, max_length=255)
    priority: PriorityType | None = None
    due_hint: str | None = Field(default=None, max_length=128)
    is_completed: bool | None = None


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    category: str
    raw_text: str
    status: str
    summary: str | None
    sentiment: str | None
    urgency: str | None
    key_points: list[str] = Field(default_factory=list)
    provider_used: str | None
    model_used: str | None
    retry_count: int
    latency_ms: float | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    tasks: list[TaskResponse] = Field(default_factory=list)


class StatsResponse(BaseModel):
    total_analyses: int
    completed_analyses: int
    failed_analyses: int
    total_tasks: int
    open_tasks: int
    completed_tasks: int
    avg_latency_ms: float


class EvalCaseResult(BaseModel):
    case_id: str
    category: str
    schema_valid: bool
    accuracy_score: float
    latency_ms: float
    retries_used: int
    notes: str


class EvaluationRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    provider: str
    model_name: str
    total_cases: int
    passed_cases: int
    schema_pass_rate: float
    avg_accuracy_score: float
    avg_latency_ms: float
    results: list[EvalCaseResult] = Field(default_factory=list)
    created_at: datetime