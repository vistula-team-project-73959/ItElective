from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DocumentAnalysis(Base):
    __tablename__ = "document_analyses"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    category = Column(String(64), nullable=False, index=True)
    raw_text = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="PENDING", index=True)
    summary = Column(Text, nullable=True)
    sentiment = Column(String(32), nullable=True)
    urgency = Column(String(32), nullable=True)
    key_points_json = Column(Text, nullable=True)
    provider_used = Column(String(64), nullable=True)
    model_used = Column(String(128), nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    latency_ms = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    tasks = relationship(
        "ActionTask",
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ActionTask(Base):
    __tablename__ = "action_tasks"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(
        Integer,
        ForeignKey("document_analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title = Column(String(255), nullable=False)
    priority = Column(String(32), nullable=False, default="MEDIUM")
    due_hint = Column(String(128), nullable=True)
    is_completed = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, nullable=False, default=utcnow)

    analysis = relationship("DocumentAnalysis", back_populates="tasks")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(Integer, primary_key=True, index=True)
    provider = Column(String(64), nullable=False)
    model_name = Column(String(128), nullable=False)
    total_cases = Column(Integer, nullable=False)
    passed_cases = Column(Integer, nullable=False)
    schema_pass_rate = Column(Float, nullable=False)
    avg_accuracy_score = Column(Float, nullable=False)
    avg_latency_ms = Column(Float, nullable=False)
    details_json = Column(Text, nullable=False)
    created_at = Column(DateTime, nullable=False, default=utcnow)


EvaluationRunRecord = EvaluationRun