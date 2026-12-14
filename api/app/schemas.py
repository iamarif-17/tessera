from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class Alternative(BaseModel):
    label: str
    confidence: float


class HeadPrediction(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    alternatives: list[Alternative] = []


class TraceStep(BaseModel):
    name: str
    ms: float


class SimilarItem(BaseModel):
    id: int
    title: str
    category: str
    score: float
    image_url: str


class PredictResponse(BaseModel):
    id: str
    model: str
    demo: bool
    total_ms: float
    predictions: dict[str, HeadPrediction]
    low_confidence: list[str]
    review_id: str | None
    trace: list[TraceStep]
    similar: list[SimilarItem]


class ReviewOut(BaseModel):
    id: str
    created_at: datetime
    title: str
    image_url: str
    predictions: dict[str, HeadPrediction]
    low_confidence: list[str]
    status: str
    corrections: dict[str, str] | None = None


class ResolveIn(BaseModel):
    corrections: dict[str, str] = {}


class HealthOut(BaseModel):
    status: str
    demo: bool
    model: str
    database: bool
