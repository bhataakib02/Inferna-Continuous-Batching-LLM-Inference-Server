"""Pydantic request/response models for the Inferna API."""

from pydantic import BaseModel, Field
from typing import Literal


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stream: bool = True
    adapter: str | None = None


class GenerateResponse(BaseModel):
    request_id: str
    text: str
    finish_reason: Literal["eos", "length", "error"]
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_latency_ms: float
