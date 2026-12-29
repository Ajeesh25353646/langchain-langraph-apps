"""Validated request payloads for the SupportOS API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PayloadModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class MessagePayload(PayloadModel):
    message: str = Field(min_length=1, max_length=4000)
    # "text" (default) keeps the original chat model; "voice" selects the
    # fast voice models in the graph nodes. Set by the voice service only.
    channel: Literal["text", "voice"] = "text"


class FeedbackPayload(PayloadModel):
    rating: Literal["thumbs_up", "thumbs_down"]
    comment: str | None = Field(default=None, max_length=4000)


class NotesPayload(PayloadModel):
    notes: str = Field(default="", max_length=10000)


class ReviewPayload(PayloadModel):
    approved: bool
    comment: str = Field(default="", max_length=4000)
