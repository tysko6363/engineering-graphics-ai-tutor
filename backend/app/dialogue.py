"""Conversation turns shared by the chat adapter and the MCP task state.

Kept separate so the MCP server, which never calls a hosted model, does not import
the OpenAI SDK through the web chat adapter.
"""
from typing import Annotated, Literal

from pydantic import Field

from .construction import Contract


class Turn(Contract):
    role: Literal["user", "assistant"]
    text: Annotated[str, Field(min_length=1, max_length=5000)]
