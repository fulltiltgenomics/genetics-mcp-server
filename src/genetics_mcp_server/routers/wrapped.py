"""The per-user "GeneGenie Wrapped" year-in-review shown on the chat front page.

Content is written by hand into the chat history database with scripts/wrapped.py; a user
without a row gets null and sees nothing.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from genetics_mcp_server.auth import auth_required
from genetics_mcp_server.db import get_chat_history_db

router = APIRouter()


class WrappedStat(BaseModel):
    value: str
    label: str


class WrappedCard(BaseModel):
    title: str
    # markdown
    body: str
    # the front page offers a print button for this card
    printable: bool = False


class WrappedMatch(BaseModel):
    name: str
    # markdown
    body: str


class WrappedContent(BaseModel):
    title: str
    intro: str | None = None
    stats: list[WrappedStat] = []
    cards: list[WrappedCard] = []
    match: WrappedMatch | None = None


class WrappedResponse(BaseModel):
    year: int
    content: WrappedContent


@router.get("/chat/wrapped", response_model=WrappedResponse | None)
async def get_wrapped(user: str = Depends(auth_required)):
    if not user:
        return None
    stored = get_chat_history_db().get_wrapped(user)
    if stored is None:
        return None
    year, content = stored
    return WrappedResponse(year=year, content=WrappedContent.model_validate(content))
