"""
Admin router for viewing all conversations and usage analytics.

Requires ENABLE_ADMIN_PAGE=true and user in ADMIN_USERS list.
When REQUIRE_AUTH=false (dev mode), any user can access.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from genetics_mcp_server.auth import admin_required
from genetics_mcp_server.db import get_chat_history_db, get_llm_config_db

logger = logging.getLogger(__name__)

router = APIRouter()


# --- Pydantic Models ---


class AdminSessionItem(BaseModel):
    id: str
    user_id: str
    title: Optional[str]
    created_at: str
    updated_at: str
    rating: Optional[int] = None
    comment: Optional[str] = None
    phenotype_code: Optional[str] = None
    message_count: int = 0
    preview: Optional[str] = None
    disposition: Optional[str] = None
    issue_count: int = 0
    issue_categories: list[str] = []
    llm_rating: Optional[int] = None
    success_label: Optional[str] = None
    # recorded LLM cost of the conversation at list price; None when no turn is attributed to it
    usd: Optional[float] = None
    # name of the instruction set in force on the session's latest message that recorded one.
    # None when no message carried a set, or when the id no longer resolves for that user
    instruction_set_name: Optional[str] = None


class AdminSessionListResponse(BaseModel):
    sessions: list[AdminSessionItem]
    total: int
    limit: int
    offset: int


class AdminMessageItem(BaseModel):
    id: str
    role: str
    content: str
    created_at: str
    thumbs_up: Optional[bool] = None


class AdminSessionDetailResponse(BaseModel):
    id: str
    user_id: str
    title: Optional[str]
    created_at: str
    updated_at: str
    rating: Optional[int] = None
    comment: Optional[str] = None
    phenotype_code: Optional[str] = None
    messages: list[AdminMessageItem]


class UsageDataPoint(BaseModel):
    date: str
    unique_users: int
    conversations: int


class UsageAnalyticsResponse(BaseModel):
    period: str
    # the days just before the window, for a trailing average; not part of the period
    lead_in: list[UsageDataPoint] = []
    data: list[UsageDataPoint]


class CostDataPoint(BaseModel):
    date: str
    usd: float


class UserUsageRow(BaseModel):
    user: str
    conversations: int
    avg_messages: float
    max_messages: int
    usd: float
    # None when none of the user's conversations in the window has an attributed turn
    avg_usd: Optional[float] = None
    max_usd: Optional[float] = None


class CostAnalyticsResponse(BaseModel):
    period: str
    # as in UsageAnalyticsResponse
    lead_in: list[CostDataPoint] = []
    daily: list[CostDataPoint]
    users: list[UserUsageRow]


class QualityRow(BaseModel):
    session_id: str
    created_at: str
    llm_quality_score: Optional[int] = None
    llm_disposition: Optional[str] = None
    success_label: Optional[str] = None
    issue_categories: list[str] = []


class QualityAnalyticsResponse(BaseModel):
    rows: list[QualityRow]


class FeedbackItem(BaseModel):
    user: str
    comment: str
    preview: str
    created_at: str
    source: str
    session_id: Optional[str] = None


class FeedbackListResponse(BaseModel):
    items: list[FeedbackItem]
    total: int
    latest_at: Optional[str] = None
    limit: int
    offset: int


# --- Endpoints ---


@router.get("/admin/sessions", response_model=AdminSessionListResponse)
async def list_all_sessions(
    limit: int = 50,
    offset: int = 0,
    user: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    session_id: Optional[str] = None,
    disposition: Optional[str] = None,
    rating: Optional[str] = Query(
        None,
        description="LLM rating filter. '1'..'5' filters that exact score; "
        "'NA' filters to unrated sessions (no llm_quality_score).",
    ),
    success_label: Optional[str] = None,
    min_issues: Optional[int] = None,
    admin_user: str = Depends(admin_required),
):
    """List all sessions across all users with optional filters."""
    # rating is a string so the unrated/"NA" case is expressible as a value;
    # "1".."5" map to the exact-score DB filter, "NA" maps to the unrated filter
    rating_value: Optional[int] = None
    unrated = False
    if rating is not None:
        if rating.upper() == "NA":
            unrated = True
        else:
            try:
                rating_value = int(rating)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail="rating must be an integer 1-5 or 'NA'",
                )

    db = get_chat_history_db()
    sessions, total = db.list_all_sessions(
        limit=limit,
        offset=offset,
        user_filter=user,
        date_from=date_from,
        date_to=date_to,
        session_id_filter=session_id,
        disposition=disposition,
        rating=rating_value,
        success_label=success_label,
        min_issues=min_issues,
        unrated=unrated,
    )

    # (user, set id) -> name, so a page of sessions from one user costs one lookup per set
    # rather than one per session. Resolved lazily: a page where nobody used an instruction set
    # never opens the config database at all
    set_names: dict[tuple[str, str], Optional[str]] = {}

    def resolve_instruction_set_name(user_id: str, set_id: Optional[str]) -> Optional[str]:
        if set_id is None:
            return None
        key = (user_id, set_id)
        if key not in set_names:
            # archived sets stay readable, so a set the user has since deleted still names itself
            found = get_llm_config_db().get_instruction_set(user_id, set_id)
            set_names[key] = found.name if found else None
        return set_names[key]

    # never get_messages here: the admin page asks for every session at once, and loading their
    # messages reads the whole database while the event loop, and every open chat, waits
    costs = db.get_session_costs()
    message_counts = db.get_message_counts()
    set_ids = db.get_latest_instruction_set_ids()
    items = []
    for s in sessions:
        preview = db.get_first_user_message(s.id)
        items.append(
            AdminSessionItem(
                usd=costs.get(s.id),
                instruction_set_name=resolve_instruction_set_name(s.user_id, set_ids.get(s.id)),
                id=s.id,
                user_id=s.user_id,
                title=s.title,
                created_at=s.created_at.isoformat(),
                updated_at=s.updated_at.isoformat(),
                rating=s.rating,
                comment=s.comment,
                phenotype_code=s.phenotype_code,
                message_count=message_counts.get(s.id, 0),
                preview=preview[:100] if preview else None,
                disposition=s.disposition,
                issue_count=s.issue_count,
                issue_categories=s.issue_categories or [],
                llm_rating=s.llm_quality_score,
                success_label=s.success_label,
            )
        )

    return AdminSessionListResponse(
        sessions=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/admin/sessions/{session_id}", response_model=AdminSessionDetailResponse)
async def get_session_detail(
    session_id: str,
    admin_user: str = Depends(admin_required),
):
    """Get full session detail with all messages (admin access, no user check)."""
    db = get_chat_history_db()
    session = db.get_session_any_user(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = db.get_messages(session_id)
    return AdminSessionDetailResponse(
        id=session.id,
        user_id=session.user_id,
        title=session.title,
        created_at=session.created_at.isoformat(),
        updated_at=session.updated_at.isoformat(),
        rating=session.rating,
        comment=session.comment,
        phenotype_code=session.phenotype_code,
        messages=[
            AdminMessageItem(
                id=m.id,
                role=m.role,
                content=m.content,
                created_at=m.created_at.isoformat(),
                thumbs_up=m.thumbs_up,
            )
            for m in messages
        ],
    )


@router.get("/admin/analytics/usage", response_model=UsageAnalyticsResponse)
async def get_usage_analytics(
    period: str = "week",
    admin_user: str = Depends(admin_required),
):
    """Get daily usage analytics (unique users and conversations per day)."""
    if period not in ("week", "month", "year"):
        raise HTTPException(status_code=400, detail="period must be 'week', 'month', or 'year'")

    db = get_chat_history_db()
    data = db.get_usage_analytics(period)
    return UsageAnalyticsResponse(
        period=period,
        lead_in=[UsageDataPoint(**d) for d in data["lead_in"]],
        data=[UsageDataPoint(**d) for d in data["data"]],
    )


@router.get("/admin/analytics/cost", response_model=CostAnalyticsResponse)
async def get_cost_analytics(
    period: str = "week",
    admin_user: str = Depends(admin_required),
):
    """LLM spend for the Cost and usage tab: USD per day, and per user beside that user's
    conversation count and mean messages per conversation, all over the same window."""
    if period not in ("week", "month", "year"):
        raise HTTPException(status_code=400, detail="period must be 'week', 'month', or 'year'")

    data = get_chat_history_db().get_cost_analytics(period)
    return CostAnalyticsResponse(
        period=period,
        lead_in=[CostDataPoint(**d) for d in data["lead_in"]],
        daily=[CostDataPoint(**d) for d in data["daily"]],
        users=[UserUsageRow(**u) for u in data["users"]],
    )


@router.get("/admin/analytics/quality", response_model=QualityAnalyticsResponse)
async def get_quality_analytics(
    admin_user: str = Depends(admin_required),
):
    """Return raw per-conversation analysis rows for the Quality plots tab.

    Aggregation (rolling windows, score shares, etc.) is done client-side, so
    this endpoint just surfaces the unaggregated rows ordered by created_at.
    """
    db = get_chat_history_db()
    rows = db.list_all_analysis_rows()
    return QualityAnalyticsResponse(rows=[QualityRow(**r) for r in rows])


@router.get("/admin/feedback", response_model=FeedbackListResponse)
async def list_feedback(
    limit: int = 50,
    offset: int = 0,
    admin_user: str = Depends(admin_required),
):
    """List all user feedback from both feedback dialogs and session comments."""
    # collect feedback from both sources, each carrying the key it is sorted by. created_at alone
    # does not order this feed: it comes from CURRENT_TIMESTAMP in both tables and has one-second
    # resolution, so any two submissions in the same second tie, and a sort on it leaves their
    # relative order to whatever order the rows arrived in. The page is a slice of that order, so
    # a boundary falling inside a tie can hand an admin the same item on two pages and never show
    # another. The tiebreak is (source, id): the two sources have separate id spaces — an
    # autoincrement int and a session uuid — and source is compared first, so an id is only ever
    # compared with one from its own space. Within a source the id only has to be unique, which
    # makes the whole key total and the page boundary the same on every request
    entries: list[tuple[tuple[str, str, int | str], FeedbackItem]] = []

    for uc in get_llm_config_db().list_all_user_comments():
        created_at = uc.created_at.isoformat()
        entries.append(
            (
                (created_at, "feedback_dialog", uc.id),
                FeedbackItem(
                    user=uc.user_id,
                    comment=uc.comment,
                    preview=uc.comment[:100],
                    created_at=created_at,
                    source="feedback_dialog",
                ),
            )
        )

    for sc in get_chat_history_db().list_sessions_with_comments():
        comment = sc["comment"]
        created_at = sc["created_at"].isoformat()
        entries.append(
            (
                (created_at, "session_comment", sc["session_id"]),
                FeedbackItem(
                    user=sc["user_id"],
                    comment=comment,
                    preview=comment[:100],
                    created_at=created_at,
                    source="session_comment",
                    session_id=sc["session_id"],
                ),
            )
        )

    # newest first, ties broken by (source, id)
    entries.sort(key=lambda e: e[0], reverse=True)
    items = [item for _, item in entries]

    total = len(items)
    latest_at = items[0].created_at if items else None
    page = items[offset : offset + limit]

    return FeedbackListResponse(
        items=page,
        total=total,
        latest_at=latest_at,
        limit=limit,
        offset=offset,
    )
