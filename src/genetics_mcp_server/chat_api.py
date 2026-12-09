"""
FastAPI chat router for LLM-powered conversations about genetics data.

Provides endpoints for:
- Streaming chat with OpenAI/Anthropic
- Tool calling via MCP tools

Run with: uvicorn genetics_mcp_server.chat_api:app --port 8000
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

load_dotenv()

from genetics_mcp_server.logging_config import setup_logging

setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

from genetics_mcp_server import rate_limit
from genetics_mcp_server.auth import (
    auth_required,
    gateway_asserted_identity,
    get_authenticated_user,
    is_public,
)
from genetics_mcp_server.config import (
    get_settings,
    require_internal_api_secret,
    warn_unless_gateway_identity_secret,
)
from genetics_mcp_server.config.defaults import (
    default_system_prompt,
    instruction_envelope,
    resolve_prompt_variant,
    verbosity_prompt,
)
from genetics_mcp_server.db import get_chat_history_db, get_llm_config_db
from genetics_mcp_server.db.llm_config_db import INSTRUCTION_SET_MAX_BODY_CHARS
from genetics_mcp_server.download_store import EXPIRED_MESSAGE, get_download_store
from genetics_mcp_server.llm_service import anthropic_error_type, get_llm_service
from genetics_mcp_server.mcp_proxy import (
    ProxyCallError,
    call_external_tool_for_app,
    read_external_app_view,
)
from genetics_mcp_server.memory_digest import render_digest
from genetics_mcp_server.memory_gate import (
    MEMORY_PROJECT_SESSION_CAP,
    memory_gate_open,
    project_log_hash,
    user_log_hash,
)
from genetics_mcp_server.rate_limit import check_rate_limit
from genetics_mcp_server.rate_limit import configure as configure_rate_limit
from genetics_mcp_server.routers import (
    access_grants_router,
    admin_router,
    api_tokens_router,
    broker_provisioning_router,
    chat_history_router,
    llm_config_router,
    wrapped_router,
)
from genetics_mcp_server.tools import TOOL_DEFINITIONS
from genetics_mcp_server.tools.definitions import (
    KNOWN_TOOL_PROFILES,
    code_execution_requested,
)
from genetics_mcp_server.turns import (
    EventSource,
    FinishHook,
    Turn,
    TurnAlreadyRunning,
    done_payload,
    get_turn_registry,
    render_transcript,
)

logger = logging.getLogger(__name__)


def _classify_error(e: Exception) -> str:
    """Map exceptions to safe, user-facing error messages."""
    name = type(e).__name__
    # Overload/internal errors can arrive mid-stream as a base APIStatusError
    # with status_code=200, so the real type is read from the error body.
    err_type = anthropic_error_type(e)
    if name == "OverloadedError" or err_type == "overloaded_error":
        return (
            "Claude is temporarily overloaded due to high demand. We retried "
            "automatically but it's still unavailable. Please wait a moment and resend."
        )
    if name == "RateLimitError":
        return "Rate limit exceeded. Please wait a moment and try again."
    if name in ("AuthenticationError", "PermissionDeniedError"):
        return "LLM service authentication error. Check server configuration."
    if name in ("APITimeoutError", "TimeoutError") or isinstance(e, asyncio.TimeoutError):
        return "Request timed out. Please try again."
    if name == "APIConnectionError":
        return "Could not connect to the LLM service. Please try again later."
    if name in ("BadRequestError", "UnprocessableEntityError"):
        # a context overflow arrives as a plain 400 and was reported byte-identical to a
        # malformed request, which sends the user looking for a bug in what they typed
        # rather than at the length of the conversation
        if "prompt is too long" in str(e):
            return (
                "This conversation is too long for the model's context window. "
                "Start a new chat to continue."
            )
        # the same 400 for an attached image over the model's pixel cap; the image is
        # replayed on every turn, so the conversation stays stuck until it is gone
        if "image dimensions exceed" in str(e):
            return (
                "An attached image is larger than the model accepts (over 8000 pixels on "
                "a side), and it is resent on every turn. Start a new chat and attach a "
                "smaller copy."
            )
        # an exhausted spend limit is a 400 as well, and nothing the user types or retries
        # changes it; the provider's own sentence says when access returns
        if "API usage limits" in str(e):
            resumes = re.search(r"regain access on ([^.'\"]+)", str(e))
            return (
                "The assistant has reached its API usage limit, so it cannot answer until "
                "the limit resets or is raised"
                + (f" (access returns on {resumes.group(1).strip()})" if resumes else "")
                + ". Retrying will not help; please contact the service administrators."
            )
        return "Invalid request sent to LLM service."
    if name == "InternalServerError" or err_type in ("api_error", "internal_server_error"):
        return "Claude had a temporary upstream error. Please try again."
    # isinstance, not a name check: unlike the branches above (which match one exact
    # exception type each), this is the catch-all for the whole APIStatusError family, and
    # a name == "APIStatusError" string compare only matched the base class itself, letting
    # subclasses like NotFoundError (e.g. an unrecognised model id) fall through to the
    # generic "internal server error" below and misreport a caller mistake as a server bug.
    from anthropic import APIStatusError

    if isinstance(e, APIStatusError):
        status = getattr(e, "status_code", None)
        if status and status >= 500:
            return "Claude had a temporary upstream error. Please try again."
        return "The LLM service returned an unexpected error. Please try again."
    return "An internal server error occurred. Please try again."


# an uploaded data file reaches the model as a REFERENCE text block, never its contents:
#   [File: <name>] attachment_id=<id> size=<bytes> type=<mime>
#   <a short preview, bounded by the browser>
# The model pulls the file itself through run_analysis inputs ({"attachment_id": ...}). The
# whole block is capped at settings.max_file_block_bytes (MAX_FILE_BLOCK_BYTES, mirrored by the
# browser), which leaves room for the header line beside a full preview; a block over it is a
# client inlining the file, and is refused rather than truncated
_FILE_BLOCK_PREFIX = "[File: "

# the frontend carries a generated plot inside the assistant's TEXT as
# [IMAGE:<format>:<alt>:<base64>], so that one render path and one persisted field cover
# both prose and artifacts. Mirrors MessageContent.tsx's marker regex; the payload cannot
# contain "]" because it is base64.
_IMAGE_MARKER_RE = re.compile(r"\[IMAGE:([^:\]]+):([^:\]]+):[^\]]+\]")

# the same carriage for a downloadable artifact: [FILE:<mime>:<name>:<base64>]. It has to be
# stripped for the reason images are, and the reason is sharper here — a CSV is base64 the
# model can nominally READ, so left in the replay it is both a large token bill every turn and
# an invitation to answer from a stale copy of the data instead of re-querying.
_FILE_MARKER_RE = re.compile(r"\[FILE:([^:\]]+):([^:\]]+):[^\]]+\]")

# and for an MCP App view: [MCPAPP:<base64 json>], whose payload is the tool result the model
# already read as text plus the structured copy its view renders from
_MCP_APP_MARKER_RE = re.compile(r"\[MCPAPP:([A-Za-z0-9+/=]*)\]")


def _mcp_app_tool(encoded: str) -> str:
    try:
        record = json.loads(base64.b64decode(encoded))
    except Exception:
        return ""
    return str(record.get("tool") or "") if isinstance(record, dict) else ""


def _strip_image_markers(content: Any) -> Any:
    """Replace inline [IMAGE:...] payloads with a short note.

    llm_service strips image bytes out of a tool result before the model sees them — the
    model cannot read an image it is handed as base64 — but the same bytes came back in
    the NEXT request inside the replayed assistant text, where nothing removed them. A
    plotting session paid ~180k tokens per plotted turn to resend pictures the model
    cannot see, and reached the 1M context limit in six turns.

    Done for every role, not just assistant: no client has a use for these bytes, and a
    client that replays them in a user turn costs the same tokens.
    """

    def sub(text: str) -> str:
        text = _IMAGE_MARKER_RE.sub(lambda m: f"[image shown to the user: {m.group(2)}]", text)
        text = _FILE_MARKER_RE.sub(
            lambda m: f"[file offered to the user as a download: {m.group(2)}]", text
        )
        return _MCP_APP_MARKER_RE.sub(
            lambda m: f"[interactive view shown to the user: {_mcp_app_tool(m.group(1))}]", text
        )

    if isinstance(content, str):
        return sub(content)
    if not isinstance(content, list):
        return content
    out = []
    for block in content:
        if (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ):
            block = {**block, "text": sub(block["text"])}
        out.append(block)
    return out


# Anthropic downscales an image whose long edge exceeds this before the model sees it, and
# refuses one over 8000 px outright with a 400 — which, because the browser replays the
# original attachment in every later turn, broke the whole conversation, not just one turn.
# Shrinking to this size here therefore loses nothing the model would have seen
_MAX_IMAGE_EDGE = 1568
# decoding is what costs memory (4 bytes a pixel), so a picture above this is refused from
# its header alone rather than decoded; a 50 MB upload can still be a compression bomb
_MAX_IMAGE_PIXELS = 100_000_000
# the provider refuses a zero-byte image with a 400, and the client replays the attachment
# on every later turn; a clipboard that offers an image flavour with nothing in it (a
# spreadsheet selection does) is how one gets attached. Text in its place lets the turn run
# and lets the model say what happened.
_EMPTY_IMAGE_NOTE = "[An attached image was empty (0 bytes) and was not sent.]"
# the provider accepts these four and answers anything else, or a media type that does not
# match the bytes, with a 400; the browser attaches any image/* file and replays it on every
# later turn, so one such attachment would otherwise end the conversation
_PROVIDER_IMAGE_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}
_UNREADABLE_IMAGE_NOTE = (
    "[An attached image could not be read and was not sent. "
    "Supported formats are JPEG, PNG, GIF and WebP.]"
)


def _shrink_image_block(block: dict) -> dict:
    """Return `block` as an image the provider accepts, no larger than _MAX_IMAGE_EDGE.

    An image already within the edge and in an accepted format is passed through, with its
    declared media type corrected if the bytes say otherwise. A larger one, or one in another
    format Pillow can decode, is re-encoded. An empty or undecodable image becomes a text
    block saying so.
    """
    source = block.get("source")
    if not (
        isinstance(source, dict)
        and source.get("type") == "base64"
        and isinstance(source.get("data"), str)
    ):
        return block
    try:
        raw = base64.b64decode(source["data"])
        if not raw:
            logger.warning("Dropped an empty attached image from the request")
            return {"type": "text", "text": _EMPTY_IMAGE_NOTE}
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            fmt = img.format
            media_type = _PROVIDER_IMAGE_TYPES.get(fmt)
            if media_type and max(width, height) <= _MAX_IMAGE_EDGE:
                if source.get("media_type") == media_type:
                    return block
                return {**block, "source": {**source, "media_type": media_type}}
            if width * height > _MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Image too large ({width}x{height} pixels). Please attach a "
                        "smaller or cropped image."
                    ),
                )
            is_jpeg = fmt == "JPEG"
            img.thumbnail((_MAX_IMAGE_EDGE, _MAX_IMAGE_EDGE))
            out = io.BytesIO()
            if is_jpeg:
                img.convert("RGB").save(out, "JPEG", quality=90)
            else:
                if img.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
                    img = img.convert("RGBA")
                img.save(out, "PNG")
    except (ValueError, OSError, Image.DecompressionBombError) as e:
        logger.warning(
            f"Dropped an attached image that could not be read "
            f"(declared {source.get('media_type')!r}): {type(e).__name__}: {e}"
        )
        return {"type": "text", "text": _UNREADABLE_IMAGE_NOTE}
    logger.info(f"Re-encoded a {width}x{height} {fmt} attached image for the provider")
    return {
        **block,
        "source": {
            **source,
            "media_type": "image/jpeg" if is_jpeg else "image/png",
            "data": base64.b64encode(out.getvalue()).decode("ascii"),
        },
    }


def _shrink_images(content: Any) -> Any:
    """Downscale every base64 image block in one message's content."""
    if not isinstance(content, list):
        return content
    return [
        _shrink_image_block(b) if isinstance(b, dict) and b.get("type") == "image" else b
        for b in content
    ]


def _message_text_len(content) -> int:
    """Characters of text in one message, ignoring inline image/document data."""
    if isinstance(content, str):
        return len(content)
    if not isinstance(content, list):
        return 0
    total = 0
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            total += len(str(block.get("text", "")))
        elif block.get("type") == "tool_result":
            # replayed tool output, which is where the bulk of a long conversation lives
            inner = block.get("content")
            total += len(inner) if isinstance(inner, str) else _message_text_len(inner)
    return total


def _reject_inlined_file_blocks(content: Any) -> None:
    """Raise HTTP 413 for any [File: block over the reference-block cap.

    An inlined file is replayed on every turn, so a single table pushes the conversation past
    the request cap or the model's context.
    """
    # string content is held only by max_request_chars: this is a tripwire for a client
    # inlining files, not a boundary, and is wrong once any client sends string content
    if not isinstance(content, list):
        return
    limit = get_settings().max_file_block_bytes
    for block in content:
        if not (isinstance(block, dict) and block.get("type") == "text"):
            continue
        text = str(block.get("text", ""))
        if not text.startswith(_FILE_BLOCK_PREFIX):
            continue
        size = len(text.encode("utf-8"))
        if size > limit:
            # cut at the first newline too, or a header without "]" echoes the file body
            name = text[len(_FILE_BLOCK_PREFIX) :].split("\n", 1)[0].split("]", 1)[0][:200]
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Attachment '{name}' was sent inline ({size} bytes; a [File: ...] block is "
                    f"capped at {limit} bytes). This is a client bug: send a reference "
                    "(attachment_id, size, type and a short preview), not the file's contents. "
                    "Reload the page and start a new chat; this file was sent in a format the "
                    "server no longer accepts."
                ),
            )


def _validate_request_size(messages: list["ChatMessage"]) -> None:
    """Bound the request as a whole. Raises HTTP 413.

    _validate_latest_message only ever inspects the newest user message, so a client-sent
    assistant turn and every replayed history turn were length-unbounded
    (genetics-results-suite-e0u). A forged assistant turn carries no system authority — the
    concern here is request size, not authority — but nothing capped it.

    Applying the per-message cap to every message would have been the tighter rule and the wrong
    one: replayed tool results are routinely larger than any typed message, so it would reject
    ordinary long conversations.
    """
    settings = get_settings()
    if len(messages) > settings.max_messages_per_request:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Too many messages in one request ({len(messages)}, limit "
                f"{settings.max_messages_per_request})."
            ),
        )
    for m in messages:
        _reject_inlined_file_blocks(m.content)
    total = sum(_message_text_len(m.content) for m in messages)
    if total > settings.max_request_chars:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Conversation too large ({total} characters, limit "
                f"{settings.max_request_chars}). Start a new chat to continue."
            ),
        )


def _validate_latest_message(messages: list["ChatMessage"]) -> None:
    """Enforce per-message limits on the newest user message.

    Caps typed text length (attachment blocks are excluded — bulk data should be
    uploaded as a file), the size of each [File: reference block, and the number of
    attachment blocks. Raises HTTP 413. Only the reference-block cap is also applied to
    history turns, by _validate_request_size.
    """
    settings = get_settings()
    latest = next((m for m in reversed(messages) if m.role == "user"), None)
    if latest is None:
        return

    content = latest.content
    if isinstance(content, str):
        text_len, attachment_count = len(content), 0
    else:
        _reject_inlined_file_blocks(content)
        # data files arrive as [File: reference blocks and images as image blocks; both are
        # attachments, excluded from the typed-text length but counted
        text_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"]
        file_text_blocks = [
            b for b in text_blocks if str(b.get("text", "")).startswith(_FILE_BLOCK_PREFIX)
        ]
        text_len = sum(len(b.get("text", "")) for b in text_blocks if b not in file_text_blocks)
        attachment_count = len(file_text_blocks) + sum(
            1 for b in content if isinstance(b, dict) and b.get("type") in ("image", "document")
        )

    if text_len > settings.max_message_chars:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Message too long ({text_len} characters, limit "
                f"{settings.max_message_chars}). For large data, upload a TSV/CSV file instead."
            ),
        )
    if attachment_count > settings.max_attachments_per_message:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Too many attachments ({attachment_count}, limit "
                f"{settings.max_attachments_per_message} per message)."
            ),
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    logger.info("Starting chat API server")
    # chat-backend runs the tool executor IN-PROCESS, so every results-api and db-api call it
    # makes carries INTERNAL_API_SECRET — or, until genetics-results-suite-618, no credential at
    # all and no signal that it was missing. Gated on require_auth because that is what
    # distinguishes a deployment from a local run against an open results-api: REQUIRE_AUTH is
    # "true" in k8s/deployments/chat-backend.yaml and false everywhere else.
    if get_settings().require_auth:
        require_internal_api_secret("chat-backend")
    # NOT fatal, unlike the line above — see warn_unless_gateway_identity_secret for why the
    # unset case is fail-closed at dispatch rather than at startup.
    warn_unless_gateway_identity_secret("chat-backend")
    configure_rate_limit(
        max_per_hour=int(os.environ.get("RATE_LIMIT_PER_HOUR", "40")),
        max_per_day=int(os.environ.get("RATE_LIMIT_PER_DAY", "100")),
        max_per_week=int(os.environ.get("RATE_LIMIT_PER_WEEK", "300")),
    )
    _restore_rate_limit_windows()
    # eagerly initialize LLM service and external MCP servers at startup
    get_llm_service()
    # initialize download store
    get_download_store()

    # periodic cleanup of expired downloads
    async def _download_cleanup_loop():
        while True:
            await asyncio.sleep(3600)
            try:
                get_download_store().cleanup_expired()
            except Exception as e:
                logger.error(f"Download cleanup error: {e}")

    cleanup_task = asyncio.create_task(_download_cleanup_loop())
    # re-derives the oauth2-proxy file and the Keycloak attribute from the grant table; None
    # when no ACCESS_GRANT_BUTTON_LABEL is set
    from genetics_mcp_server.access_grants import get_reconciler

    reconciler = get_reconciler()
    if reconciler is not None:
        reconciler.start()
    yield
    # cleanup
    cleanup_task.cancel()
    if reconciler is not None:
        reconciler.stop()
    # turns outlive their HTTP responses, so uvicorn's connection drain does not cover them.
    # Waiting here is what turns a deploy landing mid-answer into a persisted answer; the
    # bound keeps the pod inside its termination grace period (see chat-backend.yaml)
    await get_turn_registry().drain(timeout=get_settings().turn_drain_timeout_s)
    service = get_llm_service()
    await service.close()
    logger.info("Chat API server stopped")


app = FastAPI(
    title="Genetics Chat API",
    description="LLM-powered chat API for genetics data with MCP tools",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# include routers
app.include_router(api_tokens_router, prefix="/chat/v1", tags=["api-tokens"])
app.include_router(chat_history_router, prefix="/chat/v1", tags=["chat-history"])
app.include_router(llm_config_router, prefix="/chat/v1", tags=["llm-config"])
app.include_router(wrapped_router, prefix="/chat/v1", tags=["wrapped"])

app.include_router(admin_router, prefix="/chat/v1", tags=["admin"])
app.include_router(access_grants_router, prefix="/chat/v1", tags=["access-grants"])
# no /chat/v1 prefix: auth-gateway routes /provision/ to this service with no oauth2 session,
# the way it routes /mcp; the partner's client-credentials token is the whole authentication
app.include_router(broker_provisioning_router, prefix="", tags=["broker-provisioning"])


class ChatMessage(BaseModel):
    """A single message in the chat history."""

    # constrained at the model boundary, not per provider: a client-sent 'system'
    # message used to reach the OpenAI path verbatim and land in a genuine system
    # slot after the server-assembled prompt, where recency favours it. Rejecting
    # here means a future third provider cannot reintroduce the hole. The Anthropic
    # path keeps its own system-role filter as defence in depth (llm_service.py),
    # since stream_chat also takes message dicts from callers other than this model.
    role: Literal["user", "assistant"] = Field(
        ..., description="Message role: 'user' or 'assistant'"
    )
    content: str | list[dict[str, Any]] = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Request body for chat endpoint."""

    messages: list[ChatMessage] = Field(..., description="Chat message history")
    provider: str | None = Field(None, description="LLM provider: 'openai' or 'anthropic'")
    model: str | None = Field(None, description="Specific model to use")
    enable_tools: bool = Field(True, description="Enable MCP tools (only for Anthropic)")
    literature_backend: str | None = Field(
        None, description="Backend for literature search: 'europepmc' or 'perplexity'"
    )
    tool_profile: str | None = Field(
        None,
        description="Which tool surface this turn runs on. The server reads exactly one "
        "thing from it: 'code' selects the code-execution surface and every other value "
        "— None, the legacy 'api'/'bigquery'/'rag', 'nocode', and anything unrecognised "
        "— selects the no-code surface. An unrecognised value is warned about once "
        "server-side and is otherwise silent. The field stays a string because it is "
        "stored per message and per user and older rows still carry the legacy names.",
    )
    verbosity: str | None = Field(
        None,
        description="Response length: 'brief' (default) reports the analysis as its "
        "conclusions, 'detailed' lays out the full write-up. Unknown "
        "values fall back to 'brief'.",
    )
    instruction_set_id: str | None = Field(
        None,
        description="Id of one of the caller's stored instruction sets. Only the id "
        "travels: the body is loaded server-side, scoped to the authenticated user. An "
        "id that does not resolve for this user is ignored, not rejected.",
    )
    secret: bool = Field(
        False,
        description="Secret chat mode - messages are not logged or persisted.",
    )
    session_id: str | None = Field(
        None,
        max_length=64,
        description="Client conversation id. Logged (id only, never content) so distinct "
        "conversations can be counted, including secret ones. Bounded at 64 characters for "
        "the same reason message_id below is, and since genetics-results-suite-dh3 for a "
        "second one: this value is now HALF THE ARTIFACT MANIFEST KEY, so an unbounded "
        "client-chosen string would be a caller-sized key in an in-memory map, and the "
        "service has no request-body-size middleware. Every producer emits a uuid4 (36 "
        "chars): persisted ids are str(uuid.uuid4()), secret chats use crypto.randomUUID().",
    )
    capture_thinking: bool = Field(
        False,
        description="Stream each iteration's summarized reasoning as `thinking_summary` "
        "chunks in addition to the contentless `thinking` keepalive. Off for the UI, which "
        "asks for neither; set by the replay benchmark so a transcript can show the "
        "reasoning that produced each tool call. Never affects what is persisted: the text "
        "is not part of `message_content`.",
    )
    message_id: str | None = Field(
        None,
        max_length=64,
        description="Client-generated id the assistant message of this turn will be saved "
        "under; the browser mints it before the request and saves partial content under "
        "the same id when a turn is stopped or times out. Used only to key the turn's "
        "recorded metrics to chat_messages; the metrics row is written with or without it, "
        "and never for a secret chat. Bounded at 64 "
        "characters (uuid4 is 36): unlike session_id, which is only logged, this value is "
        "persisted, and the service has no request-body-size middleware.",
    )


class ChatStatusResponse(BaseModel):
    """Response for chat status endpoint."""

    available_providers: list[str]
    default_provider: str
    default_model: str
    tools_enabled: bool
    available_tools: list[str]
    user: str | None = None


# -----------------------------------------------------------------------------
# Authentication endpoints
# -----------------------------------------------------------------------------


@app.get("/chat/v1/auth", include_in_schema=False)
@is_public
async def auth(request: Request):
    """Return current authentication status."""
    user = get_authenticated_user(request)
    settings = get_settings()
    # settings.require_auth, not a second read of os.environ: this is_admin has to agree with the
    # gate admin_required applies to the endpoints the frontend shows once it is True
    is_admin = False
    if settings.enable_admin_page:
        if not settings.require_auth:
            is_admin = True
        elif user and user.lower() in settings.admin_users_list:
            is_admin = True
    # the access-grant button: admins only, and only where the deployment configured a label.
    # Everyone else gets null, so a browser without the key behaves exactly as before
    access_grants = None
    if is_admin and settings.access_grants_enabled:
        from genetics_mcp_server.access_grants import parse_expires_at

        expires_at = parse_expires_at(settings.access_grant_expires_at)
        access_grants = {
            "label": settings.access_grant_button_label,
            "expires_at": expires_at.isoformat() if expires_at else None,
        }
    return JSONResponse(
        {
            "authenticated": user is not None,
            "user": user,
            "is_admin": is_admin,
            "access_grants": access_grants,
        }
    )


@app.get("/chat/v1/me")
async def get_current_user_info(request: Request, user: str | None = Depends(auth_required)):
    """Get information about the current authenticated user."""
    return {"user": user}


# -----------------------------------------------------------------------------
# Chat API endpoints
# -----------------------------------------------------------------------------


@app.get("/status", response_model=ChatStatusResponse)
async def chat_status(
    request: Request, user: str | None = Depends(auth_required)
) -> ChatStatusResponse:
    """Get information about available LLM providers and tools."""
    settings = get_settings()
    service = get_llm_service()

    providers = []
    if service.anthropic_client:
        providers.append("anthropic")
    if service.openai_client:
        providers.append("openai")

    return ChatStatusResponse(
        available_providers=providers,
        default_provider=settings.default_provider,
        default_model=settings.default_model,
        tools_enabled=settings.mcp_enabled,
        available_tools=[t["name"] for t in TOOL_DEFINITIONS],
        user=user,
    )


@app.get("/chat/v1/tools")
async def list_tools(
    resolved: bool = False,
    tool_profile: str | None = None,
    enable_tools: bool = True,
    user: str | None = Depends(auth_required),
) -> list[dict[str, Any]]:
    """List MCP tools with their descriptions.

    Two questions, and the default answers the older one. Bare, this returns
    `TOOL_DEFINITIONS` verbatim — the raw catalogue, with the full `parameters` of each
    tool, but no profile filter, no `disabled_tools`, and neither the BigQuery nor the
    subagent definition list. That is the wrong list to show a user: it names two tools the
    server currently refuses to advertise and omits `query_database`, and it is the same
    list whichever profile the conversation is on.

    `resolved=true` answers the question the browser's tools panel actually asks — what
    *this* conversation's assistant can do — by going through `describe_available_tools`,
    which resolves the local surface and the proxied ones exactly as a chat request does.
    It carries `group` and `source` per tool instead of `parameters`: the panel groups
    by them, and the schemas are for the model, not the reader.

    Both shapes are a list of tool objects, so a caller that ignores the new fields is
    unaffected.
    """
    if not resolved:
        return TOOL_DEFINITIONS
    return get_llm_service().describe_available_tools(tool_profile, enable_tools)


@app.get("/chat/v1/tools/resolved")
async def list_resolved_tools(
    tool_profile: str | None = None,
    enable_tools: bool = True,
    user: str | None = Depends(auth_required),
) -> dict[str, Any]:
    """The LOCAL tool names a chat request with these settings would actually be given.

    `/chat/v1/tools` above answers a different question — it returns TOOL_DEFINITIONS raw,
    with no profile filter, no feature flags, and neither the BigQuery nor the subagent
    definition list — so it cannot be used to check what an arm of a benchmark ran with.
    This one resolves through `service.resolve_local_tool_names`, a one-line delegate to the
    SAME derivation the system prompt is assembled from — the prompt takes its names from
    `resolve_local_tools(...).names` (genetics-results-suite-4h6.69, -4h6.77) — so what it
    reports is what the model was handed.

    IT EXISTS TO MAKE THE SILENT FALLBACK LOUD. `code_execution_requested` coerces an
    unrecognised profile to the no-code surface rather than raising, deliberately, because
    the value is read back from `chat_messages` rows written by older clients — so a typo
    asking for code execution silently gets the data tools instead, while the request
    succeeds. A benchmark arm
    misspelled that way runs fine and reports plausible numbers. `known_profile: false` is
    the flag that turns that into something a caller can see; the resolution path also logs
    a WARNING once per distinct unknown value, which is the operator-side half of the same
    signal (genetics-results-suite-4h6.74). The browser calls this endpoint when a profile
    is picked or restored and shows the user when it comes back false.

    `count` is LOCAL tools only. External and RAG tools are proxied surfaces resolved
    separately and are not included; they are also the same for every profile, so this
    endpoint's answer is the only half a profile name still moves (see
    docs/chat-tool-reference.md § 3).

    `prompt_variant` is the RESOLVED name, not the configured string, for the same reason
    `known_profile` exists: PROMPT_VARIANT coerces an unknown name to the default rather
    than raising, so the configured value cannot tell a caller what the model was given.
    A prompt A/B runs two processes that differ only in that env var, and this is where the
    harness reads back that they really do differ.
    """
    service = get_llm_service()
    names = sorted(
        service.resolve_local_tool_names(
            code_execution=code_execution_requested(tool_profile), enable_tools=enable_tools
        )
    )
    known = tool_profile is None or tool_profile in KNOWN_TOOL_PROFILES
    return {
        "tool_profile": tool_profile,
        "enable_tools": enable_tools,
        "known_profile": known,
        "count": len(names),
        "names": names,
        "prompt_variant": resolve_prompt_variant(get_settings().prompt_variant),
    }


@app.get("/chat/v1/schema")
async def get_schema(
    table: str | None = None,
    user: str | None = Depends(auth_required),
) -> dict[str, Any]:
    """proxy to genetics-results-db /schema so the browser can fetch the BigQuery
    view catalog (resources + tables) without needing a separate URL or env var.
    reuses the executor's httpx client and BIGQUERY_API_URL."""
    service = get_llm_service()
    if not service.executor:
        raise HTTPException(status_code=503, detail="Tool executor not initialized")
    result = await service.executor.get_database_schema(table=table)
    if not result.get("success"):
        # 503 when the db service is simply unreachable (down/restarting), 502 for other upstream errors
        status = 503 if result.get("unreachable") else 502
        raise HTTPException(status_code=status, detail=result.get("error", "schema fetch failed"))
    return result["schema"]


def _resolve_user_instructions(
    user: str | None, set_id: str | None, secret: bool = False
) -> str | None:
    """Envelope fragment for the caller's selected instruction set, or None.

    Every failure path degrades to 'no instructions' rather than raising: an id that
    belongs to another user or does not exist, a set the user archived, an unavailable
    database, an over-long body, a stored body that is not text. Instructions are a
    presentation preference, and a presentation preference must never fail a chat turn.

    In secret mode only the id is logged: the set name is free text the user wrote, and
    the turn it is attached to was explicitly asked not to be logged.
    """
    if not user or not set_id:
        return None
    # the whole resolution runs under the handler, not just the fetch: a body that is not
    # a str fails inside the slice or the envelope, and that must degrade too
    try:
        instruction_set = get_llm_config_db().get_instruction_set(user, set_id)
        if instruction_set is None or instruction_set.archived_at is not None:
            logger.info(f"Instruction set {set_id} does not resolve for this user, ignoring")
            return None

        # the accessor returns the authoritative stored body, which may predate the cap or
        # survive a lowering of it, so the prompt is bounded here. len() is code points
        body = instruction_set.body[:INSTRUCTION_SET_MAX_BODY_CHARS]
        # truncate before wrapping so the envelope's fence is computed over the text that
        # actually ships — a cut landing inside a backtick run would otherwise escape it
        fragment = instruction_envelope(body) or None
        if fragment is None:
            return None

        # id (and name, outside secret mode) only: the body is user-authored text and
        # never reaches the log. logged here so nothing claims to apply a set that the
        # whitespace-only check above just dropped
        applied = f"Applying instruction set {instruction_set.id}"
        if not secret:
            applied += f" ({instruction_set.name!r})"
        logger.info(
            applied + (" [truncated to the length cap]" if instruction_set.body_over_cap else "")
        )
        return fragment
    except Exception as e:
        logger.warning(f"Could not load instruction set {set_id}, continuing without it: {e}")
        return None


def _project_name(db: Any, user: str, project_id: str) -> str | None:
    """The project's display name, for the SSE event that reports a fresh render.

    chat_history_db exposes no get-by-id accessor for a project, only the owner-scoped
    `list_projects`, which PROJECTS_MAX_PER_USER holds to 20 rows — so the name is picked
    out of that list. None when the row has gone (a delete racing this turn); the event
    still carries the counts.
    """
    return next((p.name for p in db.list_projects(user) if p.id == project_id), None)


def _load_user_memory(
    user: str | None,
    session_id: str | None,
    *,
    secret: bool,
    gateway_asserted: bool,
    db: Any = None,
    stats: dict[str, Any] | None = None,
) -> str | None:
    """The blocking half of `_resolve_user_memory`, run in a worker thread.

    Every step is a database call — the opt-in setting, the session row, the content of up
    to MEMORY_PROJECT_SESSION_CAP sessions in this session's project, and the write — and
    chat_history.db shares its volume with the nightly analysis job, so a turn resolving
    memory on the event loop would hold it for that job's busy timeout before the first
    SSE byte.
    """
    if not memory_gate_open(user, gateway_asserted=gateway_asserted, secret=secret):
        return None

    db = db or get_chat_history_db()
    session = db.get_session(session_id, user) if session_id else None
    if session is None or session.project_id is None:
        # memory is per project, so an unfiled session has none — and neither has a turn
        # whose session row the browser has not created yet. The digest window is not
        # queried at all here: called without a project it spans every session the user
        # owns, which is precisely what an unfiled conversation must not reach.
        #
        # Two consequences are deliberate. Filing or moving a session mid-conversation
        # renders a fresh digest on its next turn (set_session_project nulls the stored
        # one), and UNFILING a session drops its memory block on its next turn. Each
        # moves block 1 once, so each costs one uncached turn; that is the price of
        # "unfiled gets no memory" and of a digest that always matches the project the
        # session is in.
        return None

    if session.context_digest is not None:
        # tri-state, and '' is a hit rather than a miss: it means this session already
        # rendered and its project had nothing else in it. Reading it as falsy would
        # re-render on every turn until the project gained a second session, which is
        # memory appearing mid-conversation — and first-writer-wins means the re-render
        # could not be stored anyway. Byte-stable for the life of the session: a cache
        # block that changed between turns would invalidate the whole prefix on every
        # follow-up. Nothing is logged here — the stored bytes were logged when they
        # were rendered, and this path has no session count to report
        return session.context_digest or None

    sessions = db.get_recent_sessions_for_digest(
        user,
        MEMORY_PROJECT_SESSION_CAP,
        project_id=session.project_id,
        include_pinned=True,
        exclude_session_id=session_id,
    )
    digest = render_digest(sessions, datetime.now(timezone.utc))
    # an empty render is stored too: '' is what keeps a session whose project held
    # nothing else from re-rendering on every turn. A session created lazily and
    # filed into a project after its first turn still gets memory starting on its next
    # turn, the same one-move-of-block-1 cost as filing mid-conversation, and that is
    # deliberate. First writer wins, which costs the loser nothing unless another
    # session's title or updated_at moved between two concurrent renders; then this turn
    # ran on bytes the stored copy does not match and the next turn reads the stored ones
    # back — one cache miss, after which the session is byte-stable again
    db.set_context_digest(session_id, user, digest)
    logger.info(
        f"memory digest: user={user_log_hash(user)} "
        f"project={project_log_hash(session.project_id)} "
        f"sessions={len(sessions)} chars={len(digest)}"
    )
    if stats is not None and digest:
        # the caller's SSE "memory" event reads this back rather than recomputing it,
        # so the event and the log line can never disagree. Left untouched by an empty
        # render: there is no memory block to announce
        stats["sessions"] = len(sessions)
        stats["chars"] = len(digest)
        # runs after set_context_digest has already committed, so a failure here must not
        # cost a second uncached turn on top of this one's — the event just carries no name
        try:
            stats["project"] = _project_name(db, user, session.project_id)
        except Exception:
            stats["project"] = None
    return digest or None


async def _resolve_user_memory(
    user: str | None,
    session_id: str | None,
    *,
    secret: bool,
    gateway_asserted: bool,
    db: Any = None,
    stats: dict[str, Any] | None = None,
) -> str | None:
    """The rendered digest of this session's project, or None.

    Returns the digest TEXT, not a prompt fragment: the caller hands it to the model
    layer, which wraps it in `memory_envelope` beside the instruction envelope so both
    share one cache block.

    The gate is `memory_gate_open` — opt-in, gateway-asserted, non-secret, a named person.
    Every failure past it degrades to 'no memory' the way instruction sets do: memory is a
    convenience, and a convenience must never fail a chat turn. The opt-in read is inside
    the try for that reason: it is a query against a second database, which can fail on
    its own.
    """
    try:
        return await asyncio.to_thread(
            _load_user_memory,
            user,
            session_id,
            secret=secret,
            gateway_asserted=gateway_asserted,
            db=db,
            stats=stats,
        )
    except Exception as e:
        logger.warning(f"Could not load chat memory, continuing without it: {e}")
        return None


def _restore_rate_limit_windows() -> None:
    """Hand the limiter the requests persisted before this process started.

    Not fatal: an unreadable history only means everybody starts with empty windows.
    """
    try:
        rate_limit.restore(
            get_chat_history_db().load_rate_limit_requests(time.time() - rate_limit.LONGEST_WINDOW)
        )
    except Exception as e:
        logger.warning(f"Rate limit windows not restored: {e}")


async def _persist_admitted_request(user: str) -> None:
    """Write the request the limiter just admitted to disk, so a restart still counts it.

    Best effort and off the event loop, like _record_refusal. A failed write only means a
    restart forgets this one request. Secret chats are written too: the row is a user and
    a time, with nothing that says which conversation or that it was secret.
    """
    now = time.time()
    try:
        await asyncio.to_thread(
            lambda: get_chat_history_db().record_rate_limit_request(
                user, now, rate_limit.LONGEST_WINDOW
            )
        )
    except Exception as e:
        logger.warning(f"[user={user}] Failed to persist rate limit request: {e}")


async def _record_refusal(request: "ChatRequest", user: str | None, outcome: str) -> None:
    """Leave a zero-cost chat_turn_metrics row for a request refused before its turn began.

    The browser saves the user message before it posts, so without this row a refusal is
    indistinguishable from a turn that died silently. Best effort, off the event loop, and
    skipped for a secret chat, for the reasons LLMService._record_turn_metrics gives.
    """
    if request.secret:
        return

    def write() -> None:
        get_chat_history_db().record_turn_metrics(
            session_id=request.session_id,
            message_id=request.message_id,
            user_id=user,
            iterations=0,
            tool_call_count=0,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            cost_usd=0.0,
            wall_ms=0,
            tool_profile=request.tool_profile,
            model=request.model,
            outcome=outcome,
        )

    try:
        await asyncio.to_thread(write)
    except Exception as e:
        logger.warning(f"Failed to record {outcome} refusal: {e}")


@app.post("/chat/v1/chat")
async def stream_chat(
    request: ChatRequest,
    user: str | None = Depends(auth_required),
    gateway_asserted: bool = Depends(gateway_asserted_identity),
):
    """
    Stream chat responses as Server-Sent Events (SSE).

    Each event is one JSON object keyed by `type`; read the types off what
    `event_generator` below yields rather than from a list here.
    """
    settings = get_settings()
    service = get_llm_service()
    provider = request.provider or settings.default_provider

    # per-user rate limiting
    allowed, limit_reason, retry_after = check_rate_limit(user)
    if not allowed:
        logger.warning(f"Rate limit exceeded for user={user}: {limit_reason}")
        await _record_refusal(request, user, "rate_limited")
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit_reason}).",
            headers={"Retry-After": str(retry_after)},
        )

    await _persist_admitted_request(user)

    # enforce per-message size limits before any model call
    try:
        _validate_request_size(request.messages)
        _validate_latest_message(request.messages)
    except HTTPException as e:
        logger.warning(f"[user={user}] [session={request.session_id}] Request refused: {e.detail}")
        await _record_refusal(request, user, "too_large")
        raise

    # validate provider
    if provider == "anthropic" and not service.anthropic_client:
        raise HTTPException(
            status_code=400,
            detail="Anthropic provider not available. Check ANTHROPIC_API_KEY.",
        )
    # OpenAI support is dropped for now: refused at the boundary rather than removed, so
    # the _stream_openai path and OPENAI_API_KEY stay in place for a future reinstatement.
    # Unconditional on provider alone (not gated on service.openai_client), so the caller
    # gets the same clear rejection regardless of whether OPENAI_API_KEY happens to be set.
    if provider == "openai":
        raise HTTPException(
            status_code=400,
            detail="OpenAI provider is not currently supported. Only Claude models are available.",
        )

    # any provider string other than "anthropic" (or "openai", rejected above with its own
    # message) is unrecognised. Without this, e.g. provider="foo" fell through both checks
    # above, ran the full stream, and only hit llm_service.py's `raise ValueError` once
    # EventSourceResponse had already committed HTTP 200 — a caller mistake reported
    # byte-identical to a genuine server fault (see _classify_error).
    if provider != "anthropic":
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported provider: {provider}. Only 'anthropic' is available.",
        )

    # only Claude models are supported; everything past this point runs inside
    # EventSourceResponse, which has already committed HTTP 200 by the time an error is
    # known there, so a 4xx for a bad model choice must happen here, before the stream
    # opens (see _classify_error's NotFoundError handling for what happens if a model
    # string passes this check but the provider SDK still doesn't recognise it).
    if request.model is not None and not request.model.startswith("claude-"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported model. Only Claude models are available.",
        )

    # convert messages to dicts, dropping the base64 the client's [IMAGE:...] markers carry
    messages = [
        {"role": msg.role, "content": _strip_image_markers(msg.content)} for msg in request.messages
    ]
    # decoding a large image takes long enough to stall every other stream on this worker
    messages = await asyncio.to_thread(
        lambda: [{**m, "content": _shrink_images(m["content"])} for m in messages]
    )
    stripped_chars = sum(_message_text_len(m.content) for m in request.messages) - sum(
        _message_text_len(m["content"]) for m in messages
    )
    if stripped_chars:
        logger.info(
            f"[user={user}] [session={request.session_id}] "
            f"Stripped {stripped_chars} chars of inline image data from replayed history"
        )

    # the system prompt is assembled server-side and is never client-supplied: it carries
    # the grounding, citation, truncation and out-of-scope rules, so a request may not
    # replace it. The response-length fragment is concatenated onto it because both are
    # identical for every user, so each setting keeps its own prompt-cache entry rather
    # than invalidating the other's. The user's instructions are NOT concatenated: they
    # travel separately and land in their own cache block after this one, which both
    # keeps the shared block cacheable across users and puts the envelope's guardrail
    # postamble last, where recency favours it.
    # assembled against the tool list THIS request will actually get, so the prompt never
    # documents a tool the model was not given (genetics-results-suite-4h6.69). The SAME
    # resolved object is handed to stream_chat below, so the names the prompt is built
    # from are projected off the very definitions the model receives — one derivation, not
    # two that happen to agree (genetics-results-suite-4h6.77).
    # THE EDGE: the wire value is read once, here, and everything downstream is handed
    # the boolean. The string itself travels on unmodified to the stored row.
    code_execution = code_execution_requested(request.tool_profile)
    local_tools = service.resolve_local_tools(
        code_execution=code_execution, enable_tools=request.enable_tools
    )
    system_prompt = default_system_prompt(
        settings.app_name,
        tool_names=local_tools.names,
        variant=settings.prompt_variant,
    )
    system_prompt += verbosity_prompt(request.verbosity)
    user_instructions = _resolve_user_instructions(
        user, request.instruction_set_id, secret=request.secret
    )
    memory_stats: dict[str, Any] = {}
    # the id the browser will look the assistant message up under; minted here when a
    # caller other than the browser did not send one, so every turn is reattachable
    turn_id = request.message_id or str(uuid.uuid4())
    user_memory = await _resolve_user_memory(
        user,
        request.session_id,
        secret=request.secret,
        gateway_asserted=gateway_asserted,
        stats=memory_stats,
    )

    async def event_generator() -> EventSource:
        """(event, payload) pairs of this turn.

        Consumed by the turn registry's task, never by the HTTP response: the response is
        one subscriber among possibly several, and a client that disconnects takes its
        subscription away, not this generator.
        """
        try:
            # populated only on a fresh, non-empty render (see _load_user_memory) — never
            # on a withheld turn or a later turn reading the stored digest
            if user_memory and "sessions" in memory_stats:
                yield (
                    "message",
                    {
                        "type": "memory",
                        "project": memory_stats.get("project"),
                        "sessions": memory_stats["sessions"],
                        "chars": memory_stats["chars"],
                    },
                )
            async for chunk in service.stream_chat(
                messages=messages,
                provider=provider,
                model=request.model,
                system_prompt=system_prompt,
                enable_tools=request.enable_tools,
                literature_backend=request.literature_backend,
                tool_profile=request.tool_profile,
                code_execution=code_execution,
                secret=request.secret,
                user=user,
                session_id=request.session_id,
                user_instructions=user_instructions,
                user_memory=user_memory,
                message_id=turn_id,
                capture_thinking=request.capture_thinking,
                gateway_asserted=gateway_asserted,
                local_tools=local_tools,
            ):
                if chunk.type == "text":
                    yield "message", {"type": "content", "content": chunk.content}
                elif chunk.type == "image":
                    yield (
                        "message",
                        {
                            "type": "image",
                            "image_data": chunk.content,
                            "image_format": chunk.image_format or "png",
                            "image_alt": chunk.image_alt or "Generated image",
                        },
                    )
                elif chunk.type == "file":
                    yield (
                        "message",
                        {
                            "type": "file",
                            "file_data": chunk.content,
                            "file_mime": chunk.file_mime or "application/octet-stream",
                            "file_name": chunk.file_name or "artifact",
                        },
                    )
                elif chunk.type == "tool_use":
                    # one per tool call, carrying the input WHOLE — a run_analysis script is
                    # the thing the user most needs to read, and the prose marker this
                    # replaced cut it off at 400 chars with no way to expand it. The client
                    # renders a collapsed disclosure; a client that does not know this type
                    # drops it and simply shows no tool indicator.
                    yield "message", {"type": "tool_use", **json.loads(chunk.content)}
                elif chunk.type == "thinking":
                    # keepalive only: carries no reasoning content, and exists so a long
                    # thinking phase doesn't read as a stalled stream to the client
                    yield "message", {"type": "thinking"}
                elif chunk.type == "thinking_summary":
                    # only reached when the request opted in; the browser never does, so this
                    # branch is dead for ordinary chats rather than something they filter out
                    yield "message", {"type": "thinking_summary", **json.loads(chunk.content)}
                elif chunk.type == "usage":
                    yield "message", {"type": "usage", **json.loads(chunk.content)}
                elif chunk.type == "script_result":
                    # one per completed run_analysis. Metadata only (outcome, exception type,
                    # duration) — the script's source and output travel in the tool_result,
                    # not here. Unhandled chunk types are dropped silently by this dispatch,
                    # which is why the replay benchmark's script metrics need this branch.
                    yield "message", {"type": "script_result", **json.loads(chunk.content)}
                elif chunk.type == "mcp_app":
                    # one per call of a tool that renders with an MCP App: the tool's input
                    # and its whole CallToolResult, which the browser hands to the view it
                    # fetches from /chat/v1/mcp-apps/{tool}/view
                    yield "message", {"type": "mcp_app", **json.loads(chunk.content)}
                elif chunk.type == "done":
                    yield (
                        "message",
                        {
                            "type": "done",
                            "message_content": chunk.message_content,
                            "tool_results": chunk.tool_results,
                        },
                    )

        except Exception as e:
            logger.error(f"Error in chat stream: {e}", exc_info=True)
            error_msg = _classify_error(e)
            yield "error", {"type": "error", "error": error_msg}

    turn = Turn(turn_id, session_id=request.session_id, user=user, secret=request.secret)
    try:
        get_turn_registry().start(turn, event_generator(), _turn_persister(request, user))
    except TurnAlreadyRunning:
        raise HTTPException(
            status_code=409, detail="A turn with this message_id is already running"
        ) from None
    return _turn_response(turn, from_seq=0)


def _turn_persister(request: ChatRequest, user: str | None) -> FinishHook | None:
    """The hook that writes a turn's assistant message when the turn ends, however it ends.

    None for a secret chat or a turn with no session: neither has a row to write. The
    content is rendered from the buffered events by the same rules the browser applies to
    the live stream, so the stored transcript matches what was on screen; the browser no
    longer writes the assistant message at all.
    """
    session_id = request.session_id
    if request.secret or not session_id:
        return None

    async def persist(turn: Turn) -> None:
        content = render_transcript(turn.events)
        if not content.strip():
            return
        done = done_payload(turn.events)
        content_json = None
        tool_results_json = None
        if done is not None:
            if done.get("message_content"):
                content_json = json.dumps(done["message_content"], separators=(",", ":"))
            if done.get("tool_results"):
                tool_results_json = json.dumps(done["tool_results"], separators=(",", ":"))

        def write() -> bool:
            db = get_chat_history_db()
            # the same ownership check the save-message route applies to the browser
            if db.get_session(session_id, user) is None:
                return False
            db.add_message(
                session_id,
                turn.id,
                "assistant",
                content,
                content_json,
                request.literature_backend,
                request.tool_profile,
                tool_results_json,
                request.instruction_set_id,
                request.verbosity,
            )
            return True

        # a worker thread for the same reason the metrics write uses one: chat_history.db
        # shares its volume with the nightly analysis job and SQLite blocks on its lock
        written = await asyncio.to_thread(write)
        logger.info(
            f"[user={user}] [session={session_id}] turn {turn.id} {turn.outcome}: "
            f"assistant message {'persisted' if written else 'NOT persisted (no such session)'} "
            f"({len(content)} chars, {len(turn.events)} events)"
        )

    return persist


def _turn_response(turn: Turn, *, from_seq: int) -> EventSourceResponse:
    """One subscriber's view of a turn: the buffer from `from_seq`, then the live tail.

    Every event carries its sequence number as the SSE id, so a client that loses the
    connection asks for the rest with the number of the last one it saw plus one.
    """

    async def subscription():
        async for ev in turn.subscribe(from_seq):
            yield {"event": ev.event, "data": ev.data, "id": str(ev.seq)}

    return EventSourceResponse(
        subscription(),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _owned_turn(turn_id: str, user: str | None) -> Turn:
    turn = get_turn_registry().get(turn_id)
    # one 404 for both: whether a turn exists is not something another user learns here
    if turn is None or turn.user != user:
        raise HTTPException(status_code=404, detail="Turn not found")
    return turn


@app.get("/chat/v1/chat/turns/{turn_id}/events")
async def turn_events(
    turn_id: str,
    from_seq: int = 0,
    user: str | None = Depends(auth_required),
):
    """Reattach to a turn: replay its buffered events from `from_seq`, then tail it.

    Same SSE shape as `POST /chat/v1/chat`, which is itself the first subscription to the
    turn it starts. 404 once the turn has been evicted from the buffer; by then its
    assistant message is in the session's history.
    """
    return _turn_response(_owned_turn(turn_id, user), from_seq=from_seq)


@app.post("/chat/v1/chat/turns/{turn_id}/cancel")
async def cancel_turn(
    turn_id: str,
    user: str | None = Depends(auth_required),
):
    """Stop a running turn. Closing the stream no longer does: the run outlives its
    subscribers by design, so the Stop button has to say so explicitly."""
    cancelled = _owned_turn(turn_id, user).cancel()
    return {"cancelled": cancelled}


@app.get("/healthz")
@is_public
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


# -----------------------------------------------------------------------------
# Download endpoint
# -----------------------------------------------------------------------------


@app.get("/chat/v1/downloads/{download_id}")
async def download_file(download_id: str, user: str | None = Depends(auth_required)):
    """Serve a stored download file (TSV), to the user who generated it."""
    logger.info(f"Download requested: {download_id}")
    store = get_download_store()
    result = store.get(download_id, requester=user)
    if result is None:
        logger.error(f"Download failed (404): {download_id}")
        raise HTTPException(status_code=404, detail=EXPIRED_MESSAGE)

    data, filename, content_type = result
    logger.info(f"Serving download {download_id}: {filename} ({len(data)} bytes)")
    from starlette.responses import Response

    return Response(
        content=data,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# -----------------------------------------------------------------------------
# MCP App views: the browser's side of an external tool whose result is rendered by HTML the
# tool's own server serves (the MCP Apps extension). The browser fetches the view here rather
# than from the server because the server is behind the operator's OAuth login, which this
# process holds and the browser does not; the view's own tools/call requests come back the
# same way. Both routes need a logged-in user and nothing more: a view holds nothing a chat
# user could not ask the model to call.
# -----------------------------------------------------------------------------


class McpAppCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


@app.get("/chat/v1/mcp-apps/{tool_name}/view")
async def mcp_app_view(tool_name: str, user: str | None = Depends(auth_required)):
    """The HTML view of an external tool's MCP App and the `ui` metadata it was served with."""
    try:
        return await read_external_app_view(tool_name)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ProxyCallError as e:
        logger.error(f"MCP App view for {tool_name} failed: {e}")
        raise HTTPException(status_code=502, detail="The tool's server did not serve its view")


@app.post("/chat/v1/mcp-apps/{tool_name}/call")
async def mcp_app_call(
    tool_name: str, request: McpAppCallRequest, user: str | None = Depends(auth_required)
):
    """A tools/call made by a rendered view, relayed to the server that serves the view."""
    logger.info(f"MCP App call by {user}: {tool_name} -> {request.name}")
    try:
        return await call_external_tool_for_app(tool_name, request.name, request.arguments)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ProxyCallError as e:
        logger.error(f"MCP App call {tool_name} -> {request.name} failed: {e}")
        raise HTTPException(status_code=502, detail="The tool's server did not answer the call")


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Genetics Chat API server")
    parser.add_argument(
        "--port",
        type=int,
        default=4000,
        help="Port to run the server on (default: 4000)",
    )
    args = parser.parse_args()

    uvicorn.run(
        "genetics_mcp_server.chat_api:app",
        host="0.0.0.0",
        port=args.port,
        reload=True,
        log_config=None,
    )
