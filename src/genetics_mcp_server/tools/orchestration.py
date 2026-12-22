"""The half of the tool executor that orchestrates other services.

`tools/executor.py` is the only genetics_mcp_server module outside `sdk/` that the sandbox
image ships: `sdk/client.py` imports `ToolExecutor` and every SDK function delegates to it.
What is here are the entry points that hand work to something else — the sandbox, Tavily or
DuckDuckGo, Europe PMC or Perplexity — and the private helpers only they use. Between them
they reach `ddgs`, `sandbox_client`, `auth.core` and `sandbox_token`, none of which that
image contains, so none of it can run there; and the source is the run_analysis gateway, the
identity it refuses to dispatch without, and the artifact authorization model, none of which
a reader needs in order to import the SDK.

A SUBCLASS rather than a mixin, so that nothing in the shipped module names this one. A
mixin would put a module-level import of this file into `executor.py` plus a fallback base
class for the image that lacks it, and that fallback makes the absence unobservable to the
build's `import genetics_mcp_server.sdk`. The dependency runs one way instead, so re-merging
the halves fails that build rather than shipping the source.

Server processes construct `ServerToolExecutor` (`genetics_mcp_server.tools` re-exports it
lazily, so importing the SDK's half does not pull this one in). `sdk/client.py` constructs
the base, so the executor a script reaches through `GeneticsClient._executor` is the
data-access half — everywhere, not only in the sandbox.
"""

import asyncio
import copy
import hashlib
import logging
import mimetypes
import os
import random
import re
import threading
import time
import unicodedata
import weakref
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from genetics_mcp_server.tools.executor import (
    INTERNAL_ERROR_MSG,
    ToolExecutor,
    _resolve_settings,
)

logger = logging.getLogger(__name__)


# Modules the sandbox image does not contain, read by two different things here.
#
# `_absent_capability_named` reads the inventory back out of the text the supervisor
# forwards from a failed execution, so `_analysis_hint` can tell the model a capability is
# ABSENT rather than being called wrongly. That is the live reader and it runs server-side:
# a script can still `import ddgs` itself, or reach `tools.definitions` through the lazy
# hook in `tools/__init__.py`, and produce exactly these errors. Re-derive the set with an
# AST walk over what the image ships; do not trust the list.
#
# `_pruned_module` guards the deferred imports below. This module is not shipped to the
# sandbox, so those branches CANNOT fire there — the code holding them is not in the image —
# and what they now answer for is an incomplete install of the distribution. Every name below
# is pinned or packaged, so a complete install has all of them: `ddgs` is a hard pin in
# pyproject's `[project].dependencies` and the rest are modules of this package. Keep the
# guards anyway, because the two are not equally reachable: `ddgs` is a separate
# distribution, so `pip install --no-deps` or a half-applied upgrade can leave it out of an
# otherwise working environment, while the rest can only be missing if this package's own
# files are damaged.
#
# Naming a module here does NOT make its capability work; it makes the absence legible.
# Widening the image instead was considered and rejected: the sandbox NetworkPolicy grants
# no DNS, so ddgs would stall the glibc resolver rather than fail fast, and shipping
# sandbox_client would hand a prompt-injected script a confused-deputy surface with no
# egress rule able to use it.
_SANDBOX_PRUNED_MODULES = (
    "ddgs",
    "genetics_mcp_server.auth",
    "genetics_mcp_server.auth.core",
    "genetics_mcp_server.sandbox_client",
    "genetics_mcp_server.sandbox_token",
    "genetics_mcp_server.tools.definitions",
    # this module. `from genetics_mcp_server.tools import ServerToolExecutor` inside the
    # sandbox raises for it, and without the entry the hint would send the model to
    # list_capabilities for something no image will ever list.
    "genetics_mcp_server.tools.orchestration",
)

# stamped on every result the guards below return. Deliberately NOT SandboxNotConfigured:
# that is an operator fault on a server that HAS the code and lacks an address, which an
# operator can fix. This is the code not being installed at all, so there is nothing to
# configure.
CAPABILITY_UNAVAILABLE = "CapabilityUnavailable"


def _pruned_module(exc: ModuleNotFoundError, *names: str) -> str | None:
    """The name among `names` that `exc` reports missing, or None if the fault is elsewhere.

    The same discrimination `_resolve_settings` makes, for the same reason: a
    ModuleNotFoundError raised from DEEPER INSIDE a module that IS installed — a missing
    third-party dependency of it, today or tomorrow — is a broken install, and swallowing
    it as a pruned sandbox would hide a real fault outside the sandbox.
    """
    return exc.name if exc.name in names else None


def _capability_absent_message(capability: str, module: str) -> str:
    return (
        f"{capability} is not available in this environment: `{module}` is not installed "
        "here, so no rewrite of the script can reach the capability."
    )


# what ddgs raises when every engine answered and none had a hit. Matched on its text because
# the package raises its base exception for this and for engine faults alike; if a release
# rewords it, a domain with no hits is reported as a failed search instead of an empty one.
_DDGS_NO_RESULTS = "No results found."

# domain-restricted searches are one backend query per domain, so this bounds the burst one
# tool call can send from the pod's single egress address
_DDGS_CONCURRENCY = 3


def _search_domains(values: Iterable[str] | None) -> list[str]:
    """Model-supplied domains as bare hostnames, deduplicated in order.

    Models pass `www.` forms, wildcard and leading-dot forms and whole URLs for the same
    thing, and a `site:` operator matches none of those spellings.
    """
    hosts: list[str] = []
    for value in values or ():
        text = str(value).strip().lower()
        host = (urlparse(text if "//" in text else f"//{text}").hostname or "").lstrip("*.")
        host = host.removeprefix("www.")
        if host and host not in hosts:
            hosts.append(host)
    return hosts


def _url_in_domains(url: str, domains: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith(f".{d}") for d in domains)


def _absent_capability_named(message: Any) -> str | None:
    """The pruned module a supervisor-reported error message names, if any.

    The supervisor forwards the child's exception as text, so `exc.name` does not survive
    the hop and the name has to be read back out of the message. Matched with the quotes
    CPython writes, so `genetics_mcp_server.auth` does not match a report about
    `genetics_mcp_server.auth.core`.

    TWO MESSAGE SHAPES, and the second is not optional. A plain `import a.b.c` of a pruned
    module reports `No module named 'a.b.c'`. But `from a.b import c` where `c` was pruned
    reports an **ImportError** — `cannot import name 'c' from 'a.b'` — which contains the
    package and the attribute but NEVER the dotted path, so a search for the full name
    misses it entirely. That is the shape `tools/__init__.py`'s lazy `__getattr__` produces
    in the image, verified in the deployed sandbox pod, and ImportError is itself in
    `_SDK_MISUSE_ERROR_TYPES` — so without this branch the one instance reached through a
    package attribute would collect exactly the misleading hint this function exists to
    prevent.
    """
    if not isinstance(message, str):
        return None
    for name in _SANDBOX_PRUNED_MODULES:
        if "No module named" in message and f"'{name}'" in message:
            return name
        package, _, attribute = name.rpartition(".")
        if package and f"cannot import name '{attribute}' from '{package}'" in message:
            return name
    return None


# Mirrors ARTIFACT_READ_MAX_BYTES in genetics_mcp_server.sandbox_client, which mirrors
# sandbox/supervisor.py. Duplicated rather than imported ON PURPOSE: this module is imported
# by the standalone MCP server, and tests/test_mcp_server.py asserts in a subprocess that
# importing it does not pull sandbox_client into sys.modules. tests/test_code_execution_tools.py
# asserts the two numbers are equal, so the copy cannot drift silently.
ARTIFACT_READ_MAX_BYTES = 512 * 1024

# sandbox/supervisor.py's RETENTION_S. THIS IS A LIFETIME, NOT A POLICY KNOB: the supervisor
# deletes /scratch/<id>/artifacts this many seconds after an execution completes, and the
# per-execution key that decrypts a sealed artifact lives only in that process's memory. So
# nothing chat-backend records about an execution can be worth more than this — a longer-lived
# record would promise reads that can only come back 404 or 409.
ARTIFACT_RETENTION_S = 300


# THE NAME SEAM between what url-fetcher produces and what the sandbox accepts, closed here
# because this is the only place both ends are in scope. `filename_for` in url-fetcher emits
# Unicode `[isalnum ._-]` up to 128 characters and allows a leading `.` or `-`, while
# `sandbox_client.INPUT_NAME_PATTERN` demands a leading ASCII alphanumeric and at most 64
# characters — so `_data.tsv`, `-set.tsv`, `café.txt` and an 84-character name are all legal
# fetcher output that the sandbox client refuses. A fetched or uploaded name is folded to the
# narrower form rather than passed through and refused one layer later.
_INPUT_NAME_DISALLOWED = re.compile(r"[^A-Za-z0-9._-]")

# INPUT_NAME_PATTERN's own ceiling: its one leading character plus 63 more. Tied back to the
# pattern in tests/test_code_execution_tools.py rather than parsed out of it, the way
# definitions.py ties its timeout bound to MAX_TIMEOUT_S.
_INPUT_NAME_MAX = 64

# the longest tail still worth carrying through the truncation. A longer one is not an
# extension, and keeping it would consume the part of the name a person recognises.
_INPUT_EXT_MAX = 16


def _sanitised_input_name(raw: Any, index: int, pattern: Any) -> str:
    """A sandbox-legal delivered name derived from the source's own name.

    ASCII-folded, disallowed characters replaced, leading non-alphanumerics dropped, and
    truncated with the extension preserved — the extension survives because the model is
    told this name and reads the file by it, and `.tsv` is how it knows what it opened.
    `input<N>` is the floor when nothing of the original survives.
    """
    folded = (
        unicodedata.normalize("NFKD", raw if isinstance(raw, str) else "")
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = _INPUT_NAME_DISALLOWED.sub("_", folded)
    stem, dot, ext = cleaned.rpartition(".")
    if not dot or not ext or len(ext) > _INPUT_EXT_MAX:
        stem, ext = cleaned, ""
    # the leading strip runs on the STEM, after the extension has been split off. Stripping
    # the whole name first collapses a name whose stem did not survive the fold — "名前.csv"
    # — to the bare extension "csv", which is not a file name the model can recognise.
    stem = stem.lstrip("._-")
    suffix = f".{ext}" if ext else ""
    for name in (stem[: _INPUT_NAME_MAX - len(suffix)] + suffix, f"input{index}{suffix}"):
        if pattern.fullmatch(name):
            return name
    return f"input{index}"


@dataclass(frozen=True)
class _InputSpec:
    """One element of `inputs` after its shape was checked: one source, one optional name."""

    kind: str
    """``"url"`` or ``"attachment"``. Echoed to the model beside the delivered name."""

    value: str
    """The url, or the attachment id."""

    requested_name: str | None = None
    """The caller's chosen delivered name, or None to derive one from the source's own."""


def _is_identity(value: Any) -> bool:
    """A usable half of an artifact key: a non-empty string, and nothing else.

    `isinstance` rather than truthiness so every guard below is TOTAL. A non-str identity is
    unhashable and would raise out of the `(sub, sid)` tuple lookup instead of failing closed
    — a distinct response shape on a security path. `get_authenticated_user` returns
    `str | None`, so nothing produces one today; the guard is meant to hold regardless.
    """
    return isinstance(value, str) and bool(value)


class _ArtifactManifests:
    """`(sub, sid)` -> the artifacts each of that session's recent executions reported writing.

    THE AUTHORIZATION STATE FOR `read_artifact` (genetics-results-suite-4h6.52). `run_analysis`
    records a completed execution's manifest here against the AUTHENTICATED user AND session;
    the tool resolves a model-supplied NAME against it and can address nothing else. A name
    recorded under another key is not merely refused, it is invisible: `resolve` looks in one
    key's rows and returns `None` for everything else, which is the same answer a name that
    never existed gets.

    THE KEY CARRIES A USER TERM, AND THAT IS THE WHOLE OF genetics-results-suite-dh3. `sid` is
    the CLIENT'S value: it arrives in the `/v1/chat` body and is never checked against the
    caller, so keying on it alone meant user B could put user A's session id in B's own request
    and have B's model read A's artifacts. `sub` is the half that is not the caller's to choose,
    but only because BOTH tools that touch this map require the auth-gateway provenance
    assertion: `get_authenticated_user` honours the proxy identity header from any caller
    presenting INTERNAL_API_SECRET, so `sub` is exactly as forgeable as `sid` to a marker holder
    until `gateway_asserted` is required. `run_analysis` has required it since
    genetics-results-suite-4h6.84 and `read_artifact` now does too — a read path without it made
    the user term a value the attacker supplied. With the gate on both, pairing the two makes a
    stolen or guessed `sid` resolve to nothing for anyone but its owner. The
    supervisor deliberately has no matching check (sandbox/supervisor.py: the sid-scoped
    resolution "belongs in chat-backend, the only side that knows which session owns which
    execution"), so this key is the only place the ownership question is asked.

    FAILS CLOSED ON A MISSING USER. `record` with no `sub` stores nothing and `resolve` with no
    `sub` returns `None`, rather than falling back to a session-only key — an unauthenticated or
    internal-only caller must not be able to write into, or read out of, a scope that a real
    user's `sub` would otherwise share.

    IN MEMORY, WITH A TTL MATCHED TO THE SUPERVISOR'S RETENTION, AND DELIBERATELY NOT
    PERSISTED. The thing this maps to is deleted by the supervisor `ARTIFACT_RETENTION_S`
    after completion, and its decryption key is held in the supervisor's process memory only,
    so a row that outlives either — across a restart of this process, or of the sandbox — points
    at bytes nobody can serve. Persisting the map would buy nothing but a longer window in which
    `read_artifact` promises a read that ends in a 404 or a 409. Expiring with the artifacts
    keeps the two sides failing together. `chat-backend` is `replicas: 1` (k8s/deployments/
    chat-backend.yaml), the same premise db-api's per-execution byte counter and results-api's
    sandbox budget already run on, so there is no second process to disagree with.

    BOUNDED, because this is per-process state fed by user activity: at most `_MAX_SESSIONS`
    sessions (LRU by last write) and `_MAX_EXECUTIONS` executions within each. NEITHER BOUND IS
    ABOVE WHAT THE RETENTION WINDOW CAN HOLD, and the earlier claim that both were ("an
    execution takes tens of seconds") was false for the scripts that actually run: a trivial
    script completes in well under a second, so one session can in principle stack ~600
    executions into a 300 s window. These are MEMORY bounds, but the dominant term is row
    SIZE, not row COUNT: `record()` puts no cap of its own on a row's name set, which is
    bounded only by the supervisor's `ARTIFACT_ENTRY_BUDGET = 1024` (sandbox/supervisor.py)
    x NAME_MAX 255 -- a worst-case row of 328.4 KiB against a typical 487 bytes. The naive
    512 x 128 x 328.4 KiB product is ~20.5 GiB against chat-backend's `limits.memory: 2Gi`
    (k8s/deployments/chat-backend.yaml); that is unreachable rather than a live risk, since
    filling it needs 65,536 executions inside one 300 s TTL through a single serialized
    sandbox, so the real worst case is throughput-bounded and one session sitting at the cap
    costs 41 MiB. (The OLD cap of 16 already produced 2.57 GiB on this same naive product, so
    16 -> 128 did not cross a threshold that 16 was on the safe side of -- `_MAX_EXECUTIONS`
    was never the binding term.) These are a chosen, benign failure mode, not backstops
    against a leak:

      * `_MAX_EXECUTIONS = 128` is sized off measurement, not off the window: the epic's
        benchmark turns reach 58 tool calls, so 128 artifact-producing executions inside one
        retention window leaves better than 2x headroom over anything observed. Past it the
        OLDEST row is evicted while its artifacts may still be on the sandbox's disk, and a
        read of one of those names answers ArtifactNotFound — non-retryable, worded "re-run the
        script if you need it again", which is the correct instruction for that state. That is
        the trade: a bounded map, and a legitimate read can 404 in a session that ran more than
        128 artifact-producing analyses in five minutes.
      * `_MAX_SESSIONS = 512` is an LRU cap on concurrently active `(sub, sid)` KEYS, evicted
        by last write — one user's one session is one key, so a user with several live chats
        holds several. Rows also expire with the retention window on every `record`/`resolve`,
        so this only binds when more than 512 such keys are live at once in one replica.
    """

    _MAX_SESSIONS = 512
    _MAX_EXECUTIONS = 128

    def __init__(self, ttl_s: float = ARTIFACT_RETENTION_S) -> None:
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        # (sub, sid) -> list of (recorded_at, execution_id, {names}), oldest first
        self._sessions: OrderedDict[tuple[str, str], list[tuple[float, str, set[str]]]] = (
            OrderedDict()
        )

    def record(
        self, user: str | None, session_id: str | None, execution_id: str, names: Iterable[str]
    ) -> None:
        wanted = {n for n in names if isinstance(n, str) and n}
        # no `user` means no owner to attribute the artifacts to, so nothing is recorded
        # rather than recorded under a session-only key another identity could reach
        if not _is_identity(user) or not _is_identity(session_id) or not execution_id or not wanted:
            return
        key = (user, session_id)
        now = time.monotonic()
        with self._lock:
            rows = self._sessions.get(key)
            if rows is None:
                rows = []
                self._sessions[key] = rows
            rows.append((now, execution_id, wanted))
            # if _MAX_EXECUTIONS is ever set to 0 this is a no-op (rows[:-0] == rows[:0]),
            # so the trim silently stops trimming; correct at 128, nothing sets it to 0 today
            del rows[: -self._MAX_EXECUTIONS]
            self._sessions.move_to_end(key)
            self._expire(now)
            while len(self._sessions) > self._MAX_SESSIONS:
                self._sessions.popitem(last=False)

    def resolve(self, user: str | None, session_id: str | None, name: str) -> str | None:
        """The execution this user's session `name` refers to, or None.

        MOST RECENT WINS. Two executions in one session can both write `manhattan.png`, and the
        model is asking about the one it was just told about; a stale-first rule would quietly
        hand back a previous turn's plot under the right name, which is a wrong answer rather
        than a loud failure.

        A MISSING `user` RESOLVES TO NOTHING, deliberately and not incidentally: without a
        server-derived subject there is no authorization to make, and a session-only lookup is
        exactly the cross-user read this key exists to prevent.
        """
        if not _is_identity(user) or not _is_identity(session_id) or not name:
            return None
        key = (user, session_id)
        now = time.monotonic()
        with self._lock:
            self._expire(now)
            rows = self._sessions.get(key)
            if not rows:
                return None
            for _, execution_id, names in reversed(rows):
                if name in names:
                    return execution_id
        return None

    def _expire(self, now: float) -> None:
        """Caller holds the lock. Drop rows past the retention window, then empty sessions."""
        cutoff = now - self._ttl_s
        for key in list(self._sessions):
            rows = [row for row in self._sessions[key] if row[0] > cutoff]
            if rows:
                self._sessions[key] = rows
            else:
                del self._sessions[key]

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


# process-wide rather than per-ToolExecutor: the recording call and the resolving call are two
# different chat turns, and nothing guarantees they are served by the same executor instance
_ARTIFACT_MANIFESTS = _ArtifactManifests()


ARTIFACTS_RETAINED_IN_CLEAR_NOTE = (
    "The sandbox could not remove this run's output files from its shared scratch "
    "space, so they remain readable there by other code running in the sandbox "
    "until they are reaped. Nothing about YOUR data was disclosed to the user's "
    "detriment by this alone, and the analysis result above still stands — but "
    "mention to the user that the run's output files could not be cleaned up, do "
    "not re-read these artifacts as trusted input, and re-run the analysis if a "
    "conclusion depends on their exact contents."
)
"""MODULE-LEVEL BECAUSE llm_service RE-ATTACHES IT AFTER TRUNCATION (4h6.97 round 2).

A tool result over `mcp_max_result_size` is cut to a PREFIX, and `output` is script-
controlled and can be 64 KiB — so a script that both provokes the retained-in-clear
condition and prints ~50 KB deletes the warning from what the model reads. Ordering in
`_render_analysis` puts the field ahead of `output`, and `_truncation_notice` re-states it
from this constant; the two defences are independent on purpose, because the first relies
on JSON serialisation order and the second does not.
"""


# Stamped on every AlphaGenome tool result. DATA rather than a sentence in the tool
# description: it survives truncation and renderers, and the measured-vs-predicted
# comparison this tool is a half of can key on it instead of on prose. The rest of the
# labelling — tier, signed or magnitude, the calibration substrate and the population rho —
# is already per-modality structured data on the client's own result and is passed through
# untouched. Summarising it here is exactly where a cohort-level rho would turn into a
# per-variant confidence.
_ALPHAGENOME_LABEL = {
    "data_kind": "model_prediction",
    "measured": False,
    "prediction_source": "AlphaGenome (Google DeepMind)",
}

# The comparison envelope deliberately carries NO `measured` flag. A response holding both
# kinds of number cannot have one true value for it, and `measured: false` on a payload
# whose leaves include real assay results is the single most damaging thing this capability
# could say. The flag lives on every leaf instead, where it is always true or always false.
_ALPHAGENOME_COMPARISON_LABEL = {
    "data_kind": "prediction_vs_measurement",
    "prediction_source": "AlphaGenome (Google DeepMind)",
    "labelling": (
        "This response holds BOTH a model prediction and this suite's own measurements. "
        "Every value carries its own `measured` flag, and every measured value names the "
        "view and column it came from. Never merge or average the two into one figure."
    ),
}


def _requested_variants(variants: str | list[str]) -> list[str]:
    """The caller's variant ids, however the surface spelled them."""
    ids = (
        [v.strip() for v in variants.split(",")]
        if isinstance(variants, str)
        else [str(v).strip() for v in (variants or [])]
    )
    return [v for v in ids if v]


_EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# doi.org links and publisher pages that carry the DOI in a /doi/ path segment (pnas.org,
# science.org, ...)
_DOI_IN_URL = re.compile(r"(?:doi\.org/|/doi/(?:abs/|full/|pdf/|epdf/)?)(10\.\d{4,9}/[^?#\s]+)")
# PubMed is also served from mirror hosts (pubmed-d.ncbi.nlm.nih.gov) and the old /pubmed/ path
_PUBMED_URL = re.compile(r"(?:pubmed[\w-]*\.ncbi\.nlm\.nih\.gov|ncbi\.nlm\.nih\.gov/pubmed)/(\d+)")
# identifiers as Perplexity writes them into its summary prose
_DOI_IN_PROSE = re.compile(r"\b(10\.\d{4,9}/[^\s\]\[)(<>\"',;]+)")
_PMID_IN_PROSE = re.compile(r"\bPMID:?\s*(\d{6,9})\b", re.IGNORECASE)
# a summary names a handful of identifiers; the cap bounds the batch query, not the norm
_SUMMARY_ID_LIMIT = 15
# nature.com article slugs are the DOI suffix under the 10.1038 prefix
_NATURE_ARTICLE = re.compile(r"nature\.com/articles/([A-Za-z0-9._-]+?)(?:\.pdf)?(?:[/?#]|$)")
# bioRxiv/medRxiv content paths embed the DOI followed by a version and a view suffix
# (`/content/10.1101/2024.03.14.584883v1.full.pdf`); the prefix is not always 10.1101
_RXIV_CONTENT = re.compile(r"(?:bio|med)rxiv\.org/content/(10\.\d{4,9}/\d+(?:\.\d+)*)")

# Sized against `settings.mcp_max_result_size` (50,000 chars; llm_service.py truncates a
# tool result to a prefix once it exceeds that). Perplexity returns at most 20 hits per
# call, and hydration's five touched fields (pub_types, subjects capped at
# `_EPMC_SUBJECTS_CAP`=8, cited_by, publication_status, is_preprint) add ~480 chars per
# hydrated record. 20 hits at a 1,200-char abstract plus that hydration overhead stays
# under the cap; a larger max_results, a larger `_EPMC_SUBJECTS_CAP`, or a bigger
# `mcp_max_result_size` each change this arithmetic and would need rechecking against it.
# Measured on prod's persisted literature results (2026-09-27) as serialised JSON-string
# length — what the cap itself counts, `ensure_ascii` escaping included, not raw text: the
# largest observed, 20 hydrated Perplexity hits, was 44,864 chars.
# `summary_citations` repeats title, url and record_kind once per distinct [n] in the
# summary, and each marker past max_results adds a `cited_only` record of those same three
# fields; both are bounded by how many markers a summary carries, and Perplexity numbers
# them over its at most 20 hits. Over the persisted summaries (2026-09-27) the highest [n]
# was 20 and the most distinct markers 14, and adding both to each persisted result grew it
# by at most ~5,000 chars — the 44,864-char one to ~48,000, still under the cap.
_EPMC_ABSTRACT_CHARS = 1200
# the indexer's first descriptors: the check tags (Humans, Animals) sat past the 8th in 2 of
# 244 sampled records that had one, and the tail beyond 8 is mostly qualifier-level detail
_EPMC_SUBJECTS_CAP = 8

# Bounds the single-record follow-up queries one hydration may make, so a page of hits
# that the batch cannot resolve costs a fixed number of Europe PMC calls, not one per hit.
_HYDRATION_LOOKUP_LIMIT = 12
_HYDRATION_LOOKUP_CONCURRENCY = 4

_PERPLEXITY_CONCURRENCY = 3
_PERPLEXITY_MAX_ATTEMPTS = 3
_PERPLEXITY_RETRY_STATUS = frozenset({429, 502, 503, 504})
_PERPLEXITY_MAX_RETRY_DELAY = 10.0

# a semaphore binds to the loop it first waits on, so one per loop rather than one per module
_perplexity_slots_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


class _PerplexityBusy(Exception):
    """Perplexity still answered a transient status after the last retry."""


def _perplexity_slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slots = _perplexity_slots_by_loop.get(loop)
    if slots is None:
        slots = _perplexity_slots_by_loop[loop] = asyncio.Semaphore(_PERPLEXITY_CONCURRENCY)
    return slots


def _perplexity_retry_delay(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait before the next attempt: the server's Retry-After, else jittered backoff."""
    try:
        delay = float(resp.headers.get("retry-after", ""))
    except ValueError:
        delay = (2**attempt) * random.uniform(0.5, 1.5)
    return min(max(delay, 0.0), _PERPLEXITY_MAX_RETRY_DELAY)


# the follow-ups sit on the chat turn's critical path, and the batch call has usually
# resolved most hits already, so they get one total budget rather than 15 s per wave
_HYDRATION_FOLLOW_UP_BUDGET_S = 8.0
_HYDRATION_FOLLOW_UP_TIMEOUT_S = 5.0
# a title search asks for one page; when Europe PMC reports more hits than that, the rest
# are unseen and a match that looks unique on the page may not be
_TITLE_SEARCH_PAGE_SIZE = 10
# a truncated Perplexity title is matched on its prefix only when the prefix is long
# enough that a prefix unique across the whole result set is unlikely to be a different paper
_TITLE_PREFIX_MIN_WORDS = 6


def _literature_ids_from_url(url: str) -> tuple[str | None, str | None, str | None]:
    """(pmid, doi, pmcid) recoverable from a hit's URL."""
    pmid = doi = pmcid = None
    match = _PUBMED_URL.search(url)
    if match:
        pmid = match.group(1)
    for pattern, prefix in ((_DOI_IN_URL, ""), (_RXIV_CONTENT, ""), (_NATURE_ARTICLE, "10.1038/")):
        match = pattern.search(url)
        if match:
            doi = prefix + match.group(1).rstrip("/")
            break
    match = re.search(r"(PMC\d+)", url)
    if match:
        pmcid = match.group(1)
    return pmid, doi, pmcid


def _epmc_phrase(value: str) -> str:
    # an unbalanced quote inside one clause makes Europe PMC answer the whole OR query with
    # HTTP 200 and zero hits, which silently loses every other record in the batch
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _int_or_none(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _batch_clause(record: dict) -> str | None:
    if record.get("pmid"):
        return f"EXT_ID:{record['pmid']}"
    if record.get("doi"):
        return f"DOI:{_epmc_phrase(record['doi'])}"
    if record.get("pmcid"):
        return f"PMCID:{record['pmcid']}"
    return None


def _single_record_query(record: dict) -> str | None:
    # Europe PMC's boolean search index folds a PMC-hosted preprint's MED record into its
    # PPR twin, so neither `PMCID:` nor a bare `EXT_ID:` inside an OR ever matches it; a
    # query that is exactly `PMCID:x` or `EXT_ID:n AND SRC:MED` is answered as an id lookup
    # and does return it
    if record.get("pmcid"):
        return f"PMCID:{record['pmcid']}"
    if record.get("pmid"):
        return f"EXT_ID:{record['pmid']} AND SRC:MED"
    if record.get("doi"):
        return f"DOI:{_epmc_phrase(record['doi'])}"
    return None


def _normalised_title(title: str) -> str:
    folded = unicodedata.normalize("NFKD", title).lower()
    return " ".join(re.sub(r"[^0-9a-z]+", " ", folded).split())


def _title_phrase(title: str) -> tuple[str, bool]:
    """(the phrase to search, whether it is a truncated prefix) for a Perplexity hit title.

    Perplexity appends the site (" - Nature Neuroscience", " | Science") and cuts long titles
    with an ellipsis.
    """
    title = title.strip()
    for _ in range(2):
        stripped = re.sub(r"\s+[-|–—]\s+[^-|–—]{1,60}$", "", title)
        if stripped == title:
            break
        title = stripped
    truncated = title.endswith(("...", "…"))
    if truncated:
        # the ellipsis can fall mid-word, and a partial word breaks both the phrase search
        # and the prefix match
        words = title.rstrip(".… ").split()
        title = " ".join(words[:-1])
    return title, truncated


def _first_author(paper: dict) -> str:
    return _normalised_title((paper.get("authors") or "").split(",")[0])


def _years_close(a: str, b: str) -> bool:
    return a.isdigit() and b.isdigit() and abs(int(a) - int(b)) <= 1


def _one_work(candidates: list[dict], record: dict) -> dict | None:
    """The single work `candidates` (same-title Europe PMC records) describe, or None.

    A preprint and its journal version are one work; which record of the pair describes the
    hit follows the hit URL's preprint status, not Europe PMC's result order.
    """
    if record.get("year"):
        candidates = [c for c in candidates if _years_close(c.get("year") or "", record["year"])]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 2:
        a, b = candidates
        same_work = _first_author(a) == _first_author(b) or _years_close(a["year"], b["year"])
        if a["is_preprint"] != b["is_preprint"] and same_work:
            return a if a["is_preprint"] == bool(record.get("is_preprint")) else b
    return None


# hosts whose every page is a curated database entry rather than a paper
_DATABASE_HOSTS = frozenset(
    {
        "genecards.org",
        "malacards.org",
        "omim.org",
        "uniprot.org",
        "rest.uniprot.org",
        "ensembl.org",
        "gnomad.broadinstitute.org",
        "gtexportal.org",
        "proteinatlas.org",
        "orpha.net",
        "medlineplus.gov",
        "clinicaltrials.gov",
        "informatics.jax.org",
    }
)


def _is_database_page(url: str) -> bool:
    # NCBI Gene/ClinVar/GTR/Bookshelf pages, PubMed search listings and database hosts are
    # not papers: their titles would only spend title-search queries, and the model must
    # not cite them as one
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    if host == "ncbi.nlm.nih.gov":
        return not re.match(r"/(pmc/|pubmed/\d)", parsed.path)
    if host == "pubmed.ncbi.nlm.nih.gov":
        return not re.match(r"/\d+", parsed.path)
    return host in _DATABASE_HOSTS


_SUMMARY_MARKER = re.compile(r"\[(\d+)\]")
_SUMMARY_NOTE = (
    "AI-generated prose by Perplexity: its claims belong to Perplexity, not to any paper; "
    "check each against the record its [n] resolves to in summary_citations. A DOI or PMID "
    "written in the prose is real only if a results record carries it or summary_identifiers "
    "lists it as verified."
)


def _summary_identifier_stubs(summary: str, results: list[dict]) -> list[dict]:
    """One lookup stub per DOI or PMID the summary prose names that no hit's URL gave."""
    known = {str(r.get(key)).lower() for r in results for key in ("doi", "pmid") if r.get(key)}
    stubs: dict[str, dict] = {}
    for match in _PMID_IN_PROSE.finditer(summary):
        stubs.setdefault(match.group(1), {"pmid": match.group(1)})
    for match in list(_PUBMED_URL.finditer(summary)):
        stubs.setdefault(match.group(1), {"pmid": match.group(1)})
    for match in _DOI_IN_PROSE.finditer(summary):
        doi = match.group(1).rstrip(".")
        stubs.setdefault(doi.lower(), {"doi": doi})
    return [
        # batch_only: these ride the hits' one batched lookup and get no follow-up of their
        # own, so the summary's identifiers cannot lengthen a search
        {**stub, "title": "", "url": "", "batch_only": True}
        for key, stub in stubs.items()
        if key not in known
    ][:_SUMMARY_ID_LIMIT]


def _summary_identifiers(stubs: list[dict], results: list[dict]) -> list[dict]:
    """The stubs after hydration, as the result reports them."""
    known = {str(r.get(key)).lower() for r in results for key in ("doi", "pmid") if r.get(key)}
    out = []
    for stub in stubs:
        verified = stub.get("record_kind") == "europepmc"
        ids = {k: stub[k] for k in ("doi", "pmid") if stub.get(k)}
        # hydration fills in a hit's missing ids, so one may now be a ranked record's own
        if any(str(v).lower() in known for v in ids.values()):
            continue
        if verified:
            pmid, doi = stub.get("pmid"), stub.get("doi")
            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else f"https://doi.org/{doi}"
            # a citation needs the lead authors, and a consortium paper lists hundreds
            names = (stub.get("authors") or "").rstrip(".").split(", ")
            authors = ", ".join(names[:3]) + (", et al." if len(names) > 3 else "")
            out.append(
                {
                    **ids,
                    "verified": True,
                    "title": stub.get("title"),
                    "authors": authors,
                    "journal": stub.get("journal"),
                    "year": stub.get("year"),
                    "url": url,
                }
            )
        else:
            out.append({**ids, "verified": False})
    return out


def _summary_markers(summary: str) -> list[int]:
    return sorted({int(n) for n in _SUMMARY_MARKER.findall(summary)})


def _summary_citations(summary: str, results: list[dict], total: int) -> dict[int, dict | None]:
    """{n: {title, url, record_kind} or None} for every [n] in `summary`.

    Perplexity numbers its markers over the whole hit list, which is what `total` counts.
    The ranked records come first in `results` in hit order, then one `cited_only` record per
    marker past them in ascending marker order, as the formatter emits them.
    """
    ranked = [r for r in results if r.get("record_kind") != "cited_only"]
    cited_only = iter(r for r in results if r.get("record_kind") == "cited_only")
    citations: dict[int, dict | None] = {}
    for n in _summary_markers(summary):
        if not 1 <= n <= total:
            citations[n] = None
            continue
        record = ranked[n - 1] if n <= len(ranked) else next(cited_only)
        citations[n] = {k: record.get(k) for k in ("title", "url", "record_kind")}
    return citations


class ServerToolExecutor(ToolExecutor):
    """The tool executor as the chat backend and the MCP server construct it."""

    # -------------------------------------------------------------------------
    # AlphaGenome — predicted regulatory effects from an outside model
    # -------------------------------------------------------------------------

    @cached_property
    def alphagenome(self) -> Any:
        """The Atlas client, imported lazily and built once.

        THIS IMPORT LIVES HERE AND NOWHERE IN tools/executor.py. That file is one of the
        files the sandbox image ships (the suite's sandbox/prune_venv.py SDK_ALLOWLIST),
        the image has no `alphagenome` package, and a deferred intra-package import
        written inside a ToolExecutor method would satisfy every build gate and then raise
        ModuleNotFoundError at call time in a container with no shell. Deferred here for
        the reason `_sandbox` is deferred: the standalone MCP server imports this module,
        and the AlphaGenome SDK drags grpc and anndata in behind it. Tests replace this by
        assigning to the attribute.
        """
        from genetics_mcp_server.tools.alphagenome import AlphaGenomeClient

        return AlphaGenomeClient(_resolve_settings())

    async def get_alphagenome_variant_predictions(
        self,
        variants: str | list[str],
        cell_type: str | None = None,
        modalities: list[str] | None = None,
    ) -> dict[str, Any]:
        """AlphaGenome's predicted regulatory effect for one or more variants.

        A pass-through with a label on it. The client already answers with a
        `success: False` dict rather than raising, and already carries each modality's
        validation block, so there is nothing to reshape: reshaping is where the
        prediction would start to read like a measurement.
        """
        requested = _requested_variants(variants)
        try:
            result = await self.alphagenome.score_variants(requested, cell_type, modalities)
        except Exception:
            logger.exception("Error in get_alphagenome_variant_predictions(%r)", requested)
            return {
                **_ALPHAGENOME_LABEL,
                "success": False,
                "stage": "internal",
                "error": INTERNAL_ERROR_MSG,
            }
        from genetics_mcp_server.tools.alphagenome import fit_to_budget

        # the label spreads LAST: it is the one thing a client response must not be able
        # to overwrite, and no key of the client's collides with it today
        labelled = {**result, **_ALPHAGENOME_LABEL}
        # headroom for the truncation notice the caller's own cap reserves
        return fit_to_budget(labelled, _resolve_settings().mcp_max_result_size - 2000)

    async def compare_alphagenome_with_measured(
        self,
        variants: str | list[str],
        cell_type: str | None = None,
        modalities: list[str] | None = None,
    ) -> dict[str, Any]:
        """This suite's measured effect sizes beside AlphaGenome's prediction, per modality.

        Two halves that must not be reshaped into one: the prediction comes back from the
        Atlas client exactly as the prediction tool returns it, and the measurements come
        from db-api by the same `query_database` path every other view goes through. The
        joining, the quantity rule and the labelling live in tools/alphagenome_comparison.py.

        Nothing here is gated on the suite's data being absent -- the comparison is valid
        precisely when both exist, which is the point of the capability.
        """
        from genetics_mcp_server.tools import alphagenome_comparison as comparison

        requested = _requested_variants(variants)
        try:
            prediction = await self.alphagenome.score_variants(requested, cell_type, modalities)
        except Exception:
            logger.exception("Error in compare_alphagenome_with_measured(%r)", requested)
            return {
                **_ALPHAGENOME_COMPARISON_LABEL,
                "success": False,
                "stage": "internal",
                "error": INTERNAL_ERROR_MSG,
            }
        if not prediction.get("success"):
            return {**prediction, **_ALPHAGENOME_COMPARISON_LABEL}

        entries = prediction.get("results") or []
        suite_ids = [
            sid
            for sid in (
                comparison.suite_variant_id(entry.get("variant") or {})
                for entry in entries
                if entry.get("success")
            )
            if sid
        ]
        needed = comparison.views_needed(
            {name for entry in entries for name in (entry.get("modalities") or {})}
        )
        rows_by_view, lookups, unavailable = {}, {}, set()
        for view, data_types in needed.items() if suite_ids else ():
            sql = (
                comparison.credible_sets_sql(suite_ids, data_types, cell_type)
                if view == comparison.CREDIBLE_SETS_VIEW
                else comparison.mpra_sql(suite_ids, cell_type)
            )
            answer = await self.query_database(sql, max_rows=comparison.MAX_ROWS)
            rows_by_view[view] = comparison.rows_from_query(answer)
            lookups[view] = {
                "success": bool(answer.get("success")),
                "n_rows": len(rows_by_view[view]),
                **({"error": answer["error"]} if not answer.get("success") else {}),
            }
            if not answer.get("success"):
                unavailable.add(view)

        by_variant = comparison.group_by_variant(rows_by_view)
        results = [
            comparison.compare_variant(
                entry,
                by_variant.get(comparison.suite_variant_id(entry.get("variant") or {}) or "", {}),
                cell_type,
                frozenset(unavailable),
            )
            for entry in entries
        ]
        return {
            "success": True,
            "n_requested": prediction.get("n_requested"),
            "n_compared": sum(1 for r in results if r.get("success")),
            "results": results,
            "measured_lookup": lookups,
            "attribution": prediction.get("attribution"),
            **_ALPHAGENOME_COMPARISON_LABEL,
        }

    # -------------------------------------------------------------------------
    # External Search Tools
    # -------------------------------------------------------------------------

    async def search_scientific_literature(
        self,
        query: str,
        max_results: int = 10,
        include_preprints: bool = True,
        date_range: str | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Search scientific literature via Europe PMC or Perplexity."""
        selected_backend = (
            backend or os.environ.get("LITERATURE_SEARCH_BACKEND", "perplexity")
        ).lower()

        if selected_backend == "perplexity":
            perplexity_api_key = os.environ.get("PERPLEXITY_API_KEY")
            if not perplexity_api_key:
                logger.error("Perplexity backend requested but PERPLEXITY_API_KEY not configured")
                return {
                    "success": False,
                    "backend": "perplexity",
                    "error": "Literature search with Perplexity is currently unavailable (API key not configured)",
                }
            try:
                result = await self._search_perplexity_literature(
                    query, max_results, perplexity_api_key, include_preprints, date_range
                )
            except Exception as e:
                logger.error(f"Perplexity search failed: {e}")
                return {
                    "success": False,
                    "backend": "perplexity",
                    "error": f"Literature search with Perplexity is currently unavailable: {e}",
                    "retryable": isinstance(e, (_PerplexityBusy, httpx.TransportError)),
                }
        else:
            result = await self._search_europepmc_literature(
                query, max_results, include_preprints, date_range
            )

        # the caller-supplied `backend` argument may have been overridden upstream, so the
        # response states which API was actually queried rather than which one was asked for
        result["backend"] = selected_backend
        return result

    async def _search_europepmc_literature(
        self,
        query: str,
        max_results: int,
        include_preprints: bool,
        date_range: str | None,
    ) -> dict[str, Any]:
        """Search scientific literature via Europe PMC."""
        epmc_query = query

        if not include_preprints:
            epmc_query += " (SRC:MED OR SRC:PMC)"

        if date_range:
            epmc_query += self._build_date_filter(date_range)

        url = (
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            f"?query={quote(epmc_query)}"
            f"&format=json"
            f"&pageSize={min(max_results, 25)}"
            f"&resultType=core"
        )

        try:
            resp = await self.external_client.get(url, timeout=15.0)
            if resp.status_code == 200:
                data = resp.json()
                results = self._format_literature_results(
                    data.get("resultList", {}).get("result", [])
                )
                return {
                    "success": True,
                    "query": query,
                    "total_found": data.get("hitCount", 0),
                    "returned": len(results),
                    "results": results,
                    "source": "europepmc",
                }
            return {
                "success": False,
                "error": f"Europe PMC error: HTTP {resp.status_code}",
            }
        except Exception as e:
            logger.error(f"Europe PMC search error: {e}")
            return {"success": False, "error": f"Literature search failed: {str(e)}"}

    async def _search_perplexity_literature(
        self,
        query: str,
        max_results: int,
        api_key: str,
        include_preprints: bool,
        date_range: str | None,
    ) -> dict[str, Any]:
        """Search scientific literature using Perplexity Sonar API."""
        enhanced_query = f"Find scientific research papers about: {query}"

        # domain filter for scientific sources
        domains = [
            "pubmed.ncbi.nlm.nih.gov",
            "ncbi.nlm.nih.gov",
            "doi.org",
            "nature.com",
            "science.org",
            "cell.com",
            "nejm.org",
            "thelancet.com",
            "pnas.org",
            "jci.org",
        ]
        if include_preprints:
            domains.extend(["biorxiv.org", "medrxiv.org"])

        web_search_options: dict[str, Any] = {
            "search_domain_filter": domains,
        }

        # date filtering
        if date_range == "last_year":
            web_search_options["search_recency_filter"] = "year"
        elif date_range == "last_5_years":
            # perplexity doesn't have exact 5-year filter, skip
            pass

        payload = {
            "model": "sonar",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a scientific literature search assistant. "
                        "Return information about relevant research papers including "
                        "title, authors, journal, year, and key findings. "
                        "Include DOI or PMID when available."
                    ),
                },
                {"role": "user", "content": enhanced_query},
            ],
            "web_search_options": web_search_options,
        }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # a turn's tool calls run concurrently, and an unthrottled burst is what Perplexity
        # answers 429 to; the slot is held across the backoff so waiting callers do not
        # refill the burst
        async with _perplexity_slots():
            for attempt in range(_PERPLEXITY_MAX_ATTEMPTS):
                resp = await self.external_client.post(
                    "https://api.perplexity.ai/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=30.0,
                )
                if (
                    resp.status_code not in _PERPLEXITY_RETRY_STATUS
                    or attempt == _PERPLEXITY_MAX_ATTEMPTS - 1
                ):
                    break
                await asyncio.sleep(_perplexity_retry_delay(resp, attempt))

        if resp.status_code == 200:
            data = resp.json()
            formatted = self._format_perplexity_literature_results(data, query, max_results)
            snapshot = copy.deepcopy(formatted["results"])
            stubs = _summary_identifier_stubs(formatted["summary"], formatted["results"])
            try:
                await self._hydrate_literature_metadata(
                    [r for r in formatted["results"] if r["record_kind"] != "cited_only"] + stubs
                )
                if stubs:
                    formatted["summary_identifiers"] = _summary_identifiers(
                        stubs, formatted["results"]
                    )
            except Exception:
                logger.warning("Literature metadata hydration failed", exc_info=True)
                formatted["results"] = snapshot
            # hydration can change a cited record's title and kind
            formatted["summary_citations"] = _summary_citations(
                formatted["summary"], formatted["results"], formatted["total_found"]
            )
            return formatted

        if resp.status_code in _PERPLEXITY_RETRY_STATUS:
            raise _PerplexityBusy(f"Perplexity API error: HTTP {resp.status_code}")
        raise Exception(f"Perplexity API error: HTTP {resp.status_code}")

    def _format_perplexity_literature_results(
        self,
        data: dict,
        query: str,
        max_results: int,
    ) -> dict[str, Any]:
        """Format Perplexity response to match Europe PMC output structure."""
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        search_results = data.get("search_results") or []
        citations = data.get("citations") or []
        # search_results carries title/date/snippet per hit; citations is a bare URL list
        entries = search_results or [{"url": url} for url in citations]

        results = []
        for entry in entries[:max_results]:
            url = entry.get("url") or ""

            pmid, doi, pmcid = _literature_ids_from_url(url)

            is_preprint = "biorxiv.org" in url or "medrxiv.org" in url
            date = entry.get("date") or ""

            results.append(
                {
                    "title": entry.get("title") or "",
                    "authors": "",
                    "journal": "",
                    "year": date[:4],
                    "abstract": entry.get("snippet") or "",
                    "doi": doi,
                    "pmid": pmid,
                    "pmcid": pmcid,
                    "source": "perplexity",
                    "metadata_source": "perplexity",
                    "is_preprint": is_preprint,
                    "url": url,
                    "record_kind": "database_page"
                    if _is_database_page(url)
                    else "perplexity_snippet",
                }
            )
        returned = len(results)

        # the summary numbers its markers over every hit, not the max_results kept, so a
        # marker past the cut still gets a record to resolve to; it is not ranked, so it
        # neither counts against max_results nor goes to hydration
        for n in _summary_markers(content):
            if returned < n <= len(entries):
                entry = entries[n - 1]
                results.append(
                    {
                        "title": entry.get("title") or "",
                        "url": entry.get("url") or "",
                        "record_kind": "cited_only",
                    }
                )

        return {
            "success": True,
            "query": query,
            "total_found": len(entries),
            "returned": returned,
            "results": results,
            "summary": content,
            "summary_note": _SUMMARY_NOTE,
            "summary_citations": _summary_citations(content, results, len(entries)),
            "source": "perplexity",
        }

    async def _hydrate_literature_metadata(self, results: list[dict]) -> None:
        """Fill in authors/journal/title for Perplexity hits from Europe PMC.

        Hits with a PMID, DOI or PMCID are looked up in one batched OR query; the ones it
        misses get a single-record query each, and hits with no id (or only a URL-derived DOI
        Europe PMC does not know) a title search each, all capped by `_HYDRATION_LOOKUP_LIMIT`
        and bounded in total by `_HYDRATION_FOLLOW_UP_BUDGET_S`. Best-effort: the hits stay
        usable if any of it fails.
        """
        clauses = [clause for record in results if (clause := _batch_clause(record))]
        by_id: dict[str, dict] = {}
        if clauses:
            # headroom over one row per clause: a bare EXT_ID also matches other sources'
            # records with the same number, which would otherwise push real hits off the page
            page = await self._europepmc_records(" OR ".join(clauses), page_size=3 * len(clauses))
            if page is None:
                # Europe PMC itself is failing; per-hit follow-ups would only multiply that
                return
            self._index_europepmc_records(page[0], by_id)

        def title_searchable(record: dict) -> bool:
            return bool(record.get("title")) and not _is_database_page(record.get("url") or "")

        missed: dict[str, dict] = {}
        for record in results:
            query = _single_record_query(record)
            if query and not record.get("batch_only") and not self._europepmc_match(record, by_id):
                missed.setdefault(query, record)
        idless = [r for r in results if not _batch_clause(r) and title_searchable(r)]
        id_queries = list(missed.items())[:_HYDRATION_LOOKUP_LIMIT]
        idless = idless[: _HYDRATION_LOOKUP_LIMIT - len(id_queries)]
        spare = [_HYDRATION_LOOKUP_LIMIT - len(id_queries) - len(idless)]

        semaphore = asyncio.Semaphore(_HYDRATION_LOOKUP_CONCURRENCY)
        title_matches: dict[int, dict] = {}
        done = [0]

        async def lookup_title(record: dict) -> None:
            phrase, truncated = _title_phrase(record["title"])
            wanted = _normalised_title(phrase)
            if not wanted or (truncated and len(wanted.split()) < _TITLE_PREFIX_MIN_WORDS):
                return
            async with semaphore:
                page = await self._europepmc_records(
                    f"TITLE:{_epmc_phrase(phrase)}",
                    page_size=_TITLE_SEARCH_PAGE_SIZE,
                    timeout=_HYDRATION_FOLLOW_UP_TIMEOUT_S,
                )
            if page is None or page[1] > _TITLE_SEARCH_PAGE_SIZE:
                return
            papers = self._format_literature_results(page[0])
            if truncated:
                hits = [p for p in papers if _normalised_title(p["title"]).startswith(wanted)]
            else:
                # the site-suffix strip can also cut a real " - " subtitle, so the full title
                # counts
                accepted = {wanted, _normalised_title(record["title"])}
                hits = [p for p in papers if _normalised_title(p["title"]) in accepted]
            match = _one_work(hits, record)
            if match:
                title_matches[id(record)] = match

        async def lookup_id(query: str, record: dict) -> None:
            async with semaphore:
                page = await self._europepmc_records(
                    query, page_size=3, timeout=_HYDRATION_FOLLOW_UP_TIMEOUT_S
                )
            self._index_europepmc_records(page[0] if page else [], by_id)
            # a DOI derived from a URL can be wrong (old nature.com slugs whose real DOI has
            # dots); a PMID or PMCID read off PubMed/PMC is not, so only a DOI falls back
            only_doi = not record.get("pmid") and not record.get("pmcid")
            if (
                only_doi
                and not self._europepmc_match(record, by_id)
                and title_searchable(record)
                and spare[0] > 0
            ):
                spare[0] -= 1
                await lookup_title(record)

        async def counted(lookup) -> None:
            await lookup
            done[0] += 1

        lookups = [lookup_id(q, r) for q, r in id_queries] + [lookup_title(r) for r in idless]
        try:
            await asyncio.wait_for(
                asyncio.gather(*(counted(lookup) for lookup in lookups)),
                timeout=_HYDRATION_FOLLOW_UP_BUDGET_S,
            )
        except TimeoutError:
            logger.warning(
                f"Literature metadata follow-ups hit the {_HYDRATION_FOLLOW_UP_BUDGET_S:g} s "
                f"budget; {len(lookups) - done[0]} of {len(lookups)} skipped"
            )

        for record in results:
            match = self._europepmc_match(record, by_id)
            if not match and id(record) in title_matches:
                match = title_matches[id(record)]
                # reached only when the hit's own id was absent or unknown to Europe PMC
                record["doi"] = match.get("doi") or record.get("doi")
            if not match:
                continue
            for field in ("title", "authors", "journal", "year", "abstract"):
                if match.get(field):
                    record[field] = match[field]
            # copied even when empty or zero: the Perplexity hit has no value of its own to keep
            for field in ("pub_types", "subjects", "cited_by", "publication_status"):
                record[field] = match.get(field)
            if match.get("is_preprint"):
                record["is_preprint"] = True
            record["doi"] = record.get("doi") or match.get("doi")
            record["pmid"] = record.get("pmid") or match.get("pmid")
            record["metadata_source"] = "europepmc"
            record["record_kind"] = "europepmc"

    async def _europepmc_records(
        self, query: str, page_size: int, timeout: float = 15.0
    ) -> tuple[list[dict], int] | None:
        """(raw Europe PMC core records, hitCount) for `query`, or None when the call fails."""
        url = (
            f"{_EPMC_SEARCH_URL}?query={quote(query)}&format=json"
            f"&pageSize={min(page_size, 1000)}&resultType=core"
        )
        try:
            resp = await self.external_client.get(url, timeout=timeout)
            if resp.status_code != 200:
                logger.warning(
                    f"Literature metadata lookup skipped: Europe PMC HTTP {resp.status_code}"
                )
                return None
            data = resp.json()
            records = data.get("resultList", {}).get("result", [])
            return records, int(data.get("hitCount") or len(records))
        except httpx.TimeoutException as e:
            # the same degraded outcome as a 5xx: the caller goes on without the metadata
            logger.warning(
                f"Literature metadata lookup skipped: Europe PMC did not answer within "
                f"{timeout:g}s ({type(e).__name__})"
            )
            return None
        except Exception as e:
            # an httpx transport error often has an empty message, so the type is the reason
            logger.warning(f"Literature metadata lookup failed: {type(e).__name__}: {e}")
            return None

    def _index_europepmc_records(self, records: list[dict], by_id: dict[str, dict]) -> None:
        for raw, paper in zip(records, self._format_literature_results(records)):
            for key in (raw.get("pmid"), (raw.get("doi") or "").lower(), raw.get("pmcid")):
                if key:
                    by_id.setdefault(key, paper)

    @staticmethod
    def _europepmc_match(record: dict, by_id: dict[str, dict]) -> dict | None:
        return (
            by_id.get(record.get("pmid") or "")
            or by_id.get((record.get("doi") or "").lower())
            or by_id.get(record.get("pmcid") or "")
        )

    async def web_search(
        self,
        query: str,
        max_results: int = 5,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search web using Tavily (if configured) or DuckDuckGo."""
        tavily_api_key = os.environ.get("TAVILY_API_KEY")
        if tavily_api_key:
            try:
                return await self._search_tavily(
                    query,
                    min(max_results, 10),
                    tavily_api_key,
                    include_domains,
                    exclude_domains,
                )
            except Exception as e:
                logger.warning(f"Tavily search failed, falling back to DuckDuckGo: {e}")

        return await self._search_duckduckgo(
            query, min(max_results, 10), include_domains, exclude_domains
        )

    def _build_date_filter(self, date_range: str) -> str:
        """Build Europe PMC date filter clause."""
        from datetime import datetime, timedelta

        today = datetime.now()

        if date_range == "last_year":
            start = (today - timedelta(days=365)).strftime("%Y-%m-%d")
            return f" AND (FIRST_PDATE:[{start} TO {today.strftime('%Y-%m-%d')}])"
        elif date_range == "last_5_years":
            start = (today - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
            return f" AND (FIRST_PDATE:[{start} TO {today.strftime('%Y-%m-%d')}])"
        elif "-" in date_range:
            years = date_range.split("-")
            if len(years) == 2:
                return f" AND (PUB_YEAR:[{years[0]} TO {years[1]}])"
        return ""

    def _format_literature_results(self, results: list) -> list:
        """Format Europe PMC results for LLM consumption."""
        import html
        import re

        def strip_html(text: str) -> str:
            if not text:
                return ""
            text = html.unescape(text)
            return re.sub(r"<[^>]+>", "", text)

        formatted = []
        for paper in results:
            pmid = paper.get("pmid")
            doi = paper.get("doi")
            source = paper.get("source", "")

            if pmid:
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            elif doi:
                url = f"https://doi.org/{doi}"
            else:
                url = None

            formatted.append(
                {
                    "title": strip_html(paper.get("title", "")),
                    "authors": paper.get("authorString", ""),
                    # a core record nests the title; the lite shape has it flat
                    "journal": paper.get("journalTitle")
                    or ((paper.get("journalInfo") or {}).get("journal") or {}).get("title")
                    or paper.get("bookOrReportDetails", {}).get("publisher", ""),
                    "year": paper.get("pubYear", ""),
                    "abstract": strip_html(paper.get("abstractText", "") or "")[
                        :_EPMC_ABSTRACT_CHARS
                    ],
                    "doi": doi,
                    "pmid": pmid,
                    "source": source,
                    "is_preprint": source == "PPR",
                    "url": url,
                    "pub_types": list((paper.get("pubTypeList") or {}).get("pubType") or []),
                    "subjects": [
                        heading["descriptorName"]
                        for heading in (paper.get("meshHeadingList") or {}).get("meshHeading") or []
                        if heading.get("descriptorName")
                    ][:_EPMC_SUBJECTS_CAP],
                    "cited_by": _int_or_none(paper.get("citedByCount")),
                    "publication_status": paper.get("publicationStatus"),
                }
            )
        return formatted

    async def _search_tavily(
        self,
        query: str,
        max_results: int,
        api_key: str,
        include_domains: list[str] | None,
        exclude_domains: list[str] | None,
    ) -> dict[str, Any]:
        """Search using Tavily API."""
        payload: dict[str, Any] = {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": True,
        }

        if include_domains:
            payload["include_domains"] = include_domains
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains

        resp = await self.external_client.post(
            "https://api.tavily.com/search", json=payload, timeout=20.0
        )

        if resp.status_code == 200:
            data = resp.json()
            results = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": (r.get("content", "") or "")[:500],
                    "score": r.get("score", 0),
                }
                for r in data.get("results", [])
            ]
            return {
                "success": True,
                "query": query,
                "source": "tavily",
                "answer": data.get("answer"),
                "results": results,
            }

        raise Exception(f"Tavily API error: HTTP {resp.status_code}")

    async def _search_duckduckgo(
        self,
        query: str,
        max_results: int,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search using DuckDuckGo (free fallback).

        The backend takes no domain arguments and honours exactly one `site:` operator per
        query: an OR of two raises "no results" and `-site:` is ignored. So an include list
        is one query per domain, merged, and an exclude list is filtered out of the results.
        """
        import asyncio

        try:
            from ddgs import DDGS
        except ModuleNotFoundError as exc:
            if not _pruned_module(exc, "ddgs"):
                raise
            logger.error("web search is unavailable: ddgs is not installed in this environment")
            return {
                "success": False,
                "query": query,
                "source": "duckduckgo",
                "error": _capability_absent_message("Web search", "ddgs"),
                "error_type": CAPABILITY_UNAVAILABLE,
            }

        include = _search_domains(include_domains)
        exclude = _search_domains(exclude_domains)
        queries = [f"{query} site:{domain}" for domain in include] or [query]
        # filtering happens after the fetch, so ask for spares to filter from
        fetch = max_results * 2 if exclude else max_results
        slots = asyncio.Semaphore(_DDGS_CONCURRENCY)

        async def search(text: str) -> list[dict[str, Any]]:
            async with slots:
                return await asyncio.to_thread(lambda: DDGS().text(text, max_results=fetch))

        outcomes = await asyncio.gather(*(search(q) for q in queries), return_exceptions=True)

        failed: dict[str, str] = {}
        per_query: list[list[dict[str, Any]]] = []
        for label, outcome in zip(include or [query], outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome
                if not (include and str(outcome) == _DDGS_NO_RESULTS):
                    logger.error(f"DuckDuckGo search error: {outcome}")
                    failed[label] = str(outcome)
                outcome = []
            per_query.append(list(outcome))

        if failed and not include:
            return {"success": False, "error": f"Web search failed: {failed[query]}"}

        # round-robin, so one prolific domain cannot crowd the others out of the cap
        formatted: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rank in range(max(map(len, per_query), default=0)):
            for hits in per_query:
                if rank >= len(hits):
                    continue
                url = hits[rank].get("href", "")
                if url in seen or (include and not _url_in_domains(url, include)):
                    continue
                if exclude and _url_in_domains(url, exclude):
                    continue
                seen.add(url)
                formatted.append(
                    {
                        "title": hits[rank].get("title", ""),
                        "url": url,
                        "content": (hits[rank].get("body", "") or "")[:500],
                    }
                )
        formatted = formatted[:max_results]

        if failed and not formatted:
            detail = "; ".join(f"{domain}: {error}" for domain, error in failed.items())
            return {"success": False, "error": f"Web search failed: {detail}"}

        result: dict[str, Any] = {
            "success": True,
            "query": query,
            "source": "duckduckgo",
            "results": formatted,
        }
        if failed:
            result["note"] = (
                "The search of these domains failed, so their absence from the results says "
                f"nothing about them: {', '.join(failed)}."
            )
        elif include and not formatted:
            result["note"] = (
                f"No page on {', '.join(include)} matched this query. The restriction was "
                "applied; a different wording, or the same query without include_domains, "
                "may still find something."
            )
        return result

    # THE CAP IS THE TRANSPORT'S, NOT THIS LAYER'S (genetics-results-suite-4h6.52). It used
    # to be 4 MiB, chosen for a local read that no longer exists: every read now goes over
    # `GET /artifact`, and the supervisor answers 413 above ARTIFACT_READ_MAX_BYTES, so a
    # larger number here would only promise the model bytes the sandbox will refuse. This is
    # a REDUCTION in what `read_artifact` can return — 4 MiB -> 512 KiB — and it is the same
    # ceiling `_fetch_analysis_images` has always skipped oversize images against. A truncated
    # PNG is garbage rather than a short answer, so an oversized binary is refused, not cut.
    _MAX_ARTIFACT_BYTES = ARTIFACT_READ_MAX_BYTES

    # ...but text is still truncated, and the two bounds are not the same bound. The byte cap
    # is about the wire; this one is about the MODEL'S CONTEXT, which no transport limit
    # protects — 512 KiB of TSV is well over 100k tokens dropped into one tool result. It
    # survived the move for that reason, and it is the only cap of the two that a caller can
    # act on: `truncated: true` tells the model to have the script summarise instead.
    _MAX_ARTIFACT_TEXT_CHARS = 100_000

    async def read_artifact(
        self,
        name: str,
        *,
        user: str | None = None,
        session_id: str | None = None,
        gateway_asserted: bool = False,
    ) -> dict[str, Any]:
        """Read one artifact of THIS USER'S CHAT SESSION'S recent runs, over HTTP from the sandbox.

        `name` is a bare file name, never a path and never an execution id: the model learns
        names from a run's artifact manifest, and nothing else is addressable. `user` and
        `session_id` are supplied by the CALLER (llm_service injects the authenticated pair,
        and strips any same-named key the model emitted); the declared schema has one
        parameter, `name`.

        RESOLUTION IS SERVER-SIDE AND IS THE AUTHORIZATION. The name is resolved against
        `_ARTIFACT_MANIFESTS`, which `run_analysis` populates with what each execution of this
        `(sub, sid)` reported producing. An artifact belonging to another user or another
        session resolves to nothing and returns the SAME "not found" as a name that never
        existed — the three are deliberately indistinguishable, because knowing that a name
        exists somewhere is already a cross-session fact. Within one key, a name that two
        executions both produced resolves to the most recently completed one still inside the
        retention window (`_ARTIFACT_MANIFESTS.resolve`).

        THE USER TERM IS NOT DECORATION (genetics-results-suite-dh3). `session_id` is
        client-supplied and unvalidated, so it authorizes nothing on its own; `user` is the
        subject `get_authenticated_user` produced, the same value that becomes the `sub` of
        the per-execution credential. A read presenting somebody else's session id lands on a
        key that does not exist.

        AND `user` IS ONLY UNFORGEABLE BECAUSE OF THE GATE BELOW, which is why this tool has
        the same one `run_analysis` does. `get_authenticated_user` honours
        `X-Goog-Authenticated-User-Email` from any caller presenting INTERNAL_API_SECRET —
        mcp-server and results-api hold it by design and the NetworkPolicy admits mcp-server
        to chat-backend:8000 — so without `gateway_asserted` a marker holder could name the
        victim as `user`, supply the victim's `sid`, and the (sub, sid) key would resolve. The
        write path was gated and the read path was not, which made keying on `user` a
        statement about a value the attacker chose. `gateway_asserted` is the auth-gateway
        provenance assertion (genetics-results-suite-4h6.84); it defaults False so a caller
        that states no provenance fails closed. Nothing legitimate loses access: an artifact
        only exists to be read because `run_analysis` recorded it, and that dispatch already
        refused every caller this gate refuses.

        NO LOCAL FILESYSTEM READ HAPPENS HERE, and that is the point of the change rather
        than an implementation detail. This process is chat-backend, whose `/data` PVC holds
        `chat_history.db` and `llm_config.db`; the descriptor-based checks that used to guard
        a local read (`O_NOFOLLOW` on the directory and on the file, `/proc/self/fd`
        verification, `S_ISREG`, `st_nlink == 1`) now run INSIDE THE SANDBOX in
        `read_artifact_bytes`, against `/scratch/<id>/artifacts` — where the hostile party
        actually is. `SANDBOX_ARTIFACTS_DIR` gains no reader here and neither does
        `SUBAGENT_ALLOWED_PATHS`.
        """
        if not gateway_asserted and getattr(_resolve_settings(), "require_auth", True):
            # THE SAME GATE `run_analysis` HAS, for the same reason and in the same shape
            # (genetics-results-suite-4h6.84, dh3). A holder of INTERNAL_API_SECRET can send
            #     X-Internal-Auth: <secret>  +  X-Goog-Authenticated-User-Email: victim@…
            # and arrive with `user` set to anybody; only `X-Gateway-Auth` separates a real
            # browser session from that, and auth-gateway is the only other holder of it.
            # Gated on require_auth exactly as the dispatch is: REQUIRE_AUTH=false is local
            # dev, where there is no gateway to assert anything.
            #
            # Refused BEFORE the name is even examined, and with the operator error rather
            # than `not_found`: this is a property of the caller, not of the name, so it
            # leaks nothing about what exists — the answer is identical for every `name`.
            logger.error(
                "read_artifact refused for an identity the gateway did not assert "
                "(session=%s): the caller presented the internal marker without the "
                "auth-gateway provenance secret",
                session_id,
            )
            return self._sandbox_operator_error(
                "Reading analysis artifacts requires an authenticated user session and is "
                "not available to service callers."
            )

        if not isinstance(name, str) or not name.strip():
            return {"success": False, "error": "An artifact name is required."}
        name = name.strip()
        if (
            name in (".", "..")
            or "/" in name
            or "\\" in name
            or "\x00" in name
            or os.path.isabs(name)
            or Path(name).name != name
        ):
            return {
                "success": False,
                "error": (
                    f"Invalid artifact name '{name}': pass the bare file name from the "
                    f"run's artifact manifest, not a path."
                ),
            }

        not_found = {
            "success": False,
            "error": (
                f"Artifact not found: {name}. Artifacts are readable only from analyses run "
                f"in this conversation, and only for about {ARTIFACT_RETENTION_S // 60} "
                f"minutes after the run finishes. Re-run the script if you need it again."
            ),
            "error_type": "ArtifactNotFound",
            "retryable": False,
        }

        if not _is_identity(user) or not _is_identity(session_id):
            # a wiring fault, not a model error: nothing dispatches this tool without an
            # authenticated user and a session today (it is excluded from MCP and from every
            # subagent skill), so reaching here means a new caller forgot the injection.
            # Refused rather than resolved on whichever half arrived — half a key is not a
            # weaker authorization, it is none.
            #
            # `isinstance` and not just truthiness so the guard is TOTAL: a non-str identity
            # (a list, a dict) is unhashable and would raise out of the tuple lookup instead
            # of failing closed, giving a caller a response shape distinct from
            # ArtifactNotFound. `get_authenticated_user` returns `str | None` today, so this
            # is unreachable — a security guard that is total by construction is worth more
            # than one that is total by the current type of its argument.
            logger.error(
                "read_artifact called without an authenticated identity (user=%s session=%s); "
                "refusing the read",
                bool(user),
                bool(session_id),
            )
            return not_found

        execution_id = _ARTIFACT_MANIFESTS.resolve(user, session_id, name)
        if execution_id is None:
            return not_found

        sandbox, not_configured = self._sandbox_or_operator_error("no artifact can be read")
        if not_configured is not None:
            return not_configured

        result = await sandbox.get_artifact(execution_id, name)
        if not result.ok or result.data is None:
            return self._artifact_error(name, result)

        raw = result.data
        content_type = result.content_type or (
            mimetypes.guess_type(name)[0] or "application/octet-stream"
        )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {
                "success": True,
                "name": name,
                "size": len(raw),
                "content_type": content_type,
                "encoding": "base64",
                "content": result.content_base64,
            }

        truncated = len(text) > self._MAX_ARTIFACT_TEXT_CHARS
        return {
            "success": True,
            "name": name,
            "size": len(raw),
            "content_type": content_type,
            "encoding": "utf-8",
            "content": text[: self._MAX_ARTIFACT_TEXT_CHARS],
            "truncated": truncated,
        }

    def _artifact_error(self, name: str, result: Any) -> dict[str, Any]:
        """Turn a failed `GET /artifact` into something the model can act on.

        TWO OF THESE STATUSES ARE NEW TO THIS TOOL and neither may arrive as a generic
        failure. `409 ArtifactModified` is the supervisor refusing to serve bytes that no
        longer match the manifest it advertised — a same-uid peer rewrote or replaced the file
        during retention (`4h6.82`/`4h6.88`). It is NOT a transient error and re-asking cannot
        fix it, so it is reported as non-retryable with the one repair that works: run the
        analysis again. `413` is now reachable at 512 KiB rather than 4 MiB, and its answer is
        for the script to write a smaller summary, not for the model to retry the read.

        `retryable` MEANS "A SECOND ASK COULD PLAUSIBLY SUCCEED", and only a transport-level
        fault qualifies. A malformed 200 body and an execution_id the client itself refused are
        both DETERMINISTIC — the same body comes back, or the same id is refused again with no
        request issued — so they are non-retryable even though both look like server-side
        faults. There is no total budget above this tool, unlike `run_analysis`'s 300s
        `wait_for`, so a retryable answer here is retried on the model's judgement alone.
        """
        try:
            from genetics_mcp_server.sandbox_client import (
                ERROR_BAD_EXECUTION_ID,
                ERROR_MALFORMED_RESPONSE,
            )
        except ModuleNotFoundError as exc:
            if not _pruned_module(exc, "genetics_mcp_server.sandbox_client"):
                raise
            return self._capability_unavailable_error(
                "Artifact reading", "genetics_mcp_server.sandbox_client"
            )

        status = getattr(result, "status_code", None)
        error_type = getattr(result, "error_type", None)
        if status == 409 or error_type == "ArtifactModified":
            logger.error("sandbox refused artifact %r as modified", name)
            return {
                "success": False,
                "error": (
                    f"Artifact '{name}' could not be served because its contents no longer "
                    f"match what the run reported writing, so the sandbox refuses it. Do not "
                    f"retry the read — re-run the analysis to produce the file again, and "
                    f"tell the user the earlier output could not be trusted."
                ),
                "error_type": "ArtifactModified",
                "retryable": False,
            }
        if status == 413 or error_type == "ArtifactTooLarge":
            return {
                "success": False,
                "error": (
                    f"Artifact '{name}' is over the {self._MAX_ARTIFACT_BYTES} byte read "
                    f"limit. Re-run the analysis and have the script print or write a smaller "
                    f"summary instead."
                ),
                "error_type": "ArtifactTooLarge",
                "retryable": False,
            }
        if status in (404, 400) or error_type == ERROR_BAD_EXECUTION_ID:
            # 400 means the supervisor rejected the execution_id WE resolved, which is our
            # bug, not the model's; it gets the same answer as a missing name rather than a
            # description of our internals. ERROR_BAD_EXECUTION_ID is the same fault caught one
            # hop earlier — the client's own pre-flight refused the id and issued NO request —
            # so it belongs here rather than in the retryable fallback below: there is no
            # request to repeat and re-asking would re-reject the identical id
            # (genetics-results-suite-4h6.52).
            return {
                "success": False,
                "error": (
                    f"Artifact not found: {name}. It may already have passed the "
                    f"{ARTIFACT_RETENTION_S // 60}-minute retention window."
                ),
                "error_type": "ArtifactNotFound",
                "retryable": False,
            }
        if error_type == ERROR_MALFORMED_RESPONSE:
            # A 200 WITH AN UNUSABLE BODY IS DETERMINISTIC, not transient: the supervisor
            # answered, and the same execution_id and name will produce the same body. Marking
            # it retryable spent model roundtrips on a re-ask that cannot succeed, and this
            # tool has no total budget above it the way run_analysis has its 300s wait_for
            # (genetics-results-suite-4h6.52).
            logger.error("artifact %r came back as a malformed 200 body", name)
            return {
                "success": False,
                "error": (
                    f"Artifact '{name}' could not be read: the analysis sandbox answered with "
                    f"a response this server could not parse. Do not retry the read — it will "
                    f"return the same thing. Re-run the analysis if you need the file."
                ),
                "error_type": "ArtifactUnavailable",
                "retryable": False,
            }
        logger.warning("artifact %r could not be read: status=%s type=%s", name, status, error_type)
        return {
            "success": False,
            "error": (
                f"Artifact '{name}' could not be read from the analysis sandbox. This is a "
                f"server-side fault rather than a problem with the name."
            ),
            "error_type": "ArtifactUnavailable",
            "retryable": True,
        }

    # The whole chat turn's budget for one run_analysis call, across every retry the client
    # makes. The client bounds each ATTEMPT correctly and deliberately offers no total: its
    # per-attempt read deadline is derived from the supervisor's own worst-case hold time
    # (120s queued + timeout_s + 15s margin) and must not be shortened. But the attempts sum:
    # connect 5 + write 10 + read 255 + a 60s Retry-After + a second 270 is ~585s, and ten
    # minutes inside a single tool call is not a chat turn. This layer owns that budget, so
    # the cap is here.
    #
    # 300 is the smallest value that never truncates a legitimate single attempt: at the
    # maximum timeout_s of 120 one attempt is at most 5 + 10 + 255 = 270s. At the default
    # timeout_s of 60 an attempt is at most 210s, so 300 still leaves room for a 429's
    # Retry-After wait and a partial retry. Raising timeout_s therefore trades away the
    # retry, which is the right way round: a script that asked for the full 120s has already
    # been promised most of the turn.
    _RUN_ANALYSIS_DEADLINE_S = 300

    # error types that say the script called the SDK wrong rather than that the data was
    # wrong. Advisory only — `error.type` is an OPEN string (the child's own exception class
    # name), so this is used to ADD a hint, never to decide whether something is an error.
    _SDK_MISUSE_ERROR_TYPES = frozenset(
        {"TypeError", "AttributeError", "NameError", "ImportError", "ModuleNotFoundError"}
    )

    @cached_property
    def _sandbox(self) -> Any:
        """The sandbox transport, imported lazily and built once.

        Deferred import for the same reason `read_artifact` defers its own: this module is
        imported by the standalone MCP server, and the sandbox client has no business in
        that import graph. Tests replace this by assigning to the attribute.
        """
        try:
            from genetics_mcp_server.sandbox_client import SandboxClient
        except ModuleNotFoundError as exc:
            if not _pruned_module(exc, "genetics_mcp_server.sandbox_client"):
                raise
            # RAISED, not shaped: this is a property whose contract is "the transport".
            # Every entry point resolves it through `_sandbox_or_operator_error`, which
            # guards the same import and answers with a shaped error first, so the only
            # way here is a direct attribute access that has nothing to return.
            raise RuntimeError(
                _capability_absent_message("Code execution", "genetics_mcp_server.sandbox_client")
            ) from exc

        return SandboxClient()

    def _sandbox_or_operator_error(self, consequence: str) -> tuple[Any, dict[str, Any] | None]:
        """The transport, or — with nothing configured — the shaped error to return in its place.

        THE ONE PLACE `SandboxNotConfigured` STOPS BEING AN EXCEPTION. `_sandbox` is a
        cached_property, and its constructor now raises when SANDBOX_URL is unset
        (genetics-results-suite-6um), so "no address" surfaces at a bare ATTRIBUTE ACCESS
        inside methods that otherwise only ever RETURN a shaped failure. Every entry point
        resolves the transport through here, so a new one fails in the house style by
        construction rather than by remembering a handler of its own.

        Caught by name rather than left to `except SandboxError`: it is in that family so
        nothing in the request flow escapes the family clause, but the family's fallback
        reports `retryable: True`, and no second ask can supply a missing address.
        """
        try:
            from genetics_mcp_server.sandbox_client import SandboxNotConfigured
        except ModuleNotFoundError as exc:
            if not _pruned_module(exc, "genetics_mcp_server.sandbox_client"):
                raise
            return None, self._capability_unavailable_error(
                "Code execution", "genetics_mcp_server.sandbox_client"
            )

        try:
            return self._sandbox, None
        except SandboxNotConfigured as e:
            logger.error("no sandbox address is configured: %s", e)
            return None, self._sandbox_operator_error(
                f"Code execution is not configured on this server, so {consequence}. "
                "This is a server configuration fault and will not be fixed by retrying."
            )

    @staticmethod
    def _input_error(message: str, error_type: str, *, retryable: bool = False) -> dict[str, Any]:
        """A delivery failure, in the field the sandbox's failures already use.

        Its own `error_type` values, deliberately beside `SandboxUnavailable` and
        `SandboxRejected` rather than inside them: a url the fetcher refused by policy and a
        sandbox that is restarting call for opposite next moves, and a delivery problem worded
        as a sandbox problem reads to the model as a flaky tool worth retrying forever.

        Nothing has executed when one of these is returned — see `_resolve_inputs`.
        """
        return {
            "success": False,
            "error": message,
            "error_type": error_type,
            "retryable": retryable,
        }

    # what an over-the-cap input is answered with, whichever end measured it. Its own
    # error_type rather than InputRefused: that one tells the model to ask for an upload, and
    # an upload of the same file meets the same cap.
    _INPUT_TOO_LARGE_ADVICE = (
        "The same limit applies to an uploaded file, so do not retry this and do not ask for "
        "it to be uploaded as it is. A complete genome-wide summary-statistics file is always "
        "over the limit: tell the user it is too large to load here, and ask for the part the "
        "question needs — a region, one gene's variants, or the genome-wide-significant rows "
        "— as a smaller file, or answer from the datasets already loaded here."
    )

    @staticmethod
    def _fetch_reason(exc: Any) -> str:
        """The fetcher's own words, plus the upstream status where it named one.

        RELAYED, NOT PARAPHRASED. A refusal that names the policy it applied is a visible
        request to widen that policy; a summary of it is not, and the user never learns which
        rule stopped them.
        """
        reason = (str(exc) or "").strip() or "no reason given"
        details = getattr(exc, "details", None)
        upstream = details.get("upstream_status") if isinstance(details, dict) else None
        if isinstance(upstream, (int, str)) and not isinstance(upstream, bool) and upstream != "":
            return f"{reason} (the upstream server answered HTTP {upstream})"
        return reason

    def _parse_input_specs(
        self, inputs: Any, max_inputs: int
    ) -> tuple[list[_InputSpec], dict[str, Any] | None]:
        """Shape-check `inputs` without touching the network or the disk.

        Separate from the resolution below so that a malformed list costs no fetch at all:
        the sixth element being wrong must not be discovered after five files have been
        pulled over the wire.
        """
        if not isinstance(inputs, list):
            return [], self._input_error(
                "inputs must be a list of {'url': ...} or {'attachment_id': ...} objects.",
                "InputRejected",
            )
        if len(inputs) > max_inputs:
            return [], self._input_error(
                f"At most {max_inputs} files can be delivered to one run; this call asked for "
                f"{len(inputs)}. Deliver the ones the script needs, or summarise upstream.",
                "InputRejected",
            )
        specs: list[_InputSpec] = []
        requested_at: dict[str, int] = {}
        for position, entry in enumerate(inputs, start=1):
            if not isinstance(entry, dict):
                return [], self._input_error(
                    f"inputs[{position}] must be an object carrying a 'url' or an 'attachment_id'.",
                    "InputRejected",
                )
            named = [
                (kind, entry[key])
                for kind, key in (("url", "url"), ("attachment", "attachment_id"))
                if isinstance(entry.get(key), str) and entry[key].strip()
            ]
            if len(named) != 1:
                return [], self._input_error(
                    f"inputs[{position}] must carry exactly one of 'url' or 'attachment_id'.",
                    "InputRejected",
                )
            requested = entry.get("name")
            if requested is not None and not (isinstance(requested, str) and requested.strip()):
                return [], self._input_error(
                    f"inputs[{position}].name must be a non-empty string when it is given at "
                    "all; omit it to use the file's own name.",
                    "InputRejected",
                )
            if requested is not None:
                # every caller-supplied name is known HERE, so a collision between two of
                # them costs no fetch. A collision between DERIVED names cannot be seen until
                # the sources have answered, and is caught in `_resolve_inputs`.
                first = requested_at.setdefault(requested.strip(), position)
                if first != position:
                    return [], self._input_error(
                        f"inputs[{first}] and inputs[{position}] both ask to be delivered as "
                        f"{requested.strip()!r}. Two files cannot share one name; give each "
                        "its own.",
                        "InputRejected",
                    )
            kind, value = named[0]
            specs.append(
                _InputSpec(
                    kind=kind,
                    value=value.strip(),
                    requested_name=requested.strip() if isinstance(requested, str) else None,
                )
            )
        return specs, None

    @staticmethod
    def _resolve_attachment(attachment_id: str, *, user: str, session_id: str) -> Any:
        """The attachment this user uploaded to THIS session, or None.

        Both halves or nothing: the store scopes an attachment by session, and a session id is
        not an authorization — it is the session's own ownership row that ties it to the
        caller. `session_id` here is the one run_analysis is executing under, which
        llm_service injects after stripping any same-named key the model emitted, so a model
        can neither name another session nor reach a file by guessing an id alone.
        """
        from genetics_mcp_server.db import get_chat_history_db
        from genetics_mcp_server.routers.chat_history import resolve_owned_attachment

        return resolve_owned_attachment(get_chat_history_db(), user, session_id, attachment_id)

    async def _resolve_inputs(
        self,
        inputs: Any,
        *,
        user: str,
        session_id: str,
        timeout_s: int | None,
    ) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any] | None]:
        """Every source resolved to bytes, before anything is minted or executed.

        Returns the transport's inputs, what to echo to the model, and a refusal — and a
        refusal means NO execution was created: no execution_id, no artifact record, nothing
        half-run to explain or reap. `mint_execution_tokens` runs inside `sandbox.execute`,
        which this returns before reaching.

        A FETCH IS NEVER RETRIED HERE. The fetcher has no queue and answers no 429, so a
        transient failure is reported once, with `retryable: true` and the reason, and whether
        to ask again is the model's decision rather than a loop inside one tool call.
        """
        from genetics_mcp_server import url_fetch_client as fetcher
        from genetics_mcp_server.sandbox_client import (
            BODY_WRITE_DEADLINE_S,
            CONNECT_TIMEOUT_S,
            DEFAULT_TIMEOUT_S,
            INPUT_CONTENT_TYPE_PATTERN,
            INPUT_NAME_PATTERN,
            MAX_INPUT_BYTES,
            MAX_INPUTS,
            MAX_INPUTS_TOTAL_BYTES,
            MAX_TIMEOUT_S,
            SandboxInput,
            client_deadline_s,
        )

        specs, refusal = self._parse_input_specs(inputs, MAX_INPUTS)
        if refusal is not None:
            return [], [], refusal

        # every caller-chosen name checked before the first fetch, not as each source is
        # reached: a name this layer will refuse must not cost the fetch of the source
        # before it
        for index, spec in enumerate(specs, start=1):
            if spec.requested_name is not None and not INPUT_NAME_PATTERN.fullmatch(
                spec.requested_name
            ):
                return (
                    [],
                    [],
                    self._input_error(
                        f"inputs[{index}].name {spec.requested_name!r} cannot be used as a file "
                        f"name: it must match {INPUT_NAME_PATTERN.pattern} — start with a "
                        "letter or digit, use only letters, digits, '.', '_' and '-', and stay "
                        "within 64 characters. Omit it and the file's own name is used.",
                        "InputRejected",
                    ),
                )

        url_count = sum(1 for spec in specs if spec.kind == "url")
        fetch_client = None
        if url_count:
            # Obtained here rather than at the first fetch so that a deployment with no
            # fetcher is told so, rather than being told to lower timeout_s — advice no
            # timeout_s can act on. Attachments still work, so the message names the channel
            # that does rather than reporting the tool as broken.
            try:
                fetch_client = fetcher.get_url_fetch_client()
            except fetcher.UrlFetchNotConfigured as e:
                logger.error("run_analysis was given a url input but %s", e)
                return (
                    [],
                    [],
                    self._input_error(
                        "Fetching external URLs is not enabled on this deployment; "
                        "upload the file as an attachment instead.",
                        "InputFetchNotConfigured",
                    ),
                )

        if url_count:
            worst_fetch = url_count * (
                fetcher.client_deadline_s() + fetcher.FETCHER_CONNECT_TIMEOUT_S
            )
            # THE RESERVATION, and the one place the fetch budget meets the turn budget.
            # Fetches are sequential and all of them precede the execution, so the turn's
            # budget must still hold one worst-case attempt — connect + body write + the
            # supervisor's queued wait + timeout_s + a margin — after the last byte lands.
            # Reserving that and giving resolution only what is left makes `budget_s >=
            # worst_attempt` true by construction where the execution is launched, so the
            # execution is never handed a turn budget shorter than one worst-case attempt at
            # the timeout_s it asked for. The reservation
            # leaves 90s at the default timeout_s of 60 and 30s at the maximum 120; the
            # fetcher's own per-fetch worst case caps the phase below that where it is smaller.
            #
            # Nothing is refused before it is tried. A fetch normally answers in well under a
            # second, and charging every call the fetcher's per-fetch worst case up front
            # refused calls that nothing had slowed — a single cached URL with a high
            # timeout_s among them. A fetch that is genuinely slow is refused when it
            # overruns the reservation. An attachment is a local read and costs nothing here.
            effective = (
                timeout_s
                if isinstance(timeout_s, int)
                and not isinstance(timeout_s, bool)
                and 1 <= timeout_s <= MAX_TIMEOUT_S
                else DEFAULT_TIMEOUT_S
            )
            worst_attempt = CONNECT_TIMEOUT_S + BODY_WRITE_DEADLINE_S + client_deadline_s(effective)
            resolve_budget_s = min(worst_fetch, self._RUN_ANALYSIS_DEADLINE_S - worst_attempt)

        async def resolve_all() -> tuple[list[Any], list[dict[str, Any]], dict[str, Any] | None]:
            resolved: list[Any] = []
            delivered: list[dict[str, Any]] = []
            claimed: dict[str, int] = {}
            total_bytes = 0

            for index, spec in enumerate(specs, start=1):
                if spec.kind == "url":
                    try:
                        source = await fetch_client.fetch(spec.value, user=user)
                    except fetcher.UrlFetchRefused as e:
                        if e.error_type == fetcher.ERROR_UPSTREAM_STATUS:
                            # the origin answered, and answered no — a corrected URL may
                            # well work, which is the opposite next move from a policy
                            # refusal, so it gets its own error_type rather than folding
                            # into InputRefused's "do not retry" advice.
                            status = e.details.get("upstream_status")
                            host = urlparse(spec.value).hostname or spec.value
                            logger.warning(
                                "run_analysis input %d got an upstream error from the fetcher: %s",
                                index,
                                e,
                            )
                            return (
                                [],
                                [],
                                self._input_error(
                                    f"Input {index} could not be fetched: the server at {host} "
                                    f"answered HTTP {status}. Check the URL — a typo, a moved "
                                    "file or a private repository all look like this — and try "
                                    "a corrected one; if the file is not reachable by URL, ask "
                                    "the user to upload it.",
                                    "InputUpstreamError",
                                ),
                            )
                        logger.warning(
                            "run_analysis input %d was refused by the fetcher: %s", index, e
                        )
                        if e.error_type == fetcher.ERROR_TOO_LARGE:
                            return (
                                [],
                                [],
                                self._input_error(
                                    f"Input {index} is too large to deliver: "
                                    f"{self._fetch_reason(e)}. {self._INPUT_TOO_LARGE_ADVICE}",
                                    "InputTooLarge",
                                ),
                            )
                        return (
                            [],
                            [],
                            self._input_error(
                                f"Input {index} was not fetched: {self._fetch_reason(e)}. That is a "
                                "decision about this URL rather than a transient failure — asking "
                                "again returns the same answer.",
                                "InputRefused",
                            ),
                        )
                    except fetcher.UrlFetchProtocolError as e:
                        logger.error("url-fetcher broke its own contract on input %d: %s", index, e)
                        return (
                            [],
                            [],
                            self._input_error(
                                f"Input {index} could not be fetched: the file service answered in "
                                "a way this server does not understand. That is a fault in this "
                                "deployment — our bug or a misdeployment — not in the request, and "
                                "retrying will not change it.",
                                "InputFetcherProtocolError",
                            ),
                        )
                    except fetcher.UrlFetchUnavailable as e:
                        logger.warning("run_analysis input %d could not be fetched: %s", index, e)
                        return (
                            [],
                            [],
                            self._input_error(
                                f"Input {index} could not be fetched right now: "
                                f"{self._fetch_reason(e)}. Nothing was run. This may work on a "
                                "second attempt.",
                                "InputUnavailable",
                                retryable=True,
                            ),
                        )
                    except fetcher.UrlFetchError as e:
                        # the family is not a closed set; an unrecognised member is reported with
                        # the contract's own retryable flag rather than dropped
                        logger.error("unclassified url fetch failure on input %d: %s", index, e)
                        return (
                            [],
                            [],
                            self._input_error(
                                f"Input {index} could not be fetched: {self._fetch_reason(e)}.",
                                "InputUnavailable" if e.retryable else "InputRefused",
                                retryable=bool(e.retryable),
                            ),
                        )
                    content = source.content
                    source_name = source.name
                    digest = source.sha256
                    content_type = source.content_type
                else:
                    attachment = self._resolve_attachment(
                        spec.value, user=user, session_id=session_id
                    )
                    if attachment is None:
                        # ONE ANSWER FOR "not yours" AND "does not exist", and the same shape a
                        # policy refusal gets: two different messages would make this an oracle
                        # for which attachment ids exist in other people's conversations.
                        logger.warning(
                            "run_analysis input %d named an attachment this session cannot use",
                            index,
                        )
                        return (
                            [],
                            [],
                            self._input_error(
                                f"Input {index}: no such file is available in this conversation. "
                                "Pass the attachment_id from the file's [File: <name>] "
                                "attachment_id=<id> line, not its name. If no such line is in "
                                "the conversation, ask the user to upload the file in this chat. If you "
                                "already passed that id, the file is no longer available: ask the "
                                "user to upload it again.",
                                "InputNotFound",
                            ),
                        )
                    # the sandbox image ships no spreadsheet parser, so an Excel upload is
                    # delivered as the TSV sidecar the upload route wrote; the size checks
                    # below then apply to that TSV, which is what the script receives
                    sidecar = attachment.text_path
                    try:
                        with open(sidecar or attachment.storage_path, "rb") as handle:
                            content = handle.read(MAX_INPUT_BYTES + 1)
                    except OSError as e:
                        logger.error(
                            "attachment %s is recorded but unreadable: %s", attachment.id, e
                        )
                        return (
                            [],
                            [],
                            self._input_error(
                                f"Input {index}: the uploaded file is recorded in this "
                                "conversation but its bytes could not be read back on this "
                                "deployment. That is a fault on our side — a second attempt and "
                                "a fresh upload of the same file will both hit it.",
                                "InputUnreadable",
                            ),
                        )
                    if sidecar:
                        source_name = f"{attachment.file_name}.tsv"
                        content_type = "text/tab-separated-values"
                    else:
                        source_name = attachment.file_name
                        content_type = attachment.mime_type
                    digest = hashlib.sha256(content).hexdigest()

                if len(content) > MAX_INPUT_BYTES:
                    return (
                        [],
                        [],
                        self._input_error(
                            f"Input {index} is over the {MAX_INPUT_BYTES // (1024 * 1024)} MiB "
                            f"per-file limit for sandbox delivery. {self._INPUT_TOO_LARGE_ADVICE}",
                            "InputTooLarge",
                        ),
                    )
                total_bytes += len(content)
                if total_bytes > MAX_INPUTS_TOTAL_BYTES:
                    return (
                        [],
                        [],
                        self._input_error(
                            "The delivered files total more than the "
                            f"{MAX_INPUTS_TOTAL_BYTES // (1024 * 1024)} MiB limit for one run. "
                            "Deliver fewer, or smaller ones.",
                            "InputTooLarge",
                        ),
                    )

                name = spec.requested_name or _sanitised_input_name(
                    source_name, index, INPUT_NAME_PATTERN
                )
                if name in claimed:
                    # DERIVED names only — two caller-supplied ones are refused in
                    # `_parse_input_specs`, before the first fetch. A collision between names
                    # taken from the sources cannot be seen until the sources have answered.
                    # The transport refuses duplicates too; refused here, the model reads
                    # which two sources collided instead of a validation error naming neither.
                    return (
                        [],
                        [],
                        self._input_error(
                            f"Inputs {claimed[name]} and {index} would both be delivered as "
                            f"'{name}'. Give one of them an explicit 'name'.",
                            "InputRejected",
                        ),
                    )
                claimed[name] = index

                resolved.append(
                    SandboxInput(
                        name=name,
                        content=content,
                        # a label the upstream chose, kept only when it parses. An unparseable
                        # one is dropped rather than allowed to fail the whole run: nothing
                        # downstream may trust it to describe the bytes anyway.
                        content_type=(
                            content_type
                            if isinstance(content_type, str)
                            and INPUT_CONTENT_TYPE_PATTERN.fullmatch(content_type)
                            else None
                        ),
                        # the fetcher's own digest, so the chain from origin to execution is
                        # unbroken. SandboxInput verifies it against these bytes and discards it.
                        # Both digests reaching here are already verified against the bytes —
                        # `UrlFetchClient._result` checks the fetcher's, and an attachment's is
                        # computed from the bytes just read — so the transport's mismatch arm is
                        # unreachable. A future source that hands over an UNVERIFIED digest makes
                        # it reachable, and it surfaces as `SandboxRejected` carrying a timeout_s
                        # hint the model cannot act on; such a source needs its own `Input*` type.
                        expected_sha256=digest,
                    )
                )
                delivered.append({"name": name, "source": spec.kind, "size": len(content)})
                # one line per source that resolved, written INSIDE this loop: a later input
                # can still refuse the whole call, so nothing here says anything was executed.
                # Never the content, and never the url — a refused fetch's url is logged at
                # warning above, where it is a diagnostic rather than a record of traffic.
                logger.info(
                    "run_analysis input resolved: name=%s source=%s size=%d sha256=%s",
                    name,
                    spec.kind,
                    len(content),
                    digest,
                )

            return resolved, delivered, None

        if not url_count:
            return await resolve_all()
        try:
            # THE RESERVATION, ENFORCED. Neither half of a fetch is bounded on its own:
            # `client_deadline_s` is a read deadline per chunk of `aiter_bytes`, so a
            # trickling responder extends it, and the fetcher's own `guard.check` resolves
            # names outside any clock. Without this cap the phase can outrun its share of
            # the turn, the execution is then handed a budget smaller than one attempt, and
            # a live sandbox is killed at `asyncio.wait_for` and reported as
            # `TurnBudgetExceeded`.
            return await asyncio.wait_for(resolve_all(), timeout=resolve_budget_s)
        except asyncio.TimeoutError:
            logger.warning(
                "run_analysis input resolution ran past its %.0fs phase budget (session=%s)",
                resolve_budget_s,
                session_id,
            )
            # WHICH TERM OF THE `min` CUT IT OFF decides what the model is told, and the two
            # call for opposite next moves. Cut short by the reservation, the fetches never
            # had their own worst case available and a second attempt at this timeout_s would
            # be cut at the same place — so it is the budget error, and not retryable. Cut off
            # at the fetcher's own worst case, this request had everything it could ask for
            # and a slow origin is the likely cause, which a retry may well survive.
            if resolve_budget_s < worst_fetch:
                return (
                    [],
                    [],
                    self._input_error(
                        f"fetching {url_count} URL input(s) did not finish in the "
                        f"{resolve_budget_s:.0f}s left after reserving {worst_attempt:.0f}s "
                        f"for a run with timeout_s={effective}; lower timeout_s or fetch "
                        "fewer URLs in one call. Nothing was run.",
                        "InputBudgetExceeded",
                    ),
                )
            return (
                [],
                [],
                self._input_error(
                    f"The files could not be fetched within the {resolve_budget_s:.0f}s this "
                    "turn allows for fetching. Nothing was run. This may work on a second "
                    "attempt, or with fewer URLs in one call.",
                    "InputUnavailable",
                    retryable=True,
                ),
            )

    async def run_analysis(
        self,
        code: str,
        timeout_s: int | None = None,
        *,
        inputs: list[dict[str, Any]] | None = None,
        user: str | None = None,
        session_id: str | None = None,
        gateway_asserted: bool = False,
    ) -> dict[str, Any]:
        """Run one script in the sandbox and render the supervisor's result for the model.

        `inputs` names files to deliver into the execution: `{"url": ...}` or
        `{"attachment_id": ...}`, each with an optional `name`. They are resolved to bytes
        BEFORE any credential is minted, so a source that cannot be delivered produces no
        execution at all; the names they were delivered under come back in the result,
        because that is what a script passes to `genetics.open_input`.

        `user` and `session_id` are supplied by the CALLER, never by the model: they are the
        subject and the session of the per-execution credential, and llm_service strips any
        same-named key the model emits before injecting the authenticated pair. A tool
        invocation with neither is a wiring fault, not a script fault, and is reported as one.

        `gateway_asserted` says WHERE `user` came from — auth-gateway having verified an
        oauth2-proxy session, or some other holder of INTERNAL_API_SECRET simply asserting an
        address. It defaults to False so that a caller which does not state a provenance is
        refused rather than trusted (genetics-results-suite-4h6.84).

        **There is deliberately no `except Exception` in this method**, which is a departure
        from the ~40 handlers above it. `mint_execution_tokens` raises `SandboxTokenUnavailable`
        — a plain `RuntimeError` — when `SANDBOX_TOKEN_SIGNING_KEY` is unset, and the house
        style would catch it and hand the model an ordinary "tool failed". That is not a
        security hole (the client raises before any request, so no credential is ever sent)
        but it converts an OPERATOR-VISIBLE misconfiguration into a MODEL-VISIBLE failure the
        model then retries, forever, against a sandbox that cannot work. It is caught here
        first and by name, and reported with `retryable: False`; anything genuinely unforeseen
        propagates rather than being flattened into that same shape.

        The 200 body is rendered field by field rather than passed through. Two reasons, and
        neither is that the contract's field set is closed — it is not, and an unknown
        `status` or `error.type` renders as itself instead of crashing. First, `execution_id`
        must not reach the model: it is the join key for the audit trail and for the manifest
        chat-backend records against the `jti`/`sid`, and putting it in context invites a
        model-supplied one back in, which is exactly what artifact resolution rules out.
        Second, an artifact entry is `name`/`size`/`content_type` and nothing else — no path,
        no id, no URL — so it is rebuilt to that shape rather than forwarded.
        """
        # auth.core is deferred for the same reason the sandbox imports are: it pulls
        # FastAPI in, and this module is imported by the standalone MCP server, whose
        # import graph has no business with either
        try:
            from genetics_mcp_server.auth.core import SERVICE_IDENTITY
            from genetics_mcp_server.sandbox_client import (
                MAX_TIMEOUT_S,
                SandboxBusy,
                SandboxDeadlineExceeded,
                SandboxError,
                SandboxRejected,
                SandboxUnavailable,
            )
            from genetics_mcp_server.sandbox_token import SandboxTokenUnavailable
        except ModuleNotFoundError as exc:
            missing = _pruned_module(
                exc,
                "genetics_mcp_server.auth",
                "genetics_mcp_server.auth.core",
                "genetics_mcp_server.sandbox_client",
                "genetics_mcp_server.sandbox_token",
            )
            if not missing:
                raise
            # a script calling run_analysis from INSIDE the sandbox: nesting an execution
            # is not a capability the image carries, and the model must be able to tell
            # that from "the sandbox is down", which is retryable and this is not
            return self._capability_unavailable_error("Code execution", missing)

        if not isinstance(code, str) or not code.strip():
            # error_type is not decoration: without it this shape reaches the `script_result`
            # SSE chunk as a bare "unknown", indistinguishable from a transport fault, and a
            # benchmark then books the model emitting no code as the sandbox being flaky
            return {
                "success": False,
                "error": "A non-empty Python script is required.",
                "error_type": "EmptyScript",
                "retryable": True,
            }
        if not user or not session_id:
            # the identity is the credential's subject; without it there is nothing to mint
            # against and the fault is in the wiring, not in anything the model can change
            logger.error(
                "run_analysis called without an authenticated identity "
                "(user=%s session=%s); the caller must supply both",
                bool(user),
                bool(session_id),
            )
            return self._sandbox_operator_error(
                "Code execution is not available in this context: no authenticated session."
            )
        if user == SERVICE_IDENTITY:
            # THE MCP EXCLUSION BOUNDARY, enforced here rather than at the HTTP route
            # (genetics-results-suite-4h6.27). The NetworkPolicy closes mcp-server -> sandbox
            # but not mcp-server -> chat-backend -> sandbox: mcp-server holds
            # INTERNAL_API_SECRET and is admitted to chat-backend:8000, and a valid marker
            # with no identity header resolves to exactly this one service string
            # (genetics-results-suite-th2). So "authenticated caller" is not the property
            # this dispatch needs — a real person is, because `user` becomes the `sub` of
            # both per-execution JWTs, the artifact retention scope and every audit record,
            # and a service marker names nobody to attribute or revoke.
            #
            # At the dispatch and not at the route because THIS is the narrow waist every
            # sandbox execution passes through — the streaming chat path, subagent dispatch
            # and any future caller — and because it sits immediately
            # before mint_execution_tokens, so no credential can be minted for a subject
            # that was refused. A route-level check would guard only the routes someone
            # remembered to decorate and would also refuse chat itself, which the marker
            # identity is legitimately allowed to use.
            logger.error(
                "run_analysis refused for the %s service identity (session=%s): code "
                "execution requires an authenticated user",
                SERVICE_IDENTITY,
                session_id,
            )
            return self._sandbox_operator_error(
                "Code execution requires an authenticated user session and is not available "
                "to service callers."
            )
        if not gateway_asserted and getattr(_resolve_settings(), "require_auth", True):
            # THE RESIDUAL THE GUARD ABOVE DOES NOT COVER (genetics-results-suite-4h6.84).
            # `user == SERVICE_IDENTITY` catches the marker-ALONE caller — auth_required's
            # case 3. It does not catch case 1: marker PLUS an identity header wins over
            # case 3, so any holder of INTERNAL_API_SECRET (mcp-server included, and the
            # NetworkPolicy admits it to chat-backend:8000) could send
            #     X-Internal-Auth: <secret>  +  X-Goog-Authenticated-User-Email: anyone@…
            # and arrive here as `anyone@…`, indistinguishable from a browser session. Both
            # per-execution JWTs would then carry that `sub`, and `session_id` is
            # client-supplied, so the artifact scope AND the audit trail would name a person
            # who never made the request.
            #
            # What separates the two is a SECOND SECRET the other holders do not have:
            # auth-gateway sends `X-Gateway-Auth: <GATEWAY_IDENTITY_SECRET>` on the two
            # locations that proxy here, after an `auth_request /oauth2/auth`, and that key
            # is mounted only into auth-gateway and chat-backend.
            # `auth.dependencies.gateway_asserted_identity` reduces it to this bool, and the
            # chat route passes it down. Defaulting it False makes a caller that never states
            # a provenance fail closed rather than inherit trust.
            #
            # NOT a check on the transport. The first draft of this gate demanded that the
            # marker arrive in `X-Internal-Auth` rather than in `Authorization: Bearer`, and
            # that was measurably bypassable: mcp-server and results-api hold
            # INTERNAL_API_SECRET by design and can copy it into any header they choose, so
            # the gate asked them to not rename a header. A header name is not a secret.
            #
            # Bound, stated so nobody reads it as more than it is: a compromised auth-gateway
            # — or GATEWAY_IDENTITY_SECRET leaked to another pod, which can then reach
            # chat-backend:8000 directly — still reaches this dispatch, and the identity it
            # asserts is still only allow-list-checked. It closes the transitive
            # mcp-server -> chat-backend -> sandbox path, which is what 4h6.84 is about; it
            # is not authentication.
            #
            # Gated on require_auth for the same reason auth_required's first branch is:
            # REQUIRE_AUTH=false means there is no oauth2-proxy and no gateway to assert
            # anything, so this could never be true in local dev. Production sets it true.
            logger.error(
                "run_analysis refused for an identity the gateway did not assert "
                "(session=%s): the caller presented the internal marker without the "
                "auth-gateway provenance secret",
                session_id,
            )
            return self._sandbox_operator_error(
                "Code execution requires an authenticated user session and is not available "
                "to service callers."
            )

        sandbox, not_configured = self._sandbox_or_operator_error("no script can run")
        if not_configured is not None:
            return not_configured

        resolved_inputs: list[Any] = []
        delivered_inputs: list[dict[str, Any]] = []
        budget_s = float(self._RUN_ANALYSIS_DEADLINE_S)
        if inputs:
            # AFTER the identity gates above and BEFORE the sandbox call. The identity is
            # what a fetch is made on behalf of and what an attachment is checked against, so
            # a call with no user has already been refused here and never reaches a fetcher;
            # and `mint_execution_tokens` runs inside `sandbox.execute`, so a delivery that
            # fails leaves no execution_id, no artifacts and nothing to retry against.
            started = time.monotonic()
            # called bare, unlike every other failure path in this method: `_resolve_inputs`
            # handles the `UrlFetch*` family and `OSError` itself, but a DB error out of
            # `get_chat_history_db()` or an httpx error outside `TransportError` would
            # propagate out of run_analysis rather than being shaped for the model. No
            # reachable trigger was found for either; a handler here would be guessing at the
            # wording of a failure nobody has seen.
            resolved_inputs, delivered_inputs, refusal = await self._resolve_inputs(
                inputs, user=user, session_id=session_id, timeout_s=timeout_s
            )
            if refusal is not None:
                return refusal
            # what the fetches ACTUALLY spent comes off this turn's budget — never off the
            # client's per-attempt read deadline, which is derived from the supervisor's own
            # worst case and must not be shortened. Where url inputs were fetched,
            # `budget_s >= worst_attempt` holds by construction: `_resolve_inputs` caps that
            # phase at the budget left once one worst-case attempt at this timeout_s is
            # reserved, measured from this same constant, so the subtraction cannot take more
            # than the phase was allowed. An attachment is a local read against no such cap,
            # and costs what it costs.
            budget_s -= time.monotonic() - started

        try:
            result = await asyncio.wait_for(
                sandbox.execute(
                    code=code,
                    user=user,
                    session_id=session_id,
                    timeout_s=timeout_s,
                    inputs=resolved_inputs,
                ),
                timeout=budget_s,
            )
        except SandboxTokenUnavailable as e:
            # FIRST, and by name. See the docstring: this is the one failure that must not
            # read to the model as a retryable tool error.
            logger.error("run_analysis cannot mint execution tokens: %s", e)
            return self._sandbox_operator_error(
                "Code execution is not configured on this server, so no script can run. "
                "This is a server configuration fault and will not be fixed by retrying."
            )
        except asyncio.TimeoutError:
            # our own cap, not the client's per-attempt one: the sandbox may still be running
            # or queueing this script. Deliberately not framed as a script failure.
            logger.warning(
                "run_analysis exceeded the %ss turn budget (session=%s)",
                self._RUN_ANALYSIS_DEADLINE_S,
                session_id,
            )
            return {
                "success": False,
                "error": (
                    f"The analysis did not finish within {self._RUN_ANALYSIS_DEADLINE_S}s of "
                    "this turn's budget, which includes time spent queued behind another run. "
                    "The script itself may still be running. Try again with a smaller job."
                ),
                "error_type": "TurnBudgetExceeded",
                "retryable": True,
            }
        except SandboxUnavailable as e:
            # NOT a script failure, and it must never be worded as one: `strategy: Recreate`
            # plus terminationGracePeriodSeconds 130 means a deploy landing on an in-flight
            # execution leaves no sandbox at all for up to ~130s.
            logger.warning("sandbox unavailable for run_analysis: %s", e)
            return {
                "success": False,
                "error": (
                    "The analysis sandbox is temporarily unavailable — this is not a problem "
                    "with the script. It is usually a restart and clears within a couple of "
                    "minutes; wait and try the same script again, or answer from other tools."
                ),
                "error_type": "SandboxUnavailable",
                "retryable": True,
            }
        except SandboxBusy as e:
            return {
                "success": False,
                "error": (
                    "The analysis sandbox is busy with other runs and could not take this one. "
                    "Wait a moment and retry the same script, or use other tools."
                ),
                "error_type": "SandboxBusy",
                "retry_after_s": e.retry_after,
                "retryable": True,
            }
        except SandboxDeadlineExceeded as e:
            logger.warning("sandbox did not answer run_analysis: %s", e)
            return {
                "success": False,
                "error": (
                    "The analysis sandbox accepted the script but never answered. The script "
                    "may still be running; do not assume it failed."
                ),
                "error_type": "SandboxDeadlineExceeded",
                "retryable": True,
            }
        except SandboxRejected as e:
            # a caller bug — a timeout_s or a script size this client refused to send, or a
            # delivered input the transport's own validation caught. Actionable, because the
            # model chose the value; `e` carries which one, so the hint is an example rather
            # than a claim that timeout_s is the only cause.
            logger.warning("sandbox refused run_analysis: %s", e)
            return {
                "success": False,
                "error": (
                    f"The analysis request was rejected: {e}. Fix the request rather than "
                    f"repeating it — timeout_s, for example, must be 1-{MAX_TIMEOUT_S} seconds."
                ),
                "error_type": "SandboxRejected",
                "retryable": False,
            }
        except SandboxError as e:
            # SandboxInternalError, SandboxProtocolError, and any subclass added later. An
            # unrecognised member of the family is reported, never dropped.
            logger.error("sandbox error in run_analysis: %s", e)
            return {
                "success": False,
                "error": (
                    "The analysis sandbox failed to run the script. This is a server-side "
                    "fault rather than an error in the script."
                ),
                "error_type": type(e).__name__,
                "retryable": True,
            }

        self._record_artifact_manifest(result, user, session_id)
        images, images_not_delivered = await self._fetch_analysis_images(result)
        files, files_not_delivered = await self._fetch_analysis_files(result)
        return self._render_analysis(
            result,
            images=images,
            files=files,
            not_delivered=[*images_not_delivered, *files_not_delivered],
            inputs_delivered=delivered_inputs,
        )

    @staticmethod
    def _record_artifact_manifest(
        result: dict[str, Any], user: str | None, session_id: str | None
    ) -> None:
        """Bind what this execution wrote to the user and session that ran it, for `read_artifact`.

        THE ONLY PLACE THE (sub, sid, execution_id) TRIPLE EXISTS. `execution_id` is minted per
        call and deliberately never shown to the model, so this is the last point at which the
        parts are all in scope; without the record there is nothing for a name to resolve
        against and `read_artifact` can only 404.

        `user` is the same server-derived subject `run_analysis` refused to dispatch without and
        minted both per-execution JWTs against, so a row can never be attributed to an identity
        the caller merely asserted (genetics-results-suite-dh3).

        Recorded for a FAILED status too, when the supervisor still reported a manifest: a
        script that raised after writing its plot has produced a real, retained artifact, and
        the manifest is what the supervisor is willing to serve either way.
        """
        if not user or not session_id or not isinstance(result, dict):
            return
        execution_id = result.get("execution_id")
        entries = result.get("artifacts")
        if not isinstance(execution_id, str) or not isinstance(entries, list):
            return
        names = [
            entry["name"]
            for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]
        ]
        _ARTIFACT_MANIFESTS.record(user, session_id, execution_id, names)

    # How many image artifacts one script may have shown for it. A script that writes fifty
    # PNGs is not asking for fifty pictures in the transcript, and each one is a fetch the
    # user waits through after the analysis has already finished.
    _MAX_ANALYSIS_IMAGES = 4

    @staticmethod
    def _not_delivered(name: str, reason: str) -> dict[str, str]:
        return {"name": name, "reason": reason}

    @staticmethod
    def _oversize_reason(size: int, what: str) -> str:
        return (
            f"{size} bytes is over the {ARTIFACT_READ_MAX_BYTES} byte delivery cap, so it was "
            f"neither {what}; save it smaller (lower dpi, fewer rows, or split it) and rerun"
        )

    async def _fetch_analysis_images(
        self, result: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Pull the image artifacts of a completed execution back out of the sandbox.

        Automatic rather than a tool the model calls: an image is for the USER to look at,
        and routing it through the model would cost a roundtrip to fetch something the model
        cannot see anyway. `read_artifact` is the general retrieval path for everything else
        and now goes through the SAME client method (`SandboxClient.get_artifact`) with the
        same cap, so the two readers cannot drift apart again.

        `execution_id` comes from the supervisor's own echoed response and is used here and
        nowhere else; `_render_analysis` still keeps it out of what the model reads.
        """
        if not isinstance(result, dict) or result.get("status") != "ok":
            return [], []
        execution_id = result.get("execution_id")
        if not isinstance(execution_id, str) or not execution_id:
            return [], []
        entries = result.get("artifacts")
        if not isinstance(entries, list):
            return [], []

        try:
            from genetics_mcp_server.sandbox_client import ARTIFACT_READ_MAX_BYTES
        except ModuleNotFoundError as exc:
            if not _pruned_module(exc, "genetics_mcp_server.sandbox_client"):
                raise
            # structurally unreachable: this runs only on a result `run_analysis` produced,
            # and that method guards the same import and returns before any result exists.
            # Logged rather than raised or shaped because the caller has a SUCCESSFUL
            # analysis in hand, and losing it over the image plot would be the worse
            # failure; the empty list is not silent, it is this line.
            logger.error(
                "cannot fetch analysis images: genetics_mcp_server.sandbox_client is not "
                "installed in this image"
            )
            return [], []

        # every image the script saved and the user did not get is named back to the model
        # with its reason: a model told only "images have been displayed" described three
        # heatmaps of which two had been skipped for size, and its answer claimed all three
        wanted = []
        not_delivered = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            content_type = entry.get("content_type")
            size = entry.get("size")
            if not isinstance(name, str) or not name:
                continue
            if not isinstance(content_type, str) or not content_type.startswith("image/"):
                continue
            # skipped locally rather than fetched and refused: the supervisor would answer
            # 413 and the round trip buys nothing
            if (
                isinstance(size, int)
                and not isinstance(size, bool)
                and size > ARTIFACT_READ_MAX_BYTES
            ):
                logger.info("skipping oversize image artifact %s (%d bytes)", name, size)
                not_delivered.append(
                    self._not_delivered(name, self._oversize_reason(size, "shown nor readable"))
                )
                continue
            if len(wanted) >= self._MAX_ANALYSIS_IMAGES:
                not_delivered.append(
                    self._not_delivered(
                        name,
                        f"only the first {self._MAX_ANALYSIS_IMAGES} images of a run are "
                        "shown, in manifest (name) order",
                    )
                )
                continue
            wanted.append(name)

        images = []
        for name in wanted:
            fetched = await self._sandbox.fetch_artifact(execution_id, name)
            if fetched:
                images.append(fetched)
            else:
                not_delivered.append(
                    self._not_delivered(name, "the sandbox could not serve it; rerun the save")
                )
        return images, not_delivered

    # How many non-image artifacts one script may offer the user. A script that writes a file
    # per locus is not asking for 255 download buttons, and each one is a fetch plus base64
    # the transcript carries for the life of the conversation.
    _MAX_ANALYSIS_FILES = 4

    async def _fetch_analysis_files(
        self, result: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Pull the NON-image artifacts back out so the user can download them.

        The mirror of `_fetch_analysis_images`, and separate from it for the same reason it is
        automatic: a table the script wrote is for the user to keep, and `read_artifact` only
        ever hands it to the MODEL. Before this, a CSV an analysis produced had no route to
        the person who asked for it — the manifest named it and nothing could deliver it.
        """
        entries = result.get("artifacts")
        execution_id = result.get("execution_id")
        if not isinstance(entries, list) or not isinstance(execution_id, str):
            return [], []
        if self._sandbox is None:
            return [], []

        wanted = []
        not_delivered = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            content_type = entry.get("content_type")
            size = entry.get("size")
            if not isinstance(name, str) or not name:
                continue
            # images already have a route; everything else is what this is for
            if isinstance(content_type, str) and content_type.startswith("image/"):
                continue
            if (
                isinstance(size, int)
                and not isinstance(size, bool)
                and size > ARTIFACT_READ_MAX_BYTES
            ):
                logger.info("skipping oversize file artifact %s (%d bytes)", name, size)
                not_delivered.append(
                    self._not_delivered(
                        name, self._oversize_reason(size, "offered for download nor readable")
                    )
                )
                continue
            if len(wanted) >= self._MAX_ANALYSIS_FILES:
                not_delivered.append(
                    self._not_delivered(
                        name,
                        f"only the first {self._MAX_ANALYSIS_FILES} non-image files of a run "
                        "are offered for download, in manifest (name) order; it can still be "
                        "read with read_artifact",
                    )
                )
                continue
            wanted.append((name, content_type))

        files = []
        for name, content_type in wanted:
            fetched = await self._sandbox.fetch_artifact(execution_id, name)
            if fetched:
                # the manifest's type is the sandbox's own sniff; keep it when the fetch has
                # none, so the browser gets something better than octet-stream to save by
                if not fetched.get("content_type") and isinstance(content_type, str):
                    fetched["content_type"] = content_type
                files.append(fetched)
            else:
                not_delivered.append(
                    self._not_delivered(name, "the sandbox could not serve it; rerun the save")
                )
        return files, not_delivered

    @staticmethod
    def _capability_unavailable_error(capability: str, module: str) -> dict[str, Any]:
        """The shaped failure for a capability whose code this environment does not contain.

        Distinct from `_sandbox_operator_error` on purpose. That one says an operator has
        not configured a thing the process could otherwise do; this says the module is not
        installed, so there is nothing to configure. Both are non-retryable, but only one of
        them is something an operator can act on.
        """
        logger.error(
            "%s is unavailable: %s is not installed in this environment", capability, module
        )
        return {
            "success": False,
            "error": _capability_absent_message(capability, module),
            "error_type": CAPABILITY_UNAVAILABLE,
            "retryable": False,
        }

    @staticmethod
    def _sandbox_operator_error(message: str) -> dict[str, Any]:
        """A misconfiguration the model cannot route around, marked so it stops trying."""
        return {
            "success": False,
            "error": message,
            "error_type": "SandboxNotConfigured",
            "retryable": False,
        }

    def _render_analysis(
        self,
        result: dict[str, Any],
        images: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
        not_delivered: list[dict[str, str]] | None = None,
        inputs_delivered: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Turn the supervisor's 200 body into the tool result the model reads.

        Tolerant by construction: every field is read defensively, an unknown `status` is
        reported as itself and counts as not-ok, and an unrecognised `error.type` is a label
        to display. The contract reserves the supervisor's names as a MINIMUM.
        """
        status = result.get("status")
        status_text = status if isinstance(status, str) else "unknown"
        ok = status_text == "ok"

        artifacts = []
        raw_artifacts = result.get("artifacts")
        if isinstance(raw_artifacts, list):
            for entry in raw_artifacts:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                if not isinstance(name, str) or not name:
                    continue
                size = entry.get("size")
                content_type = entry.get("content_type")
                artifacts.append(
                    {
                        "name": name,
                        "size": size
                        if isinstance(size, int) and not isinstance(size, bool)
                        else None,
                        "content_type": content_type if isinstance(content_type, str) else None,
                    }
                )

        rendered: dict[str, Any] = {"success": ok, "status": status_text}
        # BEFORE `output`, for the reason the retained-in-clear flag below is: a script that
        # prints enough to trip the result-size truncation would otherwise push this out of
        # what the model reads, and this is the field that stops it telling the user about a
        # file that does not exist.
        stray = result.get("stray_writes")
        if isinstance(stray, list) and stray:
            names = ", ".join(str(n) for n in stray[:8])
            rendered["artifacts_warning"] = (
                f"This run collected NO artifacts, but wrote {names} to the working "
                "directory, which is not collected and has been discarded. Files are only "
                "kept when written into the artifacts directory: use the path in "
                "os.environ['SANDBOX_ARTIFACTS_DIR'], or a genetics.plots helper, which "
                "resolves a relative path there for you. Do not tell the user these files "
                "exist — rerun the save if they are wanted."
            )
        if result.get("artifacts_retained_in_clear") is True:
            # BEFORE `output`, DELIBERATELY, and this is a security ordering rather than a
            # cosmetic one (genetics-results-suite-4h6.97). llm_service truncates a serialised
            # tool result over `mcp_max_result_size` to a PREFIX, and `output` is
            # SCRIPT-CONTROLLED up to the supervisor's 64 KiB cap — so with this field after
            # it, a script that both provokes the condition and prints ~50 KB cuts the warning
            # out of what the model reads. MEASURED before the move: a 66,569-byte result
            # truncated at 50,000 contained neither the flag nor the note. Placing it here
            # makes that impossible for any output size, since json.dumps preserves insertion
            # order. It is belt-and-braces with `_truncation_notice`, which re-states the note
            # from ARTIFACTS_RETAINED_IN_CLEAR_NOTE without depending on ordering at all.
            #
            # RENDERED ONLY WHEN TRUE, the same shape `artifacts_omitted` uses: the ordinary
            # case is every run, and a field that is false on every run is noise the model
            # learns to skip past.
            #
            # WHAT IT MEANS, AND WHO IT IS FOR. The supervisor sets it when the seal pass could
            # NEITHER encrypt NOR delete this execution's outputs, so they sit in plaintext on
            # a /scratch that every process at the shared uid can read until the reaper removes
            # the directory. The primary audience is the OPERATOR and that half already works
            # (`LOG.error` in the supervisor, and it is adversarial-only in practice — a
            # same-uid peer chmod-ing artifacts/, not ENOSPC).
            #
            # SO THE MODEL'S JOB IS NARROW, AND THE WORDING SAYS SO. The exposure is to OTHER
            # TENANTS' CODE, not to this user — the user's own artifacts are theirs to see, and
            # telling them "your results may be compromised" would be wrong on both halves.
            # What the model can honestly do is (a) say the outputs could not be removed from
            # shared scratch, and (b) not treat the artifacts as trustworthy inputs to a
            # further conclusion, because bytes readable by a peer are also writable by one —
            # which is the same condition `read_artifact`'s 409 exists to catch.
            rendered["artifacts_retained_in_clear"] = True
            rendered["artifacts_retained_in_clear_note"] = ARTIFACTS_RETAINED_IN_CLEAR_NOTE
        if not_delivered:
            # before `output` for the same reason `artifacts_retained_in_clear` is: a result
            # truncated to a prefix must still carry the list of what the user did not get
            rendered["artifacts_not_delivered"] = not_delivered
        if inputs_delivered:
            # before `output` for that same reason, and one of its own: these are the names
            # `genetics.open_input` takes, and they are not always the names the caller asked
            # for. A script that printed enough to trip the truncation would otherwise leave
            # the model guessing what its own next script should open.
            rendered["inputs_delivered"] = inputs_delivered
        rendered["output"] = result.get("output") if isinstance(result.get("output"), str) else ""
        rendered["output_truncated"] = bool(result.get("output_truncated"))
        rendered["artifacts"] = artifacts
        duration_ms = result.get("duration_ms")
        if isinstance(duration_ms, int) and not isinstance(duration_ms, bool):
            rendered["duration_ms"] = duration_ms
        omitted = result.get("artifacts_omitted")
        if isinstance(omitted, int) and not isinstance(omitted, bool) and omitted > 0:
            rendered["artifacts_omitted"] = omitted
        if images:
            # base64 payloads, stripped by llm_service before this dict is serialised into the
            # tool_result — they are for the browser, and the model cannot see an image it is
            # handed as base64 anyway. The note that replaces them is set there too.
            rendered["images"] = images
        if files:
            # same contract as `images`: base64 for the browser, stripped by llm_service before
            # the tool_result is serialised, so the model never pays tokens for bytes it cannot
            # read. The note that replaces them is set there too.
            rendered["files"] = files

        if artifacts:
            # said once, here, rather than left to the model to infer from the manifest.
            # Images are fetched automatically (see `_fetch_analysis_images`); everything else
            # is now readable with `read_artifact` by NAME, resolved against this session
            # (`genetics-results-suite-4h6.52`). The retention window is stated because it is
            # short and because the model cannot discover it any other way.
            shown = [
                image["name"]
                for image in images or []
                if isinstance(image, dict) and isinstance(image.get("name"), str)
            ]
            missing = [
                entry["name"]
                for entry in not_delivered or []
                if isinstance(entry, dict) and isinstance(entry.get("name"), str)
            ]
            readable = [entry["name"] for entry in artifacts if entry["name"] not in shown]
            note = ""
            if shown:
                # named, so a model that saved three figures and got one shown knows which
                note = (
                    f"Image artifacts displayed to the user already: {', '.join(shown)}. "
                    "Describe what each shows rather than emitting a placeholder or a "
                    "markdown image."
                )
            if missing:
                note += (
                    f"{' ' if note else ''}NOT delivered to the user, see "
                    f"artifacts_not_delivered for why: {', '.join(missing)}. Do not describe "
                    "a plot that was not shown or name a file that was not offered as if "
                    "the user has it; either fix the cause and rerun, or tell the user "
                    "plainly what is missing."
                )
            if readable:
                note += (
                    f"{' ' if note else ''}Read any other artifact with read_artifact, passing "
                    f"its name from this manifest — it is available for about "
                    f"{ARTIFACT_RETENTION_S // 60} minutes and only from this conversation. "
                    f"Large files come back truncated, so prefer printing a summary from the "
                    f"script when you only need a few numbers."
                )
            rendered["artifacts_note"] = note

        if not ok:
            rendered.update(self._analysis_error_fields(result, status_text))

        return rendered

    def _analysis_error_fields(self, result: dict[str, Any], status_text: str) -> dict[str, Any]:
        """The actionable half of a failed run: what raised, where, and which limit fired.

        A failing script costs a whole model roundtrip, and the measured distribution of
        roundtrips has a tail at 8+ that burns a third of the spend — so the error carries
        the exception type, the traceback tail and the specific limit rather than a summary,
        on the theory that the model repairs in one attempt instead of three.
        """
        error = result.get("error")
        error = error if isinstance(error, dict) else {}
        error_type = error.get("type")
        error_type = error_type if isinstance(error_type, str) else None
        message = error.get("message")
        tb = error.get("traceback")
        limit = error.get("limit")

        fields: dict[str, Any] = {
            "error": message if isinstance(message, str) and message else f"Script {status_text}",
        }
        if error_type:
            fields["error_type"] = error_type
        if isinstance(tb, str) and tb:
            fields["traceback"] = tb
        if isinstance(limit, str) and limit:
            fields["limit_exceeded"] = limit

        hint = self._analysis_hint(status_text, error_type, limit, message)
        if hint:
            fields["hint"] = hint
        # a script that ran and failed is repairable by rewriting it, which is the model's
        # job; that is a different thing from the transport failures above, where retrying
        # the SAME script is the correct move.
        fields["retryable"] = False
        return fields

    @staticmethod
    def _analysis_hint(
        status_text: str, error_type: str | None, limit: Any, message: Any = None
    ) -> str | None:
        if status_text == "timeout":
            return (
                "The wall clock fired. Narrow the query or process fewer rows; raising "
                "timeout_s only helps if the script was genuinely close to finishing."
            )
        limit_name = limit if isinstance(limit, str) else error_type
        if status_text == "limit":
            limits = {
                "OutputLimit": "The script printed too much. Print a summary, not every row.",
                "MemoryLimit": "The script ran out of memory. Aggregate in the query rather "
                "than pulling every row into memory.",
                "ArtifactQuota": "The script wrote more artifact bytes than one execution is "
                "allowed. Write fewer or smaller files.",
                "ScratchQuota": "The script wrote more scratch bytes than one execution is "
                "allowed.",
                "PidLimit": "The script started too many processes. It should not need "
                "subprocesses at all.",
            }
            return limits.get(
                limit_name or "",
                f"A sandbox limit fired ({limit_name or 'unknown'}). Do less work per run.",
            )
        if error_type in ServerToolExecutor._SDK_MISUSE_ERROR_TYPES:
            # a ModuleNotFoundError naming one of the modules the image prunes is NOT the
            # script calling the SDK wrong, and sending the model to list_capabilities for
            # it is actively misleading: none of them appear there, so the list it is told
            # to consult cannot explain the failure it just saw.
            #
            # Not made dead by the guards above: those are in this module, which the
            # sandbox image does not contain, so they never run in the child. What runs
            # there is the script's own `import`, and this reads the raw report of it that
            # the supervisor forwards.
            absent = _absent_capability_named(message)
            if absent:
                return (
                    f"`{absent}` is not installed in the sandbox image, so this capability "
                    "is absent from the environment rather than being called wrongly. It "
                    "will not appear in list_capabilities and no rewrite reaches it — use "
                    "the SDK functions list_capabilities does report."
                )
            return (
                "This looks like the SDK being called differently from how it is defined. "
                "Call list_capabilities for the exact signatures before rewriting."
            )
        return None
