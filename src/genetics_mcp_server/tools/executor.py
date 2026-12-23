"""Tool executor - handles HTTP calls to genetics API and external services.

This module is the ONE genetics_mcp_server file outside `sdk/` that the sandbox image
ships, because `sdk/client.py` imports `ToolExecutor` and every SDK function delegates to
it. So what it contains is a boundary decision, not an organisational one: the half of the
executor that orchestrates other services — the sandbox gateway, artifact reads, web and
literature search — lives in `tools/orchestration.py`, which nothing here may name, and
which the image does not contain. Adding an import of it breaks the image build rather
than shipping it.
"""

import asyncio
import inspect
import json
import logging
import os
import re
import threading
import traceback
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode
from xml.sax.saxutils import quoteattr

import httpx

from genetics_mcp_server.tools.chembl import ChEMBLClient
from genetics_mcp_server.tools.sql_safety import (
    SqlValueError,
    normalize_literal,
    quote_like_pattern,
    quote_literal,
    quote_literal_list,
    sql_float,
    sql_int,
)
from genetics_mcp_server.tools.uniprot import UniProtClient

if TYPE_CHECKING:
    from genetics_mcp_server.config.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PrunedInstallSettings:
    """Stand-in for Settings where config/settings.py is not installed.

    Exactly one install is like that: the sandbox image, which ships only the SDK's
    import closure because config/settings.py names the whole internal configuration
    surface (genetics-results-suite-l41). The values are Settings' own defaults rather
    than environment reads — the sandbox holds no internal secret by design, and reading
    the variables here would put their names back into the image this is removing them
    from. tests/test_sdk_import_closure.py asserts these agree with Settings' defaults.
    """

    internal_api_secret: str = ""
    myvariant_api_url: str = "https://myvariant.info/v1"
    uniprot_api_url: str = "https://rest.uniprot.org"
    ebi_proteins_api_url: str = "https://www.ebi.ac.uk/proteins/api"
    uniprot_cache_ttl: int = 86400
    chembl_api_url: str = "https://www.ebi.ac.uk/chembl/api/data"
    chembl_cache_ttl: int = 86400


_PRUNED_INSTALL_SETTINGS = _PrunedInstallSettings()


_warned_pruned_install = False


def _resolve_settings() -> "Settings | _PrunedInstallSettings":
    """Settings, resolved at first use rather than at ToolExecutor construction.

    Deferred so that importing — or constructing — the executor never requires
    config/settings.py, which the sandbox image deliberately does not ship.

    Only config/settings.py itself going missing is the pruned install; a
    ModuleNotFoundError from anywhere else in its import chain (today python-dotenv,
    tomorrow any new optional dependency) is a broken install and must not degrade
    silently into the credential-less fallback.
    """
    global _warned_pruned_install
    try:
        from genetics_mcp_server.config.settings import get_settings
    except ModuleNotFoundError as exc:
        if exc.name not in (
            "genetics_mcp_server.config",
            "genetics_mcp_server.config.settings",
        ):
            raise
        if not _warned_pruned_install:
            _warned_pruned_install = True
            # once, not per call: in the sandbox this is the expected path
            logger.warning(
                "settings module is not installed; using the pruned-install defaults "
                "(no internal credentials, upstream endpoints at their public defaults)"
            )
        return _PRUNED_INSTALL_SETTINGS
    return get_settings()


def _endpoint_env(name: str, default: str | None = None) -> str | None:
    """An endpoint URL from the environment, read only after settings has had its chance.

    config/settings.py calls load_dotenv() at module scope, so a standalone process with
    a .env file sees these variables only once that module has been imported. These
    reads used to sit in __init__ *after* the settings import that has since been
    deferred; routing them through _resolve_settings() keeps them on the far side of
    load_dotenv() without putting the import back into construction. In the pruned
    install there is no settings module and the reads fall through to the environment
    the sandbox itself set.
    """
    _resolve_settings()
    return os.environ.get(name, default)


# --------------------------------------------------------------------------------------
# The per-execution sandbox credential (genetics-results-suite-4h6.44)
# --------------------------------------------------------------------------------------

# The supervisor writes /scratch/<execution_id>/tokens.json before it forks and names the
# PATH — never the tokens — to the child under this variable (genetics-results-suite
# sandbox/supervisor.py, ENV_TOKEN_FILE / TOKEN_FILE_NAME). The file is a JSON object
# keyed by audience: {"db-api": "<jws>", "results-api": "<jws>"}.
SANDBOX_TOKEN_FILE_ENV = "SANDBOX_TOKEN_FILE"
DB_API_AUDIENCE = "db-api"
RESULTS_API_AUDIENCE = "results-api"
SANDBOX_TOKEN_AUDIENCES = (DB_API_AUDIENCE, RESULTS_API_AUDIENCE)

# a token pair is a few hundred bytes; anything near this is not the supervisor's file
_SANDBOX_TOKEN_FILE_MAX_BYTES = 64 * 1024

_sandbox_tokens_lock = threading.Lock()
_sandbox_tokens: dict[str, str] | None = None
_sandbox_tokens_error: Exception | None = None
_sandbox_tokens_loaded = False


class SandboxCredentialError(RuntimeError):
    """The SDK could not obtain the per-execution token pair it was supposed to have.

    Either SANDBOX_TOKEN_FILE named a file that did not yield a usable pair, or a pruned
    install — the sandbox image, and only ever that — reached client construction with no
    token file and no INTERNAL_API_SECRET.
    """


def _reset_sandbox_tokens() -> None:
    """Test seam. The read is once-per-process by design; tests need to repeat it."""
    global _sandbox_tokens, _sandbox_tokens_error, _sandbox_tokens_loaded
    with _sandbox_tokens_lock:
        _sandbox_tokens = None
        _sandbox_tokens_error = None
        _sandbox_tokens_loaded = False


def _read_and_unlink(path: str) -> bytes:
    """Read the whole file once, then unlink it whether or not the read succeeded.

    O_NOFOLLOW for the same reason the supervisor writes with it: /scratch is writable by
    everything running under the shared uid, so a symlink planted at the path would
    otherwise redirect this read. The unlink is in a `finally` because a file left behind
    after a *failed read* is the worst of both outcomes.

    That `finally` covers reads, not opens: a path that cannot be OPENED at all — a
    symlink (ELOOP, by design) or a mode-000 file (EACCES) — raises before the `try` and
    is therefore left on disk. Nil impact in the pod, where the supervisor writes the file
    itself with O_EXCL|O_NOFOLLOW 0600 and reaps the whole /scratch/<execution_id>
    directory afterwards; the case exists only when something else has already put a file
    the SDK did not write at that path, which is not a state this function can improve.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        chunks: list[bytes] = []
        size = 0
        while size <= _SANDBOX_TOKEN_FILE_MAX_BYTES:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > _SANDBOX_TOKEN_FILE_MAX_BYTES:
            raise SandboxCredentialError(
                f"{path} is larger than {_SANDBOX_TOKEN_FILE_MAX_BYTES} bytes; "
                "that is not the supervisor's token file"
            )
        return b"".join(chunks)
    finally:
        try:
            os.close(fd)
        finally:
            try:
                os.unlink(path)
            except OSError as exc:
                # the credential outliving this call is worth a line even though the
                # execution can continue
                logger.warning("could not unlink %s: %s", path, exc)


def _load_sandbox_tokens() -> dict[str, str] | None:
    """The per-execution tokens, read ONCE and unlinked, or None outside the sandbox.

    READ-ONCE-AND-UNLINK IS NOT AN EXPOSURE BOUND and must not be described as one. The
    child is forked without exec from a supervisor that holds the tokens in its address
    space, and a raw /proc/self/mem scan in the child was measured to recover them —
    including from an execution that had already completed; a detached grandchild of an
    earlier execution was measured reading a live token file inside this very window.
    What bounds the exposure is genetics-results-suite-4h6.55 and nothing here.

    NEITHER IS ANY OF THIS A CONTROL OVER THE SCRIPT. The child is forked without exec and
    owns its own os.environ, so both behaviours below are conditioned on inputs the script
    can rewrite before the SDK's first use, and both were measured being rewritten:

    * Unlinking is the half of the delivery contract this side owns, and it happens only on
      the branch where SANDBOX_TOKEN_FILE is set. `os.environ.pop("SANDBOX_TOKEN_FILE")`
      before the first SDK call leaves the file on disk for the whole execution, removed
      only by the supervisor's reap. That widens a window this function would otherwise
      have closed in microseconds — but the same script could read the file itself, so it
      is hygiene against accident and misconfiguration, not containment.
    * Raising rather than degrading to no credential: SANDBOX_TOKEN_FILE being set is the
      sandbox saying it minted tokens, so failing to use them is a misconfiguration whose
      only other symptom is a bare 401 from a service that names no cause. Unsetting it
      instead takes the None branch, which is why `_build_client` refuses to build an
      uncredentialed client in a pruned install: the sandbox image is the one install where
      "no token and no secret" can never be legitimate. Note what the child still controls —
      the warning that accompanies any of this goes to this process's logger, i.e. into the
      execution's OWN captured stdout, which is returned to the model rather than to the
      pod log.
    """
    global _sandbox_tokens, _sandbox_tokens_error, _sandbox_tokens_loaded
    if _sandbox_tokens_loaded:
        if _sandbox_tokens_error is not None:
            raise _sandbox_tokens_error
        return _sandbox_tokens
    with _sandbox_tokens_lock:
        if _sandbox_tokens_loaded:
            if _sandbox_tokens_error is not None:
                raise _sandbox_tokens_error
            return _sandbox_tokens
        path = os.environ.get(SANDBOX_TOKEN_FILE_ENV, "").strip()
        tokens: dict[str, str] | None = None
        error: Exception | None = None
        if path:
            try:
                tokens = _parse_sandbox_tokens(_read_and_unlink(path), path)
            except SandboxCredentialError as exc:
                error = exc
            except OSError as exc:
                error = SandboxCredentialError(
                    f"{SANDBOX_TOKEN_FILE_ENV}={path} could not be read: {exc}"
                )
        _sandbox_tokens = tokens
        _sandbox_tokens_error = error
        _sandbox_tokens_loaded = True
    if error is not None:
        raise error
    return tokens


def _parse_sandbox_tokens(raw: bytes, path: str) -> dict[str, str]:
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise SandboxCredentialError(f"{path} is not decodable JSON: {exc}") from None
    if not isinstance(body, dict):
        raise SandboxCredentialError(f"{path} is not a JSON object")
    tokens = {}
    for audience in SANDBOX_TOKEN_AUDIENCES:
        token = body.get(audience)
        if not isinstance(token, str) or not token:
            raise SandboxCredentialError(
                f"{path} carries no usable {audience!r} token; the pair is audience-bound "
                "and a cross-audience token is a hard 401 at both validators"
            )
        tokens[audience] = token
    return tokens


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    return (url.scheme, url.host, url.port)


def _origin_display(url: httpx.URL) -> str:
    """scheme://host[:port], rebuilt from the parts rather than by blanking the URL.

    `url.copy_with(query=None, fragment=None, raw_path=b"/")` looks equivalent and is not:
    it RETAINS userinfo, so a caller-supplied password lands on a log line
    (http://user:hunter2@evil.test/collect -> "http://user:hunter2@evil.test/"). Not a
    sandbox credential, but not ours to log either.
    """
    scheme, host, port = _origin(url)
    if ":" in host:  # IPv6 literal; URL.host returns it unbracketed
        host = f"[{host}]"
    return f"{scheme}://{host}" if port is None else f"{scheme}://{host}:{port}"


class _SandboxTokenAuth(httpx.Auth):
    """Attaches the per-execution token BOUND TO THE DESTINATION of each request.

    One httpx client serves both upstreams, and the two tokens are not interchangeable:
    `aud` is validated exactly at genetics-results-db `api/sandbox_auth.py` and
    genetics-results-api `app/core/sandbox_token.py`, both of which additionally refuse a
    list-valued `aud`, so a token sent to the wrong service is a hard 401 rather than a
    degraded success. A default header on the client cannot express that, which is why
    this is per-request.

    A request to any other destination gets NO credential. That is hygiene against an
    accidental or misconfigured base URL, NOT a control over the script: the child is
    forked without exec and owns os.environ, while `base_url` and `bigquery_url` are
    cached_property reads of GENETICS_API_URL / BIGQUERY_API_URL resolved on FIRST USE and
    `sdk/__init__.py` holds `_client = None` until the first call — so a script that sets
    GENETICS_API_URL=http://evil.attacker.test/api before its first SDK call makes that
    host the matching destination and is handed the results-api token, as measured. The
    same script can read the token out of /proc/self/mem regardless
    (genetics-results-suite-4h6.55), so nothing here can be hardened into containment;
    what stops the request is the sandbox's deny-by-default egress allow-list.
    """

    def __init__(self, tokens: dict[str, str], destinations: list[tuple[str, str]]):
        self._tokens = tokens
        # longest path prefix first so two upstreams sharing an origin still resolve
        self._destinations = sorted(
            ((httpx.URL(base), audience) for base, audience in destinations),
            key=lambda item: len(str(item[0].path).rstrip("/")),
            reverse=True,
        )
        self._warned: set[str] = set()

    def audience_for(self, url: httpx.URL) -> str | None:
        """The audience whose base URL this request falls under, or None.

        The prefix match is on whole path SEGMENTS. A bare `startswith` makes `/api/bq` a
        prefix of `/api/bqx`, so with the two upstreams co-located on one origin —
        GENETICS_API_URL=http://svc:4000/api, BIGQUERY_API_URL=http://svc:4000/api/bq —
        a request to /api/bqx/steal would be handed the db-api token, which is the wrong
        audience, i.e. a token sent somewhere its base URL never said it could go. Not
        reachable in the dev stack or the cluster, where the two are distinct hosts; the
        `sorted()` above exists precisely to keep the co-located case working, so the
        matching rule has to actually support it.
        """
        path = str(url.path)
        for base, audience in self._destinations:
            if _origin(url) != _origin(base):
                continue
            prefix = str(base.path).rstrip("/")
            if path == prefix or path.startswith(f"{prefix}/"):
                return audience
        return None

    def auth_flow(self, request):
        audience = self.audience_for(request.url)
        if audience is None:
            origin = _origin_display(request.url)
            if origin not in self._warned:
                self._warned.add(origin)
                logger.warning(
                    "no per-execution token matches %s; sending it with no Authorization "
                    "header. The sandbox token is bound to db-api and results-api only.",
                    origin,
                )
        else:
            request.headers["Authorization"] = f"Bearer {self._tokens[audience]}"
        yield request


# distinguishes "caller did not ask for a row cap" from "caller asked for no cap at all",
# since None is a meaningful value for _row_limit
_KEEP_DEFAULT_ROW_LIMIT = object()


# The FinnGen LD server's ceiling on `window`: above it the answer is HTTP 400 "window must be
# between 100000 and 5000000". results-api holds the same number in app/config/ld.py; an
# upstream that changes its bounds falsifies both.
LD_MAX_WINDOW = 5_000_000

# the statistics an LD entry can carry, in the order a row lays them out. Which of them a
# panel has is results-api's to say (`GET /ld/panels`): the upstream carries r2 and d_prime,
# the suite's own matrices signed r and r2.
LD_STATISTICS = ("r", "r2", "d_prime")


def _ld_fields_param(fields: str | list[str] | None) -> str | None:
    """The `fields=` query value, or None for everything the panel carries. Names are not
    checked here: results-api refuses an unknown one, and one the panel lacks, with a 422
    that says what it does carry."""
    if fields is None:
        return None
    names = fields.split(",") if isinstance(fields, str) else list(fields)
    return ",".join(n.strip() for n in names if n and n.strip()) or None


def _ld_statistics(entry: dict[str, Any]) -> dict[str, Any]:
    """The statistics an entry carries, in LD_STATISTICS order — exactly the ones the
    caller asked for, or every one the panel has."""
    return {f: entry[f] for f in LD_STATISTICS if f in entry}


def _ld_strength(stats: dict[str, Any]) -> float:
    """r² for sorting, from r2 or from r when only r was asked for."""
    if stats.get("r2") is not None:
        return float(stats["r2"])
    if stats.get("r") is not None:
        return float(stats["r"]) ** 2
    return 0.0


def _ld_error(resp: Any) -> str:
    """One message for both LD call sites, distinguishing the proxy from the upstream.

    results-api answers 502 when the LD server itself failed or was unreachable and 4xx when
    the request was wrong, so the distinction a caller can act on — ask differently, or try
    later — survives into the message rather than collapsing into one status number."""
    if resp.status_code == 502:
        return "the LD server is unavailable (results-api could not reach it)"
    if resp.status_code == 404:
        return "the query variant is not in the LD panel, so there is no LD to report for it"
    if resp.status_code == 422:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except Exception:
            pass
        return f"LD request refused: {detail or 'invalid variant, window, threshold or panel'}"
    return f"LD lookup failed: HTTP {resp.status_code}"


def _ld_failure(resp: Any) -> dict[str, Any]:
    """The failed-LD result, with a code where the failure is one a caller can branch on.

    A variant the panel does not carry is an answer rather than an outage, and a locuszoom
    has to tell the two apart to say why its points are grey.
    """
    failure: dict[str, Any] = {"success": False, "error": _ld_error(resp)}
    if resp.status_code == 404:
        failure["error_code"] = "ld_variant_not_in_panel"
    return failure


# the index's ranking diagnostics on every hit: the strings it matched on and three
# scores the model never acts on. A hit is 470 characters with them and about half that
# without, and search_phenotypes was the largest replayed tool output in production
# (16.6M characters over 455 results, 36K per result on average)
_RANKING_FIELDS = frozenset({"search_strings", "match_score", "rank_score", "matched_key"})


def _without_ranking_fields(hits: Any) -> Any:
    if not isinstance(hits, list):
        return hits
    return [
        {k: v for k, v in hit.items() if k not in _RANKING_FIELDS} if isinstance(hit, dict) else hit
        for hit in hits
    ]


def _seg(value: Any) -> str:
    """Percent-encode a caller-supplied value for use as a URL *path segment*.

    Every by-gene/by-variant/by-region endpoint puts a caller string straight into the
    path of a request that carries the internal bearer token. Unencoded, `../../admin/users`
    resolves to a different endpoint entirely (httpx normalises `..`) and `x?a=b#c` appends
    an attacker-controlled query string — so an unvalidated segment defeats the typed
    surface. safe="" encodes `/`, `?`, `#` and everything else reserved; the bare-dot
    segments are encoded explicitly because `.` is unreserved and would survive quote().
    """
    encoded = quote(str(value), safe="")
    if encoded in (".", ".."):
        return encoded.replace(".", "%2E")
    return encoded


CELL_TYPE_EXPRESSION_LEVELS = ("summary", "dataset")

# the variant-annotation source that reads the protein structure release
PROTEIN_ANNOTATION_SOURCE = "protein"
PROTEIN_STRUCTURE_NOT_AVAILABLE = {
    "success": False,
    "error_code": "not_available",
    "error": "The protein structure layer is not available on this deployment.",
}

_VERSIONED_ENSG = re.compile(r"^(ENSG\d+)\.\d+$", re.IGNORECASE)


def _detail(resp: httpx.Response) -> str | None:
    """results-api's error `detail`, when the body is one; None for anything else."""
    try:
        body = resp.json()
    except ValueError:
        return None
    return body.get("detail") if isinstance(body, dict) else None


def _unversioned_ensg(gene: str) -> str:
    """results-api matches ENSG ids unversioned, so `ENSG00000169174.11` would be a 404."""
    m = _VERSIONED_ENSG.match(gene)
    return m.group(1).upper() if m else gene


# generic error message returned to clients
INTERNAL_ERROR_MSG = "Internal server error. Check server logs for details."

# returned when an upstream service (genetics API / BigQuery db) can't be connected to,
# as opposed to a genuine internal error — lets callers and the UI show something actionable
UPSTREAM_UNREACHABLE_MSG = (
    "The genetics data service is currently unreachable (connection failed). "
    "It may be down or restarting — please try again shortly."
)
# marker header on the synthetic response so callers can distinguish 'unreachable'
# from a real upstream 503
_UNREACHABLE_HEADER = "x-fg-upstream-unreachable"

# dbNSFP predictors get_myvariant_annotations reports as {score, prediction, rankscore};
# polyphen2 is reported per model (hdiv, hvar) because that is how dbNSFP nests it
_MYVARIANT_PREDICTORS = (
    "revel",
    "alphamissense",
    "sift",
    "clinpred",
    "primateai",
    "mutationtaster",
    "metalr",
    "metasvm",
    "fathmm",
)

# MouseMine fails by accepting the connection and then never answering, so it needs its
# own message: _ResilientAsyncClient only rewrites connect-level failures, and a read
# timeout is not "the genetics data service is down" — every other tool still works
MOUSEMINE_UNAVAILABLE_MSG = (
    "MGI (MouseMine) did not respond in time. The service is intermittently "
    "unresponsive — please try again later."
)

# variant classifications for counting coding and loss-of-function variants
CODING_VARIANTS = {
    "missense_variant",
    "frameshift_variant",
    "inframe_insertion",
    "inframe_deletion",
    "transcript_ablation",
    "stop_gained",
    "stop_lost",
    "start_lost",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "incomplete_terminal_codon_variant",
    "protein_altering_variant",
    "coding_sequence_variant",
}

LOF_VARIANTS = {
    "frameshift_variant",
    "stop_gained",
    "stop_lost",
    "start_lost",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "transcript_ablation",
}


class _ResilientAsyncClient(httpx.AsyncClient):
    """httpx client that converts upstream connection failures into a synthetic 503
    response carrying a clear message. All get/post/etc. funnel through request(), so
    every tool surfaces 'service unreachable' instead of an opaque internal error (or an
    uncaught exception in methods without a try/except) when the API/db is simply down."""

    async def request(self, method, url, **kwargs):  # type: ignore[override]
        try:
            return await super().request(method, url, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            logger.warning(f"upstream unreachable: {method} {url}: {e}")
            return httpx.Response(
                status_code=503,
                text=UPSTREAM_UNREACHABLE_MSG,
                headers={_UNREACHABLE_HEADER: "1"},
                request=httpx.Request(method, url),
            )


class ToolExecutor:
    """Executes MCP tools by making HTTP calls to the genetics API.

    The data-access half. `ServerToolExecutor` in `tools/orchestration.py` subclasses this
    with the rest; server processes construct that one, `sdk/client.py` constructs this.
    """

    def __init__(
        self,
        api_base_url: str | None = None,
        public_api_url: str | None = None,
        bigquery_api_url: str | None = None,
        row_limit: Any = _KEEP_DEFAULT_ROW_LIMIT,
        expose_columns: bool = False,
    ):
        self._client_lock = threading.Lock()
        self._api_base_url_arg = api_base_url
        self._public_api_url_arg = public_api_url
        self._bigquery_api_url_arg = bigquery_api_url
        # separate client for third-party calls: carries no default auth so the
        # internal API secret is never leaked to external services (e.g. MouseMine,
        # myvariant.info). Per-call auth (Perplexity, Tavily) is passed explicitly.
        self.external_client = _ResilientAsyncClient(timeout=30.0)
        # lazily-fetched universe of expression resources (e.g. gtex, hpa), used to
        # tell "gene absent from this resource" apart from "resource unavailable"
        self._expression_resources: list[str] | None = None
        # lazily-fetched cBioPortal metadata. The study and profile lists change
        # only when cBioPortal reimports data, and the cancer-type denominators do
        # not depend on the gene being queried, so all three are cached for the
        # process lifetime rather than refetched per call.
        self._cbio_studies: list[dict[str, Any]] | None = None
        self._cbio_profiles: list[dict[str, Any]] | None = None
        self._cbio_denominators: dict[str, dict[str, Any]] | None = None
        # inline row cap; None disables capping (see _cap_rows)
        self._row_limit: int | None = (
            self._REGION_ROW_LIMIT if row_limit is _KEEP_DEFAULT_ROW_LIMIT else row_limit
        )
        # off by default: a tool result dict IS the MCP tool payload and the chat
        # backend's model input, and this epic forbids changing either. Only the SDK
        # (which builds its own executor) asks for it. See _columns_meta.
        self._expose_columns = expose_columns

    def _columns_meta(self, resp: httpx.Response) -> dict[str, list[str]]:
        """The results-api column names for this response, when it advertised them.

        results-api's JSON range responses are bare arrays, so an EMPTY one carries no
        schema at all and a client cannot build a named frame from it — the SDK raised
        ColumnNotFoundError on a no-hit query. It now advertises the file's own header in
        an `X-Columns` response header (genetics-results-api app/core/responses.py), which
        is populated even when zero rows matched.

        Returned as a dict to splice with `**` so that, when this is off or the endpoint
        does not advertise, the result dict is byte-identical to before. `column_names`
        rather than `columns`: db-api's `columns` is REQUIRED to read its positional rows,
        while these rows are already named dicts and this list matters only when there are
        none. Conflating them would put dict rows down the positional constructor.
        """
        if not self._expose_columns:
            return {}
        raw = resp.headers.get("X-Columns")
        return {"column_names": raw.split(",")} if raw else {}

    def _columns_meta_from(self, names: list[str] | None) -> dict[str, list[str]]:
        """Same, for a TSV response whose column names were read from its header line."""
        if not self._expose_columns or not names:
            return {}
        return {"column_names": list(names)}

    @cached_property
    def base_url(self) -> str:
        """The internal results-api endpoint, resolved on first use (see _endpoint_env)."""
        return self._api_base_url_arg or _endpoint_env(
            "GENETICS_API_URL", "http://0.0.0.0:2000/api"
        )

    @cached_property
    def public_url(self) -> str:
        """Public URL for download links shown to users.

        Its default is base_url and both are non-data descriptors, so an
        `executor.base_url = X` override reaches here only if it happens BEFORE
        public_url is first read; afterwards public_url has cached the pre-override
        value. Nothing assigns any of these three URLs today — the first fixture that
        does (pointing an executor at a stub server, say) must assign base_url first, or
        assign public_url explicitly as well.
        """
        return self._public_api_url_arg or _endpoint_env("GENETICS_PUBLIC_API_URL", self.base_url)

    @cached_property
    def bigquery_url(self) -> str | None:
        """BigQuery API URL for direct SQL queries; None disables the SQL tools."""
        return self._bigquery_api_url_arg or _endpoint_env("BIGQUERY_API_URL")

    @property
    def client(self) -> _ResilientAsyncClient:
        """The internal API client, built on first use.

        Lazy because its Authorization header is the only reason __init__ needed
        settings; deferring it keeps construction free of config/settings.py. Assigning
        `executor.client = ...` still works — the setter below writes the instance dict,
        which is also where close() looks.

        Locked rather than a cached_property because functools dropped that descriptor's
        per-instance lock in 3.12: two threads racing the first access would each build a
        client, and only the winner's connection pool is the one close() ever sees. The
        service holds one shared executor across threads (mcp_server.py).

        Three sharp edges nothing triggers today, each with its own trigger condition.
        `del executor.client` raises: there is no deleter, where the cached_property this
        replaced allowed it once cached — anything that starts resetting an executor
        between reuses needs `@client.deleter` popping __dict__ first. `hasattr(executor,
        "client")` is always True *and* builds a live client as a side effect, so it can
        never answer "was one ever made?"; close() reads __dict__ rather than the
        attribute for exactly that reason. And `_client_lock` is set only by __init__, so
        the first client access on an instance built around it — `object.__new__`,
        `Mock(spec=ToolExecutor)`, a subclass skipping `super().__init__()` — raises
        AttributeError rather than building anything.
        """
        client = self.__dict__.get("client")
        if client is None:
            with self._client_lock:
                client = self.__dict__.get("client")
                if client is None:
                    client = self._build_client()
                    self.__dict__["client"] = client
        return client

    def _build_client(self) -> _ResilientAsyncClient:
        """One client, credentialled from the per-execution tokens when they exist.

        The sandbox path and the service path are mutually exclusive by design: an
        execution's token carries the real end user's `sub`, `sid` and `jti`, and those
        three are what results-api's per-execution counters are keyed on
        (app/core/sandbox_budget.py). INTERNAL_API_SECRET satisfies `is_internal_caller`
        and therefore reaches every handler while `_sandbox_principal` resolves nothing, so
        a sandbox request carrying it is served with NO ACCOUNTING AT ALL — that is
        genetics-results-suite-0lf, and it is why attaching both, or preferring the secret,
        would silently re-open it.

        db-api meters differently but on the same key: it has no request counter and no
        in-flight gate, and `_caps_for` (genetics-results-db api/main.py) grants the
        *relaxed* row and byte ceilings to the INTERNAL_API_SECRET principal with no `jti`,
        so the 200 GB `SANDBOX_AGGREGATE_BYTES_BUDGET` charged by `_charge_aggregate` is
        keyed on the execution id this token carries and is charged for no other caller.
        `genetics.sql()` is therefore metered by bytes, not by request count.
        """
        tokens = _load_sandbox_tokens()
        if tokens is not None:
            destinations = [(self.base_url, RESULTS_API_AUDIENCE)]
            if self.bigquery_url:
                destinations.append((self.bigquery_url, DB_API_AUDIENCE))
            return _ResilientAsyncClient(
                timeout=300.0, auth=_SandboxTokenAuth(tokens, destinations)
            )

        settings = _resolve_settings()
        api_secret = settings.internal_api_secret
        if not api_secret:
            if settings is _PRUNED_INSTALL_SETTINGS:
                # The pruned install is the sandbox image and nothing else (see
                # _PrunedInstallSettings), its `internal_api_secret` is "" by construction,
                # and the supervisor is the only thing that sets SANDBOX_TOKEN_FILE. So this
                # combination is never a legitimate state, which makes it the one place the
                # uncredentialed fallback can be refused outright instead of warned about.
                # Hygiene, NOT a control: the child owns os.environ and can unset the
                # variable to reach this line, but it can equally mint its own file — what
                # this buys is that an accident or a supervisor bug fails loudly here rather
                # than as a bare 401 from a service that names no cause.
                raise SandboxCredentialError(
                    f"{SANDBOX_TOKEN_FILE_ENV} is unset and no internal credential is "
                    "installed; a pruned (sandbox) install has no other way to authenticate "
                    "and must not fall back to sending requests unauthenticated"
                )
            # NOT raising outside the pruned install, and not silent either
            # (genetics-results-suite-618). Raising here would break a local run against an
            # unauthenticated results-api, which README documents as supported; the deployed
            # entrypoints call config.require_internal_api_secret() at startup so a
            # pod in this state never reaches this line. What is left is a
            # developer's own machine, where a bare 401 from results-api is the only
            # other symptom and does not name the cause.
            logger.warning(
                "no credential: %s names no per-execution token file and "
                "INTERNAL_API_SECRET is unset. Calls to %s and %s will be sent with no "
                "Authorization header and will be refused by any deployment that requires "
                "authentication",
                SANDBOX_TOKEN_FILE_ENV,
                self.base_url,
                self.bigquery_url or "the BigQuery API",
            )
        headers = {"Authorization": f"Bearer {api_secret}"} if api_secret else {}
        return _ResilientAsyncClient(timeout=300.0, headers=headers)

    @client.setter
    def client(self, value: _ResilientAsyncClient) -> None:
        self.__dict__["client"] = value

    @cached_property
    def uniprot(self) -> UniProtClient:
        """Shares external_client so UniProt/EBI outages arrive as the synthetic 503
        rather than raising, and so no internal auth header is ever sent to them."""
        return UniProtClient(self.external_client, _resolve_settings())

    @cached_property
    def chembl(self) -> ChEMBLClient:
        """Shares external_client so EBI outages arrive as the synthetic 503 rather than
        raising, and no internal auth header is ever sent to them; shares `uniprot` so
        symbol resolution has one resolver and one cache."""
        return ChEMBLClient(self.external_client, _resolve_settings(), self.uniprot)

    # -------------------------------------------------------------------------
    # myvariant.info HGVS conversion
    # -------------------------------------------------------------------------

    @staticmethod
    def _variant_to_hgvs(variant_id: str) -> str:
        """Convert chr:pos:ref:alt to myvariant.info HGVS notation.

        Handles SNVs (chr1:g.12345A>G), deletions (chr1:g.12345_12347del),
        insertions (chr1:g.12345_12346insACG), and delins/MNVs
        (chr1:g.12345_12347delinsACG).
        """
        parts = re.split(r"[:|\-_]", variant_id, maxsplit=3)
        if len(parts) != 4:
            raise ValueError(f"Invalid variant format: {variant_id}")

        chrom, pos_str, ref, alt = parts
        pos = int(pos_str)

        # normalize chromosome
        chrom_str = chrom if chrom.startswith("chr") else f"chr{chrom}"

        if len(ref) == 1 and len(alt) == 1:
            # SNV
            return f"{chrom_str}:g.{pos}{ref}>{alt}"
        elif len(alt) == 0 or alt == "-":
            # pure deletion (no alt allele)
            if len(ref) == 1:
                return f"{chrom_str}:g.{pos}del"
            else:
                return f"{chrom_str}:g.{pos}_{pos + len(ref) - 1}del"
        elif len(ref) == 0 or ref == "-":
            # pure insertion (no ref allele)
            return f"{chrom_str}:g.{pos}_{pos + 1}ins{alt}"
        elif len(ref) > len(alt) and alt == ref[: len(alt)]:
            # deletion (ref starts with alt, remaining bases are deleted)
            del_start = pos + len(alt)
            del_end = pos + len(ref) - 1
            if del_start == del_end:
                return f"{chrom_str}:g.{del_start}del"
            else:
                return f"{chrom_str}:g.{del_start}_{del_end}del"
        elif len(alt) > len(ref) and alt[: len(ref)] == ref:
            # insertion (alt starts with ref, remaining bases are inserted)
            ins_after = pos + len(ref) - 1
            return f"{chrom_str}:g.{ins_after}_{ins_after + 1}ins{alt[len(ref) :]}"
        else:
            # MNV or complex substitution → delins
            if len(ref) == 1:
                return f"{chrom_str}:g.{pos}delins{alt}"
            else:
                return f"{chrom_str}:g.{pos}_{pos + len(ref) - 1}delins{alt}"

    @staticmethod
    def _flatten_myvariant_result(data: dict[str, Any]) -> dict[str, Any]:
        """Extract key clinical/functional fields from a myvariant.info response."""
        result: dict[str, Any] = {}

        # ClinVar
        clinvar = data.get("clinvar")
        if clinvar:
            rcv = clinvar.get("rcv")
            if isinstance(rcv, list):
                significances = list(
                    {r.get("clinical_significance") for r in rcv if r.get("clinical_significance")}
                )
                conditions = list(
                    {
                        r.get("preferred_name") or r.get("conditions", {}).get("name", "")
                        for r in rcv
                        if r.get("preferred_name") or r.get("conditions")
                    }
                )
            elif isinstance(rcv, dict):
                significances = (
                    [rcv.get("clinical_significance")] if rcv.get("clinical_significance") else []
                )
                cond = rcv.get("preferred_name") or (
                    rcv.get("conditions", {}).get("name", "")
                    if isinstance(rcv.get("conditions"), dict)
                    else ""
                )
                conditions = [cond] if cond else []
            else:
                significances = []
                conditions = []

            result["clinvar"] = {
                "clinical_significance": significances,
                "conditions": conditions,
                "review_status": clinvar.get("review", {}).get("review_status")
                if isinstance(clinvar.get("review"), dict)
                else None,
                "variant_id": clinvar.get("variant_id"),
            }

        dbnsfp = data.get("dbnsfp") or {}

        # the hg38 index has no top-level cadd source; dbNSFP carries the score for the
        # protein-altering SNVs it covers
        cadd = data.get("cadd") or dbnsfp.get("cadd")
        if isinstance(cadd, dict):
            result["cadd"] = {
                "phred": cadd.get("phred"),
                "raw_score": cadd.get("rawscore", cadd.get("raw_score")),
                **({"consequence": cadd["consequence"]} if "consequence" in cadd else {}),
            }

        def collapsed(value: Any) -> Any:
            # dbNSFP repeats a value once per transcript
            if isinstance(value, list):
                unique = list(dict.fromkeys(value))
                return unique[0] if len(unique) == 1 else unique
            return value

        preds: dict[str, Any] = {}
        for name, pred_data in (
            *((p, dbnsfp.get(p)) for p in _MYVARIANT_PREDICTORS),
            *(
                (f"polyphen2_{model}", (dbnsfp.get("polyphen2") or {}).get(model))
                for model in ("hdiv", "hvar")
            ),
        ):
            if not isinstance(pred_data, dict):
                continue
            entry = {
                out: collapsed(pred_data[key])
                for key, out in (
                    ("score", "score"),
                    ("pred", "prediction"),
                    ("converted_rankscore", "rankscore"),
                    ("rankscore", "rankscore"),
                )
                if key in pred_data
            }
            if entry:
                preds[name] = entry
        if preds:
            result["functional_predictions"] = preds
        if dbnsfp.get("genename"):
            result["gene"] = collapsed(dbnsfp["genename"])

        # dbSNP
        dbsnp = data.get("dbsnp")
        if dbsnp:
            result["rsid"] = dbsnp.get("rsid")

        return result

    def _build_download_url(self, path: str, params: dict[str, Any] | None = None) -> str:
        """Build a public download URL for a genetics API endpoint."""
        url = f"{self.public_url}{path}"
        query = {"format": "tsv"}
        if params:
            query.update(params)
        return f"{url}?{urlencode(query)}"

    # a region query is unbounded by nature: a wide window can return tens of thousands
    # of rows, which is a table rather than an answer. Cap what goes into the context and
    # leave the full result behind the download URL.
    _REGION_ROW_LIMIT = 500

    def _cap_rows(self, rows: list, limit: int | None = None) -> tuple[list, bool]:
        """Cap inline rows, returning (rows, truncated).

        The cap protects the model's context, not the data — a caller that consumes rows
        programmatically (the SDK) sets `_row_limit = None` to receive the whole result set,
        while the tool surface keeps the default.
        """
        if limit is None:
            limit = self._row_limit
        if limit is None:
            return list(rows), False
        return rows[:limit], len(rows) > limit

    @staticmethod
    def _resources_param(resources: str | None) -> list[str] | None:
        """Split a comma-separated resource string into the repeated query params the API expects."""
        if not resources:
            return None
        return [r.strip() for r in resources.split(",") if r.strip()]

    async def close(self):
        """Close the HTTP clients.

        `client` is read out of the instance dict rather than through the attribute so
        closing an executor that never made an internal call does not build one first.
        """
        client = self.__dict__.get("client")
        if client is not None:
            await client.aclose()
        await self.external_client.aclose()

    # -------------------------------------------------------------------------
    # BigQuery Tools
    # -------------------------------------------------------------------------

    # bounds for values rendered into server-built SQL. The window bound also stops a caller
    # turning a gene-window scan into a whole-genome scan.
    _MAX_SQL_WINDOW = 10_000_000
    _MAX_SQL_LIMIT = 100_000

    @staticmethod
    def _query_metadata(
        payload: dict[str, Any], query_result: dict[str, Any], include: bool
    ) -> dict[str, Any]:
        """Attach the row total and truncation flag of the underlying query, and optionally
        its column names and server cap.

        `total_count` and `truncated` are unconditional: a capped result that does not say
        so is indistinguishable from a complete one, to a model and to an MCP client alike.
        `total_count` is db-api's count for the statement `query_database` sent, whose
        trailing LIMIT is stripped, so it is every matching row rather than the page.

        `results` already carries the names on every row, but an EMPTY result has no row
        to carry them: the SDK builds `pl.DataFrame({c: [] for c in columns})` so a script
        filtering a no-hit gene gets an empty frame rather than ColumnNotFound. `columns`
        is off by default so the model's payload is not padded with it.

        `capped_by_server`/`server_row_cap` travel with `columns` because they are what
        `GeneticsClient._check_truncation` reads to tell db-api's own row cap (raising
        `limit` does nothing) from the LLM-slice cut (raising `limit` is the remedy). Drop
        them here and every typed SDK method that reaches db-api through this helper gets
        the generic "raise `limit`" advice for a ceiling the caller cannot move. Absent
        keys degrade to the generic message, which is what a pre-`max_rows_applied` db-api
        or a non-BigQuery payload produces.
        """
        payload["total_count"] = query_result.get("total_rows", len(query_result.get("rows") or []))
        payload["truncated"] = query_result.get("truncated", False)
        if include:
            payload["columns"] = query_result.get("columns", [])
            payload["capped_by_server"] = query_result.get("capped_by_server", False)
            payload["server_row_cap"] = query_result.get("server_row_cap")
            if query_result.get("column_types"):
                payload["column_types"] = query_result["column_types"]
        return payload

    @staticmethod
    def _positional_rows(
        query_result: dict[str, Any],
    ) -> tuple[list[str], list[Any], dict[str, Any] | None]:
        """Split a db-api query result into column names and positional rows.

        Returns `(columns, rows, error)`; `error` is a ready-to-return failure payload
        when the two disagree, and None otherwise. `zip` truncates silently, so a row
        whose arity disagrees with `columns` must be an error rather than a shifted
        labelling: mislabelled genomic values are worse than no values. A row arriving
        as a dict is the same class of failure — zipping names against dict KEYS would
        produce plausible-looking garbage.
        """
        columns = query_result.get("columns") or []
        rows = query_result.get("rows") or []
        if rows and not columns:
            return (
                columns,
                rows,
                {
                    "success": False,
                    "error": "query result has rows but no column names",
                },
            )
        for row in rows:
            if not isinstance(row, (list, tuple)):
                return (
                    columns,
                    rows,
                    {
                        "success": False,
                        "error": f"query result row is {type(row).__name__}, expected a positional list",
                    },
                )
            if len(row) != len(columns):
                return (
                    columns,
                    rows,
                    {
                        "success": False,
                        "error": (
                            f"query result row has {len(row)} values but "
                            f"{len(columns)} column names"
                        ),
                    },
                )
        return columns, rows, None

    def _bq_gene_payload(
        self,
        gene: str,
        query_result: dict[str, Any],
        filename: str,
        with_metadata: bool,
    ) -> dict[str, Any]:
        """Shape a BigQuery by-gene query result for its two consumers.

        db-api returns rows POSITIONALLY (a list per row, names in a separate `columns`
        key), and the two consumers want opposite things with that:

        - `results` goes to the model, which cannot interpret `["19", 44908822, 12.3]`,
          so rows become dicts. This set is capped, so zipping is cheap.
        - `_download_data` keeps the positional `{columns, rows}` form that
          `_convert_to_tsv` handles directly — the download can carry 100k rows, and
          re-materialising each as a dict only to flatten it back is waste.
        """
        columns, rows, error = self._positional_rows(query_result)
        if error:
            return error
        payload = {
            "success": True,
            "gene": gene,
            "results": [dict(zip(columns, row)) for row in rows],
            "_download_data": {"columns": columns, "rows": rows, "filename": filename},
        }
        return self._query_metadata(payload, query_result, with_metadata)

    @staticmethod
    def _gene_window_cte(gene_literal: str) -> str:
        """CTE resolving a gene symbol to its chromosome and span.

        `gene_literal` must already have come through sql_safety.quote_literal.
        """
        return (
            f"WITH g AS ("
            f"  SELECT chr, MIN(gene_start) AS gstart, MAX(gene_end) AS gend"
            f"  FROM gene_annotations_v WHERE symbol = {gene_literal} GROUP BY chr"
            f") "
        )

    @staticmethod
    def _strip_trailing_limit(sql: str) -> tuple[str, bool]:
        """Strip a trailing LIMIT clause (and optional semicolon) from SQL. Returns (sql, was_stripped)."""
        stripped = re.sub(r"\bLIMIT\s+\d+\s*;?\s*$", "", sql, flags=re.IGNORECASE).strip()
        # also strip a bare trailing semicolon
        stripped = stripped.rstrip(";").rstrip()
        return stripped, stripped != sql.strip().rstrip(";").rstrip()

    async def query_database(
        self,
        sql: str,
        max_rows: int = 1000,
        dry_run: bool = False,
        *,
        strip_limit: bool = True,
    ) -> dict[str, Any]:
        """Execute a SQL query against the genetics BigQuery database.

        `strip_limit` exists for the SDK: the chat tool drops a trailing LIMIT so the
        download link carries the whole result, but a script's `genetics.sql()` has no
        download and runs under db-api's 25 000-row sandbox cap, so a stripped `LIMIT 10`
        over a large view came back flagged truncated and the SDK raised on a query that
        was correctly bounded.
        """
        if not self.bigquery_url:
            return {
                "success": False,
                "error": "BigQuery API URL not configured. Set BIGQUERY_API_URL environment variable.",
            }

        try:
            # strip SQL LIMIT so the download gets the full result set;
            # always fetch up to 100k rows for the download, the LLM
            # result is truncated to max_rows and further by mcp_max_result_size
            download_sql = self._strip_trailing_limit(sql)[0] if strip_limit else sql
            # 100 000 is at or above every reachable db-api `caps.max_rows` (25 000 for a
            # sandbox execution, 100 000 relaxed), and that is what makes the `truncated` bit
            # below mean "the SERVER capped this" rather than "your own max_rows capped this".
            # Lower `fetch_max` past either of those and `capped_by_server` starts going True
            # for a cut the caller's own `max_rows` caused, at which point the SDK tells them
            # "raising `max_rows` does nothing" exactly when raising it is the remedy.
            fetch_max = max(max_rows, 100_000)

            resp = await self.client.post(
                f"{self.bigquery_url}/query",
                json={"sql": download_sql, "max_rows": fetch_max, "dry_run": dry_run},
                timeout=300.0,
            )
            if resp.status_code != 200:
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }

            data = resp.json()
            columns = data.get("columns", [])
            all_rows = data.get("rows", [])

            # download gets all fetched rows
            download_data = (
                {"columns": columns, "rows": all_rows, "filename": "finngenie_results.tsv"}
                if all_rows
                else None
            )

            # LLM gets at most max_rows
            llm_rows = all_rows[:max_rows] if len(all_rows) > max_rows else all_rows

            # db-api cut the result set itself. Its cap is per-credential, not the 100 000 of
            # `fetch_max`: a sandbox execution runs at SANDBOX_MAX_ROWS, a quarter of that. So
            # the flag is named for WHO capped rather than for a number that is wrong for the
            # caller that matters, and `server_row_cap` carries the number db-api actually
            # applied (absent on a db-api that predates the field).
            capped_by_server = data.get("truncated", False)
            result: dict[str, Any] = {
                "success": True,
                "sql": sql,
                "columns": columns,
                "rows": llm_rows,
                "total_rows": data.get("total_rows", 0),
                "rows_in_download": len(all_rows),
                "capped_by_server": capped_by_server,
                "server_row_cap": data.get("max_rows_applied"),
                "bytes_processed": data.get("bytes_processed", 0),
                # two different cuts: the LLM slice (raise `max_rows`) and db-api's own row cap
                # (raising `max_rows` past it does nothing). `capped_by_server` is what tells
                # them apart downstream — see GeneticsClient._check_truncation.
                "truncated": len(all_rows) > max_rows or capped_by_server,
            }
            if download_data:
                result["_download_data"] = download_data
            # only for the SDK, like `column_names`: the model has no use for it
            if self._expose_columns and data.get("column_types"):
                result["column_types"] = data["column_types"]

            return result
        except Exception as e:
            logger.error(f"Error in query_database: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_database_schema(self, table: str | None = None) -> dict[str, Any]:
        """Get schema information for the BigQuery tables."""
        if not self.bigquery_url:
            return {
                "success": False,
                "error": "BigQuery API URL not configured. Set BIGQUERY_API_URL environment variable.",
            }

        try:
            params = {}
            if table:
                params["table"] = table
            resp = await self.client.get(f"{self.bigquery_url}/schema", params=params)
            if resp.status_code == 200:
                return {"success": True, "schema": resp.json()}
            if resp.headers.get(_UNREACHABLE_HEADER):
                return {"success": False, "error": UPSTREAM_UNREACHABLE_MSG, "unreachable": True}
            return {
                "success": False,
                "error": f"HTTP {resp.status_code}: {resp.text}",
            }
        except Exception as e:
            logger.error(f"Error in get_database_schema: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # Search Tools
    # -------------------------------------------------------------------------

    async def search_phenotypes(
        self, query: str, limit: int = 100, resource: str | None = None
    ) -> dict[str, Any]:
        """Search phenotypes via autocomplete endpoint. Supports comma-separated trait names.

        `resource` restricts the hits to one resource; it is also the only way to search an
        on_request resource (a sandbox custom GWAS release), which the index leaves out of
        every search that does not name it.
        """
        normalized_query = ",".join(term.strip() for term in query.split(","))
        params: dict[str, Any] = {
            "q": normalized_query,
            "types": "phenotypes",
            "limit": limit,
            "format": "json",
        }
        if resource:
            params["resources"] = resource
        resp = await self.client.get(f"{self.base_url}/v1/search", params=params)
        if resp.status_code == 200:
            return {
                "success": True,
                **self._columns_meta(resp),
                "results": _without_ranking_fields(resp.json()),
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def search_genes(self, query: str, limit: int = 10) -> dict[str, Any]:
        """Search genes via autocomplete endpoint. Supports comma-separated gene names."""
        normalized_query = ",".join(term.strip() for term in query.split(","))
        resp = await self.client.get(
            f"{self.base_url}/v1/search",
            params={"q": normalized_query, "types": "genes", "limit": limit, "format": "json"},
        )
        if resp.status_code == 200:
            return {"success": True, **self._columns_meta(resp), "results": resp.json()}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def lookup_variants_by_rsid(self, rsids: str) -> dict[str, Any]:
        """Convert rsIDs to variant IDs (chr:pos:ref:alt format)."""
        if not rsids or not rsids.strip():
            return {"success": False, "error": "No rsIDs provided"}

        normalized_rsids = ",".join(term.strip() for term in rsids.split(","))
        resp = await self.client.get(
            f"{self.base_url}/v1/rsid/variants",
            params={"rsids": normalized_rsids},
        )
        if resp.status_code == 200:
            return {"success": True, "variants": resp.json()}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def lookup_phenotype_names(self, codes: list[str]) -> dict[str, Any]:
        """Batch lookup phenotype codes to names."""
        if not codes:
            return {"success": False, "error": "No phenotype codes provided"}

        resp = await self.client.get(
            f"{self.base_url}/v1/trait_name_mapping", params={"format": "json"}
        )
        if resp.status_code == 200:
            full_mapping = resp.json()
            result = {code: full_mapping.get(code, f"Unknown: {code}") for code in codes}
            return {"success": True, "names": result}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    # -------------------------------------------------------------------------
    # Credible Sets Tools
    # -------------------------------------------------------------------------

    async def get_credible_sets_by_gene(
        self,
        gene: str,
        window: int = 500000,
        resource: str | None = None,
        data_types: str | None = None,
        summarize: bool = True,
    ) -> dict[str, Any]:
        """Get credible sets for a gene region."""
        try:
            params: dict[str, Any] = {"window": window}
            if resource:
                params["resources"] = resource
            if data_types:
                params["data_types"] = data_types

            dl_params: dict[str, Any] = {"window": window}
            if resource:
                dl_params["resources"] = resource
            if data_types:
                dl_params["data_types"] = data_types
            download_url = self._build_download_url(
                f"/v1/credible_sets_by_gene/{_seg(gene)}", dl_params
            )

            if summarize:
                params["format"] = "tsv"
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_gene/{_seg(gene)}", params=params
                )
                if resp.status_code == 200:
                    summary = self._summarize_credible_sets_simple(resp.text)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "gene": gene,
                        "_download_url": download_url,
                        **summary,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
            else:
                params["format"] = "json"
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_gene/{_seg(gene)}", params=params
                )
                if resp.status_code == 200:
                    results = resp.json()
                    results = self._prioritize_variants(results)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "gene": gene,
                        "total_count": len(results),
                        "results": results,
                        "_download_url": download_url,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
        except Exception as e:
            logger.error(
                f"Error in get_credible_sets_by_gene({gene}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_sets_by_variant(
        self,
        variant: str,
        resource: str | None = None,
        data_types: str | None = None,
        summarize: bool = True,
    ) -> dict[str, Any]:
        """Get credible sets containing a specific variant."""
        try:
            params: dict[str, Any] = {}
            if resource:
                params["resources"] = resource
            if data_types:
                params["data_types"] = data_types

            dl_params = {k: v for k, v in params.items()}
            download_url = self._build_download_url(
                f"/v1/credible_sets_by_variant/{_seg(variant)}", dl_params
            )

            if summarize:
                params["format"] = "tsv"
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_variant/{_seg(variant)}",
                    params=params,
                )
                if resp.status_code == 200:
                    summary = self._summarize_credible_sets_simple(resp.text)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "variant": variant,
                        "_download_url": download_url,
                        **summary,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
            else:
                params["format"] = "json"
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_variant/{_seg(variant)}",
                    params=params,
                )
                if resp.status_code == 200:
                    results = resp.json()
                    results = self._prioritize_variants(results)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "variant": variant,
                        "total_count": len(results),
                        "results": results,
                        "_download_url": download_url,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
        except Exception as e:
            logger.error(
                f"Error in get_credible_sets_by_variant({variant}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_sets_by_region(
        self,
        region: str,
        resource: str | None = None,
        coding_only: bool = False,
        summarize: bool = True,
    ) -> dict[str, Any]:
        """Get credible sets overlapping a genomic region across resources."""
        try:
            params: dict[str, Any] = {}
            rlist = self._resources_param(resource)
            if rlist:
                params["resources"] = rlist
            if coding_only:
                params["coding_only"] = "true"

            download_url = self._build_download_url(
                f"/v1/credible_sets_by_region/{region}", dict(params)
            )
            url = f"{self.base_url}/v1/credible_sets_by_region/{_seg(region)}"

            if summarize:
                params["format"] = "tsv"
                resp = await self.client.get(url, params=params, timeout=300.0)
                if resp.status_code == 200:
                    summary = self._summarize_credible_sets_simple(resp.text)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "region": region,
                        "_download_url": download_url,
                        **summary,
                    }
                return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

            params["format"] = "json"
            resp = await self.client.get(url, params=params, timeout=300.0)
            if resp.status_code == 200:
                results = self._prioritize_variants(resp.json())
                rows, truncated = self._cap_rows(results)
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "region": region,
                    "total_count": len(results),
                    "truncated": truncated,
                    "results": rows,
                    "_download_url": download_url,
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_credible_sets_by_region({region}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_sets_by_phenotype(
        self,
        phenotype: str,
        resource: str = "finngen",
        summarize: bool = True,
    ) -> dict[str, Any]:
        """Get credible sets for a phenotype."""
        try:
            download_url = self._build_download_url(
                f"/v1/credible_sets_by_phenotype/{resource}/{phenotype}"
            )

            if summarize:
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_phenotype/{_seg(resource)}/{_seg(phenotype)}",
                    params={"format": "tsv"},
                )
                if resp.status_code == 200:
                    summary = self._summarize_credible_sets_trait(resp.text)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "phenotype": phenotype,
                        "_download_url": download_url,
                        **summary,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
            else:
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_phenotype/{_seg(resource)}/{_seg(phenotype)}",
                    params={"format": "json"},
                )
                if resp.status_code == 200:
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "phenotype": phenotype,
                        "results": resp.json(),
                        "_download_url": download_url,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
        except Exception as e:
            logger.error(
                f"Error in get_credible_sets_by_phenotype({phenotype}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_set_leads_by_phenotype(
        self, phenotype: str, resource: str = "finngen"
    ) -> dict[str, Any]:
        """Get one lead variant per credible set for a phenotype."""
        try:
            download_url = self._build_download_url(
                f"/v1/credible_sets_by_phenotype_leads/{resource}/{phenotype}"
            )
            resp = await self.client.get(
                f"{self.base_url}/v1/credible_sets_by_phenotype_leads/{_seg(resource)}/{_seg(phenotype)}",
                params={"format": "json"},
                timeout=300.0,
            )
            if resp.status_code == 200:
                results = resp.json()
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "phenotype": phenotype,
                    "resource": resource,
                    "count": len(results),
                    "results": results,
                    "_download_url": download_url,
                }
            if resp.status_code == 404:
                return {
                    "success": False,
                    "error": f"Not found: phenotype '{phenotype}' in resource '{resource}'",
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_credible_set_leads_by_phenotype({resource}, {phenotype}): "
                f"{e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_set_by_id(
        self,
        resource: str,
        phenotype: str,
        credible_set_id: str,
    ) -> dict[str, Any]:
        """Get all variants in a specific credible set."""
        try:
            encoded_cs_id = quote(credible_set_id, safe="")
            download_url = self._build_download_url(
                f"/v1/credible_sets_by_id/{resource}/{phenotype}/{encoded_cs_id}"
            )
            resp = await self.client.get(
                f"{self.base_url}/v1/credible_sets_by_id/{_seg(resource)}/{_seg(phenotype)}/{encoded_cs_id}",
                params={"format": "json"},
            )
            if resp.status_code == 200:
                variants = resp.json()
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "resource": resource,
                    "phenotype": phenotype,
                    "credible_set_id": credible_set_id,
                    "n_variants": len(variants),
                    "variants": variants,
                    "_download_url": download_url,
                }
            return {
                "success": False,
                "error": f"HTTP {resp.status_code}: {resp.text}",
            }
        except Exception as e:
            logger.error(
                f"Error in get_credible_set_by_id({credible_set_id}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_sets_by_qtl_gene(
        self,
        gene: str,
        data_types: str | None = None,
        resource: str | None = None,
        summarize: bool = True,
    ) -> dict[str, Any]:
        """Get QTL credible sets where gene is the molecular trait.

        Defaults to the credible set-level summary, matching the sibling credible-set tools:
        the variant-level result for a well-studied gene exceeds the tool-result size cap by
        more than an order of magnitude and gets truncated to a positional prefix.
        """
        try:
            params: dict[str, Any] = {}
            if data_types:
                params["data_types"] = data_types
            if resource:
                params["resources"] = resource

            dl_params = {k: v for k, v in params.items()}
            download_url = self._build_download_url(
                f"/v1/credible_sets_by_qtl_gene/{_seg(gene)}", dl_params
            )

            if summarize:
                params["format"] = "tsv"
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_qtl_gene/{_seg(gene)}",
                    params=params,
                )
                if resp.status_code == 200:
                    summary = self._summarize_credible_sets_simple(resp.text)
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "gene": gene,
                        "_download_url": download_url,
                        **summary,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
            else:
                params["format"] = "json"
                resp = await self.client.get(
                    f"{self.base_url}/v1/credible_sets_by_qtl_gene/{_seg(gene)}",
                    params=params,
                )
                if resp.status_code == 200:
                    return {
                        "success": True,
                        **self._columns_meta(resp),
                        "gene": gene,
                        "results": resp.json(),
                        "_download_url": download_url,
                    }
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }
        except Exception as e:
            logger.error(
                f"Error in get_credible_sets_by_qtl_gene({gene}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # Gene Data Tools
    # -------------------------------------------------------------------------

    async def _get_expression_resources(self) -> list[str]:
        """Fetch (and cache) the full set of expression resources the API serves.

        Used to distinguish "gene not covered by a resource" from "resource
        unavailable" in get_gene_expression. Returns [] on failure so the caller
        degrades gracefully (it just omits the coverage annotation)."""
        if self._expression_resources is None:
            try:
                resp = await self.client.get(f"{self.base_url}/v1/resources")
                resp.raise_for_status()
                self._expression_resources = [
                    e["resource"] for e in resp.json().get("expression", [])
                ]
            except Exception:
                self._expression_resources = []
        return self._expression_resources

    async def get_gene_expression(self, gene: str) -> dict[str, Any]:
        """Get tissue expression for a gene."""
        resp = await self.client.get(
            f"{self.base_url}/v1/expression_by_gene/{_seg(gene)}", params={"format": "json"}
        )
        if resp.status_code == 200:
            results = resp.json()
            out: dict[str, Any] = {
                "success": True,
                **self._columns_meta(resp),
                "gene": gene,
                "results": results,
                "_download_data": {"results": results, "filename": f"{gene}_expression.tsv"},
            }
            # Annotate which expression resources returned no rows for this gene, so a
            # zero-coverage resource (e.g. HPA lacks IHC data for many genes) is not
            # mistaken for the resource being unavailable. The endpoint merges all
            # resources and silently omits those with no matching rows.
            expected = await self._get_expression_resources()
            if expected:
                returned = {r.get("resource") for r in results}
                no_data = sorted(r for r in expected if r not in returned)
                if no_data:
                    out["resources_with_no_data"] = no_data
            return out
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_cell_type_expression(
        self, gene: str, level: str = "summary", include_low_support: bool = False
    ) -> dict[str, Any]:
        """Single-cell expression by cell type for one or more genes.

        results-api marks thinly supported summary rows `low_support` (the rule and its
        thresholds are its own); they are left out here unless asked for, and counted.
        """
        if level not in CELL_TYPE_EXPRESSION_LEVELS:
            return {
                "success": False,
                "error": f"level must be one of {', '.join(CELL_TYPE_EXPRESSION_LEVELS)}, got {level!r}",
            }
        genes = ",".join(_unversioned_ensg(g.strip()) for g in gene.split(",") if g.strip())
        resp = await self.client.get(
            f"{self.base_url}/v1/cell_type_expression/{_seg(genes)}",
            params={"level": level, "format": "json"},
        )
        if resp.status_code == 200:
            results = resp.json()
            hidden = {}
            if level == "summary" and not include_low_support:
                kept = [r for r in results if r.get("low_support") is not True]
                hidden = {"low_support_rows_hidden": len(results) - len(kept)}
                results = kept
            return {
                "success": True,
                **self._columns_meta(resp),
                "gene": genes,
                "level": level,
                "release": resp.headers.get("X-Dataset-Version"),
                **hidden,
                "results": results,
                "_download_data": {
                    "results": results,
                    "filename": f"{genes}_cell_type_expression_{level}.tsv",
                },
            }
        # results-api answers 404 for an unknown gene too; a deployment with no cell-type data
        # registers no route at all, so its 404 is FastAPI's own, and only that is a statement
        # about the deployment ("not configured" is what older servers answered)
        if resp.status_code == 404 and (
            "not configured" in resp.text or _detail(resp) == "Not Found"
        ):
            return {
                "success": False,
                "error_code": "not_available",
                "error": "Single-cell cell-type expression is not available on this deployment.",
            }
        if resp.status_code == 503:
            return {
                "success": False,
                "error_code": "release_not_loaded",
                "error": (
                    "Single-cell cell-type expression is temporarily unavailable: the server "
                    "has not loaded its data release yet. Try again in a few minutes."
                ),
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_asm_qtl_by_variant(
        self, variant: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get ASM-QTL data for a variant via the sumstats endpoint."""
        phenotypes = "CpG,MDS"
        if resources:
            # map resource names to phenotype codes
            pheno_map = {"decode_cpg": "CpG", "decode_mds": "MDS"}
            phenotypes = ",".join(pheno_map.get(r.strip(), r.strip()) for r in resources.split(","))
        params: dict[str, Any] = {
            "variants": variant,
            "phenotypes": phenotypes,
            "format": "json",
        }
        resp = await self.client.get(
            f"{self.base_url}/v1/summary_stats/decode/asmqtl", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "variant": variant,
                "results": results,
                "_download_data": {"results": results, "filename": f"{variant}_asm_qtl.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_asm_qtl_by_gene(
        self,
        gene: str,
        resources: str | None = None,
        window: int = 500000,
        limit: int = 500,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get ASM-QTL data for variants near a gene via BigQuery.

        Selects variants by genomic coordinates (gene body ± window) rather than
        by `gene_most_severe`: most-severe-consequence attribution is unreliable
        for regulatory variants and misses signals that sit near — but not inside —
        the gene. Gene coordinates come from `gene_annotations_v`.
        """
        try:
            gene = normalize_literal(gene, name="gene")
            gene_lit = quote_literal(gene, name="gene")
            window_sql = sql_int(window, name="window", minimum=0, maximum=self._MAX_SQL_WINDOW)
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
            # Re-parsing the SQL token is safe only while the floor stays >= 0: sql_int
            # parenthesises negatives, and int("(-5)") raises a plain ValueError that the
            # `except SqlValueError` below does not catch, so the tool would raise instead
            # of returning an error dict. Four sibling tools repeat this exact pair
            # (get_open_chromatin/variant_effect/mpra/mpra_pip_concordance_by_gene).
            limit = int(limit_sql)
            dataset_filter = ""
            if resources:
                ds_map = {"decode_cpg": "deCODE_asmQTL_CpG", "decode_mds": "deCODE_asmQTL_MDS"}
                datasets = [ds_map.get(r.strip(), r.strip()) for r in resources.split(",")]
                quoted = quote_literal_list(datasets, name="resources")
                dataset_filter = f" AND a.dataset IN ({quoted})"
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"{self._gene_window_cte(gene_lit)}"
            f"SELECT a.* FROM asm_qtl_v a "
            f"JOIN g ON CAST(a.chr AS STRING) = CAST(g.chr AS STRING) "
            f"AND a.pos BETWEEN g.gstart - {window_sql} AND g.gend + {window_sql} "
            f"WHERE TRUE{dataset_filter} "
            f"ORDER BY a.mlog10p DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=limit)
        if result.get("success"):
            return self._bq_gene_payload(gene, result, f"{gene}_asm_qtl.tsv", with_metadata)
        return result

    async def get_open_chromatin_by_variant(
        self, variant: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get open-chromatin atlas peaks overlapping a variant position via the results-api."""
        params: dict[str, Any] = {"format": "json"}
        if resources:
            # list value -> repeated query params, which the API's list[str] Query expects
            params["resources"] = [r.strip() for r in resources.split(",")]
        resp = await self.client.get(
            f"{self.base_url}/v1/open_chromatin/variant/{_seg(variant)}", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "variant": variant,
                "results": results,
                "_download_data": {"results": results, "filename": f"{variant}_open_chromatin.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_open_chromatin_by_region(
        self, chrom: str, start: int, end: int, resources: str | None = None
    ) -> dict[str, Any]:
        """Get open-chromatin atlas peaks overlapping a genomic region via the results-api."""
        params: dict[str, Any] = {"format": "json"}
        if resources:
            params["resources"] = [r.strip() for r in resources.split(",")]
        resp = await self.client.get(
            f"{self.base_url}/v1/open_chromatin/region/{_seg(chrom)}/{_seg(start)}/{_seg(end)}",
            params=params,
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "region": f"{chrom}:{start}-{end}",
                "results": results,
                "_download_data": {
                    "results": results,
                    "filename": f"{chrom}_{start}_{end}_open_chromatin.tsv",
                },
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_open_chromatin_by_peak(
        self, peak_id: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get an open-chromatin atlas peak by its peak id via the results-api."""
        params: dict[str, Any] = {"format": "json"}
        rlist = self._resources_param(resources)
        if rlist:
            params["resources"] = rlist
        resp = await self.client.get(
            f"{self.base_url}/v1/open_chromatin/peak/{_seg(peak_id)}", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "peak_id": peak_id,
                "count": len(results),
                "results": results,
                "_download_data": {"results": results, "filename": f"{peak_id}_open_chromatin.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_peak_to_genes(
        self, peak_id: str, resources: str | None = None, gencode_version: str | None = None
    ) -> dict[str, Any]:
        """Get the genes an Open4Gene chromatin peak is linked to."""
        params: dict[str, Any] = {"format": "json"}
        rlist = self._resources_param(resources)
        if rlist:
            params["resources"] = rlist
        if gencode_version:
            params["gencode_version"] = gencode_version
        resp = await self.client.get(
            f"{self.base_url}/v1/peak_to_genes/{_seg(peak_id)}", params=params, timeout=300.0
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "peak_id": peak_id,
                "count": len(results),
                "results": results,
                "_download_data": {"results": results, "filename": f"{peak_id}_peak_to_genes.tsv"},
            }
        if resp.status_code == 404:
            return {"success": False, "error": f"Not found: peak '{peak_id}'"}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_gene_to_peaks(
        self, gene: str, resources: str | None = None, gencode_version: str | None = None
    ) -> dict[str, Any]:
        """Get the Open4Gene chromatin peaks linked to a gene, per cell type."""
        params: dict[str, Any] = {"format": "json"}
        rlist = self._resources_param(resources)
        if rlist:
            params["resources"] = rlist
        if gencode_version:
            params["gencode_version"] = gencode_version
        resp = await self.client.get(
            f"{self.base_url}/v1/gene_to_peaks/{_seg(gene)}", params=params, timeout=300.0
        )
        if resp.status_code == 200:
            results = resp.json()
            rows, truncated = self._cap_rows(results)
            return {
                "success": True,
                **self._columns_meta(resp),
                "gene": gene,
                "total_count": len(results),
                "truncated": truncated,
                "results": rows,
                "_download_data": {"results": results, "filename": f"{gene}_gene_to_peaks.tsv"},
            }
        if resp.status_code == 404:
            return {"success": False, "error": f"Not found: gene '{gene}'"}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_open_chromatin_by_gene(
        self,
        gene: str,
        resources: str | None = None,
        window: int = 500000,
        limit: int = 500,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get open-chromatin atlas peaks near a gene via BigQuery.

        The results-api has no open_chromatin by-gene endpoint, so peaks are selected by
        genomic coordinates (gene body ± window) against `open_chromatin_v` — region overlap,
        not `gene_most_severe` attribution, so nearby regulatory/enhancer peaks are not missed.
        Gene coordinates come from `gene_annotations_v`; resources are filtered on the view's
        derived `resource` column.
        """
        try:
            gene = normalize_literal(gene, name="gene")
            gene_lit = quote_literal(gene, name="gene")
            window_sql = sql_int(window, name="window", minimum=0, maximum=self._MAX_SQL_WINDOW)
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
            limit = int(limit_sql)
            resource_filter = ""
            if resources:
                rlist = [r.strip() for r in resources.split(",")]
                quoted = quote_literal_list(rlist, name="resources")
                resource_filter = f" AND a.resource IN ({quoted})"
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"{self._gene_window_cte(gene_lit)}"
            f"SELECT a.* FROM open_chromatin_v a "
            f"JOIN g ON CAST(a.chr AS STRING) = CAST(g.chr AS STRING) "
            f"AND a.peak_start <= g.gend + {window_sql} AND a.peak_end >= g.gstart - {window_sql} "
            f"WHERE TRUE{resource_filter} "
            f"ORDER BY a.tissue, a.cell_type, a.peak_start LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=limit)
        if result.get("success"):
            return self._bq_gene_payload(gene, result, f"{gene}_open_chromatin.tsv", with_metadata)
        return result

    # -------------------------------------------------------------------------
    # ENCODE regulatory hub (ccre_v, ccre_gene_links_v, tf_motif_sites_v)
    # -------------------------------------------------------------------------

    # cCREs are at most 350 bp wide and motif sites tens of bp, so a clustering-key bound of
    # that width around the position loses nothing and keeps the read to a few blocks
    _CCRE_MAX_WIDTH = 350
    _MOTIF_SITE_MAX_WIDTH = 100
    _ENCODE_MAX_PADDING = 1000
    # chr1, the longest GRCh38 chromosome: a larger position cannot be on any of them
    _GRCH38_MAX_POSITION = 248_956_422
    # the highest stored motif score (measured on chr21); a floor above it could only ever
    # return nothing
    _MOTIF_MAX_SCORE = 1000
    _ENCODE_TOP_TERMS = 3
    _ENCODE_TOP_ACTIVITY = 5

    @staticmethod
    def _encode_chr_pos(
        variant: str | None, chrom: str | int | None, position: int | None
    ) -> tuple[int, int]:
        """Resolve the variant (or chrom + position) to the integer chr and 1-based position.

        The ENCODE tables are partitioned on an INT64 chr, and an unpruned scan of the link
        table reads every chromosome's biosamples array, so the chromosome must reach the SQL
        as a validated integer literal rather than as a join or a cast.
        """
        if variant:
            parts = re.split(r"[:_-]", str(variant).strip())
            if len(parts) not in (2, 4):
                raise SqlValueError(
                    f"invalid variant: {variant!r}. Expected chr:pos:ref:alt (e.g. 21:44057219:G:A)"
                )
            chrom, position = parts[0], parts[1]
        if chrom is None or position is None:
            raise SqlValueError("give either variant (chr:pos:ref:alt) or chrom and position")
        text = str(chrom).strip().upper().removeprefix("CHR")
        text = {"X": "23", "Y": "24"}.get(text, text)
        # isdecimal, not isdigit: '²' is a digit that int() refuses
        if not text.isdecimal() or not 1 <= int(text) <= 24:
            raise SqlValueError(f"invalid chromosome: {chrom!r}. Use 1-22, X (23) or Y (24)")
        try:
            pos = int(str(position).strip())
        except ValueError:
            raise SqlValueError(f"invalid position: {position!r}") from None
        if not 1 <= pos <= ToolExecutor._GRCH38_MAX_POSITION:
            raise SqlValueError(
                f"position must be between 1 and {ToolExecutor._GRCH38_MAX_POSITION} "
                f"(the longest GRCh38 chromosome), got {pos}"
            )
        return int(text), pos

    @staticmethod
    def _encode_text_literal(value: str, *, name: str) -> str:
        """Quote a biosample term or organ, which may contain spaces, for an exact match.

        quote_literal's allow-list has no space, and ENCODE terms do ('thoracic aorta'), so
        this borrows the LIKE pattern's allow-list and drops the wildcards it adds. Real
        terms also carry an apostrophe ("Peyer's patch"), which is the one character added:
        it is backslash-escaped, and backslash stays outside the allow-list, so an accepted
        value cannot turn the escape into a closing quote. The allow-list sees the value twice:
        with each apostrophe as an allowed placeholder, so the length cap and the whitespace
        check (a newline inside the literal leaves it unclosed) cover the characters beside
        it, and without them, so a value of apostrophes alone is refused.
        """
        if not isinstance(value, str):
            raise SqlValueError(f"{name} must be a string, got {type(value).__name__}")
        text = value.strip()
        try:
            for probe in (text.replace("'", "_"), text.replace("'", "")):
                quote_like_pattern(probe, name=name)
        except SqlValueError:
            raise SqlValueError(
                f"invalid {name}: {value!r}. Only letters, digits, spaces, apostrophes and "
                f"_ . , ( ) : / + - are allowed (max 128 characters)."
            ) from None
        escaped = text.replace("'", "\\'")
        return f"'{escaped}'"

    def _encode_biosample_filter(self, organ: str | None, biosample: str | None) -> str:
        """`AND ...` predicates on encode_biosamples_v aliased `b`; empty when unfiltered."""
        clauses = ""
        if organ:
            lit = self._encode_text_literal(organ, name="organ")
            clauses += f" AND LOWER({lit}) IN UNNEST(SPLIT(LOWER(IFNULL(b.organ, '')), ';'))"
        if biosample:
            lit = self._encode_text_literal(biosample, name="biosample")
            clauses += f" AND LOWER(b.biosample_term) = LOWER({lit})"
        return clauses

    @staticmethod
    def _encode_json(value: Any) -> list:
        if not value:
            return []
        if isinstance(value, str):
            return json.loads(value)
        return list(value)

    def _encode_rows(self, query_result: dict[str, Any]) -> list[dict[str, Any]] | dict[str, Any]:
        columns, rows, error = self._positional_rows(query_result)
        if error:
            return error
        return [dict(zip(columns, row)) for row in rows]

    def _encode_top_terms_sql(self, source: str, key: str) -> str:
        """Top biosample terms by score per `key` from CTE `source` (key..., biosample_term, score)."""
        return (
            f"SELECT {key}, TO_JSON_STRING(ARRAY_AGG(STRUCT(biosample_term, "
            f"ROUND(score, 3) AS score) ORDER BY score DESC, biosample_term "
            f"LIMIT {self._ENCODE_TOP_TERMS})) AS top_biosamples "
            f"FROM (SELECT {key}, biosample_term, MAX(score) AS score FROM {source} "
            f"GROUP BY {key}, biosample_term) GROUP BY {key}"
        )

    def _encode_variant_sql(
        self,
        chr_lit: int,
        pos: int,
        padding: int,
        bio_filter: str,
        limit: int,
        max_per_element: int,
        min_motif_score: int = 0,
    ) -> dict[str, str]:
        """The three statements behind get_regulatory_elements_by_variant."""
        lo = pos - self._CCRE_MAX_WIDTH - padding
        hi = pos + padding
        # 0-based half-open: a 1-based p is inside when ccre_start < p <= ccre_end, and the
        # padding widens both sides of that; the BETWEEN is the clustering-key bound
        near = (
            f"chr = {chr_lit} AND ccre_start BETWEEN {lo} AND {hi} "
            f"AND ccre_start - {padding} < {pos} AND {pos} <= ccre_end + {padding}"
        )
        top = self._ENCODE_TOP_ACTIVITY
        elements = (
            f"WITH c AS ("
            f"SELECT ccre_id, ccre_start, ccre_end, class, n_tfs, activity, tfs, "
            f"GREATEST(ccre_start + 1 - {pos}, {pos} - ccre_end, 0) AS distance_bp "
            f"FROM ccre_v WHERE {near}), "
            f"a AS (SELECT c.ccre_id, x.biosample_id, x.class AS activity_class, "
            f"b.biosample_term, b.organ "
            f"FROM c, UNNEST(c.activity) x "
            f"JOIN encode_biosamples_v b ON b.biosample_id = x.biosample_id "
            f"WHERE TRUE{bio_filter}), "
            f"n AS (SELECT ccre_id, COUNT(DISTINCT biosample_id) AS n_active "
            f"FROM a GROUP BY ccre_id), "
            f"o AS (SELECT ccre_id, TO_JSON_STRING(ARRAY_AGG(STRUCT(organ, n_biosamples) "
            f"ORDER BY n_biosamples DESC, organ LIMIT {top})) AS top_organs "
            f"FROM (SELECT ccre_id, og AS organ, COUNT(DISTINCT biosample_id) AS n_biosamples "
            f"FROM a, UNNEST(SPLIT(a.organ, ';')) og GROUP BY ccre_id, og) GROUP BY ccre_id), "
            f"t AS (SELECT ccre_id, TO_JSON_STRING(ARRAY_AGG(STRUCT(biosample_term, n_biosamples) "
            f"ORDER BY n_biosamples DESC, biosample_term LIMIT {top})) AS top_biosamples "
            f"FROM (SELECT ccre_id, biosample_term, COUNT(DISTINCT biosample_id) AS n_biosamples "
            f"FROM a GROUP BY ccre_id, biosample_term) GROUP BY ccre_id), "
            f"k AS (SELECT ccre_id, TO_JSON_STRING(ARRAY_AGG(STRUCT(activity_class AS class, "
            f"n_biosamples) ORDER BY n_biosamples DESC, activity_class)) AS activity_classes "
            f"FROM (SELECT ccre_id, activity_class, COUNT(DISTINCT biosample_id) AS n_biosamples "
            f"FROM a GROUP BY ccre_id, activity_class) GROUP BY ccre_id) "
            f"SELECT c.ccre_id, {chr_lit} AS chr, c.ccre_start, c.ccre_end, c.class, "
            f"c.distance_bp, IFNULL(n.n_active, 0) AS n_active_biosamples, "
            f"o.top_organs, t.top_biosamples, k.activity_classes, c.n_tfs, "
            f"TO_JSON_STRING(ARRAY(SELECT AS STRUCT tf, n_biosamples_bound, n_biosamples_tested "
            f"FROM UNNEST(c.tfs) ORDER BY n_biosamples_bound DESC, tf "
            f"LIMIT {max_per_element})) AS tfs "
            f"FROM c LEFT JOIN n USING (ccre_id) LEFT JOIN o USING (ccre_id) "
            f"LEFT JOIN t USING (ccre_id) LEFT JOIN k USING (ccre_id) "
            f"ORDER BY c.distance_bp, c.ccre_start LIMIT {limit}"
        )
        links = (
            f"WITH l AS ("
            f"SELECT ccre_id, symbol, ensembl_gene_id, distance_to_tss, is_self_promoter, "
            f"is_nearest_gene, biosamples FROM ccre_gene_links_v WHERE {near}), "
            f"s AS (SELECT l.ccre_id, l.symbol, x.biosample_id, x.score, b.biosample_term "
            f"FROM l, UNNEST(l.biosamples) x "
            f"JOIN encode_biosamples_v b ON b.biosample_id = x.biosample_id "
            f"WHERE TRUE{bio_filter}), "
            f"agg AS (SELECT ccre_id, symbol, COUNT(DISTINCT biosample_id) AS n_biosamples, "
            f"MAX(score) AS max_score FROM s GROUP BY ccre_id, symbol), "
            f"top AS ({self._encode_top_terms_sql('s', 'ccre_id, symbol')}) "
            f"SELECT l.ccre_id, l.symbol, l.ensembl_gene_id, l.distance_to_tss, "
            f"l.is_self_promoter, l.is_nearest_gene, agg.n_biosamples, "
            f"ROUND(agg.max_score, 3) AS max_score, top.top_biosamples "
            f"FROM l JOIN agg USING (ccre_id, symbol) JOIN top USING (ccre_id, symbol) "
            f"ORDER BY l.ccre_id, l.is_self_promoter, agg.n_biosamples DESC, "
            f"agg.max_score DESC, l.symbol"
        )
        motifs = (
            f"SELECT tf, motif_id, strand, score, site_start, site_end, ccre_id "
            f"FROM tf_motif_sites_v WHERE chr = {chr_lit} "
            f"AND site_start BETWEEN {pos - self._MOTIF_SITE_MAX_WIDTH} AND {pos} "
            f"AND site_start < {pos} AND {pos} <= site_end "
            f"AND score >= {min_motif_score} "
            f"ORDER BY score DESC, tf, motif_id"
        )
        return {"elements": elements, "links": links, "motifs": motifs}

    async def get_regulatory_elements_by_variant(
        self,
        variant: str | None = None,
        chrom: str | None = None,
        position: int | None = None,
        padding: int = 150,
        organ: str | None = None,
        biosample: str | None = None,
        limit: int = 20,
        max_per_element: int = 15,
        min_motif_score: int = 0,
    ) -> dict[str, Any]:
        """ENCODE cCREs at or near a variant, with activity, rE2G links, bound TFs and motifs.

        Three statements run concurrently — one per table — each carrying the chr literal and
        summarising its arrays in SQL, so no biosample array is shipped to Python.
        """
        try:
            chr_lit, pos = self._encode_chr_pos(variant, chrom, position)
            padding = int(
                sql_int(padding, name="padding", minimum=0, maximum=self._ENCODE_MAX_PADDING)
            )
            limit = int(sql_int(limit, name="limit", minimum=1, maximum=100))
            max_per_element = int(
                sql_int(max_per_element, name="max_per_element", minimum=1, maximum=1000)
            )
            min_motif_score = int(
                sql_int(
                    min_motif_score,
                    name="min_motif_score",
                    minimum=0,
                    maximum=self._MOTIF_MAX_SCORE,
                )
            )
            bio_filter = self._encode_biosample_filter(organ, biosample)
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = self._encode_variant_sql(
            chr_lit, pos, padding, bio_filter, limit, max_per_element, min_motif_score
        )
        # only the elements' `truncated` reaches the payload: a cut in the links or motif
        # statements would be silent here and in the SDK. It is not reachable at limit <= 100
        # (chr21: at most 30 links per element and 114 motif sites at one position), but a
        # wider padding or a higher element limit would make it real.
        elements_r, links_r, motifs_r = await asyncio.gather(
            self.query_database(sql["elements"], max_rows=limit),
            self.query_database(sql["links"], max_rows=10_000),
            self.query_database(sql["motifs"], max_rows=1_000),
        )
        for r in (elements_r, links_r, motifs_r):
            if not r.get("success"):
                return r
        elements = self._encode_rows(elements_r)
        links = self._encode_rows(links_r)
        motifs = self._encode_rows(motifs_r)
        for shaped in (elements, links, motifs):
            if isinstance(shaped, dict):
                return shaped

        by_ccre: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for link in links:
            link["top_biosamples"] = self._encode_json(link.get("top_biosamples"))
            by_ccre[link.pop("ccre_id")].append(link)
        for el in elements:
            el["activity"] = {
                "n_active_biosamples": el.pop("n_active_biosamples"),
                "top_organs": self._encode_json(el.pop("top_organs")),
                "top_biosamples": self._encode_json(el.pop("top_biosamples")),
                "classes": self._encode_json(el.pop("activity_classes")),
            }
            el["tfs"] = self._encode_json(el.get("tfs"))
            el["tfs_truncated"] = (el.get("n_tfs") or 0) > len(el["tfs"])
            genes = by_ccre.get(el["ccre_id"], [])
            el["n_linked_genes"] = len(genes)
            el["linked_genes"] = genes[:max_per_element]
            el["linked_genes_truncated"] = len(genes) > max_per_element

        variant_label = variant.strip() if variant else f"{chr_lit}:{pos}"
        return {
            "success": True,
            "variant": variant_label,
            "chr": chr_lit,
            "position": pos,
            "padding": padding,
            "filters": {"organ": organ, "biosample": biosample},
            "min_motif_score": min_motif_score,
            "total_count": elements_r.get("total_rows", len(elements)),
            "truncated": bool(elements_r.get("truncated")),
            "elements": elements,
            "motif_sites": motifs,
        }

    async def get_regulatory_elements_by_gene(
        self,
        gene: str,
        organ: str | None = None,
        biosample: str | None = None,
        exclude_self_promoter: bool = True,
        min_biosamples: int = 1,
        limit: int = 50,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """ENCODE cCREs that rE2G predicts to regulate a gene, with the top biosample terms.

        The gene's chromosome is resolved first, so the link query carries a chr literal: a
        join on the gene table cannot prune the partition. rE2G names some genes by an older
        symbol than gene_annotations_v does, so either side can miss: a symbol only rE2G
        knows resolves its chromosome from the link table itself, and a current symbol with
        no link rows is retried under the symbol rE2G files its Ensembl id under.
        """
        try:
            gene = normalize_literal(gene, name="gene")
            gene_lit = quote_literal(gene, name="gene")
            min_sql = sql_int(min_biosamples, name="min_biosamples", minimum=1, maximum=100_000)
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
            limit = int(limit_sql)
            bio_filter = self._encode_biosample_filter(organ, biosample)
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        gene_r = await self.query_database(
            f"SELECT DISTINCT chr, ensembl_gene_id FROM gene_annotations_v "
            f"WHERE symbol = {gene_lit} ORDER BY chr",
            max_rows=10,
        )
        if not gene_r.get("success"):
            return gene_r
        gene_rows = self._encode_rows(gene_r)
        if isinstance(gene_rows, dict):
            return gene_rows
        chroms = sorted({int(r["chr"]) for r in gene_rows if r.get("chr") is not None})
        # versions are dropped because rE2G stores bare ids; an id of any other shape is
        # skipped rather than refused, since it only feeds the fallback
        ensembl_ids = sorted(
            {
                m.group(1)
                for r in gene_rows
                if (m := re.fullmatch(r"(ENSG\d+)(?:\.\d+)?", str(r.get("ensembl_gene_id") or "")))
            }
        )
        if not chroms:
            # the link table's chr and symbol columns only, so the biosamples array is not
            # read even though no partition can be named yet
            link_chr_r = await self.query_database(
                f"SELECT DISTINCT chr FROM ccre_gene_links_v WHERE symbol = {gene_lit} "
                f"ORDER BY chr",
                max_rows=10,
            )
            if not link_chr_r.get("success"):
                return link_chr_r
            chroms = [int(r[0]) for r in link_chr_r.get("rows") or [] if r and r[0] is not None]
        if not chroms:
            return {
                "success": False,
                "error": f"Not found: gene '{gene}' (use search_genes to resolve an alias)",
            }
        chr_pred = (
            f"chr = {chroms[0]}"
            if len(chroms) == 1
            else f"chr IN ({', '.join(str(c) for c in chroms)})"
        )
        self_promoter = " AND NOT is_self_promoter" if exclude_self_promoter else ""

        def links_sql(symbol_pred: str) -> str:
            return (
                f"WITH l AS ("
                f"SELECT chr, ccre_id, ccre_start, ccre_end, distance_to_tss, is_self_promoter, "
                f"is_nearest_gene, biosamples FROM ccre_gene_links_v "
                f"WHERE {chr_pred} AND {symbol_pred}{self_promoter}), "
                f"s AS (SELECT l.ccre_id, x.biosample_id, x.score, b.biosample_term "
                f"FROM l, UNNEST(l.biosamples) x "
                f"JOIN encode_biosamples_v b ON b.biosample_id = x.biosample_id "
                f"WHERE TRUE{bio_filter}), "
                f"agg AS (SELECT ccre_id, COUNT(DISTINCT biosample_id) AS n_biosamples, "
                f"MAX(score) AS max_score FROM s GROUP BY ccre_id), "
                f"top AS ({self._encode_top_terms_sql('s', 'ccre_id')}), "
                f"c AS (SELECT ccre_id, class FROM ccre_v WHERE {chr_pred}) "
                f"SELECT l.ccre_id, l.chr, l.ccre_start, l.ccre_end, c.class, l.distance_to_tss, "
                f"l.is_self_promoter, l.is_nearest_gene, agg.n_biosamples, "
                f"ROUND(agg.max_score, 3) AS max_score, top.top_biosamples "
                f"FROM l JOIN agg USING (ccre_id) JOIN top USING (ccre_id) "
                f"LEFT JOIN c USING (ccre_id) "
                f"WHERE agg.n_biosamples >= {min_sql} "
                f"ORDER BY agg.n_biosamples DESC, agg.max_score DESC, l.ccre_start "
                f"LIMIT {limit_sql}"
            )

        stored_symbols = [gene]
        result = await self.query_database(links_sql(f"symbol = {gene_lit}"), max_rows=limit)
        if not result.get("success"):
            return result
        if not result.get("rows") and ensembl_ids:
            ids = quote_literal_list(ensembl_ids, name="ensembl_gene_id")
            alt_r = await self.query_database(
                f"SELECT DISTINCT symbol FROM ccre_gene_links_v WHERE {chr_pred} "
                f"AND ensembl_gene_id IN ({ids}) AND symbol != {gene_lit} ORDER BY symbol",
                max_rows=10,
            )
            if not alt_r.get("success"):
                return alt_r
            alt = [r[0] for r in alt_r.get("rows") or [] if r and r[0]]
            if alt:
                stored_symbols = alt
                try:
                    alt_lits = quote_literal_list(alt, name="symbol")
                except SqlValueError as e:
                    return {"success": False, "error": f"link table symbol for {gene}: {e}"}
                result = await self.query_database(
                    links_sql(f"symbol IN ({alt_lits})"), max_rows=limit
                )
                if not result.get("success"):
                    return result
        payload = self._bq_gene_payload(
            gene, result, f"{gene}_regulatory_elements.tsv", with_metadata
        )
        if not payload.get("success"):
            return payload
        for row in payload["results"]:
            row["top_biosamples"] = self._encode_json(row.get("top_biosamples"))
        extra: dict[str, Any] = {}
        if stored_symbols != [gene]:
            extra["re2g_symbol"] = stored_symbols[0] if len(stored_symbols) == 1 else stored_symbols
            extra["note"] = (
                f"rE2G stores these links under {', '.join(stored_symbols)}, its symbol for "
                f"the Ensembl gene {gene} names ({', '.join(ensembl_ids)})"
            )
        return {
            **payload,
            **extra,
            "chr": chroms[0] if len(chroms) == 1 else chroms,
            "filters": {"organ": organ, "biosample": biosample},
            "exclude_self_promoter": exclude_self_promoter,
            "min_biosamples": int(min_sql),
        }

    async def get_variant_effect_by_variant(
        self, variant: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get in-silico predicted variant effect on chromatin accessibility via the results-api.

        Returns per-model (chrombpnet/flare) per-cell-type predicted scores for the variant.
        FLARE scores are pan-context (cell_type may be null); ChromBPNet scores are per context.
        """
        params: dict[str, Any] = {"format": "json"}
        if resources:
            # list value -> repeated query params, which the API's list[str] Query expects
            params["resources"] = [r.strip() for r in resources.split(",")]
        resp = await self.client.get(
            f"{self.base_url}/v1/variant_effect/variant/{_seg(variant)}", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "variant": variant,
                "results": results,
                "_download_data": {"results": results, "filename": f"{variant}_variant_effect.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_variant_effect_by_gene(
        self,
        gene: str,
        resources: str | None = None,
        window: int = 500000,
        limit: int = 500,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get in-silico predicted variant effects on chromatin accessibility near a gene via BigQuery.

        Variants are selected by genomic coordinates (gene body ± window) against
        `variant_effect_v` — the table is variant-indexed (single `pos`), so a point-position
        overlap is used, not `gene_most_severe` attribution, so nearby regulatory variants are
        not missed. Gene coordinates come from `gene_annotations_v`; resources are filtered on
        the view's derived `resource` column. Rows carry per-model (chrombpnet/flare) predicted
        scores so the agent can summarize how strongly and in which cell types accessibility is
        predicted to be affected (FLARE is pan-context, so cell_type may be null).
        """
        try:
            gene = normalize_literal(gene, name="gene")
            gene_lit = quote_literal(gene, name="gene")
            window_sql = sql_int(window, name="window", minimum=0, maximum=self._MAX_SQL_WINDOW)
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
            limit = int(limit_sql)
            resource_filter = ""
            if resources:
                rlist = [r.strip() for r in resources.split(",")]
                quoted = quote_literal_list(rlist, name="resources")
                resource_filter = f" AND a.resource IN ({quoted})"
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"{self._gene_window_cte(gene_lit)}"
            f"SELECT a.* FROM variant_effect_v a "
            f"JOIN g ON CAST(a.chr AS STRING) = CAST(g.chr AS STRING) "
            f"AND a.pos BETWEEN g.gstart - {window_sql} AND g.gend + {window_sql} "
            f"WHERE TRUE{resource_filter} "
            f"ORDER BY a.mlog10p DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=limit)
        if result.get("success"):
            return self._bq_gene_payload(gene, result, f"{gene}_variant_effect.tsv", with_metadata)
        return result

    async def get_mpra_by_variant(
        self, variant: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get measured MPRA cis-regulatory allelic activity for a variant via the results-api.

        Returns LONG rows (one per cell_line, incl. 'meta') with emVar/active/log2Skew/log2FC —
        measured intrinsic allelic activity, distinct from in-silico variant_effect predictions.
        """
        params: dict[str, Any] = {"format": "json"}
        if resources:
            # list value -> repeated query params, which the API's list[str] Query expects
            params["resources"] = [r.strip() for r in resources.split(",")]
        resp = await self.client.get(
            f"{self.base_url}/v1/mpra/variant/{_seg(variant)}", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "variant": variant,
                "results": results,
                "_download_data": {"results": results, "filename": f"{variant}_mpra.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_mpra_by_region(
        self, chrom: str, start: int, end: int, resources: str | None = None
    ) -> dict[str, Any]:
        """Get measured MPRA cis-regulatory allelic activity for variants in a region via the results-api."""
        params: dict[str, Any] = {"format": "json"}
        if resources:
            params["resources"] = [r.strip() for r in resources.split(",")]
        resp = await self.client.get(
            f"{self.base_url}/v1/mpra/region/{_seg(chrom)}/{_seg(start)}/{_seg(end)}", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "region": f"{chrom}:{start}-{end}",
                "results": results,
                "_download_data": {
                    "results": results,
                    "filename": f"{chrom}_{start}_{end}_mpra.tsv",
                },
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_mpra_by_gene(
        self,
        gene: str,
        resources: str | None = None,
        window: int = 500000,
        limit: int = 500,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get measured MPRA cis-regulatory allelic activity near a gene via BigQuery.

        Mirrors get_variant_effect_by_gene: mpra is variant-indexed (single `pos`), so variants
        are selected by coordinate overlap (gene body ± window) against `mpra_v`, not
        `gene_most_severe` attribution, so nearby regulatory variants are not missed. Gene
        coordinates come from `gene_annotations_v`; resources are filtered on the view's derived
        `resource` column. Rows are LONG (one per variant per cell_line, incl. 'meta') carrying
        emVar/active/log2Skew/log2FC so the agent can summarize which variants are functionally
        active and how strongly; ordered by allelic-skew significance.
        """
        try:
            gene = normalize_literal(gene, name="gene")
            gene_lit = quote_literal(gene, name="gene")
            window_sql = sql_int(window, name="window", minimum=0, maximum=self._MAX_SQL_WINDOW)
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
            limit = int(limit_sql)
            resource_filter = ""
            if resources:
                rlist = [r.strip() for r in resources.split(",")]
                quoted = quote_literal_list(rlist, name="resources")
                resource_filter = f" AND a.resource IN ({quoted})"
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"{self._gene_window_cte(gene_lit)}"
            f"SELECT a.* FROM mpra_v a "
            f"JOIN g ON CAST(a.chr AS STRING) = CAST(g.chr AS STRING) "
            f"AND a.pos BETWEEN g.gstart - {window_sql} AND g.gend + {window_sql} "
            f"WHERE TRUE{resource_filter} "
            f"ORDER BY a.log2Skew_mlog10p DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=limit)
        if result.get("success"):
            return self._bq_gene_payload(gene, result, f"{gene}_mpra.tsv", with_metadata)
        return result

    # -------------------------------------------------------------------------
    # HLA Tools
    # -------------------------------------------------------------------------

    # An HLA allele name is gene-stripped and two-field: letters/digits for the locus,
    # '*', then colon-separated numeric fields, optionally with a WHO expression suffix
    # letter (N/L/S/C/A/Q). Anything else is rejected rather than interpolated into SQL.
    _HLA_ALLELE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*\*\d{2,3}(:\d{2,3})+[NLSCAQ]?$")

    async def get_hla_by_phenotype(
        self,
        phenotypes: list[str],
        genes: str | None = None,
        resource: str = "finngen",
    ) -> dict[str, Any]:
        """Get every classical HLA allele association for the given phenotype(s).

        One read returns a trait's whole HLA profile (187 alleles across 10 genes), so
        this is the tool for "what drives the MHC signal for X?". There is no by-variant
        form: an HLA allele has no chr:pos:ref:alt identity. For the reverse question —
        which traits an allele is associated with — use get_hla_by_allele.
        """
        if not phenotypes:
            return {"success": False, "error": "No phenotypes provided"}
        pheno_param = ",".join(p.strip() for p in phenotypes if p.strip())
        if not pheno_param:
            return {"success": False, "error": "No phenotypes provided"}

        params: dict[str, Any] = {"phenotypes": pheno_param, "format": "json"}
        if genes:
            params["genes"] = ",".join(g.strip() for g in genes.split(",") if g.strip())

        try:
            path = f"/v1/hla/{_seg(resource)}"
            resp = await self.client.get(f"{self.base_url}{path}", params=params, timeout=300.0)
            if resp.status_code == 200:
                results = resp.json()
                rows, truncated = self._cap_rows(results)
                download_params = {k: v for k, v in params.items() if k != "format"}
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "resource": resource,
                    "phenotypes": phenotypes,
                    "total_count": len(results),
                    "truncated": truncated,
                    "results": rows,
                    "_download_url": self._build_download_url(path, download_params),
                }
            if resp.status_code in (404, 422):
                return {"success": False, "error": f"{resp.status_code}: {resp.text}"}
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_hla_by_phenotype({phenotypes}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_hla_by_allele(
        self,
        allele: str,
        min_mlogp: float = 7.3,
        min_info: float = 0.5,
        resource: str = "finngen",
        max_rows: int = 200,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get every phenotype an HLA allele is associated with, via BigQuery.

        The per-phenotype files results-api serves cannot answer this — it spans all
        2,808 of them — so it goes through `hla_associations_v`. `min_info` defaults to
        0.5 because rare, badly-imputed alleles produce huge unstable betas that read as
        spectacular associations; pass 0 to see them anyway.
        """
        # the data stores alleles gene-stripped ('B*27:05'), but the conventional written
        # form carries the gene ('HLA-B*27:05') and that is what a user will type, so it
        # is normalized here rather than costing a turn on a rejection
        name = re.sub(r"^HLA-", "", allele.strip(), flags=re.IGNORECASE)
        if not self._HLA_ALLELE_RE.match(name):
            return {
                "success": False,
                "error": f"'{allele}' is not an HLA allele name. Expected a gene-stripped "
                f"two-field name such as 'B*27:05' or 'DQB1*02:01'.",
            }

        try:
            # normalized before quoting so the value echoed back in the payload is the one
            # the allow-list saw — uniformity with the `gene` sites, not a security fix:
            # this resource only lands in a JSON field, never a filename or a header
            resource = normalize_literal(resource, name="resource")
            resource_lit = quote_literal(resource, name="resource")
            limit_sql = sql_int(max_rows, name="max_rows", minimum=1, maximum=self._MAX_SQL_LIMIT)
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        info_filter = f" AND info >= {float(min_info)}" if min_info else ""
        sql = (
            f"SELECT phenotype, gene, allele, mlog10p, pval, beta, se, "
            f"af, af_cases, af_controls, info "
            f"FROM hla_associations_v "
            f"WHERE allele = '{name}' AND resource = {resource_lit} "
            f"AND mlog10p >= {float(min_mlogp)}{info_filter} "
            f"ORDER BY mlog10p DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=max_rows)
        if result.get("success"):
            columns, rows, error = self._positional_rows(result)
            if error:
                return error
            payload = {
                "success": True,
                "allele": name,
                "resource": resource,
                "min_mlogp": min_mlogp,
                "min_info": min_info,
                "count": len(rows),
                # the model cannot tell mlog10p from beta from af in a bare positional
                # list, so it gets named rows; the download keeps the positional form
                # `_convert_to_tsv` handles, whose `results` branch needs dicts
                "results": [dict(zip(columns, row)) for row in rows],
                "_download_data": {
                    "columns": columns,
                    "rows": rows,
                    "filename": f"{name.replace('*', '_').replace(':', '_')}_hla.tsv",
                },
            }
            return self._query_metadata(payload, result, with_metadata)
        return result

    # -------------------------------------------------------------------------
    # rCNV Tools (Collins et al. 2022 dosage sensitivity map)
    # -------------------------------------------------------------------------

    # the published data spells an HPO term id without the colon (HP:0012759 -> HP0012759).
    # Both spellings are accepted from the caller because both are in circulation and a
    # rejection would cost a turn.
    _HPO_ID_RE = re.compile(r"^HP:?(\d{7})$", re.IGNORECASE)
    # matches an id-shaped string that _HPO_ID_RE rejected only on digit count, so a typo
    # like HP:12759 gets a digit-count error instead of falling into the name branch's
    # character-set rejection
    _HPO_ID_LOOSE_RE = re.compile(r"^HP:?\d+$", re.IGNORECASE)

    _DOSAGE_COLUMNS = (
        "symbol, symbol_gencode_v19, ensembl_gene_id, phaplo, ptriplo, "
        "haploinsufficient, triplosensitive"
    )

    _RCNV_COLUMNS = (
        "r.phenotype, p.trait_name, r.cnv_type, r.symbol, r.symbol_gencode_v19, "
        "r.ensembl_gene_id, r.n_nominal_cohorts, r.top_cohort, r.case_freq, "
        "r.control_freq, r.beta, r.beta_lower, r.beta_upper, r.z, r.mlog10p, "
        "r.mlog10_fdr_q, r.mlog10p_secondary, r.phaplo, r.ptriplo, "
        "r.haploinsufficient, r.triplosensitive"
    )

    # the paper's own significance call, both tiers and the secondary-evidence requirement
    # that gates them. Thresholding on either primary statistic alone returns a different
    # gene list than the one Collins et al. published.
    _RCNV_SIGNIFICANT = (
        "(r.mlog10_fdr_q > -LOG10(0.01) OR r.mlog10p > -LOG10(2.90e-6)) "
        "AND (r.n_nominal_cohorts >= 2 OR r.mlog10p_secondary > -LOG10(0.05))"
    )

    async def get_dosage_sensitivity(
        self,
        genes: list[str],
        max_rows: int = 1000,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get pHaplo / pTriplo dosage-sensitivity scores for genes, via BigQuery.

        Matching is case-insensitive across `symbol`, `symbol_gencode_v19` and
        `ensembl_gene_id` in one pass: the scores were published against GENCODE v19, so a
        gene renamed since then is reachable only under its old spelling, and a caller
        holding either name (or the ENSG id) should not have to know which.

        `max_rows` is not on the tool surface: the caller already bounds the work by the
        list it passes, and the view holds one row per gene.
        """
        if not isinstance(genes, (list, tuple)):
            return {
                "success": False,
                "error": "genes must be a list of gene symbols or Ensembl IDs",
            }
        bad = next((g for g in genes if not isinstance(g, str)), None)
        if bad is not None:
            return {"success": False, "error": f"genes must be strings, got {bad!r}"}
        names = [g.strip() for g in genes if g.strip()]
        if not names:
            return {"success": False, "error": "No genes provided"}

        try:
            # the view stores the canonical upper-case spelling; upper-casing both sides is
            # what makes 'shank3' and 'Shank3' hit
            quoted = quote_literal_list([n.upper() for n in names], name="genes")
            limit_sql = sql_int(max_rows, name="max_rows", minimum=1, maximum=self._MAX_SQL_LIMIT)
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"SELECT {self._DOSAGE_COLUMNS} "
            f"FROM dosage_sensitivity_v "
            f"WHERE UPPER(symbol) IN ({quoted}) "
            f"OR UPPER(symbol_gencode_v19) IN ({quoted}) "
            f"OR UPPER(ensembl_gene_id) IN ({quoted}) "
            f"ORDER BY phaplo DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=max_rows)
        if result.get("success"):
            columns, rows, error = self._positional_rows(result)
            if error:
                return error
            payload = {
                "success": True,
                "genes": names,
                "count": len(rows),
                "results": [dict(zip(columns, row)) for row in rows],
                "_download_data": {
                    "columns": columns,
                    "rows": rows,
                    "filename": "dosage_sensitivity.tsv",
                },
            }
            return self._query_metadata(payload, result, with_metadata)
        return result

    async def get_rcnv_associations(
        self,
        gene: str | None = None,
        phenotype: str | None = None,
        cnv_type: str | None = None,
        min_mlog10p: float | None = None,
        max_fdr_q: float | None = None,
        significant_only: bool = False,
        include_no_estimate: bool = False,
        limit: int = 200,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Get rare-CNV gene association statistics, via BigQuery.

        `phenotype` takes an HPO id in either spelling or a substring of the phenotype's
        name: search_phenotypes reads the results-api phenotype index, which does not
        cover a BigQuery-only dataset, so the name search has to happen here against the
        `phenotypes_v` row this query already joins for the display name.

        Rows where the gene was tested but the meta-analysis produced no estimate carry
        NULL in every statistic column (`beta` through `mlog10_fdr_q_secondary`) and are 65% of the view; they are excluded unless
        `include_no_estimate` is set, because a page of NULLs answers nothing.
        """
        if gene is None and phenotype is None:
            return {
                "success": False,
                "error": "Provide at least one of gene= or phenotype=",
            }

        filters: list[str] = []
        try:
            if gene is not None:
                gene = normalize_literal(gene, name="gene")
                gene_lit = quote_literal(gene.upper(), name="gene")
                filters.append(
                    f"(UPPER(r.symbol) = {gene_lit} "
                    f"OR UPPER(r.symbol_gencode_v19) = {gene_lit} "
                    f"OR UPPER(r.ensembl_gene_id) = {gene_lit})"
                )
            if phenotype is not None:
                if not isinstance(phenotype, str) or not phenotype.strip():
                    raise SqlValueError("phenotype must be a non-empty string")
                text = phenotype.strip()
                hpo = self._HPO_ID_RE.match(text)
                if hpo:
                    phenotype = f"HP{hpo.group(1)}"
                    filters.append(f"r.phenotype = '{phenotype}'")
                elif self._HPO_ID_LOOSE_RE.match(text):
                    raise SqlValueError(
                        f"invalid phenotype: {text!r}. An HPO id carries exactly 7 digits "
                        f"(e.g. HP:0001249 or HP0001249)."
                    )
                elif text.upper() == "UNKNOWN":
                    phenotype = "UNKNOWN"
                    filters.append("r.phenotype = 'UNKNOWN'")
                else:
                    phenotype = text
                    # upper-cased after quoting so a rejection echoes what the caller
                    # actually wrote; the quotes and the % wrappers have no case
                    pattern = quote_like_pattern(text, name="phenotype").upper()
                    filters.append(f"UPPER(p.trait_name) LIKE {pattern}")
            if cnv_type is not None:
                if not isinstance(cnv_type, str) or cnv_type.strip().upper() not in ("DEL", "DUP"):
                    raise SqlValueError(f"cnv_type must be 'DEL' or 'DUP', got {cnv_type!r}")
                cnv_type = cnv_type.strip().upper()
                filters.append(f"r.cnv_type = '{cnv_type}'")
            if not include_no_estimate:
                filters.append("r.beta IS NOT NULL")
            if min_mlog10p is not None:
                filters.append(
                    f"r.mlog10p >= {sql_float(min_mlog10p, name='min_mlog10p', minimum=0.0)}"
                )
            if max_fdr_q is not None:
                q = sql_float(max_fdr_q, name="max_fdr_q", minimum=0.0, maximum=1.0)
                if float(max_fdr_q) == 0.0:
                    raise SqlValueError("max_fdr_q must be > 0, got 0")
                filters.append(f"r.mlog10_fdr_q >= -LOG10({q})")
            if significant_only:
                filters.append(f"({self._RCNV_SIGNIFICANT})")
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"SELECT {self._RCNV_COLUMNS} "
            f"FROM rcnv_gene_associations_v r "
            # LEFT, so a phenotype group with no row in phenotypes_v still returns its
            # association rows on the gene and HPO-id paths; the name column is then NULL
            # rather than the rows missing. On the name-search path this join is LEFT in
            # name only: the LIKE filter tests p.trait_name, which is NULL for such a group,
            # so those rows never pass WHERE and the query behaves as an INNER JOIN there.
            f"LEFT JOIN phenotypes_v p "
            f"ON p.dataset = r.dataset AND p.trait_original = r.phenotype "
            f"WHERE {' AND '.join(filters)} "
            f"ORDER BY r.mlog10p DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=limit)
        if result.get("success"):
            columns, rows, error = self._positional_rows(result)
            if error:
                return error
            payload = {
                "success": True,
                "gene": gene,
                "phenotype": phenotype,
                "cnv_type": cnv_type,
                "significant_only": significant_only,
                "count": len(rows),
                "results": [dict(zip(columns, row)) for row in rows],
                "_download_data": {
                    "columns": columns,
                    "rows": rows,
                    "filename": f"{gene}_rcnv.tsv" if gene else "rcnv_associations.tsv",
                },
            }
            return self._query_metadata(payload, result, with_metadata)
        return result

    async def get_mpra_pip_concordance_by_gene(
        self,
        gene: str,
        window: int = 500000,
        resource: str = "finngen",
        min_pip: float = 0.1,
        limit: int = 500,
        with_metadata: bool = False,
    ) -> dict[str, Any]:
        """Cross-reference FinnGen fine-mapped credible-set PIP against MEASURED MPRA emVar calls.

        Serves the regulatory-buffering signal (Kanai et al.): whether high-PIP fine-mapped
        variants near a gene actually show measured cis-regulatory allelic activity in MPRA.
        Joins credible_sets_v (fine-mapped, filtered to `resource`, pip >= min_pip) to the MPRA
        meta row (mpra_v.cell_line='meta') on the shared chr:pos:ref:alt `variant` key — both
        views use the same variant convention (X=23), so the string join is exact. The meta row
        is used for the core call because it carries the cross-cell-line emVar/log2Skew summary.
        Distinct from get_mpra_by_gene, which returns MPRA rows without the PIP cross-reference.

        Equivalent raw BigQuery join a user could run via query_database:

            WITH g AS (
              SELECT chr, MIN(gene_start) AS gstart, MAX(gene_end) AS gend
              FROM gene_annotations_v
              WHERE symbol = 'PCSK9' GROUP BY chr
            )
            SELECT c.variant, c.pip, c.cs_id, c.trait, c.data_type,
                   m.emVar, m.active, m.log2Skew, m.log2Skew_mlog10p, m.log2FC, m.cohort
            FROM credible_sets_v c
            JOIN g ON CAST(c.chr AS STRING) = CAST(g.chr AS STRING)
              AND c.pos BETWEEN g.gstart - 500000 AND g.gend + 500000
            JOIN mpra_v m
              ON m.variant = c.variant AND m.cell_line = 'meta'
            WHERE c.resource = 'finngen' AND c.pip >= 0.1
            ORDER BY m.emVar DESC, c.pip DESC
        """
        try:
            gene = normalize_literal(gene, name="gene")
            gene_lit = quote_literal(gene, name="gene")
            # unlike the HLA site above, nothing reads `resource` after this — the payload comes
            # from _bq_gene_payload(gene, ...) and only `resource_lit` reaches the SQL, and
            # quote_literal normalizes internally — so the rebind is uniformity, not effect.
            resource = normalize_literal(resource, name="resource")
            resource_lit = quote_literal(resource, name="resource")
            window_sql = sql_int(window, name="window", minimum=0, maximum=self._MAX_SQL_WINDOW)
            min_pip_sql = sql_float(min_pip, name="min_pip", minimum=0.0, maximum=1.0)
            limit_sql = sql_int(limit, name="limit", minimum=1, maximum=self._MAX_SQL_LIMIT)
            limit = int(limit_sql)
        except SqlValueError as e:
            return {"success": False, "error": str(e)}

        sql = (
            f"{self._gene_window_cte(gene_lit)}"
            f"SELECT c.variant, c.pip, c.cs_id, c.trait, c.data_type, "
            f"c.mlog10p AS gwas_mlog10p, c.beta, "
            f"m.emVar, m.active, m.log2Skew, m.log2Skew_mlog10p, m.log2FC, m.cohort "
            f"FROM credible_sets_v c "
            f"JOIN g ON CAST(c.chr AS STRING) = CAST(g.chr AS STRING) "
            f"AND c.pos BETWEEN g.gstart - {window_sql} AND g.gend + {window_sql} "
            f"JOIN mpra_v m "
            f"ON m.variant = c.variant AND m.cell_line = 'meta' "
            f"WHERE c.resource = {resource_lit} AND c.pip >= {min_pip_sql} "
            f"ORDER BY m.emVar DESC, c.pip DESC LIMIT {limit_sql}"
        )
        result = await self.query_database(sql, max_rows=limit)
        if result.get("success"):
            return self._bq_gene_payload(
                gene, result, f"{gene}_mpra_pip_concordance.tsv", with_metadata
            )
        return result

    async def get_gene_disease_associations(self, gene: str) -> dict[str, Any]:
        """Get gene-disease associations."""
        resp = await self.client.get(
            f"{self.base_url}/v1/gene_disease/{_seg(gene)}", params={"format": "json"}
        )
        if resp.status_code == 200:
            results = resp.json()
            result: dict[str, Any] = {
                "success": True,
                **self._columns_meta(resp),
                "gene": gene,
                "results": results,
            }
            if results:
                result["_download_data"] = {
                    "results": results,
                    "filename": f"{gene}_disease_associations.tsv",
                }
            return result
        elif resp.status_code == 404:
            # this endpoint expresses "no associations" as a 404, so the schema it
            # advertises rides on the 404 too (genetics-results-suite-8a1)
            return {
                "success": True,
                **self._columns_meta(resp),
                "gene": gene,
                "results": [],
                "message": "No Mendelian disease associations found",
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_exome_results_by_gene(self, gene: str) -> dict[str, Any]:
        """Get exome sequencing results for a gene."""
        resp = await self.client.get(
            f"{self.base_url}/v1/exome_results_by_gene/{_seg(gene)}",
            params={"format": "json"},
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "gene": gene,
                "results": results,
                "_download_data": {"results": results, "filename": f"{gene}_exome_results.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_exome_results_by_variant(
        self, variant: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get exome sequencing results for a single variant across resources."""
        params: dict[str, Any] = {"format": "json"}
        rlist = self._resources_param(resources)
        if rlist:
            params["resources"] = rlist
        resp = await self.client.get(
            f"{self.base_url}/v1/exome_results_by_variant/{_seg(variant)}", params=params
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "variant": variant,
                "count": len(results),
                "results": results,
                "_download_data": {"results": results, "filename": f"{variant}_exome_results.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_exome_results_by_region(
        self, region: str, resources: str | None = None
    ) -> dict[str, Any]:
        """Get exome sequencing results overlapping a genomic region across resources."""
        params: dict[str, Any] = {"format": "json"}
        rlist = self._resources_param(resources)
        if rlist:
            params["resources"] = rlist
        download_url = self._build_download_url(
            f"/v1/exome_results_by_region/{region}",
            {"resources": rlist} if rlist else None,
        )
        resp = await self.client.get(
            f"{self.base_url}/v1/exome_results_by_region/{_seg(region)}",
            params=params,
            timeout=300.0,
        )
        if resp.status_code == 200:
            results = resp.json()
            rows, truncated = self._cap_rows(results)
            return {
                "success": True,
                **self._columns_meta(resp),
                "region": region,
                "total_count": len(results),
                "truncated": truncated,
                "results": rows,
                "_download_url": download_url,
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_exome_results_by_phenotype(self, resource: str, phenotype: str) -> dict[str, Any]:
        """Get individual variant exome results for a specific phenotype."""
        try:
            resp = await self.client.get(
                f"{self.base_url}/v1/exome_results_by_phenotype/{_seg(resource)}/{_seg(phenotype)}",
                params={"format": "json"},
                timeout=300.0,
            )
            if resp.status_code == 200:
                results = resp.json()
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "resource": resource,
                    "phenotype": phenotype,
                    "count": len(results),
                    "results": results,
                    "_download_url": self._build_download_url(
                        f"/v1/exome_results_by_phenotype/{resource}/{phenotype}"
                    ),
                }
            if resp.status_code == 404:
                return {
                    "success": False,
                    "error": f"Not found: phenotype '{phenotype}' in resource '{resource}'",
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_exome_results_by_phenotype({resource}, {phenotype}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # the summary states the threshold beside the count so the model can re-threshold
    _EXOME_WIDE_MLOG10P = 6.0
    _BURDEN_SUMMARY_TOP = 20

    @staticmethod
    def _burden_mlog10p(row: dict[str, Any]) -> float:
        value = row.get("mlog10p_burden")
        return float(value) if isinstance(value, (int, float)) else float("-inf")

    def _summarize_gene_burden(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Summarize one trait's burden rows, which must already be sorted strongest first."""
        threshold = self._EXOME_WIDE_MLOG10P
        by_annotation: dict[str, dict[str, int]] = {}
        significant_genes = set()
        for row in rows:
            counts = by_annotation.setdefault(
                str(row.get("annotation")), {"n_rows": 0, "n_significant": 0}
            )
            counts["n_rows"] += 1
            if self._burden_mlog10p(row) >= threshold:
                counts["n_significant"] += 1
                significant_genes.add(row.get("gene"))
        return {
            "total_count": len(rows),
            "n_genes": len({row.get("gene") for row in rows}),
            "significance_mlog10p": threshold,
            "n_significant_genes": len(significant_genes),
            "by_annotation": by_annotation,
            "top_results": rows[: self._BURDEN_SUMMARY_TOP],
        }

    async def get_gene_based_results_by_phenotype(
        self,
        resource: str,
        phenotype: str,
        genes: str | list[str] | None = None,
        annotation: str | None = None,
        min_mlog10p: float | None = None,
        summarize: bool = True,
    ) -> dict[str, Any]:
        """Get gene burden results for one phenotype, unfiltered by significance.

        One trait is every gene x annotation, tens of thousands of rows, so the whole
        table never goes inline: the default is a summary, `genes` returns just the rows
        asked for (the tested-and-null check), and rows are otherwise capped like the
        region tools. The full table stays behind `_download_url`.
        """
        try:
            resp = await self.client.get(
                f"{self.base_url}/v1/gene_based_results_by_phenotype/{_seg(resource)}/{_seg(phenotype)}",
                params={"format": "json"},
                timeout=300.0,
            )
            if resp.status_code == 200:
                results = resp.json()
                gene_list = (
                    [g.strip() for g in genes.split(",")] if isinstance(genes, str) else genes
                )
                gene_list = [g for g in gene_list or [] if g]
                payload: dict[str, Any] = {
                    "success": True,
                    **self._columns_meta(resp),
                    "resource": resource,
                    "phenotype": phenotype,
                }
                if gene_list:
                    wanted = {g.upper() for g in gene_list}
                    results = [
                        r
                        for r in results
                        if str(r.get("gene")).upper() in wanted
                        or str(r.get("gene_id")).upper() in wanted
                    ]
                    found = {str(r.get(k)).upper() for r in results for k in ("gene", "gene_id")}
                    # a gene with no row was not tested in this trait, which is a different
                    # answer from tested-and-null
                    payload["genes_not_found"] = [g for g in gene_list if g.upper() not in found]
                if annotation:
                    results = [r for r in results if r.get("annotation") == annotation]
                if min_mlog10p is not None:
                    results = [r for r in results if self._burden_mlog10p(r) >= min_mlog10p]
                # strongest first, so a capped result is the top of the ranking
                results.sort(key=self._burden_mlog10p, reverse=True)
                if summarize and not gene_list:
                    payload.update(self._summarize_gene_burden(results))
                else:
                    rows, truncated = self._cap_rows(results)
                    payload.update(
                        {"total_count": len(results), "truncated": truncated, "results": rows}
                    )
                payload["_download_url"] = self._build_download_url(
                    f"/v1/gene_based_results_by_phenotype/{resource}/{phenotype}"
                )
                return payload
            if resp.status_code == 404:
                return {
                    "success": False,
                    "error": f"Not found: phenotype '{phenotype}' in resource '{resource}'",
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_gene_based_results_by_phenotype({resource}, {phenotype}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_gene_based_results(
        self, gene: str, traits: list[str] | None = None
    ) -> dict[str, Any]:
        """Get gene-level burden test results (genebass, BRaVa, IBD, BipEx2, SCHEMA).

        Without `traits` results-api reads the combined per-dataset files, where genebass
        and BRaVa carry only their mlog10p_burden > 4 hits; with them it reads the unfiltered
        per-trait files, so a gene's null result in a named trait comes back as a row.
        """
        import csv
        import io

        params = {"traits": ",".join(traits)} if traits else None
        resp = await self.client.get(f"{self.base_url}/v1/gene_based/{_seg(gene)}", params=params)
        if resp.status_code == 200:
            reader = csv.DictReader(io.StringIO(resp.text), delimiter="\t")
            results = list(reader)
            # this one returns TSV, so its schema is the header line the reader already
            # consumed — `tabix -h` prints it even when no row matched the gene's locus,
            # and it was being dropped on the floor (genetics-results-suite-8a1)
            result: dict[str, Any] = {
                "success": True,
                **self._columns_meta_from(reader.fieldnames),
                "gene": gene,
                "count": len(results),
                "results": results,
            }
            if results:
                result["_download_data"] = {
                    "results": results,
                    "filename": f"{gene}_gene_based_results.tsv",
                }
            return result
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    # -------------------------------------------------------------------------
    # LD Tools (the FinnGen LD server, reached through results-api's proxy)
    # -------------------------------------------------------------------------

    def _parse_variant(self, variant: str) -> tuple[str, int, str, str]:
        """Parse variant ID into components.

        Args:
            variant: Variant ID in chr:pos:ref:alt format

        Returns:
            Tuple of (chromosome, position, ref, alt)

        Raises:
            ValueError: If variant format is invalid
        """
        parts = variant.split(":")
        if len(parts) != 4:
            raise ValueError(f"Invalid variant format: {variant}. Expected chr:pos:ref:alt")
        chr_str, pos_str, ref, alt = parts
        try:
            pos = int(pos_str)
        except ValueError:
            raise ValueError(f"Invalid position in variant: {variant}")
        return chr_str, pos, ref, alt

    async def _ld_request(
        self,
        variant: str,
        *,
        window: int,
        r2_threshold: float,
        panel: str,
        fields: str | list[str] | None = None,
    ):
        """One LD call, through results-api rather than straight to the LD server.

        The redirection is not stylistic. The LD server is on the public internet and the
        sandbox has no DNS and no internet egress — the design of record in
        genetics-results-suite `k8s/network-policies/sandbox-policy.yaml`, load-bearing
        against exfiltration — so `genetics.ld(...)` in a run_analysis script resolved
        nothing and every locuszoom came back uncoloured. results-api is reachable from the
        sandbox and is not itself confined, so it makes the call the script cannot.

        `self.client` and not `external_client`: this is now a results-api request like every
        other, so it carries the same credential and is subject to the same per-execution
        accounting a sandbox caller is already bound by. Nothing here reinterprets the answer
        — results-api passes the upstream's own `ld` entries through, so the two call sites
        below keep the parsing they always had.
        """
        return await self.client.get(
            f"{self.base_url}/v1/ld/{_seg(variant)}",
            params=self._ld_params(
                window=window, r2_threshold=r2_threshold, panel=panel, fields=fields
            ),
            timeout=30.0,
        )

    async def _ld_pair_request(
        self,
        variant: str,
        other: str,
        *,
        r2_threshold: float,
        panel: str,
        fields: str | list[str] | None = None,
    ):
        """One pair through results-api's pair route, same path discipline as _ld_request.

        results-api owns what a pair means per source: on one of its own panels it reads
        both variants' blocks, so an empty answer is "below the panel's floor" with both
        variants present, and a pair further apart than the panel computes is refused
        before any read; on the upstream it is the window query that just reaches the
        other variant. Doing that here would have to know which panel is which.
        """
        return await self.client.get(
            f"{self.base_url}/v1/ld/{_seg(variant)}/{_seg(other)}",
            params=self._ld_params(r2_threshold=r2_threshold, panel=panel, fields=fields),
            timeout=30.0,
        )

    @staticmethod
    def _ld_params(**values: Any) -> dict[str, Any]:
        params = {k: v for k, v in values.items() if k != "fields"}
        fields = _ld_fields_param(values.get("fields"))
        if fields is not None:
            params["fields"] = fields
        return params

    @staticmethod
    def _ld_envelope(data: dict[str, Any]) -> dict[str, Any]:
        """What results-api says about the source: which statistics are on every entry, and
        for one of its own panels the floor and cap that make absence mean "below the floor"
        rather than "not computed" (both null for the upstream, which states neither)."""
        return {
            "fields": data.get("fields"),
            "r2_floor": data.get("r2_floor"),
            "max_distance": data.get("max_distance"),
        }

    async def get_ld_panels(self) -> dict[str, Any]:
        """The LD panels results-api serves from its own matrices, with their semantics."""
        try:
            resp = await self.client.get(f"{self.base_url}/v1/ld/panels", timeout=30.0)
            if resp.status_code != 200:
                return {
                    "success": False,
                    "error": f"LD panel listing failed: HTTP {resp.status_code}",
                }
            data = resp.json()
            return {
                "success": True,
                "panels": data.get("panels", []),
                "default_panel": data.get("default_panel"),
                "upstream_fields": data.get("upstream_fields"),
            }
        except Exception as e:
            logger.error(f"Error in get_ld_panels: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_ld_between_variants(
        self,
        variant1: str,
        variant2: str,
        r2_threshold: float = 0.1,
        panel: str = "sisu42",
        fields: str | list[str] | None = None,
    ) -> dict[str, Any]:
        """Get LD statistics between two specific variants."""
        try:
            try:
                chr1, _, _, _ = self._parse_variant(variant1)
                chr2, _, _, _ = self._parse_variant(variant2)
            except ValueError as e:
                return {"success": False, "error": str(e)}

            # normalize chromosome format for comparison
            chr1_norm = chr1.replace("chr", "")
            chr2_norm = chr2.replace("chr", "")

            if chr1_norm != chr2_norm:
                return {
                    "success": False,
                    "error": f"Variants must be on same chromosome. Got chr{chr1_norm} and chr{chr2_norm}",
                }

            resp = await self._ld_pair_request(
                variant1, variant2, r2_threshold=r2_threshold, panel=panel, fields=fields
            )

            if resp.status_code != 200:
                return _ld_failure(resp)

            data = resp.json()
            envelope = self._ld_envelope(data)
            ld_results = data.get("ld", [])

            if not ld_results:
                if envelope["r2_floor"] is not None:
                    # both variants are in this panel, or the answer would have been a 404
                    message = (
                        f"Both variants are in the panel; the pair is below r2 "
                        f"{max(r2_threshold, envelope['r2_floor']):g} (the panel holds pairs "
                        f"at r2 >= {envelope['r2_floor']:g}; below that is independent, "
                        f"not unknown)"
                    )
                else:
                    message = (
                        f"No LD found between variants (r2 < {r2_threshold} or variant not "
                        f"in reference panel)"
                    )
                return {
                    "success": True,
                    "variant1": variant1,
                    "variant2": variant2,
                    "in_ld": False,
                    "panel": panel,
                    **envelope,
                    "message": message,
                }

            match = ld_results[0]
            return {
                "success": True,
                "variant1": variant1,
                "variant2": variant2,
                "in_ld": True,
                **_ld_statistics(match),
                "panel": panel,
                **envelope,
            }

        except Exception as e:
            logger.error(
                f"Error in get_ld_between_variants({variant1}, {variant2}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_variants_in_ld(
        self,
        variant: str,
        window: int = 1_500_000,
        r2_threshold: float = 0.6,
        panel: str = "sisu42",
        fields: str | list[str] | None = None,
    ) -> dict[str, Any]:
        """Get all variants in LD with a given variant."""
        try:
            try:
                self._parse_variant(variant)
            except ValueError as e:
                return {"success": False, "error": str(e)}

            resp = await self._ld_request(
                variant, window=window, r2_threshold=r2_threshold, panel=panel, fields=fields
            )

            if resp.status_code != 200:
                return _ld_failure(resp)

            data = resp.json()
            envelope = self._ld_envelope(data)
            ld_results = data.get("ld", [])

            # extract variants in LD (the "other" variant from each pair)
            variants_in_ld = []
            for entry in ld_results:
                v1 = entry.get("variation1", "")
                v2 = entry.get("variation2", "")
                other_variant = v2 if v1 == variant else v1
                variants_in_ld.append({"variant": other_variant, **_ld_statistics(entry)})

            # sort by r2 descending
            variants_in_ld.sort(key=_ld_strength, reverse=True)

            result: dict[str, Any] = {
                "success": True,
                "query_variant": variant,
                "window": window,
                "r2_threshold": r2_threshold,
                "panel": panel,
                **envelope,
                "n_variants": len(variants_in_ld),
                "variants": variants_in_ld,
            }
            if variants_in_ld:
                result["_download_data"] = {
                    "results": variants_in_ld,
                    "filename": f"{variant}_ld_variants.tsv",
                }
            return result

        except Exception as e:
            logger.error(f"Error in get_variants_in_ld({variant}): {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # Colocalization and Reports
    # -------------------------------------------------------------------------

    async def get_colocalization(self, variant: str) -> dict[str, Any]:
        """Get colocalization results for a variant."""
        resp = await self.client.get(
            f"{self.base_url}/v1/colocalization_by_variant/{_seg(variant)}",
            params={"format": "json"},
        )
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "variant": variant,
                "results": results,
                "_download_data": {"results": results, "filename": f"{variant}_colocalization.tsv"},
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_colocalization_by_credible_set(
        self,
        resource: str,
        phenotype: str,
        credible_set_id: str,
        dual_format: bool = False,
    ) -> dict[str, Any]:
        """Get credible sets that colocalize with one specific credible set."""
        encoded_cs_id = quote(credible_set_id, safe="")
        path = f"/v1/colocalization_by_credible_set_id/{_seg(resource)}/{_seg(phenotype)}/{encoded_cs_id}"
        params: dict[str, Any] = {"format": "json"}
        if dual_format:
            params["dual_format"] = "true"
        resp = await self.client.get(f"{self.base_url}{path}", params=params, timeout=300.0)
        if resp.status_code == 200:
            results = resp.json()
            return {
                "success": True,
                **self._columns_meta(resp),
                "resource": resource,
                "phenotype": phenotype,
                "credible_set_id": credible_set_id,
                "count": len(results),
                "results": results,
                "_download_url": self._build_download_url(
                    path, {"dual_format": "true"} if dual_format else None
                ),
            }
        if resp.status_code == 404:
            return {
                "success": False,
                "error": f"Not found: credible set '{credible_set_id}' "
                f"for phenotype '{phenotype}' in resource '{resource}'",
            }
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_available_resources(self) -> dict[str, Any]:
        """Get catalog of available data resources."""
        resp = await self.client.get(f"{self.base_url}/v1/resources")
        if resp.status_code == 200:
            return {"success": True, "resources": resp.json()}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def list_datasets(
        self, resource: str | None = None, include_stats: bool = True
    ) -> dict[str, Any]:
        """Get catalog of datasets with descriptions, products, and aggregate stats."""
        params: dict[str, Any] = {}
        if resource:
            params["resource"] = resource
        if not include_stats:
            params["include_stats"] = "false"
        resp = await self.client.get(f"{self.base_url}/v1/datasets", params=params)
        if resp.status_code == 200:
            return {"success": True, "datasets": resp.json()}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def on_request_datasets(self) -> tuple[tuple[str, str], ...] | None:
        """(resource, data_type) of every dataset this deployment serves only on request —
        the sandbox custom GWAS releases — or None when results-api could not say.

        The route is results-api's own, and one of its own so that a results-api too old
        to know it answers 404 ("unknown") and never the whole catalogue.
        """
        resp = await self.client.get(
            f"{self.base_url}/v1/datasets/on_request", params={"include_stats": "false"}
        )
        if resp.status_code != 200:
            return None
        return tuple(sorted({(d["resource"], d.get("data_type") or "") for d in resp.json()}))

    async def get_dataset_display_names(self) -> dict[str, Any]:
        """Get the display-name overrides keyed by the raw `dataset` column value."""
        resp = await self.client.get(f"{self.base_url}/v1/dataset_display_names")
        if resp.status_code == 200:
            return {"success": True, "display_names": resp.json()}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    async def get_resource_metadata(
        self, resource: str, phenotypes: list[str] | str | None = None
    ) -> dict[str, Any]:
        """Get harmonized per-trait metadata (sample sizes, trait names) for a resource,
        or of the named phenotypes only."""
        params: dict[str, str] = {"format": "json"}
        if phenotypes:
            codes = [phenotypes] if isinstance(phenotypes, str) else list(phenotypes)
            params["phenotypes"] = ",".join(c.strip() for c in codes if c and c.strip())
        resp = await self.client.get(
            f"{self.base_url}/v1/resource_metadata/{_seg(resource)}",
            params=params,
            timeout=300.0,
        )
        if resp.status_code == 200:
            results = resp.json()
            rows, truncated = (
                self._cap_rows(results) if isinstance(results, list) else (results, False)
            )
            return {
                "success": True,
                "resource": resource,
                "count": len(results) if isinstance(results, list) else None,
                "truncated": truncated,
                "metadata": rows,
                "_download_url": self._build_download_url(
                    f"/v1/resource_metadata/{_seg(resource)}"
                ),
            }
        if resp.status_code == 404:
            what = (
                f"phenotypes {phenotypes!r} in resource '{resource}'"
                if phenotypes
                else f"resource '{resource}'"
            )
            return {"success": False, "error": f"Not found: {what}"}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}

    # -------------------------------------------------------------------------
    # Variant Annotation Tools
    # -------------------------------------------------------------------------

    async def get_variant_annotations(
        self,
        variant: str | None = None,
        region: str | None = None,
        gene: str | None = None,
        variants: list[str] | None = None,
        source: str = "finngen",
    ) -> dict[str, Any]:
        """Get variant annotations by variant, region, gene, or batch variants."""
        # `source` is a free string, so without this the residue map is one argument away on
        # every surface that offers this tool, whatever the deployment's flag says
        if source == PROTEIN_ANNOTATION_SOURCE and not self._protein_structure_offered():
            return dict(PROTEIN_STRUCTURE_NOT_AVAILABLE)
        return await self._variant_annotations(variant, region, gene, variants, source)

    @staticmethod
    def _protein_structure_offered() -> bool:
        settings = _resolve_settings()
        # the sandbox image carries no deployment flags; there results-api, which registers
        # the source only where it serves a release, is the gate
        if settings is _PRUNED_INSTALL_SETTINGS:
            return True
        return settings.protein_structure_offered

    async def _variant_annotations(
        self,
        variant: str | None = None,
        region: str | None = None,
        gene: str | None = None,
        variants: list[str] | None = None,
        source: str = "finngen",
    ) -> dict[str, Any]:
        # exactly one query type must be provided
        provided = sum(x is not None for x in [variant, region, gene, variants])
        if provided != 1:
            return {
                "success": False,
                "error": "Exactly one of 'variant', 'region', 'gene', or 'variants' must be provided",
            }
        if variants is not None and not variants:
            return {"success": False, "error": "No variants provided"}

        # determine query key/value for GET requests
        query_key: str | None = None
        query_value: str | None = None
        if variants is None:
            query_key = (
                "variant" if variant is not None else "region" if region is not None else "gene"
            )
            query_value = variant or region or gene

        try:
            if variants is not None:
                # POST endpoint for batch variant lookup
                resp = await self.client.post(
                    f"{self.base_url}/v1/variant_annotation/{_seg(source)}",
                    params={"format": "json"},
                    json={"variants": variants},
                    timeout=300.0,
                )
            else:
                # GET endpoint for single variant, region, or gene
                params: dict[str, Any] = {"format": "json", query_key: query_value}
                resp = await self.client.get(
                    f"{self.base_url}/v1/variant_annotation/{_seg(source)}",
                    params=params,
                    timeout=300.0,
                )

            if resp.status_code == 200:
                results = resp.json()
                query_desc = query_value if variants is None else f"{len(variants)} variants"
                result: dict[str, Any] = {
                    "success": True,
                    **self._columns_meta(resp),
                    "source": source,
                    "query": query_desc,
                    "count": len(results),
                    "results": results,
                }
                # results-api sends none for a source with no configured version
                version = resp.headers.get("X-Dataset-Version")
                if version:
                    result["version"] = version
                if results:
                    if variants is None:
                        result["_download_url"] = self._build_download_url(
                            f"/v1/variant_annotation/{source}", {query_key: query_value}
                        )
                    else:
                        result["_download_data"] = {
                            "results": results,
                            "filename": "variant_annotations.tsv",
                        }
                return result
            if source == PROTEIN_ANNOTATION_SOURCE:
                return self._structure_failure(resp)
            if resp.status_code == 404:
                return {"success": False, "error": f"Not found: {resp.text}"}
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(f"Error in get_variant_annotations: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # Protein Structure Layer
    # -------------------------------------------------------------------------

    @staticmethod
    def _structure_failure(resp: httpx.Response) -> dict[str, Any]:
        """A refusal from the protein structure routes, worded for whoever has to act on it."""
        status, detail = resp.status_code, _detail(resp)
        if status == 404:
            # a deployment without a release pointer registers neither the routes nor the
            # `protein` annotation source. FastAPI's own 404 is read as that only because
            # `_structure_path_arg` has already refused the arguments that miss every route
            # on a deployment that has them; a 404 with any other detail is results-api's
            # own answer about what was asked for
            if detail == "Not Found" or str(detail).startswith("Unknown annotation source"):
                return dict(PROTEIN_STRUCTURE_NOT_AVAILABLE)
            return {
                "success": False,
                "error_code": "not_found",
                "error": detail or f"Not found: {resp.text}",
            }
        if status == 503 and not resp.headers.get(_UNREACHABLE_HEADER):
            return {
                "success": False,
                "error_code": "release_not_loaded",
                "error": (
                    "The protein structure layer is temporarily unavailable: the server has "
                    "not loaded its release yet. Try again in a few minutes."
                ),
            }
        # 413 is the route's own limit on a JSON body; a sandbox execution's per-response
        # limit arrives as 429 with this code
        if status == 413 or (status == 429 and "sandbox_response_bytes" in resp.text):
            return {
                "success": False,
                "error_code": "too_large",
                "error": (
                    f"The response is over the per-response size limit ({detail or resp.text}). "
                    "For PAE, ask for the rows of the positions you need (positions=[...]) "
                    "instead of the whole matrix."
                ),
            }
        if status == 422:
            return {
                "success": False,
                "error_code": "invalid_request",
                "error": str(detail or resp.text),
            }
        return {"success": False, "error": f"HTTP {status}: {resp.text}"}

    @staticmethod
    def _structure_path_arg(value: Any, what: str) -> str | dict[str, Any]:
        """A `protein` or `model_file_id` fit to be a path segment, or the failure to return."""
        text = _unversioned_ensg(str(value if value is not None else "").strip())
        if not text or re.search(r"[\s/\\]", text):
            return {
                "success": False,
                "error_code": "invalid_request",
                "error": f"{what} must be one name without spaces or slashes, got {value!r}",
            }
        return text

    async def get_protein_models(self, protein: str) -> dict[str, Any]:
        """The model files of a protein (UniProt accession, gene name or ENSG id)."""
        protein = self._structure_path_arg(protein, "protein")
        if isinstance(protein, dict):
            return protein
        resp = await self.client.get(f"{self.base_url}/v1/protein_structure/models/{_seg(protein)}")
        if resp.status_code != 200:
            return self._structure_failure(resp)
        results = resp.json()
        return {
            "success": True,
            **self._columns_meta(resp),
            "protein": protein,
            "release": resp.headers.get("X-Dataset-Version"),
            "count": len(results),
            "results": results,
        }

    async def _protein_rows(self, kind: str, protein: str) -> dict[str, Any]:
        import io

        import polars as pl

        protein = self._structure_path_arg(protein, "protein")
        if isinstance(protein, dict):
            return protein
        # TSV, because results-api refuses the JSON form of a gene whose rows pass its
        # per-response limit
        resp = await self.client.get(
            f"{self.base_url}/v1/protein_structure/{kind}/{_seg(protein)}",
            params={"format": "tsv"},
        )
        if resp.status_code != 200:
            return self._structure_failure(resp)
        # quote_char=None: feature descriptions are free text and may hold a quote
        frame = pl.read_csv(
            io.BytesIO(resp.content),
            separator="\t",
            null_values="NA",
            infer_schema_length=None,
            quote_char=None,
        )
        return {
            "success": True,
            **self._columns_meta_from(frame.columns),
            "protein": protein,
            "release": resp.headers.get("X-Dataset-Version"),
            "count": frame.height,
            "results": frame.to_dicts(),
        }

    async def get_protein_residues(self, protein: str) -> dict[str, Any]:
        """Per-residue rows of every model file of a protein."""
        return await self._protein_rows("residues", protein)

    async def get_protein_features(self, protein: str) -> dict[str, Any]:
        """Sequence features (UniProt features and TED domains) of a protein."""
        return await self._protein_rows("features", protein)

    @staticmethod
    def _score_predictors(header: str | None, names: list[str]) -> dict[str, dict[str, Any]]:
        """Direction and licence of each of `names`, from the scores route's own statement.

        The header is `name;direction=...;licence=...` per predictor, comma-separated. Only
        a piece of exactly that shape is believed, and a direction only when it is one of
        the contract's two values: a piece that states anything else, or a name stated
        twice with different values, states nothing. A predictor left without a direction
        gets the one the contract mirror knows, and None where that has none either; a
        licence has no fallback.
        """
        from genetics_mcp_server.sdk import _structure_contract as contract

        directions = (contract.SCORE_HIGHER_IS_DAMAGING, contract.SCORE_LOWER_IS_DAMAGING)
        seen: dict[str, set[tuple[str | None, str | None]]] = {}
        for part in (header or "").split(","):
            name, *fields = (f.strip() for f in part.split(";"))
            if not name:
                continue
            pairs = [
                (k.strip(), sep, v.strip()) for k, sep, v in (f.partition("=") for f in fields)
            ]
            keys = [k for k, _sep, _v in pairs]
            well_formed = all(k and sep for k, sep, _v in pairs) and len(set(keys)) == len(keys)
            entry = {k: v for k, _sep, v in pairs} if well_formed else {}
            direction = entry.get("direction")
            seen.setdefault(name, set()).add(
                (direction if direction in directions else None, entry.get("licence") or None)
            )
        stated = {
            name: next(iter(values)) if len(values) == 1 else (None, None)
            for name, values in seen.items()
        }
        return {
            name: {
                "direction": stated.get(name, (None, None))[0]
                or contract.SCORE_DIRECTIONS.get(name),
                "licence": stated.get(name, (None, None))[1],
            }
            for name in names
        }

    async def get_protein_scores(
        self, protein: str, predictors: list[str] | str | None = None
    ) -> dict[str, Any]:
        """Per-residue missense predictor scores of a protein, one row per (accession, predictor, position)."""
        import io

        import polars as pl

        from genetics_mcp_server.sdk import _structure_contract as contract

        protein = self._structure_path_arg(protein, "protein")
        if isinstance(protein, dict):
            return protein
        params = {"format": "tsv"}
        if predictors is not None:
            asked = predictors.split(",") if isinstance(predictors, str) else list(predictors)
            asked = list(dict.fromkeys(str(p).strip() for p in asked if str(p).strip()))
            if not asked:
                return {
                    "success": False,
                    "error_code": "invalid_request",
                    "error": "predictors must name at least one predictor; leave it out for all",
                }
            params["predictor"] = ",".join(asked)
        # TSV, because results-api refuses the JSON form of the largest gene's rows
        resp = await self.client.get(
            f"{self.base_url}/v1/protein_structure/scores/{_seg(protein)}", params=params
        )
        if resp.status_code != 200:
            detail = _detail(resp)
            # the scores object is the one optional part of a release, so its absence is
            # not the layer's absence and must not read as `not_available` or `not_found`
            if resp.status_code == 404 and "no predictor scores" in str(detail):
                return {
                    "success": False,
                    "error_code": "scores_not_available",
                    "error": (
                        f"No missense predictor scores on this deployment ({detail}). The rest "
                        "of the protein structure layer is unaffected: draw protein_track "
                        "without predictors=, and do not retry."
                    ),
                }
            return self._structure_failure(resp)
        types = {str: pl.Utf8, int: pl.Int64, float: pl.Float64}
        frame = pl.read_csv(
            io.BytesIO(resp.content),
            separator="\t",
            null_values="NA",
            schema_overrides={name: types[kind] for name, kind in contract.SCORE_COLUMNS},
            quote_char=None,
        )
        # an accession under several genes repeats under each, with the same scores
        frame = frame.unique(
            subset=["accession", "predictor", "protein_position"], keep="first", maintain_order=True
        )
        described = self._score_predictors(
            resp.headers.get("X-Score-Predictors"),
            frame["predictor"].unique(maintain_order=True).to_list(),
        )
        frame = frame.with_columns(
            pl.col("predictor")
            .replace_strict(
                {name: d[key] for name, d in described.items()}, default=None, return_dtype=pl.Utf8
            )
            .alias(key)
            for key in ("direction", "licence")
        )
        # the one place a percentile is turned, so that no script has to and none does twice
        frame = frame.with_columns(
            pl.when(pl.col("direction") == contract.SCORE_HIGHER_IS_DAMAGING)
            .then(pl.col("percentile"))
            .when(pl.col("direction") == contract.SCORE_LOWER_IS_DAMAGING)
            .then(100.0 - pl.col("percentile"))
            .otherwise(None)
            .alias("damage_percentile")
        )
        return {
            "success": True,
            **self._columns_meta_from(frame.columns),
            "protein": protein,
            "release": resp.headers.get("X-Dataset-Version"),
            "predictors": described,
            "count": frame.height,
            "results": frame.to_dicts(),
        }

    @staticmethod
    def _variant_key(variant: Any) -> str:
        """A variant id in the spelling the variant-to-residue map uses, to match rows to input."""
        parts = re.split(r"[:_-]", str(variant).strip().upper().removeprefix("CHR"))
        if len(parts) != 4:
            return str(variant).strip()
        parts[0] = {"X": "23", "Y": "24"}.get(parts[0], parts[0])
        return ":".join(parts)

    async def get_protein_variant_residues(self, variants: list[str] | str) -> dict[str, Any]:
        """The residue each variant changes, one row per (variant, protein), values typed.

        `variants_without_residue_row` lists the variants given that came back with no row.
        """
        variants = [variants] if isinstance(variants, str) else [str(v) for v in variants or []]
        result = await self._variant_annotations(
            variants=variants, source=PROTEIN_ANNOTATION_SOURCE
        )
        if not result.get("success"):
            return result
        rows = []
        for raw in result["results"]:
            row = {k: (None if v in ("NA", "") else v) for k, v in raw.items()}
            for column in ("pos", "aa_pos", "file_position"):
                if row.get(column) is not None:
                    row[column] = int(row[column])
            if row.get("mu_snp") is not None:
                row["mu_snp"] = float(row["mu_snp"])
            rows.append(row)
        found = {self._variant_key(r["variant"]) for r in rows}
        result["results"] = rows
        result["variants_without_residue_row"] = [
            v for v in variants if self._variant_key(v) not in found
        ]
        if "_download_data" in result:
            result["_download_data"] = {"results": rows, "filename": "variant_residues.tsv"}
        return result

    async def get_protein_structure_file(self, model_file_id: str) -> dict[str, Any]:
        """One model file of the release, as PDB text bytes in `content`."""
        model_file_id = self._structure_path_arg(model_file_id, "model_file_id")
        if isinstance(model_file_id, dict):
            return model_file_id
        resp = await self.client.get(
            f"{self.base_url}/v1/protein_structure/structure/{_seg(model_file_id)}"
        )
        if resp.status_code != 200:
            return self._structure_failure(resp)
        return {
            "success": True,
            "model_file_id": model_file_id,
            "release": resp.headers.get("X-Dataset-Version"),
            "content": resp.content,
        }

    @staticmethod
    def _position_ranges(positions: list[int]) -> str:
        """Ascending positions as the routes' `positions` value, runs folded to N-M."""
        parts: list[str] = []
        start = prev = positions[0]
        for p in positions[1:] + [None]:
            if p is not None and p == prev + 1:
                prev = p
                continue
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            if p is not None:
                start = prev = p
        return ",".join(parts)

    async def get_protein_pae(
        self,
        model_file_id: str,
        positions: list[int] | None = None,
        n_residues: int | None = None,
    ) -> dict[str, Any]:
        """PAE of one model file in the release's uint8 encoding, in `pae`.

        Without `positions` it is the whole n x n matrix as bytes; with them, a dict of
        {file position: that position's row of n bytes}. `n_residues`, when the caller has
        it from the model table, lets a whole matrix past the per-response limit be
        fetched as blocks of rows instead of being refused.
        """
        from genetics_mcp_server.sdk import _structure_contract as contract

        model_file_id = self._structure_path_arg(model_file_id, "model_file_id")
        if isinstance(model_file_id, dict):
            return model_file_id
        base = f"{self.base_url}/v1/protein_structure/pae/{_seg(model_file_id)}"
        whole = positions is None
        if whole and (n_residues is None or n_residues**2 <= contract.MAX_RESPONSE_BYTES):
            resp = await self.client.get(base)
            if resp.status_code != 200:
                return self._structure_failure(resp)
            return {
                "success": True,
                "model_file_id": model_file_id,
                "n_residues": int(resp.headers["X-PAE-Size"]),
                "release": resp.headers.get("X-Dataset-Version"),
                "pae": resp.content,
            }
        if whole:
            wanted = list(range(1, n_residues + 1))
        else:
            try:
                wanted = sorted({int(p) for p in positions})
            except (TypeError, ValueError):
                wanted = []
            if not wanted or wanted[0] < 1:
                return {
                    "success": False,
                    "error_code": "invalid_request",
                    "error": f"positions must be file positions (integers from 1), got {positions!r}",
                }
        n, release, blocks, done = n_residues, None, [], 0
        while done < len(wanted):
            # one row is within the limit whatever the model's length, and its response
            # carries the length the following blocks are sized by
            size = contract.pae_rows_per_request(n) if n else 1
            block = wanted[done : done + size]
            resp = await self.client.get(
                f"{base}/rows", params={"positions": self._position_ranges(block)}
            )
            if resp.status_code != 200:
                return self._structure_failure(resp)
            n = int(resp.headers["X-PAE-Size"])
            release = resp.headers.get("X-Dataset-Version")
            if len(resp.content) != len(block) * n:
                return {
                    "success": False,
                    "error": (
                        f"PAE rows of {model_file_id} came back as {len(resp.content)} bytes "
                        f"where {len(block)} rows of {n} were asked for"
                    ),
                }
            blocks.append((block, resp.content))
            done += len(block)
        if whole:
            pae: Any = b"".join(body for _, body in blocks)
        else:
            pae = {
                p: body[k * n : (k + 1) * n] for block, body in blocks for k, p in enumerate(block)
            }
        return {
            "success": True,
            "model_file_id": model_file_id,
            "n_residues": n,
            "release": release,
            "pae": pae,
        }

    async def get_protein_structure_inputs(
        self,
        protein: str | None = None,
        variants: list[str] | None = None,
        positions: list[int] | None = None,
        pae: bool = True,
    ) -> dict[str, Any]:
        """Everything `sdk.structure.protein()` takes for one protein: `models`, `structures`, `pae`.

        The protein is named by `protein`, or is the one the `variants` change. With
        `variants` or `positions` only the model files containing those residues are
        fetched, and of PAE only those residues' rows — enough for distances among them and
        for each one's neighbourhood. With neither, every model file and whole PAE matrices.
        `positions` lists the protein positions that were fetched for, `variants` the
        variants' residue rows on this protein.
        """
        if protein is None and not variants:
            return {"success": False, "error": "Give a protein, or the variants on one"}
        variant_rows: list[dict[str, Any]] = []
        if variants:
            mapped = await self.get_protein_variant_residues(variants)
            if not mapped.get("success"):
                return mapped
            variant_rows = mapped["results"]
            if not variant_rows:
                return {
                    "success": False,
                    "error_code": "no_residue_row",
                    "error": (
                        "None of the variants has a residue row: each is either not missense on "
                        "the canonical UniProt isoform under the release's annotation, or on a "
                        "protein this deployment does not serve."
                    ),
                }
        target = protein
        if target is None:
            candidates = sorted({r["accession"] for r in variant_rows})
            if len(candidates) > 1:
                return {
                    "success": False,
                    "error_code": "ambiguous_protein",
                    "error": (
                        f"The variants fall on {len(candidates)} proteins ({', '.join(candidates)}); "
                        "pass protein=<accession> to choose one."
                    ),
                }
            target = candidates[0]
        listed = await self.get_protein_models(target)
        if not listed.get("success"):
            return listed
        accessions = sorted({m["accession"] for m in listed["results"]})
        if len(accessions) > 1 and variant_rows:
            accessions = [a for a in accessions if any(r["accession"] == a for r in variant_rows)]
        if len(accessions) != 1:
            return {
                "success": False,
                "error_code": "ambiguous_protein" if accessions else "not_found",
                "error": (
                    f"{target} names {len(accessions)} proteins in the release "
                    f"({', '.join(accessions)}); pass one UniProt accession."
                    if accessions
                    else f"None of the variants falls on a protein of {target}."
                ),
            }
        accession = accessions[0]
        models = sorted(
            (m for m in listed["results"] if m["accession"] == accession),
            key=lambda m: m["protein_start"],
        )
        variant_rows = [r for r in variant_rows if r["accession"] == accession]
        length = max(m["protein_end"] for m in models)
        try:
            needed = sorted({int(p) for p in positions or []} | {r["aa_pos"] for r in variant_rows})
        except (TypeError, ValueError):
            needed = [0]
        if needed and not 1 <= needed[0] <= needed[-1] <= length:
            return {
                "success": False,
                "error_code": "invalid_request",
                "error": f"positions must be protein positions of {accession}, 1 to {length}",
            }
        structures: dict[str, bytes] = {}
        matrices: dict[str, Any] = {}
        for m in models:
            start, end = m["protein_start"], m["protein_end"]
            inside = [p - start + 1 for p in needed if start <= p <= end]
            if needed and not inside:
                continue
            mid = m["model_file_id"]
            fetched = await self.get_protein_structure_file(mid)
            if not fetched.get("success"):
                return fetched
            structures[mid] = fetched["content"]
            if pae and m["has_pae"]:
                fetched = await self.get_protein_pae(mid, inside or None, m["n_residues"])
                if not fetched.get("success"):
                    return fetched
                matrices[mid] = fetched["pae"]
        return {
            "success": True,
            "accession": accession,
            "release": listed.get("release"),
            "models": models,
            "structures": structures,
            "pae": matrices or None,
            "positions": needed,
            "variants": variant_rows,
        }

    _STRUCTURE_MAX_VARIANTS = 50
    _STRUCTURE_NO_RESIDUE_ROW = (
        "no residue row: not missense on the canonical UniProt isoform under the release's "
        "annotation, or on a protein this deployment does not serve"
    )

    def _structure_variants_arg(self, variants: Any, least: int = 1) -> list[str] | dict[str, Any]:
        """The tool argument as a list of distinct variants, or the failure to return."""
        given = [variants] if isinstance(variants, str) else list(variants or [])
        distinct = list(dict.fromkeys(str(v).strip() for v in given if str(v).strip()))
        if len(distinct) < least:
            return {"success": False, "error": f"Give at least {least} different variant(s)"}
        if len(distinct) > self._STRUCTURE_MAX_VARIANTS:
            return {
                "success": False,
                "error": f"At most {self._STRUCTURE_MAX_VARIANTS} variants per call, got {len(distinct)}",
            }
        return distinct

    async def _structure_tool_rows(self, variants: list[str]) -> dict[str, Any]:
        """`get_protein_variant_residues`, with each row's variant spelled as the caller wrote it.

        The map spells a variant its own way (X is 23, no `chr`), and a result that names a
        variant differently from the question reads as a different variant.
        """
        mapped = await self.get_protein_variant_residues(variants)
        if mapped.get("success"):
            written = {self._variant_key(v): v for v in reversed(variants)}
            for row in mapped["results"]:
                row["variant"] = written.get(self._variant_key(row["variant"]), row["variant"])
        return mapped

    async def _structure_tool(self, name: str, call: Any) -> dict[str, Any]:
        from genetics_mcp_server.sdk.errors import GeneticsUsageError

        try:
            return await call
        except GeneticsUsageError as e:
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.error(f"Error in {name}: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_protein_features_at_variant(self, variants: list[str] | str) -> dict[str, Any]:
        """The residue each variant changes, the features covering it and its pLDDT."""
        return await self._structure_tool(
            "get_protein_features_at_variant", self._protein_features_at_variant(variants)
        )

    async def _protein_features_at_variant(self, variants: Any) -> dict[str, Any]:
        from genetics_mcp_server.sdk import structure

        variants = self._structure_variants_arg(variants)
        if isinstance(variants, dict):
            return variants
        mapped = await self._structure_tool_rows(variants)
        if not mapped.get("success"):
            return mapped
        features: dict[str, Any] = {}
        plddt: dict[str, list[float]] = {}
        results = []
        for row in mapped["results"]:
            accession, mid = row["accession"], row["model_file_id"]
            if accession not in features:
                fetched = await self.get_protein_features(accession)
                if fetched.get("success"):
                    features[accession] = fetched["results"]
                elif fetched.get("error_code") == "not_found":
                    # the route answers 404 both for a protein with no feature and for one
                    # whose rows it cannot reach by accession; only the first is an empty list
                    no_rows = str(fetched["error"]).startswith("No feature rows")
                    features[accession] = [] if no_rows else fetched["error"]
                else:
                    return fetched
            if mid and mid not in plddt:
                fetched = await self.get_protein_structure_file(mid)
                if not fetched.get("success"):
                    return fetched
                plddt[mid] = structure.parse_model(fetched["content"])["plddt"].to_list()
            entry: dict[str, Any] = {
                "variant": row["variant"],
                "gene_name": row.get("gene_name"),
                "accession": accession,
                "residue_change": f"{row['aa_ref']}{row['aa_pos']}{row['aa_alt']}",
                "protein_position": row["aa_pos"],
                "plddt": round(plddt[mid][row["file_position"] - 1], 2) if mid else None,
                "model_file_id": mid,
                "file_position": row["file_position"],
                "mu_snp": row.get("mu_snp"),
            }
            if isinstance(features[accession], str):
                entry["features"] = None
                entry["features_unavailable"] = features[accession]
            else:
                entry["features"] = [
                    {
                        k: f.get(k)
                        for k in (
                            "source",
                            "feature_type",
                            "start",
                            "end",
                            "description",
                            "evidence_tier",
                            "evidence",
                        )
                    }
                    for f in features[accession]
                    if f["start"] <= row["aa_pos"] <= f["end"]
                ]
            results.append(entry)
        result = {
            "success": True,
            "release": mapped.get("version"),
            "count": len(results),
            "results": results,
        }
        if mapped["variants_without_residue_row"]:
            result["variants_without_residue_row"] = mapped["variants_without_residue_row"]
            result["without_residue_row_means"] = self._STRUCTURE_NO_RESIDUE_ROW
        return result

    async def get_3d_distance_between_variants(self, variants: list[str]) -> dict[str, Any]:
        """Calpha distance, PAE and lower pLDDT for each pair of variants on one protein."""
        return await self._structure_tool(
            "get_3d_distance_between_variants", self._distance_between_variants(variants)
        )

    async def _distance_between_variants(self, variants: Any) -> dict[str, Any]:
        from itertools import combinations

        from genetics_mcp_server.sdk import structure

        variants = self._structure_variants_arg(variants, least=2)
        if isinstance(variants, dict):
            return variants
        mapped = await self._structure_tool_rows(variants)
        if not mapped.get("success"):
            return mapped
        by_accession: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in mapped["results"]:
            by_accession[row["accession"]][row["variant"]] = row
        pairs: list[dict[str, Any]] = []
        compared: set[frozenset[str]] = set()
        for accession, rows in by_accession.items():
            positions = sorted({r["aa_pos"] for r in rows.values()})
            measured: dict[tuple[int, int], dict[str, Any]] = {}
            has_pae = None
            if len(positions) > 1:
                inputs = await self.get_protein_structure_inputs(
                    protein=accession, positions=positions
                )
                if not inputs.get("success"):
                    return inputs
                has_pae = inputs["pae"] is not None
                protein = structure.protein(inputs["models"], inputs["structures"], inputs["pae"])
                measured = {
                    (d["position_a"], d["position_b"]): d
                    for d in structure.distances(protein, positions).to_dicts()
                }
            for a, b in combinations(rows.values(), 2):
                compared.add(frozenset((a["variant"], b["variant"])))
                a, b = sorted((a, b), key=lambda r: r["aa_pos"])
                pair: dict[str, Any] = {
                    "variant_a": a["variant"],
                    "variant_b": b["variant"],
                    "gene_name": a.get("gene_name"),
                    "accession": accession,
                    "residue_a": f"{a['aa_ref']}{a['aa_pos']}",
                    "residue_b": f"{b['aa_ref']}{b['aa_pos']}",
                }
                d = measured.get((a["aa_pos"], b["aa_pos"]))
                if d is None:
                    pair["status"] = "same_residue"
                elif d["distance"] is None:
                    # each model file has its own coordinate frame, so there is no distance
                    # to give for a pair no file contains
                    pair |= {
                        "status": "no_shared_model_file",
                        "distance": None,
                        "reason": d["reason"],
                    }
                else:
                    pair |= {
                        "status": "measured",
                        "distance": round(d["distance"], 2),
                        "pae": d["pae"],
                        "min_plddt": round(d["min_plddt"], 2),
                        "model_file_id": d["model_file_id"],
                        "same_window": d["same_window"],
                    }
                    if not has_pae:
                        pair["pae_unavailable"] = "the release holds no PAE for this protein"
                pairs.append(pair)
        with_rows = {r["variant"] for r in mapped["results"]}
        for a, b in combinations(sorted(with_rows), 2):
            if frozenset((a, b)) not in compared:
                pairs.append({"variant_a": a, "variant_b": b, "status": "different_proteins"})
        shown, truncated = self._cap_rows(pairs)
        result = {
            "success": True,
            "release": mapped.get("version"),
            "units": "distance and pae in angstrom (Calpha to Calpha); plddt 0-100",
            "count": len(pairs),
            "pairs": shown,
        }
        if truncated:
            result["truncated"] = True
            result["note"] = (
                f"first {len(shown)} of {len(pairs)} pairs shown; ask for fewer variants"
            )
        if mapped["variants_without_residue_row"]:
            result["variants_without_residue_row"] = mapped["variants_without_residue_row"]
            result["without_residue_row_means"] = self._STRUCTURE_NO_RESIDUE_ROW
        return result

    async def get_3d_neighbourhood(
        self,
        variant: str | None = None,
        protein: str | None = None,
        position: int | None = None,
        radius: float = 15.0,
        pae_cutoff: int = 15,
        apply_pae_filter: bool = True,
        variants: list[str] | None = None,
    ) -> dict[str, Any]:
        """The residues within `radius` of a residue, and which of `variants` are among them."""
        return await self._structure_tool(
            "get_3d_neighbourhood",
            self._neighbourhood(
                variant, protein, position, radius, pae_cutoff, apply_pae_filter, variants
            ),
        )

    async def _neighbourhood(
        self,
        variant: str | None,
        protein: str | None,
        position: int | None,
        radius: float,
        pae_cutoff: int,
        apply_pae_filter: bool,
        variants: list[str] | None,
    ) -> dict[str, Any]:
        from genetics_mcp_server.sdk import structure

        if (variant is None) == (position is None) or (position is not None and not protein):
            return {
                "success": False,
                "error": "Give the centre as `variant`, or as `protein` with `position`",
            }
        candidates = self._structure_variants_arg(variants, least=0)
        if isinstance(candidates, dict):
            return candidates
        mapped: dict[str, Any] = {"results": [], "variants_without_residue_row": []}
        asked = candidates + ([variant.strip()] if variant else [])
        if asked:
            mapped = await self._structure_tool_rows(list(dict.fromkeys(asked)))
            if not mapped.get("success"):
                return mapped
        centre_variant = None
        if variant is not None:
            if variant.strip() in mapped["variants_without_residue_row"]:
                return {
                    "success": False,
                    "error_code": "no_residue_row",
                    "error": f"{variant} has {self._STRUCTURE_NO_RESIDUE_ROW}.",
                }
            key = self._variant_key(variant)
            on = [r for r in mapped["results"] if self._variant_key(r["variant"]) == key]
            # the routes take an accession, a gene name or an ENSG id, so this does too
            named = _unversioned_ensg(protein.strip()).upper() if protein else None
            centres = [
                r
                for r in on
                if named is None
                or named in {str(r.get(k)).upper() for k in ("accession", "gene_id", "gene_name")}
            ]
            if len(centres) != 1:
                return {
                    "success": False,
                    "error_code": "ambiguous_protein" if centres else "not_found",
                    "error": (
                        f"{variant} changes a residue on "
                        f"{', '.join(sorted(r['accession'] for r in on))}"
                        + ("" if centres else f", not on {protein}")
                        + "; pass protein=<one of these accessions>."
                    ),
                }
            centre_variant = centres[0]
            protein, position = centre_variant["accession"], centre_variant["aa_pos"]
        inputs = await self.get_protein_structure_inputs(protein=protein, positions=[position])
        if not inputs.get("success"):
            return inputs
        accession = inputs["accession"]
        position = inputs["positions"][0]
        found = structure.neighbourhood(
            structure.protein(inputs["models"], inputs["structures"], inputs["pae"]),
            position,
            radius=radius,
            pae_cutoff=pae_cutoff if apply_pae_filter else None,
        )
        neighbours = [
            {**n, "distance": round(n["distance"], 2), "plddt": round(n["plddt"], 2)}
            for n in found["neighbours"].sort("distance").to_dicts()
        ]
        by_position = {n["protein_position"]: n for n in neighbours}
        # one file is the usual case, and its id on every row would be most of the payload
        files = sorted({n["model_file_id"] for n in neighbours})
        for n in neighbours:
            del n["file_position"]
            if len(files) == 1:
                del n["model_file_id"]
        centre = by_position[position]
        shown, truncated = self._cap_rows(neighbours)
        result: dict[str, Any] = {
            "success": True,
            "release": inputs.get("release"),
            "accession": accession,
            "gene_name": inputs["models"][0].get("gene_name"),
            "centre": {
                "protein_position": position,
                "residue": centre["residue"],
                "plddt": centre["plddt"],
                **({"variant": centre_variant["variant"]} if centre_variant else {}),
            },
            "radius": found["radius"],
            "pae_cutoff": found["pae_cutoff"],
            "pae_filter_applied": found["pae_filter_applied"],
            "units": "distance and pae in angstrom (Calpha to Calpha); plddt 0-100",
            "model_file_ids": files,
            "count": len(neighbours),
            "neighbours": shown,
        }
        if not found["pae_filter_applied"]:
            result["pae_filter_note"] = (
                "the release holds no PAE for this protein, so the neighbourhood is distance-only"
                if inputs["pae"] is None
                else "no PAE filter was asked for, so the neighbourhood is distance-only"
            )
        if truncated:
            result["truncated"] = True
            result["note"] = f"nearest {len(shown)} of {len(neighbours)} neighbours shown"
        if candidates:
            keys = {self._variant_key(v) for v in candidates}
            rows = [r for r in mapped["results"] if self._variant_key(r["variant"]) in keys]
            here = {r["variant"] for r in rows if r["accession"] == accession}
            placed = []
            for row in rows:
                if row["accession"] != accession:
                    if row["variant"] not in here:
                        placed.append(
                            {
                                "variant": row["variant"],
                                "status": "different_protein",
                                "accession": row["accession"],
                            }
                        )
                    continue
                entry = {
                    "variant": row["variant"],
                    "residue": f"{row['aa_ref']}{row['aa_pos']}",
                    "in_neighbourhood": row["aa_pos"] in by_position,
                }
                if entry["in_neighbourhood"]:
                    n = by_position[row["aa_pos"]]
                    entry |= {k: n[k] for k in ("distance", "pae", "plddt")}
                placed.append(entry)
            result["variants"] = placed
            missing = [v for v in mapped["variants_without_residue_row"] if v in candidates]
            if missing:
                result["variants_without_residue_row"] = missing
                result["without_residue_row_means"] = self._STRUCTURE_NO_RESIDUE_ROW
        return result

    # -------------------------------------------------------------------------
    # Summary Statistics Tools
    # -------------------------------------------------------------------------

    async def get_summary_stats(
        self,
        variants: list[str],
        phenotypes: list[str],
        resource: str = "finngen",
        data_type: str = "gwas",
    ) -> dict[str, Any]:
        """Get summary statistics for variant-phenotype pairs from a resource."""
        if not variants:
            return {"success": False, "error": "No variants provided"}
        if not phenotypes:
            return {"success": False, "error": "No phenotypes provided"}

        # normalize variant separators to dash (API expects CHR-POS-REF-ALT)
        normalized = []
        for v in variants:
            normalized.append(re.sub(r"[:_|]", "-", v.strip()))

        try:
            resp = await self.client.post(
                f"{self.base_url}/v1/summary_stats/{_seg(resource)}/{_seg(data_type)}",
                params={"format": "json"},
                json={"variants": normalized, "phenotypes": phenotypes},
                timeout=300.0,
            )
            if resp.status_code == 200:
                results = resp.json()
                result: dict[str, Any] = {
                    "success": True,
                    **self._columns_meta(resp),
                    "resource": resource,
                    "data_type": data_type,
                    "count": len(results),
                    "results": results,
                }
                if results:
                    result["_download_data"] = {"results": results, "filename": "summary_stats.tsv"}
                return result
            if resp.status_code == 404:
                return {
                    "success": False,
                    "error": f"Not found: {resp.text}",
                }
            return {
                "success": False,
                "error": f"HTTP {resp.status_code}: {resp.text}",
            }
        except Exception as e:
            logger.error(f"Error in get_summary_stats: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_summary_stats_by_region(
        self,
        region: str,
        phenotypes: list[str],
        resource: str = "finngen",
        data_type: str = "gwas",
    ) -> dict[str, Any]:
        """Get every summary stat record in a genomic region for one or more phenotypes."""
        if not phenotypes:
            return {"success": False, "error": "No phenotypes provided"}
        try:
            path = f"/v1/summary_stats_by_region/{_seg(resource)}/{_seg(data_type)}/{_seg(region)}"
            pheno_param = ",".join(p.strip() for p in phenotypes if p.strip())
            resp = await self.client.get(
                f"{self.base_url}{path}",
                params={"phenotypes": pheno_param, "format": "json"},
                timeout=300.0,
            )
            if resp.status_code == 200:
                results = resp.json()
                rows, truncated = self._cap_rows(results)
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "region": region,
                    "resource": resource,
                    "data_type": data_type,
                    "phenotypes": phenotypes,
                    "total_count": len(results),
                    "truncated": truncated,
                    "results": rows,
                    "_download_url": self._build_download_url(path, {"phenotypes": pheno_param}),
                }
            if resp.status_code in (404, 422):
                return {"success": False, "error": f"{resp.status_code}: {resp.text}"}
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_summary_stats_by_region({region}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_credible_sets_stats(
        self,
        resource_or_dataset: str,
        trait: str | None = None,
    ) -> dict[str, Any]:
        """Get credible sets statistics for a dataset."""
        try:
            resp = await self.client.get(
                f"{self.base_url}/v1/credible_sets/{_seg(resource_or_dataset)}/stats",
                params={"format": "json"},
            )
            if resp.status_code != 200:
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }

            data = resp.json()
            if not data:
                return {
                    "success": True,
                    "resource_or_dataset": resource_or_dataset,
                    "n_traits": 0,
                    "totals": {},
                    "traits": [],
                }

            # either column: `trait` may be a display form of the study's code, and callers
            # hold whichever one a previous result showed them
            if trait:
                data = [
                    row for row in data if trait in (row.get("trait"), row.get("trait_original"))
                ]

            # compute aggregate totals
            stat_cols = [
                "n_risk_cs",
                "n_risk_cs_with_coding",
                "n_risk_cs_with_coding_pip_gt_0_05",
                "n_risk_cs_with_lof",
                "n_risk_cs_with_lof_pip_gt_0_05",
                "n_protective_cs",
                "n_protective_cs_with_coding",
                "n_protective_cs_with_coding_pip_gt_0_05",
                "n_protective_cs_with_lof",
                "n_protective_cs_with_lof_pip_gt_0_05",
            ]

            totals = {}
            for col in stat_cols:
                totals[col] = sum(row.get(col, 0) or 0 for row in data)

            download_url = self._build_download_url(
                f"/v1/credible_sets/{resource_or_dataset}/stats"
            )

            return {
                "_download_url": download_url,
                "success": True,
                "resource_or_dataset": resource_or_dataset,
                "n_traits": len(data),
                "totals": totals,
                "traits": data,
            }
        except Exception as e:
            logger.error(
                f"Error in get_credible_sets_stats({resource_or_dataset}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # Variant List Analysis
    # -------------------------------------------------------------------------

    async def analyze_variant_list(
        self,
        variants: str,
        resource: str | None = None,
    ) -> dict[str, Any]:
        """Analyze a list of variants for phenotype, QTL, and tissue patterns."""
        try:
            parsed = self._parse_variant_list(variants)
            if not parsed:
                return {"success": False, "error": "No valid variants found in input"}

            has_betas = any(v.get("beta") is not None for v in parsed)
            variant_ids = [v["variant"] for v in parsed]
            # build lookup for input betas
            input_betas: dict[str, float | None] = {v["variant"]: v.get("beta") for v in parsed}

            variants_payload = {"variants": "\n".join(variant_ids)}

            async def _fetch_cs_batch() -> list[dict[str, Any]]:
                params: dict[str, Any] = {"format": "json"}
                if resource:
                    params["resources"] = resource
                try:
                    resp = await self.client.post(
                        f"{self.base_url}/v1/credible_sets_by_variant",
                        params=params,
                        json=variants_payload,
                    )
                    if resp.status_code == 200:
                        return resp.json()
                    return []
                except Exception:
                    return []

            async def _fetch_nearest_batch() -> list[dict[str, Any]]:
                try:
                    resp = await self.client.post(
                        f"{self.base_url}/v1/nearest_genes",
                        params={"format": "json", "n": 1, "gene_type": "protein_coding"},
                        json=variants_payload,
                    )
                    if resp.status_code == 200:
                        return resp.json()
                    return []
                except Exception:
                    return []

            cs_raw, genes_raw = await asyncio.gather(
                _fetch_cs_batch(),
                _fetch_nearest_batch(),
            )

            def _normalize_vid(v: str) -> str:
                return v.replace("-", ":")

            # group credible set results by variant
            cs_by_variant: dict[str, list] = defaultdict(list)
            for r in cs_raw:
                if "variant" in r:
                    vid = _normalize_vid(r["variant"])
                elif "chr" in r and "pos" in r and "ref" in r and "alt" in r:
                    vid = f"{r['chr']}:{r['pos']}:{r['ref']}:{r['alt']}"
                else:
                    continue
                cs_by_variant[vid].append(r)
            cs_results = [
                {"variant": vid, "results": cs_by_variant.get(vid, [])} for vid in variant_ids
            ]

            # build per-variant nearest gene results
            nearest_by_variant: dict[str, dict] = {}
            for g in genes_raw:
                vid = _normalize_vid(g.get("variant", ""))
                if vid and vid not in nearest_by_variant:
                    nearest_by_variant[vid] = {
                        "variant": vid,
                        # hgnc_symbol is empty for a GENCODE-only gene, so the GENCODE name leads
                        "gene": g.get("gene_name") or g.get("hgnc_symbol") or "",
                        "distance": g.get("distance", 0),
                    }
            gene_results = [
                nearest_by_variant.get(vid, {"variant": vid, "gene": "", "distance": -1})
                for vid in variant_ids
            ]

            # aggregate credible set data
            def _new_counts() -> dict:
                return {
                    "variants": set(),
                    "consistent": set(),
                    "inconsistent": set(),
                    "resources": set(),
                    "datasets": set(),
                }

            gwas_counts: dict[str, dict] = defaultdict(_new_counts)
            pqtl_counts: dict[str, dict] = defaultdict(_new_counts)
            eqtl_counts: dict[str, dict] = defaultdict(_new_counts)
            caqtl_counts: dict[str, dict] = defaultdict(
                lambda: {"variants": set(), "resources": set(), "datasets": set()}
            )
            tissue_eqtl_variants: dict[str, set] = defaultdict(set)
            pqtl_variants: set[str] = set()
            variants_with_cs: set[str] = set()

            for cs_data in cs_results:
                vid = cs_data["variant"]
                for r in cs_data["results"]:
                    data_type = r.get("data_type")
                    if not data_type:
                        continue
                    variants_with_cs.add(vid)

                    cs_beta = r.get("beta")
                    in_beta = input_betas.get(vid)
                    cs_resource = r.get("resource", "")
                    cs_dataset = r.get("dataset", "")

                    if data_type == "GWAS":
                        trait = r.get("trait", "")
                        if trait:
                            gwas_counts[trait]["variants"].add(vid)
                            if cs_resource:
                                gwas_counts[trait]["resources"].add(cs_resource)
                            if cs_dataset:
                                gwas_counts[trait]["datasets"].add(cs_dataset)
                            if has_betas and in_beta is not None and cs_beta is not None:
                                if (in_beta > 0) == (cs_beta > 0):
                                    gwas_counts[trait]["consistent"].add(vid)
                                else:
                                    gwas_counts[trait]["inconsistent"].add(vid)

                    elif data_type == "pQTL":
                        gene = r.get("gene_most_severe", "")
                        if gene:
                            pqtl_counts[gene]["variants"].add(vid)
                            pqtl_variants.add(vid)
                            if cs_resource:
                                pqtl_counts[gene]["resources"].add(cs_resource)
                            if cs_dataset:
                                pqtl_counts[gene]["datasets"].add(cs_dataset)
                            if has_betas and in_beta is not None and cs_beta is not None:
                                if (in_beta > 0) == (cs_beta > 0):
                                    pqtl_counts[gene]["consistent"].add(vid)
                                else:
                                    pqtl_counts[gene]["inconsistent"].add(vid)

                    elif data_type == "eQTL":
                        gene = r.get("gene_most_severe", "")
                        tissue = r.get("cell_type", "")
                        if gene and tissue:
                            key = f"{gene}||{tissue}"
                            eqtl_counts[key]["variants"].add(vid)
                            tissue_eqtl_variants[tissue].add(vid)
                            if cs_resource:
                                eqtl_counts[key]["resources"].add(cs_resource)
                            if cs_dataset:
                                eqtl_counts[key]["datasets"].add(cs_dataset)
                            if has_betas and in_beta is not None and cs_beta is not None:
                                if (in_beta > 0) == (cs_beta > 0):
                                    eqtl_counts[key]["consistent"].add(vid)
                                else:
                                    eqtl_counts[key]["inconsistent"].add(vid)

                    elif data_type == "caQTL":
                        tissue = r.get("cell_type", "")
                        if tissue:
                            caqtl_counts[tissue]["variants"].add(vid)
                            if cs_resource:
                                caqtl_counts[tissue]["resources"].add(cs_resource)
                            if cs_dataset:
                                caqtl_counts[tissue]["datasets"].add(cs_dataset)

            # lookup phenotype names for GWAS traits
            trait_codes = list(gwas_counts.keys())
            code_to_name: dict[str, str] = {}
            if trait_codes:
                names_data = await self.lookup_phenotype_names(trait_codes)
                if names_data.get("success"):
                    code_to_name = names_data.get("names", {})

            # build output sorted by count descending
            gwas_phenotypes = sorted(
                [
                    {
                        "trait": trait,
                        "name": code_to_name.get(trait, ""),
                        "resource": ", ".join(sorted(d["resources"])),
                        "dataset": ", ".join(sorted(d["datasets"])),
                        "n_variants": len(d["variants"]),
                        **(
                            {
                                "n_consistent": len(d["consistent"]),
                                "n_inconsistent": len(d["inconsistent"]),
                            }
                            if has_betas
                            else {}
                        ),
                    }
                    for trait, d in gwas_counts.items()
                ],
                key=lambda x: -x["n_variants"],
            )

            pqtl_genes = sorted(
                [
                    {
                        "gene": gene,
                        "resource": ", ".join(sorted(d["resources"])),
                        "dataset": ", ".join(sorted(d["datasets"])),
                        "n_variants": len(d["variants"]),
                        **(
                            {
                                "n_consistent": len(d["consistent"]),
                                "n_inconsistent": len(d["inconsistent"]),
                            }
                            if has_betas
                            else {}
                        ),
                    }
                    for gene, d in pqtl_counts.items()
                ],
                key=lambda x: -x["n_variants"],
            )

            eqtl_genes = sorted(
                [
                    {
                        "gene": key.split("||")[0],
                        "tissue": key.split("||")[1],
                        "resource": ", ".join(sorted(d["resources"])),
                        "dataset": ", ".join(sorted(d["datasets"])),
                        "n_variants": len(d["variants"]),
                        **(
                            {
                                "n_consistent": len(d["consistent"]),
                                "n_inconsistent": len(d["inconsistent"]),
                            }
                            if has_betas
                            else {}
                        ),
                    }
                    for key, d in eqtl_counts.items()
                ],
                key=lambda x: -x["n_variants"],
            )

            caqtl_tissues = sorted(
                [
                    {
                        "tissue": tissue,
                        "resource": ", ".join(sorted(d["resources"])),
                        "dataset": ", ".join(sorted(d["datasets"])),
                        "n_variants": len(d["variants"]),
                    }
                    for tissue, d in caqtl_counts.items()
                ],
                key=lambda x: -x["n_variants"],
            )

            tissue_enrichment = sorted(
                [
                    {"tissue": tissue, "n_eqtl_variants": len(vids)}
                    for tissue, vids in tissue_eqtl_variants.items()
                ],
                key=lambda x: -x["n_eqtl_variants"],
            )

            variant_genes = [
                {"variant": g["variant"], "nearest_gene": g["gene"], "distance": g["distance"]}
                for g in gene_results
            ]

            return {
                "success": True,
                "n_variants": len(variant_ids),
                "n_variants_with_cs": len(variants_with_cs),
                "input_has_betas": has_betas,
                "gwas_phenotypes": gwas_phenotypes,
                "pqtl_genes": pqtl_genes,
                "eqtl_genes": eqtl_genes,
                "caqtl_tissues": caqtl_tissues,
                "tissue_enrichment": tissue_enrichment,
                "pqtl_summary": {"n_variants_with_pqtl": len(pqtl_variants)},
                "variant_genes": variant_genes,
            }

        except Exception as e:
            logger.error(f"Error in analyze_variant_list: {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    @staticmethod
    def _parse_variant_list(text: str) -> list[dict[str, Any]]:
        """Parse a variant list with optional beta/se/pvalue columns.

        Accepts one variant per line, tab or comma separated.
        Variant format: chr:pos:ref:alt (chr prefix optional).
        Optional header row detected by first field not matching variant pattern.
        """
        # canonical form uses : as CPRA separator
        variant_pattern = re.compile(
            r"^(?:chr)?(\d{1,2}|X|Y|MT):(\d+):([ACGT]+):([ACGT]+)$", re.IGNORECASE
        )
        # accepted CPRA separators: : - _ | / \
        cpra_sep_pattern = re.compile(r"[-_|/\\]")
        results = []

        def _normalize_variant(raw: str) -> re.Match | None:
            """Try to match a variant, normalizing CPRA separators and chr23->X."""
            m = variant_pattern.match(raw)
            if m:
                return m
            normalized = cpra_sep_pattern.sub(":", raw)
            # convert chr23 -> chrX
            normalized = re.sub(r"^(?:chr)?23:", "X:", normalized, flags=re.IGNORECASE)
            return variant_pattern.match(normalized)

        # normalize literal \n (from inline pasting) to actual newlines
        text = text.replace("\\n", "\n")

        # if input is a single line with space-separated variants, split into multiple lines
        raw_lines = text.strip().splitlines()
        if len(raw_lines) == 1 and "\t" not in raw_lines[0] and "," not in raw_lines[0]:
            tokens = raw_lines[0].split()
            if len(tokens) > 1 and all(_normalize_variant(t) for t in tokens):
                raw_lines = tokens

        lines = [line.strip() for line in raw_lines if line.strip()]
        if not lines:
            return []

        # detect field separator: tab > spaces > comma
        if "\t" in lines[0]:
            sep = "\t"
        elif "," in lines[0]:
            sep = ","
        else:
            sep = None  # split on whitespace

        def _split_fields(line: str) -> list[str]:
            if sep is None:
                return line.split()
            return line.split(sep)

        # detect header row
        first_fields = _split_fields(lines[0])
        first_field = first_fields[0].strip()
        has_header = not _normalize_variant(first_field)
        start_idx = 1 if has_header else 0

        # detect column positions from header
        col_map: dict[str, int] = {}
        if has_header:
            for i, col in enumerate(first_fields):
                col_lower = col.strip().lower()
                if col_lower in ("variant", "varid", "var_id", "snp", "id"):
                    col_map["variant"] = i
                elif col_lower in ("beta", "effect"):
                    col_map["beta"] = i
                elif col_lower in ("se", "stderr", "standard_error"):
                    col_map["se"] = i
                elif col_lower in ("pvalue", "p", "pval", "p_value"):
                    col_map["pvalue"] = i

        for line in lines[start_idx:]:
            fields = [f.strip() for f in _split_fields(line)]
            if not fields:
                continue

            # get variant from mapped column or first field
            var_idx = col_map.get("variant", 0)
            if var_idx >= len(fields):
                continue
            raw_var = fields[var_idx]

            m = _normalize_variant(raw_var)
            if not m:
                continue

            chrom = m.group(1)
            if chrom == "23":
                chrom = "X"
            variant_id = f"{chrom}:{m.group(2)}:{m.group(3).upper()}:{m.group(4).upper()}"

            entry: dict[str, Any] = {"variant": variant_id}

            # parse optional stats columns
            for stat_name in ("beta", "se", "pvalue"):
                idx = col_map.get(stat_name, None)
                if idx is None and not has_header:
                    # positional: variant, beta, se, pvalue
                    positional = {"beta": 1, "se": 2, "pvalue": 3}
                    idx = positional.get(stat_name)
                if idx is not None and idx < len(fields):
                    try:
                        entry[stat_name] = float(fields[idx])
                    except (ValueError, TypeError):
                        entry[stat_name] = None
                else:
                    entry[stat_name] = None

            results.append(entry)

        return results

    async def get_nearest_genes(
        self,
        variant: str,
        gene_type: str = "protein_coding",
        n: int = 3,
        max_distance: int = 1000000,
        gencode_version: str | None = None,
        return_hgnc_symbol_if_only_ensg: bool = False,
    ) -> dict[str, Any]:
        """Get genes nearest to a variant."""
        try:
            params: dict[str, Any] = {
                "format": "json",
                "gene_type": gene_type,
                "n": n,
                "max_distance": max_distance,
                "return_hgnc_symbol_if_only_ensg": return_hgnc_symbol_if_only_ensg,
            }
            if gencode_version:
                params["gencode_version"] = gencode_version

            resp = await self.client.get(
                f"{self.base_url}/v1/nearest_genes/{_seg(variant)}",
                params=params,
            )
            if resp.status_code == 200:
                results = resp.json()
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "variant": variant,
                    "genes": results,
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(f"Error in get_nearest_genes({variant}): {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_genes_in_region(
        self,
        chr: str,
        start: int,
        end: int,
        gene_type: str = "protein_coding",
        gencode_version: str | None = None,
    ) -> dict[str, Any]:
        """Get all genes in a genomic region."""
        try:
            params: dict[str, Any] = {
                "format": "json",
                "gene_type": gene_type,
            }
            if gencode_version:
                params["gencode_version"] = gencode_version

            resp = await self.client.get(
                f"{self.base_url}/v1/genes_in_region/{_seg(chr)}/{_seg(start)}/{_seg(end)}",
                params=params,
            )
            if resp.status_code == 200:
                results = resp.json()
                return {
                    "success": True,
                    **self._columns_meta(resp),
                    "region": f"{chr}:{start}-{end}",
                    "genes": results,
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_genes_in_region({chr}:{start}-{end}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_gene_group_members(
        self,
        group_id: int | None = None,
        group_name: str | None = None,
        exclude_olfactory: bool = True,
    ) -> dict[str, Any]:
        """Enumerate the member genes of an HGNC gene group by id or name."""
        # exactly one of group_id/group_name is required
        provided = sum(x is not None for x in (group_id, group_name))
        if provided != 1:
            return {
                "success": False,
                "error": "Provide exactly one of 'group_id' or 'group_name'",
            }

        params: dict[str, Any] = (
            {"group_id": group_id} if group_id is not None else {"group_name": group_name}
        )
        # default to excluding olfactory receptors: they are GPCRs that dominate
        # large families by sheer count and are rarely the analysis target
        params["exclude_olfactory"] = exclude_olfactory

        try:
            resp = await self.client.get(f"{self.base_url}/v1/gene_group/members", params=params)
            if resp.status_code == 200:
                data = resp.json()
                count = data.get("count", 0)
                result: dict[str, Any] = {
                    "success": True,
                    **self._columns_meta(resp),
                    "group_id": data.get("group_id"),
                    "group_name": data.get("group_name"),
                    "exclude_olfactory": data.get("exclude_olfactory", exclude_olfactory),
                    "count": count,
                    "members": data.get("members", []),
                }
                if not count:
                    # the API loaded but has no members for this group yet (gene-group
                    # files may not be loaded) — not an error, just nothing to return
                    result["message"] = (
                        "Gene group has no members yet; gene-group data may not be loaded."
                    )
                return result
            if resp.status_code == 404:
                queried = (
                    f"group_id={group_id}" if group_id is not None else f"group_name={group_name!r}"
                )
                return {"success": False, "error": f"Unknown gene group ({queried})"}
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in get_gene_group_members(group_id={group_id}, group_name={group_name!r}): "
                f"{e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def normalize_gene_symbols(self, symbols: list[str]) -> dict[str, Any]:
        """Resolve previous/alias gene symbols to current approved HGNC symbols."""
        cleaned = [s.strip() for s in (symbols or []) if s and s.strip()]
        if not cleaned:
            return {
                "success": False,
                "error": "Provide a non-empty list of gene symbols",
            }

        # gene symbols never contain commas, so comma-join is a safe query encoding
        joined = ",".join(cleaned)

        try:
            resp = await self.client.get(
                f"{self.base_url}/v1/gene/normalize", params={"symbols": joined}
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "success": True,
                    "mappings": data.get("mappings", []),
                    "unresolved": data.get("unresolved", []),
                }
            return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
        except Exception as e:
            logger.error(
                f"Error in normalize_gene_symbols(symbols={cleaned}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # MGI / MouseMine
    # -------------------------------------------------------------------------

    # MouseMine InterMine endpoint — JSON-encoded PathQuery results.
    # Templates would be friendlier but pin us to JAX-named templates that
    # change over releases. Inline PathQuery XML keeps this self-contained.
    _MOUSEMINE_URL = "https://www.mousemine.org/mousemine/service/query/results"
    # MouseMine is a public best-effort instance and is regularly slow; cap the wait so a
    # hung upstream can't hold an MCP tool call open. Each _mgi_* helper issues one query,
    # so this is also the worst case for the whole search_mgi call.
    _MOUSEMINE_TIMEOUT = 20.0
    _MGI_MARKER_URL = "https://www.informatics.jax.org/marker"
    _MGI_ALLELE_URL = "https://www.informatics.jax.org/allele"

    async def search_mgi(
        self,
        query: str,
        query_type: str = "gene_phenotypes",
        species: str = "mouse",
        max_results: int = 25,
    ) -> dict[str, Any]:
        """Search MGI (Mouse Genome Informatics) via MouseMine for curated
        mouse phenotypes, alleles, and human-mouse orthologs.
        """
        size = max(1, min(max_results, 100))
        try:
            if query_type == "gene_phenotypes":
                results = await self._mgi_gene_phenotypes(query, size)
            elif query_type == "phenotype_genes":
                results = await self._mgi_phenotype_genes(query, size)
            elif query_type == "allele":
                results = await self._mgi_allele(query, size)
            elif query_type == "ortholog":
                results = await self._mgi_ortholog(query, species, size)
            else:
                return {
                    "success": False,
                    "error": f"Unknown query_type: {query_type}",
                }

            # _mgi_* helpers may surface an upstream HTTP error as a dict
            if isinstance(results, dict) and results.get("_error"):
                return {"success": False, "error": results["_error"]}

            return {
                "success": True,
                "query": query,
                "query_type": query_type,
                "returned": len(results),
                "results": results,
                "source": "mgi",
            }
        except Exception as e:
            logger.error(
                f"Error in search_mgi({query!r}, type={query_type}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def _mousemine_query(self, path_query_xml: str, size: int) -> dict[str, Any]:
        """Execute a MouseMine PathQuery and return the parsed JSON body.

        Returns the raw InterMine response dict on success, or a sentinel
        {'_error': '...'} dict on HTTP failure so the caller can surface the
        error without raising.
        """
        params = {
            "query": path_query_xml,
            "format": "json",
            "size": str(size),
        }
        try:
            resp = await self.external_client.get(
                self._MOUSEMINE_URL, params=params, timeout=self._MOUSEMINE_TIMEOUT
            )
        except httpx.TimeoutException:
            # the connection succeeds and the read then hangs, so _ResilientAsyncClient's
            # ConnectError path never fires. Without this the timeout reaches search_mgi's
            # generic handler and a routine upstream outage is reported to the user as an
            # internal error and to the log as a traceback.
            logger.warning("MouseMine did not respond within %ss", self._MOUSEMINE_TIMEOUT)
            return {"_error": MOUSEMINE_UNAVAILABLE_MSG}
        if resp.status_code != 200:
            # truncate body to keep error messages bounded
            body = (resp.text or "")[:200]
            return {"_error": f"MouseMine HTTP {resp.status_code}: {body}"}
        return resp.json()

    @staticmethod
    def _marker_url(mgi_id: str | None) -> str | None:
        if not mgi_id:
            return None
        return f"{ToolExecutor._MGI_MARKER_URL}/{mgi_id}"

    @staticmethod
    def _allele_url(mgi_id: str | None) -> str | None:
        if not mgi_id:
            return None
        return f"{ToolExecutor._MGI_ALLELE_URL}/{mgi_id}"

    async def _mgi_gene_phenotypes(
        self, gene_symbol: str, size: int
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Look up MP phenotype terms and alleles for a gene symbol.

        MouseMine attaches MP annotations to genotypes that involve an allele
        of the gene. We aggregate per-gene so a single gene row carries its
        phenotype term set and allele list.
        """
        # gene -> MP annotations through genotypes; also pull allele identifiers.
        # MouseMine no longer exposes Genotype.phenotypeTerms; MP terms are now
        # reached via Genotype.ontologyAnnotations.ontologyTerm, and the MPTerm
        # type constraint keeps disease (DOID) annotations out of the phenotype
        # set. Mouse is selected by NCBI taxon id (10090) because its organism
        # shortName is "M. musculus/domesticus", not "M. musculus".
        pheno_xml = (
            '<query name="" model="genomic" '
            'view="Gene.primaryIdentifier Gene.symbol Gene.name '
            "Gene.alleles.genotypes.ontologyAnnotations.ontologyTerm.identifier "
            "Gene.alleles.genotypes.ontologyAnnotations.ontologyTerm.name "
            "Gene.alleles.primaryIdentifier Gene.alleles.symbol "
            'Gene.alleles.name">'
            f'<constraint path="Gene.symbol" op="=" value={quoteattr(gene_symbol)}/>'
            '<constraint path="Gene.organism.taxonId" op="=" value="10090"/>'
            '<constraint path="Gene.alleles.genotypes.ontologyAnnotations'
            '.ontologyTerm" type="MPTerm"/>'
            "</query>"
        )
        data = await self._mousemine_query(pheno_xml, size * 50)
        if "_error" in data:
            return data

        rows = data.get("results", [])
        # the view above produces one row per (gene, allele, MP term);
        # collapse by gene
        by_gene: dict[str, dict[str, Any]] = {}
        for r in rows:
            mgi_id = r[0]
            symbol = r[1]
            name = r[2]
            mp_id = r[3]
            mp_term = r[4]
            allele_id = r[5]
            allele_symbol = r[6]
            allele_name = r[7]

            entry = by_gene.setdefault(
                mgi_id or symbol,
                {
                    "mgi_id": mgi_id,
                    "symbol": symbol,
                    "name": name,
                    "phenotype_terms": [],
                    "alleles": [],
                    "url": self._marker_url(mgi_id),
                },
            )
            if mp_id and not any(p["mp_id"] == mp_id for p in entry["phenotype_terms"]):
                entry["phenotype_terms"].append({"mp_id": mp_id, "term": mp_term})
            if allele_id and not any(a["mgi_id"] == allele_id for a in entry["alleles"]):
                entry["alleles"].append(
                    {
                        "mgi_id": allele_id,
                        "symbol": allele_symbol,
                        "name": allele_name,
                        "url": self._allele_url(allele_id),
                    }
                )

        return list(by_gene.values())[:size]

    async def _mgi_phenotype_genes(
        self, term_query: str, size: int
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Look up genes annotated to an MP term (identifier or term name)."""
        # distinguish MP:NNNNNNN identifier from a free-text term name
        is_mp_id = term_query.upper().startswith("MP:")
        if is_mp_id:
            term_constraint = (
                '<constraint path="OntologyAnnotation.ontologyTerm.identifier" '
                f'op="=" value={quoteattr(term_query.upper())}/>'
            )
        else:
            # InterMine string-substring match is LIKE with * wildcards;
            # wrap with * on both sides for case-insensitive substring search
            term_constraint = (
                '<constraint path="OntologyAnnotation.ontologyTerm.name" '
                f'op="LIKE" value={quoteattr(f"*{term_query}*")}/>'
            )

        # MP annotations in MouseMine are attached to Genotype subjects; we
        # traverse subject.alleles.feature to reach the annotated gene. If this
        # path ever returns empty in practice, the alternative to try is
        # OntologyAnnotation.subject.featureGenotypes.feature.
        xml = (
            '<query name="" model="genomic" '
            'view="OntologyAnnotation.ontologyTerm.identifier '
            "OntologyAnnotation.ontologyTerm.name "
            "OntologyAnnotation.subject.alleles.feature.primaryIdentifier "
            "OntologyAnnotation.subject.alleles.feature.symbol "
            'OntologyAnnotation.subject.alleles.feature.name">'
            f"{term_constraint}"
            '<constraint path="OntologyAnnotation.ontologyTerm" type="MPTerm"/>'
            '<constraint path="OntologyAnnotation.subject" type="Genotype"/>'
            "</query>"
        )
        data = await self._mousemine_query(xml, size * 20)
        if "_error" in data:
            return data

        rows = data.get("results", [])
        by_gene: dict[str, dict[str, Any]] = {}
        for r in rows:
            mp_id = r[0]
            mp_term = r[1]
            mgi_id = r[2]
            symbol = r[3]
            name = r[4]
            if not mgi_id:
                continue
            entry = by_gene.setdefault(
                mgi_id,
                {
                    "mgi_id": mgi_id,
                    "symbol": symbol,
                    "name": name,
                    "phenotype_terms": [],
                    "url": self._marker_url(mgi_id),
                },
            )
            if mp_id and not any(p["mp_id"] == mp_id for p in entry["phenotype_terms"]):
                entry["phenotype_terms"].append({"mp_id": mp_id, "term": mp_term})

        return list(by_gene.values())[:size]

    async def _mgi_allele(
        self, allele_query: str, size: int
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Look up allele details by MGI allele ID or symbol."""
        is_mgi_id = allele_query.upper().startswith("MGI:")
        constraint_path = "Allele.primaryIdentifier" if is_mgi_id else "Allele.symbol"
        constraint_value = allele_query.upper() if is_mgi_id else allele_query

        # MP terms hang off Genotype.ontologyAnnotations.ontologyTerm (the old
        # Genotype.phenotypeTerms field is gone); the MPTerm type constraint
        # keeps disease (DOID) annotations out of the phenotype set.
        xml = (
            '<query name="" model="genomic" '
            'view="Allele.primaryIdentifier Allele.symbol Allele.name '
            "Allele.alleleType Allele.feature.primaryIdentifier "
            "Allele.feature.symbol Allele.feature.name "
            "Allele.genotypes.ontologyAnnotations.ontologyTerm.identifier "
            'Allele.genotypes.ontologyAnnotations.ontologyTerm.name">'
            f'<constraint path="{constraint_path}" op="=" '
            f"value={quoteattr(constraint_value)}/>"
            '<constraint path="Allele.genotypes.ontologyAnnotations'
            '.ontologyTerm" type="MPTerm"/>'
            "</query>"
        )
        data = await self._mousemine_query(xml, size * 50)
        if "_error" in data:
            return data

        rows = data.get("results", [])
        by_allele: dict[str, dict[str, Any]] = {}
        for r in rows:
            allele_id = r[0]
            allele_symbol = r[1]
            allele_name = r[2]
            allele_type = r[3]
            gene_id = r[4]
            gene_symbol = r[5]
            gene_name = r[6]
            mp_id = r[7]
            mp_term = r[8]

            entry = by_allele.setdefault(
                allele_id or allele_symbol,
                {
                    "mgi_id": gene_id,
                    "symbol": gene_symbol,
                    "name": gene_name,
                    "alleles": [
                        {
                            "mgi_id": allele_id,
                            "symbol": allele_symbol,
                            "name": allele_name,
                            "allele_type": allele_type,
                            "url": self._allele_url(allele_id),
                        }
                    ],
                    "phenotype_terms": [],
                    "url": self._marker_url(gene_id),
                },
            )
            if mp_id and not any(p["mp_id"] == mp_id for p in entry["phenotype_terms"]):
                entry["phenotype_terms"].append({"mp_id": mp_id, "term": mp_term})

        return list(by_allele.values())[:size]

    async def _mgi_ortholog(
        self, gene_symbol: str, species: str, size: int
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Look up mouse-human orthologs of a gene symbol.

        species='human' means the input is a human gene and we want mouse
        orthologs; species='mouse' is the inverse direction.
        """
        # Select the source organism by NCBI taxon id (human 9606, mouse 10090)
        # rather than shortName, since mouse's shortName is "M. musculus/
        # domesticus" and an "M. musculus" match returns nothing.
        source_taxon = "9606" if species == "human" else "10090"
        xml = (
            '<query name="" model="genomic" '
            'view="Gene.primaryIdentifier Gene.symbol Gene.name '
            "Gene.homologues.homologue.primaryIdentifier "
            "Gene.homologues.homologue.symbol "
            "Gene.homologues.homologue.name "
            'Gene.homologues.homologue.organism.shortName">'
            f'<constraint path="Gene.symbol" op="=" value={quoteattr(gene_symbol)}/>'
            f'<constraint path="Gene.organism.taxonId" op="=" '
            f'value="{source_taxon}"/>'
            "</query>"
        )
        data = await self._mousemine_query(xml, size * 10)
        if "_error" in data:
            return data

        rows = data.get("results", [])
        by_gene: dict[str, dict[str, Any]] = {}
        for r in rows:
            mgi_id = r[0]
            symbol = r[1]
            name = r[2]
            ortho_id = r[3]
            ortho_symbol = r[4]
            ortho_name = r[5]
            ortho_organism = r[6]

            entry = by_gene.setdefault(
                mgi_id or symbol,
                {
                    "mgi_id": mgi_id,
                    "symbol": symbol,
                    "name": name,
                    "orthologs": [],
                    "url": self._marker_url(mgi_id),
                },
            )
            if ortho_id and not any(o["mgi_id"] == ortho_id for o in entry["orthologs"]):
                entry["orthologs"].append(
                    {
                        "mgi_id": ortho_id,
                        "symbol": ortho_symbol,
                        "name": ortho_name,
                        "organism": ortho_organism,
                    }
                )

        return list(by_gene.values())[:size]

    # -------------------------------------------------------------------------
    # cBioPortal
    # -------------------------------------------------------------------------

    # Public cBioPortal REST API. Public studies need no authentication; the data
    # is ODbL-licensed, so every result carries the attribution string below and
    # study-level citations where we have them.
    _CBIO_API = "https://www.cbioportal.org/api"
    _CBIO_STUDY_URL = "https://www.cbioportal.org/study/summary"

    _CBIO_ATTRIBUTION = "Data from cBioPortal (ODbL). Cite cBioPortal and the originating studies."

    # cBioPortal is majority GRCh37 and does not lift over, so genomic coordinates
    # from it must never be compared against this suite's GRCh38 positions. Gene
    # symbols and protein changes are build-independent, which is why every query
    # type here keys on those and reports coordinates only tagged with their build.
    _CBIO_BUILD_NOTE = (
        "cBioPortal reports each record on the build of its source study (mostly "
        "GRCh37) and does not lift over. This suite is GRCh38, so do NOT compare "
        "these genomic coordinates with GRCh38 positions. Gene symbol and protein "
        "change are build-independent — match on those. To go from a GRCh38 "
        "variant to a protein change first, use get_variant_protein_effect."
    )

    # mutations/fetch returns one record per mutated sample, so a hot gene is huge
    # pan-cancer (TP53 is ~142k records / ~100 MB). Above this many records we drop
    # to the curated cohort below, which keeps TP53 at ~23k records / ~17 MB.
    _CBIO_MAX_MUTATION_RECORDS = 25000

    # TCGA PanCancer Atlas plus the MSK pan-cancer cohorts: large, broadly
    # non-overlapping, and deep enough to rank hotspots for genes too hot to fetch
    # whole. Used only as the fallback scope, never silently for normal genes.
    _CBIO_CURATED_STUDY_IDS = frozenset({"msk_impact_2017", "msk_chord_2024"})
    _CBIO_CURATED_SUFFIX = "pan_can_atlas"

    # discrete CNA levels as returned by genomic-data-counts
    _CBIO_CNA_LABELS = {
        "2": "amplification",
        "1": "gain",
        "0": "diploid",
        "-1": "shallow_deletion",
        "-2": "deep_deletion",
    }

    async def search_cbioportal(
        self,
        query: str,
        query_type: str = "gene_summary",
        cancer_types: list[str] | None = None,
        max_results: int = 25,
    ) -> dict[str, Any]:
        """Search cBioPortal for somatic alteration frequencies in cancer cohorts."""
        size = max(1, min(max_results, 100))
        try:
            if query_type == "gene_summary":
                result = await self._cbio_gene_summary(query)
            elif query_type == "gene_by_cancer_type":
                result = await self._cbio_gene_by_cancer_type(query, cancer_types, size)
            elif query_type == "gene_mutations":
                result = await self._cbio_gene_mutations(query, size)
            elif query_type == "gene_fusions":
                result = await self._cbio_gene_fusions(query, size)
            elif query_type == "variant_hotspot":
                result = await self._cbio_variant_hotspot(query)
            elif query_type == "study_search":
                result = await self._cbio_study_search(query, size)
            else:
                return {
                    "success": False,
                    "error": f"Unknown query_type: {query_type}",
                }

            if isinstance(result, dict) and result.get("_error"):
                return {"success": False, "error": result["_error"]}

            return {
                "success": True,
                "query": query,
                "query_type": query_type,
                "source": "cbioportal",
                "attribution": self._CBIO_ATTRIBUTION,
                **result,
            }
        except Exception as e:
            logger.error(
                f"Error in search_cbioportal({query!r}, type={query_type}): {e}\n"
                f"{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # --- transport -----------------------------------------------------------

    async def _cbio_get(
        self, path: str, params: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> Any:
        """GET a cBioPortal endpoint. Returns parsed JSON, or a {'_error': ...}
        sentinel on HTTP failure so callers can surface it without raising."""
        resp = await self.external_client.get(
            f"{self._CBIO_API}{path}", params=params, timeout=timeout
        )
        if resp.status_code != 200:
            return {"_error": f"cBioPortal HTTP {resp.status_code}: {(resp.text or '')[:200]}"}
        return resp.json()

    async def _cbio_post(
        self,
        path: str,
        body: Any,
        params: dict[str, Any] | None = None,
        timeout: float = 120.0,
    ) -> Any:
        """POST to a cBioPortal endpoint, with the same error sentinel as _cbio_get.

        The timeout is generous because the pan-cancer fetches legitimately take
        several seconds against 539 studies.
        """
        resp = await self.external_client.post(
            f"{self._CBIO_API}{path}", json=body, params=params, timeout=timeout
        )
        if resp.status_code != 200:
            return {"_error": f"cBioPortal HTTP {resp.status_code}: {(resp.text or '')[:200]}"}
        return resp.json()

    async def _cbio_count(self, path: str, body: Any) -> int | dict[str, Any]:
        """Ask how many records a fetch would return, without downloading them.

        projection=META returns an empty body and a total-count header, which is
        what makes the size guard in _cbio_gene_mutations cheap (~0.4s).
        """
        resp = await self.external_client.post(
            f"{self._CBIO_API}{path}",
            json=body,
            params={"projection": "META"},
            timeout=60.0,
        )
        if resp.status_code != 200:
            return {"_error": f"cBioPortal HTTP {resp.status_code}: {(resp.text or '')[:200]}"}
        try:
            return int(resp.headers.get("total-count", 0))
        except ValueError:
            return {"_error": "cBioPortal returned a non-numeric total-count header"}

    # --- cached metadata -----------------------------------------------------

    async def _cbio_get_studies(self) -> list[dict[str, Any]] | dict[str, Any]:
        if self._cbio_studies is None:
            data = await self._cbio_get("/studies", {"projection": "SUMMARY"})
            if isinstance(data, dict):
                return data
            self._cbio_studies = data
        return self._cbio_studies

    async def _cbio_get_profiles(self) -> list[dict[str, Any]] | dict[str, Any]:
        if self._cbio_profiles is None:
            data = await self._cbio_get("/molecular-profiles", {"pageSize": 10000})
            if isinstance(data, dict):
                return data
            self._cbio_profiles = data
        return self._cbio_profiles

    async def _cbio_profile_ids(
        self, alteration_type: str, study_ids: set[str] | None = None
    ) -> list[str] | dict[str, Any]:
        profiles = await self._cbio_get_profiles()
        if isinstance(profiles, dict):
            return profiles
        return [
            p["molecularProfileId"]
            for p in profiles
            if p.get("molecularAlterationType") == alteration_type
            and (study_ids is None or p.get("studyId") in study_ids)
        ]

    async def _cbio_resolve_gene(self, symbol: str) -> dict[str, Any]:
        """Resolve a HUGO symbol to its Entrez gene id."""
        data = await self._cbio_get(f"/genes/{quote(symbol.strip().upper(), safe='')}")
        if isinstance(data, dict) and data.get("_error"):
            if "HTTP 404" in data["_error"]:
                return {"_error": f"Gene not found in cBioPortal: {symbol}"}
            return data
        return {
            "hugo_symbol": data.get("hugoGeneSymbol"),
            "entrez_gene_id": data.get("entrezGeneId"),
            "gene_type": data.get("type"),
        }

    @staticmethod
    def _cbio_normalize_label(label: str) -> str:
        """Fold the free-text CANCER_TYPE values studies use into one key.

        Studies spell the same disease differently ("Non Small Cell Lung Cancer"
        vs "Non-Small Cell Lung Cancer"), and leaving them split understates the
        sample counts of the biggest cancer types.
        """
        return re.sub(r"[^a-z0-9]+", " ", (label or "").lower()).strip()

    @staticmethod
    def _cbio_gene_filter(
        entrez_gene_id: int, symbol: str, profile_ids: list[str]
    ) -> dict[str, Any]:
        """StudyViewFilter gene filter selecting samples altered in one gene.

        The include* flags mirror what the cBioPortal web UI sends with all
        annotation filters switched off — omitting them silently drops mutations
        whose driver status or germline/somatic status is unknown.
        """
        return {
            "molecularProfileIds": profile_ids,
            "geneQueries": [
                [
                    {
                        "hugoGeneSymbol": symbol,
                        "entrezGeneId": entrez_gene_id,
                        "includeSomatic": True,
                        "includeGermline": True,
                        "includeUnknownStatus": True,
                        "includeDriver": True,
                        "includeVUS": True,
                        "includeUnknownOncogenicity": True,
                        "includeUnknownTier": True,
                        "tiersBooleanMap": {},
                    }
                ]
            ],
        }

    @staticmethod
    def _cbio_counts_by_label(payload: Any) -> dict[str, dict[str, Any]]:
        """Fold a clinical-data-counts response into {normalized: {label, count}}."""
        entries = payload if isinstance(payload, list) else [payload]
        merged: dict[str, dict[str, Any]] = {}
        for entry in entries:
            for c in (entry or {}).get("counts", []):
                key = ToolExecutor._cbio_normalize_label(c.get("value", ""))
                if not key:
                    continue
                row = merged.setdefault(key, {"label": c.get("value"), "count": 0})
                row["count"] += c.get("count", 0)
        return merged

    async def _cbio_cancer_type_denominators(self) -> dict[str, dict[str, Any]]:
        """Samples with mutation data, broken down by cancer type.

        Gene-independent, so it is fetched once and reused. genomicProfiles
        restricts to samples that actually have a mutation profile — without it
        the counts include unsequenced samples and every frequency comes out low.
        """
        if self._cbio_denominators is None:
            studies = await self._cbio_get_studies()
            if isinstance(studies, dict):
                return studies
            body = {
                "attributes": [{"attributeId": "CANCER_TYPE"}],
                "studyViewFilter": {
                    "studyIds": [s["studyId"] for s in studies],
                    "genomicProfiles": [["mutations"]],
                },
            }
            data = await self._cbio_post("/clinical-data-counts/fetch", body)
            if isinstance(data, dict) and data.get("_error"):
                return data
            self._cbio_denominators = self._cbio_counts_by_label(data)
        return self._cbio_denominators

    # --- query handlers ------------------------------------------------------

    async def _cbio_gene_summary(self, symbol: str) -> dict[str, Any]:
        """Pan-cancer somatic mutation and copy-number frequency for one gene."""
        gene = await self._cbio_resolve_gene(symbol)
        if gene.get("_error"):
            return gene

        studies = await self._cbio_get_studies()
        if isinstance(studies, dict):
            return studies
        study_ids = [s["studyId"] for s in studies]

        gene_filter = [{"hugoGeneSymbol": gene["hugo_symbol"], "profileType": "mutations"}]
        cna_filter = [{"hugoGeneSymbol": gene["hugo_symbol"], "profileType": "cna"}]
        mut_body = {"genomicDataFilters": gene_filter, "studyViewFilter": {"studyIds": study_ids}}
        cna_body = {"genomicDataFilters": cna_filter, "studyViewFilter": {"studyIds": study_ids}}

        mut_data, cna_data = await asyncio.gather(
            self._cbio_post("/mutation-data-counts/fetch", mut_body, {"projection": "SUMMARY"}),
            self._cbio_post("/genomic-data-counts/fetch", cna_body),
        )
        if isinstance(mut_data, dict) and mut_data.get("_error"):
            return mut_data

        result: dict[str, Any] = {"gene": gene, "pan_cancer": {}}

        counts = {c["value"]: c["count"] for c in (mut_data[0]["counts"] if mut_data else [])}
        mutated = counts.get("MUTATED", 0)
        profiled = mutated + counts.get("NOT_MUTATED", 0)
        result["pan_cancer"]["mutation"] = {
            "altered_samples": mutated,
            "profiled_samples": profiled,
            "frequency": round(mutated / profiled, 5) if profiled else None,
            "not_profiled_samples": counts.get("NOT_PROFILED", 0),
        }

        # CNA counts are per discrete level; "NA" means the sample has no CNA call
        # for this gene and must be excluded from the denominator.
        if not (isinstance(cna_data, dict) and cna_data.get("_error")) and cna_data:
            levels = {c["value"]: c["count"] for c in cna_data[0].get("counts", [])}
            cna_profiled = sum(v for k, v in levels.items() if k != "NA")
            result["pan_cancer"]["copy_number"] = {
                "profiled_samples": cna_profiled,
                "levels": {
                    self._CBIO_CNA_LABELS.get(k, k): {
                        "samples": v,
                        "frequency": round(v / cna_profiled, 5) if cna_profiled else None,
                    }
                    for k, v in levels.items()
                    if k != "NA" and k != "0"
                },
            }

        result["cohort"] = self._cbio_cohort_summary(studies)
        result["genome_build_note"] = self._CBIO_BUILD_NOTE
        result["url"] = (
            f"https://www.cbioportal.org/results/cancerTypesSummary"
            f"?gene_list={quote(gene['hugo_symbol'] or symbol)}"
        )
        return result

    async def _cbio_gene_by_cancer_type(
        self, symbol: str, cancer_types: list[str] | None, size: int
    ) -> dict[str, Any]:
        """Somatic mutation frequency for one gene, broken down by cancer type.

        Cancer type comes from each sample's CANCER_TYPE clinical attribute rather
        than its study's headline cancer type — otherwise the large pan-cancer
        cohorts (MSK-IMPACT is ~10k samples) all collapse into "Mixed".
        """
        gene = await self._cbio_resolve_gene(symbol)
        if gene.get("_error"):
            return gene

        studies = await self._cbio_get_studies()
        if isinstance(studies, dict):
            return studies
        profile_ids = await self._cbio_profile_ids("MUTATION_EXTENDED")
        if isinstance(profile_ids, dict):
            return profile_ids

        num_body = {
            "attributes": [{"attributeId": "CANCER_TYPE"}],
            "studyViewFilter": {
                "studyIds": [s["studyId"] for s in studies],
                "geneFilters": [
                    self._cbio_gene_filter(gene["entrez_gene_id"], gene["hugo_symbol"], profile_ids)
                ],
            },
        }
        num_data, denominators = await asyncio.gather(
            self._cbio_post("/clinical-data-counts/fetch", num_body),
            self._cbio_cancer_type_denominators(),
        )
        if isinstance(num_data, dict) and num_data.get("_error"):
            return num_data
        if isinstance(denominators, dict) and denominators.get("_error"):
            return denominators

        numerators = self._cbio_counts_by_label(num_data)
        wanted = {self._cbio_normalize_label(c) for c in cancer_types} if cancer_types else None

        rows = []
        for key, num in numerators.items():
            if wanted is not None and key not in wanted:
                continue
            den = denominators.get(key)
            if not den or not den["count"]:
                continue
            rows.append(
                {
                    "cancer_type": den["label"],
                    "altered_samples": num["count"],
                    "profiled_samples": den["count"],
                    "frequency": round(num["count"] / den["count"], 5),
                }
            )

        # a 2-of-3 "frequency" from a tiny cohort outranks every real signal
        min_cohort = 100
        ranked = sorted(
            (r for r in rows if r["profiled_samples"] >= min_cohort),
            key=lambda r: -r["frequency"],
        )
        small = [r for r in rows if r["profiled_samples"] < min_cohort]

        return {
            "gene": gene,
            "returned": len(ranked[:size]),
            "results": ranked[:size],
            "cancer_types_matched": len(rows),
            "cancer_types_below_min_cohort": len(small),
            "min_cohort_samples": min_cohort,
            "denominator_basis": (
                "samples with any mutation profile in that cancer type. This is not "
                "gene-panel aware: a sample sequenced on a panel that omits this gene "
                "still counts in the denominator, so frequencies are lower bounds. "
                "Compare against not_profiled_samples from gene_summary to judge how "
                "much panel coverage varies for this gene."
            ),
            "genome_build_note": self._CBIO_BUILD_NOTE,
            "url": (
                f"https://www.cbioportal.org/results/cancerTypesSummary"
                f"?gene_list={quote(gene['hugo_symbol'] or symbol)}"
            ),
        }

    async def _cbio_gene_mutations(self, symbol: str, size: int) -> dict[str, Any]:
        """Recurrent protein changes (hotspots) for one gene across all cohorts."""
        gene = await self._cbio_resolve_gene(symbol)
        if gene.get("_error"):
            return gene

        profile_ids = await self._cbio_profile_ids("MUTATION_EXTENDED")
        if isinstance(profile_ids, dict):
            return profile_ids

        body = {"molecularProfileIds": profile_ids, "entrezGeneIds": [gene["entrez_gene_id"]]}
        total = await self._cbio_count("/mutations/fetch", body)
        if isinstance(total, dict):
            return total

        scope = "all_studies"
        if total > self._CBIO_MAX_MUTATION_RECORDS:
            studies = await self._cbio_get_studies()
            if isinstance(studies, dict):
                return studies
            curated = {
                s["studyId"]
                for s in studies
                if s["studyId"] in self._CBIO_CURATED_STUDY_IDS
                or self._CBIO_CURATED_SUFFIX in s["studyId"]
            }
            curated_ids = await self._cbio_profile_ids("MUTATION_EXTENDED", curated)
            if isinstance(curated_ids, dict):
                return curated_ids
            body = {"molecularProfileIds": curated_ids, "entrezGeneIds": [gene["entrez_gene_id"]]}
            scope = "curated_cohort"

        data = await self._cbio_post("/mutations/fetch", body, {"projection": "SUMMARY"})
        if isinstance(data, dict) and data.get("_error"):
            return data

        by_change: dict[str, dict[str, Any]] = {}
        seen: dict[str, set[str]] = defaultdict(set)
        builds: dict[str, int] = defaultdict(int)
        for rec in data:
            change = rec.get("proteinChange") or "(unspecified)"
            entry = by_change.setdefault(
                change,
                {
                    "protein_change": change,
                    "protein_position": rec.get("proteinPosStart"),
                    "mutation_type": rec.get("mutationType"),
                    "sample_count": 0,
                    "coordinates_by_build": {},
                },
            )
            key = rec.get("uniqueSampleKey") or f"{rec.get('studyId')}:{rec.get('sampleId')}"
            if key in seen[change]:
                continue
            seen[change].add(key)
            entry["sample_count"] += 1

            build = rec.get("ncbiBuild") or "unknown"
            builds[build] += 1
            # keyed by build and never merged: the same protein change sits at
            # different genomic positions in GRCh37 and GRCh38
            entry["coordinates_by_build"].setdefault(
                build,
                {
                    "chromosome": rec.get("chr"),
                    "start_position": rec.get("startPosition"),
                    "reference_allele": rec.get("referenceAllele"),
                    "variant_allele": rec.get("variantAllele"),
                },
            )

        ranked = sorted(by_change.values(), key=lambda e: -e["sample_count"])
        return {
            "gene": gene,
            "returned": len(ranked[:size]),
            "results": ranked[:size],
            "distinct_protein_changes": len(by_change),
            "total_mutation_records": total,
            "records_analyzed": len(data),
            "scope": scope,
            "scope_note": (
                "Counts come from the TCGA PanCancer Atlas and MSK pan-cancer "
                "cohorts, not every study: the full set exceeded "
                f"{self._CBIO_MAX_MUTATION_RECORDS} records. Rankings hold, absolute "
                "counts are lower than pan-cancer totals."
                if scope == "curated_cohort"
                else "All cBioPortal studies with mutation data."
            ),
            "genome_builds": dict(builds),
            "genome_build_note": self._CBIO_BUILD_NOTE,
            "url": (
                f"https://www.cbioportal.org/results/mutations"
                f"?gene_list={quote(gene['hugo_symbol'] or symbol)}"
            ),
        }

    async def _cbio_gene_fusions(self, symbol: str, size: int) -> dict[str, Any]:
        """Structural-variant (fusion) partners observed for one gene."""
        gene = await self._cbio_resolve_gene(symbol)
        if gene.get("_error"):
            return gene

        profile_ids = await self._cbio_profile_ids("STRUCTURAL_VARIANT")
        if isinstance(profile_ids, dict):
            return profile_ids

        data = await self._cbio_post(
            "/structural-variant/fetch",
            {"molecularProfileIds": profile_ids, "entrezGeneIds": [gene["entrez_gene_id"]]},
        )
        if isinstance(data, dict) and data.get("_error"):
            return data

        partners: dict[str, dict[str, Any]] = {}
        for rec in data:
            site1 = rec.get("site1HugoSymbol") or ""
            site2 = rec.get("site2HugoSymbol") or ""
            partner = site2 if site1 == gene["hugo_symbol"] else site1
            partner = partner or "(intergenic)"
            entry = partners.setdefault(
                partner,
                {
                    "partner_gene": partner,
                    "sample_count": 0,
                    "studies": set(),
                    "variant_classes": set(),
                },
            )
            entry["sample_count"] += 1
            entry["studies"].add(rec.get("studyId"))
            if rec.get("variantClass"):
                entry["variant_classes"].add(rec["variantClass"])

        ranked = sorted(partners.values(), key=lambda e: -e["sample_count"])[:size]
        for e in ranked:
            e["study_count"] = len(e["studies"])
            e["studies"] = sorted(s for s in e["studies"] if s)[:10]
            e["variant_classes"] = sorted(e["variant_classes"])

        return {
            "gene": gene,
            "returned": len(ranked),
            "results": ranked,
            "total_structural_variant_records": len(data),
            "distinct_partners": len(partners),
            "genome_build_note": self._CBIO_BUILD_NOTE,
            "url": (
                f"https://www.cbioportal.org/results/structuralVariants"
                f"?gene_list={quote(gene['hugo_symbol'] or symbol)}"
            ),
        }

    async def _cbio_variant_hotspot(self, query: str) -> dict[str, Any]:
        """How many samples carry a somatic mutation at one protein residue.

        Accepts 'TP53 R175H', 'TP53 R175' or 'TP53 175' — only the residue number
        is used for the count, so all three give the recurrence at that position.
        """
        parts = query.replace(":", " ").split()
        if len(parts) < 2:
            return {
                "_error": (
                    "variant_hotspot needs a gene and a residue, e.g. 'TP53 R175H' or 'TP53 175'."
                )
            }
        symbol, residue = parts[0], parts[1]
        match = re.search(r"(\d+)", residue)
        if not match:
            return {"_error": f"Could not read a residue position from {residue!r}."}
        position = int(match.group(1))

        gene = await self._cbio_resolve_gene(symbol)
        if gene.get("_error"):
            return gene

        data = await self._cbio_post(
            "/mutation-counts-by-position/fetch",
            [
                {
                    "entrezGeneId": gene["entrez_gene_id"],
                    "proteinPosStart": position,
                    "proteinPosEnd": position,
                }
            ],
        )
        if isinstance(data, dict) and data.get("_error"):
            return data

        count = data[0].get("count", 0) if data else 0
        return {
            "gene": gene,
            "protein_position": position,
            "sample_count": count,
            "note": (
                "Samples with any somatic mutation at this residue, across all "
                "cBioPortal studies — not restricted to one amino-acid substitution. "
                "Use gene_mutations for the per-substitution breakdown."
            ),
            "genome_build_note": self._CBIO_BUILD_NOTE,
            "url": (
                f"https://www.cbioportal.org/results/mutations"
                f"?gene_list={quote(gene['hugo_symbol'] or symbol)}"
            ),
        }

    async def _cbio_study_search(self, query: str, size: int) -> dict[str, Any]:
        """Find cBioPortal studies whose name, id or cancer type matches a term."""
        studies = await self._cbio_get_studies()
        if isinstance(studies, dict):
            return studies

        term = query.strip().lower()
        matches = [
            s
            for s in studies
            if term in (s.get("name") or "").lower()
            or term in (s.get("studyId") or "").lower()
            or term in (s.get("cancerTypeId") or "").lower()
            or term in (s.get("description") or "").lower()
        ]
        matches.sort(key=lambda s: -(s.get("allSampleCount") or 0))

        return {
            "returned": len(matches[:size]),
            "matched": len(matches),
            "results": [
                {
                    "study_id": s.get("studyId"),
                    "name": s.get("name"),
                    "cancer_type_id": s.get("cancerTypeId"),
                    "sample_count": s.get("allSampleCount"),
                    "reference_genome": s.get("referenceGenome"),
                    "citation": s.get("citation"),
                    "pmid": s.get("pmid"),
                    "url": f"{self._CBIO_STUDY_URL}?id={quote(s.get('studyId') or '')}",
                }
                for s in matches[:size]
            ],
            "cohort": self._cbio_cohort_summary(studies),
        }

    @staticmethod
    def _cbio_cohort_summary(studies: list[dict[str, Any]]) -> dict[str, Any]:
        """Size and genome-build makeup of the cohort behind a result.

        Derived from the live study list rather than hardcoded, since cBioPortal
        adds studies and migrates them to hg38 over time.
        """
        builds: dict[str, int] = defaultdict(int)
        for s in studies:
            builds[s.get("referenceGenome") or "unknown"] += 1
        return {
            "studies": len(studies),
            "samples": sum(s.get("allSampleCount") or 0 for s in studies),
            "studies_by_reference_genome": dict(builds),
        }

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------

    def _prioritize_variants(self, results: list) -> list:
        """Sort results to show most informative variants first."""
        high_priority = {
            "missense_variant",
            "frameshift_variant",
            "stop_gained",
            "stop_lost",
            "start_lost",
            "splice_acceptor_variant",
            "splice_donor_variant",
            "splice_region_variant",
            "inframe_insertion",
            "inframe_deletion",
        }
        medium_priority = {
            "synonymous_variant",
            "5_prime_UTR_variant",
            "3_prime_UTR_variant",
        }

        def sort_key(item):
            consequence = item.get("most_severe") or ""
            pip = item.get("pip") or 0
            mlog10p = item.get("mlog10p") or 0

            if consequence in high_priority:
                priority = 0
            elif consequence in medium_priority:
                priority = 1
            else:
                priority = 2
            return (priority, -pip, -mlog10p)

        return sorted(results, key=sort_key)

    def _summarize_credible_sets_trait(self, tsv_data: str) -> dict:
        """Summarize variant-level TSV data into credible set-level summary with coding/LoF counts."""
        import io

        import polars as pl

        df = pl.read_csv(
            io.StringIO(tsv_data),
            separator="\t",
            null_values=["NA"],
            infer_schema_length=None,
        )

        if df.is_empty():
            return {"n_cs": 0, "cs": []}

        gene_counts = (
            df.group_by(["cs_id", "gene_most_severe", "most_severe"])
            .len()
            .group_by(["cs_id", "gene_most_severe"])
            .agg(pl.struct(["most_severe", "len"]).alias("consequence_count"))
            .group_by("cs_id")
            .agg(
                pl.struct(["gene_most_severe", "consequence_count"]).alias(
                    "gene_consequence_counts"
                )
            )
        )

        # get lead variant (max pip, then max mlog10p as tiebreaker) for each cs_id
        # use sort_by().first() inside agg to correctly sort within each group
        lead_variant_cols = [
            "cs_size",
            "chr",
            "pos",
            "ref",
            "alt",
            "mlog10p",
            "beta",
            "se",
            "pip",
            "aaf",
            "most_severe",
            "gene_most_severe",
        ]
        lead_variants = df.group_by("cs_id").agg(
            [
                pl.col(c)
                .sort_by(["pip", "mlog10p"], descending=[True, True], nulls_last=True)
                .first()
                for c in lead_variant_cols
            ]
        )

        # aggregate stats from all variants in each credible set
        cs_stats = df.group_by("cs_id").agg(
            [
                pl.col("aaf").min().alias("min_aaf"),
                pl.col("aaf").max().alias("max_aaf"),
                pl.col("most_severe").is_in(CODING_VARIANTS).sum().alias("n_coding"),
                pl.col("most_severe").is_in(LOF_VARIANTS).sum().alias("n_lof"),
            ]
        )

        result = (
            lead_variants.join(cs_stats, on="cs_id")
            .join(gene_counts, on="cs_id", how="left")
            .sort("mlog10p", descending=True, nulls_last=True)
        )

        summaries = []
        for row in result.to_dicts():
            gcc = []
            for gc in row.get("gene_consequence_counts") or []:
                gene = gc.get("gene_most_severe") or "unknown"
                counts = {
                    item["most_severe"]: item["len"] for item in gc.get("consequence_count") or []
                }
                gcc.append({"gene": gene, "consequence_counts": counts})

            summaries.append(
                {
                    "cs_id": row["cs_id"],
                    "cs_size": row["cs_size"],
                    "n_coding": row["n_coding"],
                    "n_lof": row["n_lof"],
                    "min_aaf": row["min_aaf"],
                    "max_aaf": row["max_aaf"],
                    "lead_variant": {
                        "id": f"{row['chr']}:{row['pos']}:{row['ref']}:{row['alt']}",
                        "mlog10p": row["mlog10p"],
                        "beta": row["beta"],
                        "se": row["se"],
                        "pip": row["pip"],
                        "aaf": row["aaf"],
                        "most_severe": row["most_severe"],
                        "gene_most_severe": row["gene_most_severe"],
                    },
                    "gene_consequence_counts": gcc,
                }
            )

        return {"n_cs": len(summaries), "cs": summaries}

    def _summarize_credible_sets_simple(self, tsv_data: str) -> dict:
        """Simpler summary with coding/LoF counts, grouped by data_type."""
        import io

        import polars as pl

        df = pl.read_csv(
            io.StringIO(tsv_data),
            separator="\t",
            null_values=["NA"],
            infer_schema_length=None,
        )

        if df.is_empty():
            return {"n_cs": 0, "cs": {}}

        # A cs_id identifies a credible set only WITHIN one dataset's fine-mapping run of
        # one trait in one cell type; it is not globally unique. caQTL cs_ids are derived
        # from the peak, so the same one recurs in every cell type the peak was tested in
        # (IL7R: 46 distinct cs_ids but 129 real credible sets), and eQTL Catalogue cs_ids
        # like ENSG00000187608_L1 recur across QTD studies. Grouping on cs_id alone merged
        # those into one row each, undercounting credible sets by up to 4x and silently
        # dropping whole cell types from the summary (13 -> 9 for IL7R caQTL).
        key_cols = [c for c in ("resource", "dataset", "trait", "cell_type") if c in df.columns]
        key_cols.append("cs_id")

        lead_variant_cols = [
            c
            for c in (
                "cs_size",
                "resource",
                "data_type",
                "cell_type",
                "trait",
                "chr",
                "pos",
                "ref",
                "alt",
                "mlog10p",
                "beta",
                "se",
                "pip",
                "aaf",
                "most_severe",
                "gene_most_severe",
            )
            if c not in key_cols
        ]

        # both aggregations in one pass: joining them would have to match on nullable key
        # columns (cell_type is null for GWAS), where null != null drops rows
        result = (
            df.group_by(key_cols)
            .agg(
                [
                    pl.col(c)
                    .sort_by(["pip", "mlog10p"], descending=[True, True], nulls_last=True)
                    .first()
                    for c in lead_variant_cols
                ]
                + [
                    pl.col("aaf").min().alias("min_aaf"),
                    pl.col("aaf").max().alias("max_aaf"),
                    pl.col("most_severe").is_in(CODING_VARIANTS).sum().alias("n_coding"),
                    pl.col("most_severe").is_in(LOF_VARIANTS).sum().alias("n_lof"),
                ]
            )
            .sort("mlog10p", descending=True, nulls_last=True)
        )

        # group by data_type
        grouped: dict[str, list] = {}
        for row in result.to_dicts():
            data_type = row["data_type"] or "unknown"
            if data_type not in grouped:
                grouped[data_type] = []
            grouped[data_type].append(
                {
                    "cs_id": row["cs_id"],
                    "cs_size": row["cs_size"],
                    "resource": row["resource"],
                    "cell_type": row["cell_type"],
                    "trait": row["trait"],
                    "n_coding": row["n_coding"],
                    "n_lof": row["n_lof"],
                    "min_aaf": row["min_aaf"],
                    "max_aaf": row["max_aaf"],
                    "lead_variant": {
                        "id": f"{row['chr']}:{row['pos']}:{row['ref']}:{row['alt']}",
                        "mlog10p": row["mlog10p"],
                        "beta": row["beta"],
                        "se": row["se"],
                        "pip": row["pip"],
                        "aaf": row["aaf"],
                        "most_severe": row["most_severe"],
                        "gene_most_severe": row["gene_most_severe"],
                    },
                }
            )

        total_cs = sum(len(cs_list) for cs_list in grouped.values())
        return {
            "n_cs": total_cs,
            "counts": self._summary_counts(df, grouped),
            "cs": grouped,
        }

    @staticmethod
    def _summary_counts(df, grouped: dict[str, list]) -> dict[str, dict[str, int]]:
        """Per-data-type distinct counts, derived from the full variant-level frame.

        Placed before `cs` in the returned dict so it survives truncation: "how many
        peaks / cell types / associations" then has a definitive answer even when the
        per-credible-set list is cut off, instead of the model counting whatever rows
        happened to fit and reporting that as the total.
        """
        import polars as pl

        def _n_distinct(frame, column: str) -> int | None:
            if column not in frame.columns:
                return None
            return frame[column].drop_nulls().n_unique()

        counts: dict[str, dict[str, int]] = {}
        for data_type, cs_list in grouped.items():
            predicate = (
                pl.col("data_type").is_null()
                if data_type == "unknown"
                else pl.col("data_type") == data_type
            )
            sub = df.filter(predicate)

            variant_cols = [c for c in ("chr", "pos", "ref", "alt") if c in sub.columns]
            entry: dict[str, int | None] = {
                "n_credible_sets": len(cs_list),
                # variant-level row count: what an equivalent BigQuery COUNT(*) returns
                "n_associations": sub.height,
                "n_variants": (
                    sub.select(variant_cols).unique().height if len(variant_cols) == 4 else None
                ),
                "n_traits": _n_distinct(sub, "trait"),
                "n_cell_types": _n_distinct(sub, "cell_type"),
                "n_datasets": _n_distinct(sub, "dataset"),
            }
            if data_type == "caQTL":
                # the caQTL molecular trait is a chromatin peak. trait_original holds the
                # peak id on every endpoint, while credible_sets_by_qtl_gene remaps trait
                # to the linked gene, so the peak count must come from trait_original
                entry["n_peaks"] = _n_distinct(sub, "trait_original")
            counts[data_type] = {k: v for k, v in entry.items() if v}
        return counts

    # -------------------------------------------------------------------------
    # myvariant.info
    # -------------------------------------------------------------------------

    _MYVARIANT_DEFAULT_FIELDS = "clinvar,dbnsfp,dbsnp"

    async def get_myvariant_annotations(
        self,
        variant: str | None = None,
        variants: list[str] | None = None,
        fields: str | None = None,
    ) -> dict[str, Any]:
        """Get clinical/functional variant annotations from myvariant.info."""
        base_url = _resolve_settings().myvariant_api_url

        req_fields = fields or self._MYVARIANT_DEFAULT_FIELDS
        params: dict[str, str] = {"fields": req_fields, "assembly": "hg38"}

        try:
            if variant:
                # single variant lookup
                try:
                    hgvs_id = self._variant_to_hgvs(variant)
                except ValueError as e:
                    return {"success": False, "error": str(e)}

                url = f"{base_url}/variant/{quote(hgvs_id, safe='')}"
                resp = await self.external_client.get(url, params=params, timeout=15.0)

                if resp.status_code == 404:
                    return {"success": True, "variant": variant, "found": False, "annotations": {}}
                if resp.status_code == 429:
                    return {
                        "success": False,
                        "error": "myvariant.info rate limit exceeded. Try again shortly.",
                    }
                resp.raise_for_status()

                data = resp.json()
                annotations = self._flatten_myvariant_result(data)
                return {
                    "success": True,
                    "variant": variant,
                    "found": bool(annotations),
                    "annotations": annotations,
                }

            elif variants:
                if len(variants) > 1000:
                    return {"success": False, "error": "Maximum 1000 variants per batch query."}

                # convert all variant IDs to HGVS
                hgvs_ids = []
                conversion_errors = []
                for v in variants:
                    try:
                        hgvs_ids.append(self._variant_to_hgvs(v))
                    except ValueError:
                        conversion_errors.append(v)

                if not hgvs_ids:
                    return {
                        "success": False,
                        "error": f"Could not convert any variants to HGVS format. Invalid: {conversion_errors}",
                    }

                # batch query via POST
                url = f"{base_url}/variant"
                post_data = {
                    "ids": ",".join(hgvs_ids),
                    "fields": req_fields,
                    "assembly": "hg38",
                }

                resp = await self.external_client.post(
                    url,
                    data=post_data,
                    headers={"content-type": "application/x-www-form-urlencoded"},
                    timeout=30.0,
                )

                if resp.status_code == 429:
                    return {
                        "success": False,
                        "error": "myvariant.info rate limit exceeded. Try again shortly.",
                    }
                resp.raise_for_status()

                results_list = resp.json()
                if not isinstance(results_list, list):
                    results_list = [results_list]

                # map back to original variant IDs
                hgvs_to_original = dict(zip(hgvs_ids, variants[: len(hgvs_ids)]))
                annotations = {}
                for item in results_list:
                    hgvs_key = item.get("_id", item.get("query", ""))
                    original_id = hgvs_to_original.get(hgvs_key, hgvs_key)
                    if item.get("notfound"):
                        annotations[original_id] = {"found": False}
                    else:
                        flat = self._flatten_myvariant_result(item)
                        annotations[original_id] = {"found": bool(flat), **flat}

                result: dict[str, Any] = {
                    "success": True,
                    "total_queried": len(variants),
                    "total_found": sum(1 for a in annotations.values() if a.get("found")),
                    "annotations": annotations,
                }
                if conversion_errors:
                    result["conversion_errors"] = conversion_errors
                return result

            else:
                return {
                    "success": False,
                    "error": "Provide either 'variant' or 'variants' parameter.",
                }

        except httpx.TimeoutException:
            logger.error("myvariant.info request timed out")
            return {"success": False, "error": "myvariant.info request timed out."}
        except Exception as e:
            logger.error(f"myvariant.info error: {e}", exc_info=True)
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    # -------------------------------------------------------------------------
    # UniProt / EBI Proteins
    # -------------------------------------------------------------------------

    # the logic lives in tools/uniprot.py; these exist because llm_service dispatches
    # tools with getattr(self.executor, tool_name). Each returns the client's result
    # unchanged apart from an optional download hint, so the resolution block it
    # carries — which protein was actually resolved — always reaches the agent.

    # a result wider than this is a table, not an answer: the rows go to a TSV link
    # instead of into the context
    _DOWNLOAD_THRESHOLD = 25

    @staticmethod
    def _download_hint(
        result: dict[str, Any],
        filename: str,
        min_rows: int = 1,
        key: str = "results",
        rows: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Attach a _download_data hint for a row list in a tool result.

        `key` names the result field holding the rows; `rows` overrides it where the
        downloadable table is wider than what the tool returned (a summary it trimmed).
        The payload key stays "results" either way — llm_service accepts that shape or
        the columnar one, and nothing else.
        """
        if not isinstance(result, dict) or not result.get("success"):
            return result
        table = result.get(key) if rows is None else rows
        if (
            isinstance(table, list)
            and len(table) >= min_rows
            and all(isinstance(r, dict) for r in table)
        ):
            result["_download_data"] = {"results": table, "filename": filename}
        return result

    async def get_protein_annotations(
        self,
        query: str | list[str],
        organism_id: int = 9606,
        include: list[str] | None = None,
        feature_types: list[str] | None = None,
        residue_range: str | None = None,
    ) -> dict[str, Any]:
        """Get UniProt annotations for a gene symbol, an accession, or a batch of them."""
        try:
            result = await self.uniprot.get_protein_annotations(
                query,
                organism_id=organism_id,
                include=include,
                feature_types=feature_types,
                residue_range=residue_range,
            )
        except Exception as e:
            logger.error(
                f"Error in get_protein_annotations({query!r}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}
        # a batch of accessions is a table (the 167-gene zymogen case); one protein is not
        if isinstance(query, list):
            return self._download_hint(result, "protein_annotations.tsv")
        return result

    async def map_protein_variants(
        self,
        variants: list[str],
        query: str,
        organism_id: int = 9606,
    ) -> dict[str, Any]:
        """Map protein-level variants (e.g. P70A) to genomic coordinates."""
        try:
            return await self.uniprot.map_protein_variants(variants, query, organism_id=organism_id)
        except Exception as e:
            logger.error(
                f"Error in map_protein_variants({query!r}, {variants!r}): {e}\n"
                f"{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}

    async def get_variant_protein_effect(
        self,
        variants: list[str] | str,
    ) -> dict[str, Any]:
        """Map genomic coding SNVs (e.g. 12:40340400:G:A) to their UniProt protein effect."""
        try:
            result = await self.uniprot.get_variant_protein_effect(variants)
        except Exception as e:
            logger.error(
                f"Error in get_variant_protein_effect({variants!r}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}
        return self._download_hint(result, "variant_protein_effect.tsv")

    async def search_uniprot(
        self,
        query: str | None = None,
        keyword: str | None = None,
        organism_id: int = 9606,
        reviewed_only: bool = True,
        fields: list[str] | None = None,
        size: int = 25,
        count_only: bool = False,
    ) -> dict[str, Any]:
        """Search UniProtKB by free text or keyword, or count the matches."""
        try:
            result = await self.uniprot.search_uniprot(
                query=query,
                keyword=keyword,
                organism_id=organism_id,
                reviewed_only=reviewed_only,
                fields=fields,
                size=size,
                count_only=count_only,
            )
        except Exception as e:
            logger.error(
                f"Error in search_uniprot({query!r}, keyword={keyword!r}): {e}\n"
                f"{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}
        return self._download_hint(result, "uniprot_search.tsv", min_rows=self._DOWNLOAD_THRESHOLD)

    # -------------------------------------------------------------------------
    # ChEMBL
    # -------------------------------------------------------------------------

    # the logic lives in tools/chembl.py, for the same reason as the UniProt delegates
    # above: llm_service dispatches with getattr(self.executor, tool_name), so a tool
    # needs a method here, but nothing about it needs a ToolExecutor. Each returns the
    # client's result unchanged apart from a download hint, so the resolution block —
    # which target or which molecule the query was read as — always reaches the agent.

    # a download filename is interpolated into a Content-Disposition header unescaped
    # (chat_api.py), so it is built from an identifier ChEMBL resolved or from this
    # constant — never from the agent-supplied query
    _CHEMBL_FILENAME_FALLBACK = "chembl"

    # A LIST QUERY IS ONE MODEL ROUND TRIP INSTEAD OF N. Measured on benchmark run
    # a08b371d: one turn spent 37 tool calls and $4.80 asking get_drug_targets_for_gene
    # about 25 genes one at a time, because the schema offered no way to ask about more
    # than one. The per-call HTTP is unchanged and still the cheap part — what the batch
    # removes is the model iteration between each call, which is ~8s and a full context
    # re-read apiece.
    _BATCH_MAX = 50
    # ChEMBL is a public API with no published burst allowance, and the point here is the
    # round trips, not the wall clock: 5 in flight turns 25 sequential calls into 5 waves
    # while staying a polite client. Raising it trades goodwill for a second or two.
    _BATCH_CONCURRENCY = 5

    async def _fan_out(self, queries, call):
        """`call(q)` for every q, bounded-concurrent, one failure never sinking the rest.

        Returns (results_by_query, errors_by_query) with the input order preserved. A
        query that raised is in `errors` and absent from `results`, never both: a batch
        that silently drops an input is worse than one that says which input it lost,
        because the caller cannot see the gap in a table it did not write.
        """
        semaphore = asyncio.Semaphore(self._BATCH_CONCURRENCY)

        async def one(query):
            async with semaphore:
                return await call(query)

        settled = await asyncio.gather(*(one(q) for q in queries), return_exceptions=True)
        results, errors = {}, {}
        for query, outcome in zip(queries, settled):
            if isinstance(outcome, BaseException):
                logger.error(f"batch item {query!r} failed: {outcome}")
                errors[query] = INTERNAL_ERROR_MSG
            else:
                results[query] = outcome
        return results, errors

    @staticmethod
    def _batch_queries(query):
        """The query list for a batch call, or None when this is a single-query call.

        Deduplicated preserving order — a repeated gene in a model-built list would
        otherwise buy a second identical HTTP request and a duplicate table row.
        """
        if isinstance(query, (list, tuple)):
            seen, out = set(), []
            for item in query:
                item = str(item).strip()
                if item and item not in seen:
                    seen.add(item)
                    out.append(item)
            return out
        return None

    def _batched(self, queries, results, errors, rows_key, filename):
        """A batch result in the shape the single-query one has, flattened.

        Every row carries the `query` it came from. That is the same rule uniprot's
        `_annotate_batch` follows and it exists for the same reason: a table assembled
        from a batch must never be able to attribute a row to the wrong entity.
        `per_query` keeps each input's own resolution block, which the tool descriptions
        tell the model to read before citing anything — flattening must not lose it.
        """
        rows, empty = [], []
        for query in queries:
            result = results.get(query)
            if not isinstance(result, dict) or not result.get("success"):
                if query not in errors:
                    errors[query] = (
                        (result or {}).get("error") or (result or {}).get("note") or "no result"
                    )
                continue
            found = result.get(rows_key) or []
            if not found:
                empty.append(query)
            for row in found:
                rows.append({"query": query, **row} if isinstance(row, dict) else row)
        out = {
            "success": True,
            "batch": {
                "n_queries": len(queries),
                "n_rows": len(rows),
                # named rather than left to be inferred from an absent key: "ChEMBL knows
                # this gene and records no drug" and "the lookup failed" are different
                # answers and the model must not report one as the other
                "no_rows_for": empty,
                "failed": errors,
            },
            "per_query": {q: results[q] for q in queries if q in results},
            rows_key: rows,
        }
        return self._download_hint(out, filename, min_rows=self._DOWNLOAD_THRESHOLD, key=rows_key)

    async def get_drug_targets_for_gene(
        self,
        query: str | list[str],
        min_phase: float = 0,
        include_indications: bool = False,
        max_results: int = 25,
    ) -> dict[str, Any]:
        """Get the drugs and clinical candidates acting on a gene's ChEMBL target.

        A list `query` answers for every gene in one call; `max_results` then applies
        per gene, not to the flattened table.
        """
        batch = self._batch_queries(query)
        if batch is not None:
            if not batch:
                return {"success": False, "error": "query list is empty"}
            if len(batch) > self._BATCH_MAX:
                return {
                    "success": False,
                    "error": f"at most {self._BATCH_MAX} genes per call, got {len(batch)}",
                }
            results, errors = await self._fan_out(
                batch,
                lambda gene: self.get_drug_targets_for_gene(
                    gene,
                    min_phase=min_phase,
                    include_indications=include_indications,
                    max_results=max_results,
                ),
            )
            return self._batched(batch, results, errors, "drugs", "chembl_drugs.tsv")
        try:
            result = await self.chembl.get_drug_targets_for_gene(
                query,
                min_phase=min_phase,
                include_indications=include_indications,
                max_results=max_results,
            )
        except Exception as e:
            logger.error(
                f"Error in get_drug_targets_for_gene({query!r}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}
        target_id = result.get("target_chembl_id") if isinstance(result, dict) else None
        return self._download_hint(
            result,
            f"{target_id or self._CHEMBL_FILENAME_FALLBACK}_chembl_drugs.tsv",
            min_rows=self._DOWNLOAD_THRESHOLD,
            key="drugs",
        )

    async def get_drug_profile(self, query: str | list[str]) -> dict[str, Any]:
        """Get ChEMBL's profile for a drug: phase, ATC, mechanisms, indications.

        A list `query` profiles every drug in one call.
        """
        batch = self._batch_queries(query)
        if batch is not None:
            if not batch:
                return {"success": False, "error": "query list is empty"}
            if len(batch) > self._BATCH_MAX:
                return {
                    "success": False,
                    "error": f"at most {self._BATCH_MAX} drugs per call, got {len(batch)}",
                }
            results, errors = await self._fan_out(batch, self.get_drug_profile)
            # `indications` rather than a `drugs` list: the single-drug result puts the
            # drug in a scalar `drug` key, so per_query is where the profiles live and
            # the flat table is the indications, one row each
            return self._batched(batch, results, errors, "indications", "chembl_profiles.tsv")
        try:
            result = await self.chembl.get_drug_profile(query)
        except Exception as e:
            logger.error(f"Error in get_drug_profile({query!r}): {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}
        drug = result.get("drug") if isinstance(result, dict) else None
        molecule_id = (drug or {}).get("molecule_chembl_id") or self._CHEMBL_FILENAME_FALLBACK
        # the result keeps the best-evidenced indications only; the download gets them all
        rows = result.pop("_all_indications", None) if isinstance(result, dict) else None
        return self._download_hint(
            result,
            f"{molecule_id}_chembl_profile.tsv",
            min_rows=self._DOWNLOAD_THRESHOLD,
            key="indications",
            rows=rows,
        )

    async def get_target_bioactivity(
        self, query: str | list[str], pchembl_min: float = 6.0, max_results: int = 25
    ) -> dict[str, Any]:
        """Summarise the compounds with measured potency against a gene's target.

        A list `query` answers for every target in one call; `max_results` then applies
        per target, not to the flattened table.
        """
        batch = self._batch_queries(query)
        if batch is not None:
            if not batch:
                return {"success": False, "error": "query list is empty"}
            if len(batch) > self._BATCH_MAX:
                return {
                    "success": False,
                    "error": f"at most {self._BATCH_MAX} targets per call, got {len(batch)}",
                }
            results, errors = await self._fan_out(
                batch,
                lambda target: self.get_target_bioactivity(
                    target, pchembl_min=pchembl_min, max_results=max_results
                ),
            )
            # `top_compounds`, the key the client actually returns — the single-query
            # path never names it because it downloads `_all_compounds` instead, so a
            # plausible-looking "compounds" here would flatten to an empty table for
            # every target and report n_rows 0 with no error
            return self._batched(batch, results, errors, "top_compounds", "chembl_bioactivity.tsv")
        try:
            result = await self.chembl.get_target_bioactivity(
                query, pchembl_min=pchembl_min, max_results=max_results
            )
        except Exception as e:
            logger.error(
                f"Error in get_target_bioactivity({query!r}): {e}\n{traceback.format_exc()}"
            )
            return {"success": False, "error": INTERNAL_ERROR_MSG}
        # the full per-molecule summary is the downloadable table; only the top slice is
        # in the result, so it is popped rather than shown
        rows = result.pop("_all_compounds", None) if isinstance(result, dict) else None
        target_id = result.get("target_chembl_id") if isinstance(result, dict) else None
        return self._download_hint(
            result,
            f"{target_id or self._CHEMBL_FILENAME_FALLBACK}_chembl_bioactivity.tsv",
            min_rows=self._DOWNLOAD_THRESHOLD,
            rows=rows,
        )

    # -------------------------------------------------------------------------
    # Code execution support (genetics-results-suite-4h6)
    # -------------------------------------------------------------------------

    async def list_capabilities(self, module: str | None = None) -> dict[str, Any]:
        """Describe the `genetics` SDK surface one module at a time.

        The point of the tool is that the catalogue costs nothing until it is asked for:
        the model carries one short tool description instead of a signature per data
        product, so adding a dataset — which adds an SDK argument or function — costs no
        per-turn context. Signatures are read out of the live SDK objects rather than a
        checked-in copy, so they cannot drift from what a script can actually call.

        What it renders is per-function signatures and docstrings, and module-level
        docstrings deliberately not: sdk.__doc__ describes the deployment around the SDK,
        naming INTERNAL_API_SECRET, GENETICS_API_URL and BIGQUERY_API_URL and the services
        behind them, none of which is needed to write a call.

        This tool is NOT in mcp_server.py's _mcp_disabled, so an MCP client sees whatever
        it returns, and that IS new disclosure — the SDK is not the MCP tool surface, so
        none of it is a restatement of the tool list. It is judged acceptable on its
        content: signatures and function docstrings describe the SDK's shape, not data,
        session state or any execution.

        Be honest about what stripping module docs does NOT remove. Function docstrings
        are written to describe the SDK, so they disclose SDK internals by CATEGORY, and
        the categories are what to reason about — an enumeration of the individual strings
        has been re-derived twice and been wrong both times, so treat the examples as
        illustrative, not exhaustive:

        - the settings mechanism, including that endpoint URLs come from the environment
          and cannot be set from a script (`_URL_SETTINGS`, `configure`);
        - internal service and component names (`db-api`, the FinnGen LD server, the
          sandbox itself);
        - the execution model behind an argument — e.g. that `limit=` still runs the full
          join and ORDER BY server-side;
        - limit and quota values: the per-execution row cap, the per-query and
          per-execution byte quotas, and the SDK's own row ceilings.

        Rewriting the docstrings is a separate decision (it would also drift the generated
        sandbox stubs). Bare `<view>` names are NOT in this list: they already appear in
        MCP tool descriptions, so they are not new disclosure. The dataset that backs them
        is never named — db-api resolves it — so it cannot leak here either.
        """
        try:
            return _sdk_capabilities(module)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.error(f"Error in list_capabilities({module!r}): {e}\n{traceback.format_exc()}")
            return {"success": False, "error": INTERNAL_ERROR_MSG}


# --------------------------------------------------------------------------- SDK catalogue

# the modules a script sees, in the order the index reports them. They are the ones the
# sandbox stubs are generated from (sandbox/stubs/*.pyi), so the tool and the shipped
# reference describe the same surface.
_SDK_MODULES = (
    "genetics",
    "client",
    "errors",
    "plots",
    "linemodels",
    "mr",
    "enrichment",
    "structure",
)

# one-line labels written here rather than taken from each module's __doc__. The catalogue
# renders per-function signatures and docstrings only: module docstrings describe the
# deployment around the SDK — the env vars endpoints and credentials come from, the
# services behind it, the per-execution row and byte quotas — none of which a script needs
# to write a call, and list_capabilities is reachable from MCP.
_SDK_MODULE_SUMMARIES = {
    "genetics": "the sync functions a script calls; every one returns a polars DataFrame",
    "client": "the awaitable GeneticsClient form of the same functions",
    "errors": "what a script catches",
    "plots": "ready-made standard figures; they draw, they do not fetch",
    "linemodels": (
        "cluster variants by the linear relationship between their effects in two or more "
        "GWAS (Pirinen's linemodels); the defaults it derives are reported back"
    ),
    "mr": (
        "Mendelian randomization from fine-mapped exposures to outcomes with summary "
        "statistics: instruments, harmonisation, estimates and checks in one call"
    ),
    "enrichment": (
        "gene set enrichment (over-representation, preranked GSEA, competitive gene-level "
        "test, a density-matched locus test for GWAS leads, and collapsing redundant sets) "
        "against the gene set collections this deployment ships"
    ),
    "structure": (
        "protein structure geometry on predicted models: Calpha distances, PAE and 3D "
        "neighbourhoods, computed on model files and PAE already in memory"
    ),
}

# `genetics` re-exports these beyond the data functions; the data functions themselves come
# from sdk._FUNCTIONS, which is the SDK's own export list rather than a second copy of it
_SDK_EXTRA_FUNCTIONS = ("configure", "get_client", "close", "parse_region")

# fully-qualified reprs that inspect produces for evaluated annotations, written the way a
# script writes them
_ANNOTATION_ALIASES = {
    "polars.dataframe.frame.DataFrame": "pl.DataFrame",
    "genetics_mcp_server.sdk.client.GeneticsClient": "GeneticsClient",
}


def _render_annotations(text: str) -> str:
    for long_name, short_name in _ANNOTATION_ALIASES.items():
        text = text.replace(long_name, short_name)
    return text


def _render_def(name: str, func: Any, *, is_async: bool) -> str:
    signature = inspect.signature(func)
    params = list(signature.parameters.values())
    # every renderable object here is either a bound-form class method or a sync wrapper
    # whose __wrapped__ is one, so `self` is always present and never part of the surface
    if params and params[0].name == "self":
        signature = signature.replace(parameters=params[1:])
    keyword = "async def" if is_async else "def"
    lines = [_render_annotations(f"{keyword} {name}{signature}:")]
    doc = inspect.getdoc(func)
    if doc:
        body = "\n".join(f"    {line}".rstrip() for line in doc.splitlines())
        lines.append(f'    """{body.lstrip()}\n    """')
    else:
        lines.append("    ...")
    return "\n".join(lines)


def _render_class(name: str, cls: type) -> str:
    bases = ", ".join(base.__name__ for base in cls.__bases__)
    doc = inspect.getdoc(cls)
    if doc:
        body = "\n".join(f"    {line}".rstrip() for line in doc.splitlines())
        return f'class {name}({bases}):\n    """{body.lstrip()}\n    """'
    return f"class {name}({bases}):\n    ..."


def _sdk_members(module: str) -> list[tuple[str, Any]]:
    """(name, object) pairs for one SDK module, in the order they should be rendered."""
    from genetics_mcp_server import sdk
    from genetics_mcp_server.sdk import client as sdk_client
    from genetics_mcp_server.sdk import errors as sdk_errors

    if module == "genetics":
        names = list(sdk._OFFERED) + list(_SDK_EXTRA_FUNCTIONS)
        return [(n, getattr(sdk, n)) for n in names if hasattr(sdk, n)]
    if module == "client":
        names = list(sdk._OFFERED) + ["close"]
        return [
            (n, getattr(sdk_client.GeneticsClient, n))
            for n in names
            if hasattr(sdk_client.GeneticsClient, n)
        ]
    if module in ("plots", "linemodels", "mr", "enrichment", "structure"):
        # __all__ rather than a name list here: the module's own export list is what the
        # generated stub reads too, so the catalogue and the stub cannot disagree about
        # which functions exist
        import importlib

        surface = importlib.import_module(f"genetics_mcp_server.sdk.{module}")
        return [(n, getattr(surface, n)) for n in surface.__all__]
    return [
        (n, obj)
        for n, obj in vars(sdk_errors).items()
        if inspect.isclass(obj) and obj.__module__ == sdk_errors.__name__
    ]


# The import line, on EVERY response rather than only the index (genetics-results-suite-706).
# It used to appear only when `module` was omitted — but a model that knows which module it
# wants calls straight through with `module="genetics"`, and that response carried signatures
# and nothing about how to reach them. The one other place the line exists is `sdk.__doc__`,
# which this catalogue deliberately strips (see `_SDK_MODULE_SUMMARIES`), so there was no
# reachable statement of it at all and sessions opened by probing `pkgutil.iter_modules()`.
#
# It names BOTH forms on purpose. `genetics` is the sandbox alias — the name every tool
# description, stub file and schema doc already uses, and the one a `run_analysis` script
# should write. `genetics_mcp_server.sdk` is the package, and is what an MCP client reading
# this catalogue outside the sandbox would have to import, since the alias ships only in the
# sandbox image.
_SDK_USAGE = (
    "import genetics  (in a run_analysis script; the package itself is genetics_mcp_server.sdk)"
)

# How a name in each module is actually written at a call site. The import line alone reads as
# `genetics.<name>(...)` for every module — right for `genetics`, wrong for the other three,
# and measured wrong: a session read `def locuszoom(...)` out of module="plots", called
# `genetics.locuszoom(...)`, got an AttributeError, and spent two more executions finding
# `genetics.plots`. The prefix is rendered against a real member name so the example cannot
# name a function the module does not export.
_SDK_CALL_PREFIXES = {
    "genetics": "genetics.",
    "client": "await genetics.get_client().",
    "errors": "except genetics.",
    "plots": "genetics.plots.",
    "linemodels": "genetics.linemodels.",
    "mr": "genetics.mr.",
    "enrichment": "genetics.enrichment.",
    "structure": "genetics.structure.",
}


def _sdk_usage(module: str | None) -> str:
    if module is None:
        return _SDK_USAGE
    first = next((name for name, _obj in _sdk_members(module)), None)
    if first is None:
        return _SDK_USAGE
    return f"{_SDK_USAGE}; call these as {_SDK_CALL_PREFIXES[module]}{first}"


def _sdk_capabilities(module: str | None = None) -> dict[str, Any]:
    from genetics_mcp_server.sdk import client as sdk_client

    if module is not None and module not in _SDK_MODULES:
        raise ValueError(
            f"unknown SDK module '{module}'; expected one of: {', '.join(_SDK_MODULES)}"
        )

    if module is None:
        return {
            "success": True,
            "usage": _sdk_usage(None),
            "modules": [
                {
                    "module": name,
                    "summary": _SDK_MODULE_SUMMARIES[name],
                    "names": [n for n, _ in _sdk_members(name)],
                }
                for name in _SDK_MODULES
            ],
            "next": "call list_capabilities(module=...) for signatures and docstrings",
        }

    blocks = []
    if module == "genetics" and hasattr(sdk_client, "MAX_ROWS"):
        blocks.append(f"MAX_ROWS: int = {sdk_client.MAX_ROWS}")
    for name, obj in _sdk_members(module):
        if inspect.isclass(obj):
            blocks.append(_render_class(name, obj))
        else:
            blocks.append(_render_def(name, obj, is_async=module == "client"))
    return {
        "success": True,
        "module": module,
        "usage": _sdk_usage(module),
        "signatures": "\n\n".join(blocks),
    }
