"""Shared test fixtures for genetics-mcp-server tests."""

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

# set test environment before importing app modules
os.environ.setdefault("GENETICS_API_URL", "http://0.0.0.0:2000/api")
# disable auth for tests by default (overrides .env which may have REQUIRE_AUTH=true)
os.environ["REQUIRE_AUTH"] = "false"
# no background cache requests unless a test asks for them: a keep-alive or pre-warm task
# scheduled by one test would still be pending when its event loop closes
os.environ["CACHE_KEEPALIVE_MINUTES"] = "0"
os.environ["CACHE_PREWARM"] = "false"


# what results-api answers a finngen deployment: the three sandbox custom GWAS releases,
# R14 also with HLA, the phenotype-PC GWAS, and the R12 sex-specific and recessive GWAS.
# Every test sees this deployment (see the autouse fixture below).
FINNGEN_ON_REQUEST_DATASETS = (
    ("finngen_custom_r12", "gwas"),
    ("finngen_custom_r13", "gwas"),
    ("finngen_custom_r14", "gwas"),
    ("finngen_custom_r14", "hla"),
    ("finngen_phenotype_pca", "gwas_phenotype_pc"),
    ("finngen_recessive", "gwas_recessive"),
    ("finngen_sex_specific", "gwas_sex_specific"),
)


@pytest.fixture(autouse=True)
def on_request_datasets_known(monkeypatch):
    """Pin the deployment the prompt and tool-description tests describe.

    The custom GWAS section and hints render from a probe of results-api; without this the
    tests would depend on whatever happens to listen on GENETICS_API_URL — a dev stack
    answering, or nothing. The cache is cleared as well, so a test that installs its own
    answer (tests/test_custom_gwas_gating.py) is not served this one."""
    from genetics_mcp_server.config import prompt_blocks

    monkeypatch.setattr(
        prompt_blocks, "_probe_on_request_datasets", lambda: FINNGEN_ON_REQUEST_DATASETS
    )
    monkeypatch.setattr(prompt_blocks, "_on_request_datasets", None)


@pytest.fixture
def deployment_answers(monkeypatch):
    """Install what results-api answers the on-request probe, in place of the finngen
    deployment every test otherwise sees."""
    from genetics_mcp_server.config import prompt_blocks

    def install(answer):
        monkeypatch.setattr(prompt_blocks, "_probe_on_request_datasets", lambda: answer)
        monkeypatch.setattr(prompt_blocks, "_on_request_datasets", None)

    return install


SANDBOX_SIGNING_KEY = "test-sandbox-signing-key-that-is-32-bytes+"


@pytest.fixture
def signing_key(monkeypatch):
    """Mint sandbox tokens with SANDBOX_SIGNING_KEY. A module whose every test needs it
    opts in with `pytestmark = pytest.mark.usefixtures("signing_key")`."""
    from genetics_mcp_server.config import settings as settings_module

    settings_module.get_settings.cache_clear()
    monkeypatch.setenv("SANDBOX_TOKEN_SIGNING_KEY", SANDBOX_SIGNING_KEY)
    yield
    settings_module.get_settings.cache_clear()


def pytest_configure(config):
    """Abort the run if genetics_mcp_server resolves outside the tree being tested.

    genetics-results-suite-6o3: in a fresh worktree `uv run pytest` fell through to the
    pyenv shim, whose interpreter has the MAIN checkout installed editable. The worktree's
    tests then ran against the main checkout's source and reported green — edits made in
    the worktree were invisible, and the numbers were right only because both trees
    happened to sit on the same clean commit.

    The package is resolved from the environment (an editable install contributes a .pth
    pointing at ONE tree's src/), not from this file's location, so nothing else in the
    run notices the mismatch. Checked in pytest_configure so it aborts before a single
    test is collected: a failure buried in a run is the outcome this guard exists to
    prevent.
    """
    rootdir = Path(config.rootpath).resolve()
    fix = (
        f"Fix, from {rootdir}:\n"
        f"    uv sync --extra dev\n"
        f'    uv run python -c "import genetics_mcp_server, sys; '
        f'print(genetics_mcp_server.__file__); print(sys.executable)"\n'
        f"Both printed paths must be under {rootdir}."
    )
    try:
        import genetics_mcp_server
    except ImportError as exc:
        raise pytest.UsageError(
            f"genetics_mcp_server is not importable ({exc}), so these tests cannot be "
            f"testing anything.\n"
            f"    interpreter    : {sys.executable}\n"
            f"    pytest rootdir : {rootdir}\n" + fix
        ) from exc

    package = Path(genetics_mcp_server.__file__).resolve().parent
    if not package.is_relative_to(rootdir):
        raise pytest.UsageError(
            "genetics_mcp_server is imported from OUTSIDE the tree pytest is testing, so "
            "this run would exercise another checkout's source and report green.\n"
            f"    imported package : {package}\n"
            f"    pytest rootdir   : {rootdir}\n"
            f"    interpreter      : {sys.executable}\n"
            "The interpreter is not this tree's .venv (typically the pyenv shim, picked "
            "up when the worktree venv has no pytest).\n" + fix
        )


@pytest.fixture(autouse=True)
def no_retry_backoff(monkeypatch):
    """Upstream retries wait between attempts; the suite has no upstream to wait for."""
    from genetics_mcp_server.tools import orchestration, uniprot

    monkeypatch.setattr(uniprot, "_TRANSIENT_BASE_DELAY", 0.0)
    monkeypatch.setattr(orchestration, "_perplexity_retry_delay", lambda resp, attempt: 0.0)


@pytest.fixture(autouse=True)
def rate_limiter_off_disk(monkeypatch):
    """Cut the chat rate limiter off from its database; returns the real persist function.

    That database is whatever CHAT_HISTORY_DB resolves to on the machine, so left connected
    every chat post in the suite would write a row to a developer's real history, and the
    app's startup would restore those rows into the next test's windows.
    """
    from genetics_mcp_server import chat_api

    async def persist_nothing(user):
        return None

    real_persist = chat_api._persist_admitted_request
    monkeypatch.setattr(chat_api, "_persist_admitted_request", persist_nothing)
    monkeypatch.setattr(chat_api, "_restore_rate_limit_windows", lambda: None)
    return real_persist


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Defence in depth, not the fix for the order-dependent auth failures — those came from
    an importlib.reload() in test_temperature.py, which was removed. A stale lru_cache was
    investigated and refuted as the cause.

    Both handles are cleared because they can drift apart: production reads get_settings via
    the package (`genetics_mcp_server.config`), while a reload of the submodule rebinds the
    submodule's handle and leaves the package re-exporting the pre-reload function. Clearing
    only one would miss whichever half a future reload leaves behind. Today they are the same
    object, so the second clear is a no-op.
    """
    from genetics_mcp_server.config import get_settings as pkg_get_settings
    from genetics_mcp_server.config.settings import get_settings as mod_get_settings

    def clear_all():
        for fn in (pkg_get_settings, mod_get_settings):
            fn.cache_clear()

    clear_all()
    yield
    clear_all()


@contextmanager
def settings_env(**overrides):
    """Override environment variables and rebuild the settings snapshot from them.

    The only correct way to move REQUIRE_AUTH in a test since genetics-results-suite-pol: both
    the auth gate and /chat/v1/auth's is_admin read it through Settings, so patching one module
    global no longer moves the other — and no longer exists to be patched. The cache is cleared
    on both edges so neither the test nor whatever runs after it sees a snapshot built from the
    other's environment.

    Both handles are cleared for the same reason as `clear_settings_cache`: a reload of the
    submodule leaves the package re-exporting the pre-reload function, so clearing one would miss
    whichever half the reload left behind. Absent such a reload the two are the same object and
    the second clear is a no-op.
    """
    from genetics_mcp_server.config import get_settings as pkg_get_settings
    from genetics_mcp_server.config.settings import get_settings as mod_get_settings

    def clear_all():
        for fn in (pkg_get_settings, mod_get_settings):
            fn.cache_clear()

    with patch.dict(os.environ, {k: str(v) for k, v in overrides.items()}):
        clear_all()
        try:
            yield
        finally:
            clear_all()


def close_and_unlink(db, db_path):
    """Both databases run in WAL mode, which leaves `-wal`/`-shm` sidecars next to the file.
    SQLite only removes them on the last clean close, and the cached connections outlive the
    fixture, so unlinking the database alone strands two files per test in the temp dir.
    Connections opened on worker threads cannot be closed from here, hence the suppression;
    `db` may be None when construction itself failed.
    """
    if db is not None:
        for conn in db._connections.values():
            try:
                conn.close()
            except Exception:
                pass
        db._connections.clear()
    for suffix in ("", "-wal", "-shm"):
        try:
            os.unlink(db_path + suffix)
        except FileNotFoundError:
            pass


@contextmanager
def temp_singleton_db(db_class):
    """A fresh instance of one of the Singleton database classes over a temporary file,
    removed again on exit.

    This leaves the module global that `get_chat_history_db()` / `get_llm_config_db()`
    caches alone; the `chat_history_db` and `llm_config_db` fixtures reset it as well.
    """
    from genetics_mcp_server.db.singleton import Singleton

    Singleton._instances.pop(db_class, None)

    # a temporary file instead of :memory: to allow multiple connections
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    db = db_class(db_path)
    try:
        yield db
    finally:
        Singleton._instances.pop(db_class, None)
        close_and_unlink(db, db_path)


@contextmanager
def authed_client(db_getter, db, user="test@example.com"):
    """A TestClient signed in as `user`, with the router's database getter (a dotted
    path, as `patch` takes it) answering `db`."""
    from fastapi.testclient import TestClient

    from genetics_mcp_server.auth import auth_required
    from genetics_mcp_server.chat_api import app

    async def mock_auth():
        return user

    app.dependency_overrides[auth_required] = mock_auth
    try:
        with patch(db_getter, return_value=db):
            with TestClient(app) as client:
                yield client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def chat_history_db(monkeypatch):
    """Create a temporary ChatHistoryDB instance for testing.

    get_chat_history_db() caches whatever the metaclass hands it in a module global, so a call made
    while this fixture's instance is the singleton would outlive the test and keep pointing
    at the unlinked file, which the next connection recreates empty. monkeypatch restores
    the global at teardown.
    """
    from genetics_mcp_server.db import chat_history_db as chat_history_db_module
    from genetics_mcp_server.db.chat_history_db import ChatHistoryDB

    monkeypatch.setattr(chat_history_db_module, "_chat_history_db", None)
    with temp_singleton_db(ChatHistoryDB) as db:
        yield db


@pytest.fixture
def llm_config_db(monkeypatch):
    """Create a temporary LLMConfigDB instance for testing.

    get_llm_config_db() caches whatever the metaclass hands it in a module global, so a call made
    while this fixture's instance is the singleton would outlive the test and keep pointing
    at the unlinked file, which the next connection recreates empty. monkeypatch restores
    the global at teardown.
    """
    from genetics_mcp_server.db import llm_config_db as llm_config_db_module
    from genetics_mcp_server.db.llm_config_db import LLMConfigDB

    monkeypatch.setattr(llm_config_db_module, "_llm_config_db", None)
    with temp_singleton_db(LLMConfigDB) as db:
        yield db


def block_writes(db, table, event="INSERT"):
    """Make writes to a table abort, standing in for a disk error or a lock timeout.

    RAISE(ABORT) undoes the offending statement and leaves the transaction open, which is
    exactly what SQLite does to a failed write in real life. CREATE TRIGGER is not DML, so
    python does not open a transaction for it and it is committed as it runs.
    """
    db._conn.execute(
        f"CREATE TRIGGER block_{table} BEFORE {event} ON {table} "
        "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
    )


def unblock_writes(db, table):
    db._conn.execute(f"DROP TRIGGER IF EXISTS block_{table}")


@pytest.fixture
def test_client():
    """Create a FastAPI TestClient for testing API endpoints."""
    from fastapi.testclient import TestClient

    from genetics_mcp_server.chat_api import app

    with TestClient(app) as client:
        yield client


@pytest.fixture
def tool_executor():
    """Create a ToolExecutor instance for testing."""
    from genetics_mcp_server.tools import ToolExecutor

    executor = ToolExecutor()
    yield executor


@pytest.fixture
def sdk_for_profile(monkeypatch):
    """The `genetics` package as imported under a given CONFIG_PROFILE, restored afterwards."""
    import importlib

    import genetics_mcp_server.sdk as sdk

    def _load(profile):
        if profile is None:
            monkeypatch.delenv("CONFIG_PROFILE", raising=False)
        else:
            monkeypatch.setenv("CONFIG_PROFILE", profile)
        return importlib.reload(sdk)

    yield _load
    monkeypatch.undo()
    importlib.reload(sdk)
