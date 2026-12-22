"""Configuration settings for genetics MCP server."""

import logging
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# the profiles whose results-api can serve a cell-type expression release at all. Within them
# a deployment still opts in with CELL_TYPE_EXPRESSION_ENABLED; elsewhere the endpoint answers
# 404 "not configured", so advertising the tool would only invite failures
CELL_TYPE_EXPRESSION_PROFILES = frozenset({"daly", "finngen"})

# the profiles whose results-api can serve a protein structure release; the same two-step
# gate as above, with PROTEIN_STRUCTURE_ENABLED as the deployment's opt-in
PROTEIN_STRUCTURE_PROFILES = frozenset({"daly", "finngen"})
PROTEIN_STRUCTURE_TOOLS = frozenset(
    {
        "get_protein_features_at_variant",
        "get_3d_distance_between_variants",
        "get_3d_neighbourhood",
    }
)


# the same two-step gate as above, with ENCODE_REGULATORY_ENABLED as the deployment's opt-in.
# finngen is listed ahead of its data: the four views (datasets.yaml) and the SDK gate stay
# daly-only, because the deploy's example-scan preflight checks every view a profile exposes
# and would refuse finngen deploys until the tables exist. Turning the hub on for finngen also
# takes widening both to finngen once the tables are loaded there
ENCODE_REGULATORY_PROFILES = frozenset({"daly", "finngen"})
ENCODE_REGULATORY_TOOLS = frozenset(
    {
        "get_regulatory_elements_by_variant",
        "get_regulatory_elements_by_gene",
    }
)


@dataclass
class Settings:
    """Application settings loaded from environment."""

    # genetics API
    genetics_api_url: str = field(
        default_factory=lambda: os.environ.get("GENETICS_API_URL", "http://localhost:2000/api")
    )

    # BigQuery API (for direct SQL queries)
    bigquery_api_url: str | None = field(default_factory=lambda: os.environ.get("BIGQUERY_API_URL"))

    # LLM providers
    anthropic_api_key: str | None = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY")
    )
    openai_api_key: str | None = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY"))

    # shared secret for service-to-service calls (bearer form of auth_required, and the
    # /tokens/validate caller). read here rather than at each use site so the four consumers
    # cannot disagree, and so no value can be snapshotted before config/settings.py's load_dotenv()
    internal_api_secret: str = field(
        default_factory=lambda: os.environ.get("INTERNAL_API_SECRET", "")
    )

    # auth-gateway's provenance secret (genetics-results-suite-4h6.84). Held by auth-gateway
    # and chat-backend ONLY — not by mcp-server, not by results-api, not by the sandbox — so
    # its presence on a request is a fact about who relayed it that no other holder of
    # internal_api_secret can forge by choosing a different header. Separate from
    # internal_api_secret for exactly the reason sandbox_token_signing_key is: a distinct
    # blast radius and independent rotation.
    gateway_identity_secret: str = field(
        default_factory=lambda: os.environ.get("GATEWAY_IDENTITY_SECRET", "")
    )

    # signing key for the per-execution sandbox tokens (docs/code-execution-security.md §4).
    # Deliberately NOT internal_api_secret: separate key, separate blast radius, independent
    # rotation. Only chat-backend (mint) and db-api/results-api (verify) hold it; the sandbox
    # holds neither this nor internal_api_secret.
    sandbox_token_signing_key: str = field(
        default_factory=lambda: os.environ.get("SANDBOX_TOKEN_SIGNING_KEY", "")
    )

    # base URL of the sandbox supervisor (docs/code-execution-security.md §2, the HTTP
    # contract). ONE value: the in-cluster Service in production, the local Docker container
    # in dev — the contract is identical in both, so nothing downstream may branch on which
    # one this points at. NO DEFAULT, for the same reason sandbox_token_signing_key has none
    # (genetics-results-suite-6um): the old default 127.0.0.1:8080 is db-api's port on a dev
    # machine, so an unset SANDBOX_URL sent /execute at a real authenticating service whose
    # answers classify as confusing sandbox errors instead of "nothing is configured". Empty
    # here and refused loudly at SandboxClient construction; the cluster sets it explicitly
    # (k8s/deployments/chat-backend.yaml), dev sets it to what run-sandbox-local.sh publishes.
    sandbox_url: str = field(default_factory=lambda: os.environ.get("SANDBOX_URL", ""))

    # whether a sandbox supervisor is actually deployed at sandbox_url. A DEPLOYMENT FACT,
    # not a preference, and false until the deploy that creates the sandbox sets it — the
    # same env var name db-api and results-api already gate their token verification on, so
    # one value describes the sandbox's existence across the three services that care.
    #
    # While it is false, `disabled_tools` CONTAINS `run_analysis`, so no resolved tool
    # list contains it (genetics-results-suite-4h6.56). Shipping it enabled
    # ahead of the sandbox is the expensive failure, not the safe one: the system prompt
    # tells the model to PREFER it, and an unreachable sandbox classifies as
    # SandboxUnavailable with retryable: True, so every chat turn is steered into a tool
    # that always fails and invites a retry. Removing it from the list also removes the
    # prompt's guidance for it, because the prompt is assembled from the tool list in force
    # (genetics-results-suite-4h6.69) — there is deliberately no prompt edit to remember.
    sandbox_enabled: bool = field(
        default_factory=lambda: (
            os.environ.get("SANDBOX_ENABLED", "false").lower() in ("1", "true", "yes")
        )
    )

    # base URL of the url-fetcher (url-fetcher/server.py, the two-route contract). NO DEFAULT,
    # for the same reason sandbox_url has none: a guessed address points a POST at whatever
    # occupies a common port on a dev machine, and that service's answers classify as fetcher
    # failures instead of "nothing is configured". Empty here and refused loudly at
    # UrlFetchClient construction.
    url_fetcher_url: str = field(default_factory=lambda: os.environ.get("URL_FETCHER_URL", ""))

    # bounds of the in-memory per-user fetch cache (url_fetch_client.FetchCache). Either at or
    # below zero disables caching, which must change nothing but latency. The TTL is minutes
    # rather than hours because the cache exists to serve one analysis loop — measured on the
    # staging chat DB, a reply runs 2.5 executions at the median and 16 at the tail — not to
    # stand in for a download store.
    url_fetch_cache_ttl_seconds: int = field(
        default_factory=lambda: int(os.environ.get("URL_FETCH_CACHE_TTL_SECONDS", "900"))
    )
    # two fetches at the per-fetch cap (url_fetch_client.MAX_FETCH_BYTES); a larger ceiling is
    # resident memory in a single-replica process for files an analysis loop rarely revisits
    url_fetch_cache_max_bytes: int = field(
        default_factory=lambda: int(os.environ.get("URL_FETCH_CACHE_MAX_BYTES", "33554432"))
    )

    # the tool profile a user gets before choosing one. It is served through the user-settings
    # endpoint rather than applied to the chat request, because the browser sends its choice
    # explicitly on every turn and sends null for "All" — a request-side default could not tell
    # that null from an omitted field, and would make "All" unselectable. Empty means the
    # browser's own default, which is null, the full surface.
    default_tool_profile: str = field(
        default_factory=lambda: os.environ.get("DEFAULT_TOOL_PROFILE", "").strip()
    )

    # web search
    tavily_api_key: str | None = field(default_factory=lambda: os.environ.get("TAVILY_API_KEY"))

    # literature search
    perplexity_api_key: str | None = field(
        default_factory=lambda: os.environ.get("PERPLEXITY_API_KEY")
    )

    # branding
    app_name: str = field(default_factory=lambda: os.environ.get("APP_NAME", "FinnGenie"))

    # which named system-prompt variant this deployment serves (config.defaults
    # PROMPT_VARIANTS). Deployment-side and never per-request, so a prompt A/B runs as two
    # processes of ONE build that differ only in this value — nothing else can confound the
    # comparison. Empty, or a name this build does not define, serves the default variant
    # and logs a warning; /chat/v1/tools/resolved reports what was actually resolved.
    prompt_variant: str = field(
        default_factory=lambda: os.environ.get("PROMPT_VARIANT", "").strip()
    )

    # LLM defaults
    default_provider: str = "anthropic"
    default_model: str = field(
        default_factory=lambda: os.environ.get("DEFAULT_MODEL", "claude-fable-5-2")
    )
    fast_model: str = "claude-haiku-4-5"
    # caps thinking + visible text together, and is a ceiling rather than a
    # reservation (only generated tokens are billed). Kept well inside the
    # 5-minute per-iteration timeout in llm_service; turns that need more room
    # are continued across iterations instead of being given a larger single cap.
    max_tokens: int = field(default_factory=lambda: int(os.environ.get("MAX_TOKENS", "16384")))
    # how many times a turn cut short by max_tokens may be resumed before the
    # truncation is reported to the user. Bounds a model that always runs long.
    max_continuations: int = field(
        default_factory=lambda: int(os.environ.get("MAX_CONTINUATIONS", "3"))
    )
    # what one user turn may spend before it is told to finish: once the spend crosses
    # this line the tools the model just asked for still run, and the next model call
    # is made with tool calling turned off and an instruction to write the final answer
    # from the results in hand. The user is told afterwards. Set to 0 to disable.
    max_turn_cost_usd: float = field(
        default_factory=lambda: float(os.environ.get("MAX_TURN_COST_USD", "20.0"))
    )
    # the unconditional stop above that: the loop ends at the first model call that
    # crosses it, whether or not the answer is finished. Every other bound here limits
    # a shape of failure that was known in advance; this one limits the bill for shapes
    # that were not. A value below the finish budget makes the stop the only guard,
    # since it is checked first. Set to 0 to disable.
    max_turn_cost_hard_usd: float = field(
        default_factory=lambda: float(os.environ.get("MAX_TURN_COST_HARD_USD", "50.0"))
    )
    # which model answers when a safety classifier declines the request (Fable's cover
    # research biology, so a genetics question can trip one). "default" lets Anthropic
    # pick by refusal category; a model id pins the substitute; empty turns the fallback
    # off and the refusal reaches the user as a notice. Only models that run the
    # classifiers accept the parameter (`model_supports_refusal_fallback`).
    refusal_fallback: str = field(
        default_factory=lambda: os.environ.get("REFUSAL_FALLBACK", "default")
    )
    # which model the chat loop retries on, client side, when a refusal stands after the
    # server-side fallback: the API leaves a category with no recommended fallback and a
    # streaming decline inside an open tool-use block unretried. Must be one of the refused
    # model's permitted credit targets (Opus 4.8 or Opus 5 for Fable); empty turns it off
    # and the refusal reaches the user as a notice
    refusal_retry_model: str = field(
        default_factory=lambda: os.environ.get("REFUSAL_RETRY_MODEL", "claude-opus-5")
    )
    # How the streaming call reacts to a REFUSAL rather than a transient fault. Both default
    # to the behaviour production has always had, and exist so a benchmark can push the API
    # as hard as it allows without either changing what a real user experiences.
    #
    # anthropic_max_retries bounds the existing exponential backoff over connection errors,
    # 5xx and overloaded_error.
    #
    # anthropic_retry_rate_limit is OFF by default, and that is a deliberate product choice
    # rather than an oversight: a 429 means the account's capacity is already spent, so
    # retrying in front of a waiting user buys a longer spinner and takes capacity from the
    # next request. A benchmark has no waiting user and wants the turn to land eventually, so
    # it turns this on. When on, `retry-after` is honoured when the response carries it and
    # the exponential backoff is the fallback when it does not.
    anthropic_max_retries: int = field(
        default_factory=lambda: int(os.environ.get("ANTHROPIC_MAX_RETRIES", "3"))
    )
    anthropic_retry_rate_limit: bool = field(
        default_factory=lambda: (
            os.environ.get("ANTHROPIC_RETRY_RATE_LIMIT", "").lower() in ("1", "true", "yes")
        )
    )
    # cap on a single honoured `retry-after`, so a header naming an hour cannot park a worker
    # for one. Past this the wait is refused and the error propagates as it does today.
    anthropic_retry_after_max_s: int = field(
        default_factory=lambda: int(os.environ.get("ANTHROPIC_RETRY_AFTER_MAX_S", "60"))
    )

    # temperature is off by default; many current models (Fable, Opus 4.7+)
    # reject it. set TEMPERATURE to opt in for models that still support it.
    temperature: float | None = field(
        default_factory=lambda: (
            float(os.environ["TEMPERATURE"]) if os.environ.get("TEMPERATURE", "").strip() else None
        )
    )

    # how long shutdown waits for chat turns whose clients are gone. Must fit inside the
    # pod's terminationGracePeriodSeconds together with uvicorn's own connection drain
    turn_drain_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("TURN_DRAIN_TIMEOUT_S", "270"))
    )

    # MCP settings
    mcp_enabled: bool = True
    mcp_max_iterations: int = 25
    mcp_max_result_size: int = 50000

    # replayed tool results are cleared from the model's view, oldest first, once the
    # history the client sends passes the trigger, down to the target; the last
    # `keep_turns` assistant turns keep theirs. Measured over production: tool results
    # were 81% of the replayed history in every session that passed a quarter of the
    # window, and a 500k-token history re-sent after a 5-minute pause costs about $3
    # before the model has read the question. Characters, not tokens: the server has no
    # tokenizer, and JSON tool output runs about 3 characters per token. 0 disables it
    history_prune_trigger_chars: int = field(
        default_factory=lambda: int(os.environ.get("HISTORY_PRUNE_TRIGGER_CHARS", "900000"))
    )
    history_prune_target_chars: int = field(
        default_factory=lambda: int(os.environ.get("HISTORY_PRUNE_TARGET_CHARS", "600000"))
    )
    history_prune_keep_turns: int = field(
        default_factory=lambda: int(os.environ.get("HISTORY_PRUNE_KEEP_TURNS", "2"))
    )

    # how long after a turn ends its conversation is kept in the prompt cache by
    # zero-output re-sends (prompt_cache.py). While this is on, the conversation is written
    # with the 5-minute TTL (1.25x input) instead of the 1-hour one (2x), and a reply inside
    # the window still reads it. On Fable a cache read is 0.025x input, so a few re-sends
    # cost far less than the 1-hour premium on every written token. 0 turns the re-sends
    # off and puts the conversation back on the 1-hour TTL
    cache_keepalive_minutes: float = field(
        default_factory=lambda: float(os.environ.get("CACHE_KEEPALIVE_MINUTES", "20"))
    )
    # re-read the tool definitions and the shared system block before their 1-hour cache
    # entry lapses, so a conversation that starts after a quiet hour does not write them
    # again at 2x input
    cache_prewarm: bool = field(
        default_factory=lambda: os.environ.get("CACHE_PREWARM", "true").lower() == "true"
    )

    # optional tools (disabled by default)
    enable_credible_sets_stats: bool = field(
        default_factory=lambda: (
            os.environ.get("ENABLE_CREDIBLE_SETS_STATS", "false").lower() in ("1", "true", "yes")
        )
    )

    # NOT one of the "optional tools" above: literature search is part of the shipped
    # surface, so this defaults TRUE and exists only to take it back out. The case it was
    # added for is the benchmark, where an external API's key, latency and spend otherwise
    # ride along in every arm and neither arm is measuring them.
    #
    # Turning it off is safe for the prompt because the gate in config/defaults.py keys on
    # the tool NAMES a block mentions: with search_scientific_literature out of
    # `disabled_tools`' complement, ~1.9 KB of citation and backend-naming instructions
    # drop out with it. That is what stops this repeating the run_analysis failure, where
    # the tool went away and the prompt kept telling the model to use it.
    enable_literature_search: bool = field(
        default_factory=lambda: (
            os.environ.get("ENABLE_LITERATURE_SEARCH", "true").lower() in ("1", "true", "yes")
        )
    )

    # myvariant.info API
    myvariant_api_url: str = field(
        default_factory=lambda: os.environ.get("MYVARIANT_API_URL", "https://myvariant.info/v1")
    )

    # UniProt REST API (protein entries, search, sequences)
    uniprot_api_url: str = field(
        default_factory=lambda: os.environ.get("UNIPROT_API_URL", "https://rest.uniprot.org")
    )
    # EBI Proteins API, used for protein-position-to-genome coordinate mapping
    ebi_proteins_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "EBI_PROTEINS_API_URL", "https://www.ebi.ac.uk/proteins/api"
        )
    )
    # UniProt entries change at most weekly, so a long TTL is safe
    uniprot_cache_ttl: int = field(
        default_factory=lambda: int(os.environ.get("UNIPROT_CACHE_TTL", "86400"))
    )

    # AlphaGenome Atlas (Google DeepMind) regulatory-track variant predictions. No default:
    # the key is per-deployment and there is nothing sensible to fall back to. Its absence is
    # a deployment fact, not a preference — see `disabled_tools`, which withdraws the tool
    # rather than letting every call fail at the transport.
    alphagenome_api_key: str | None = field(
        default_factory=lambda: os.environ.get("ALPHAGENOME_API_KEY")
    )
    # whether this deployment offers AlphaGenome at all — the deployment's intent, reviewable
    # independently of whether a key happens to be present. `disabled_tools` withdraws both
    # tools when this is false OR the key is absent, so a key reaching the wrong deployment
    # does not turn the feature on.
    alphagenome_enabled: bool = field(
        default_factory=lambda: (
            os.environ.get("ALPHAGENOME_ENABLED", "false").lower() in ("1", "true", "yes")
        )
    )
    # whether this deployment's results-api has a cell-type expression release pointer. The
    # deploy derives it from the same tfvar that sets the pointer, so the tool is offered exactly
    # where the endpoint can answer; a profile outside CELL_TYPE_EXPRESSION_PROFILES never gets
    # the tool even with this set.
    cell_type_expression_enabled: bool = field(
        default_factory=lambda: (
            os.environ.get("CELL_TYPE_EXPRESSION_ENABLED", "false").lower() in ("1", "true", "yes")
        )
    )
    # whether this deployment's BigQuery dataset has the ENCODE regulatory hub loaded. Unlike
    # the release-pointer flags nothing derives it: deploy.sh reads it from the tfvars. A
    # profile outside ENCODE_REGULATORY_PROFILES never gets the hub even with this set.
    encode_regulatory_enabled: bool = field(
        default_factory=lambda: (
            os.environ.get("ENCODE_REGULATORY_ENABLED", "false").lower() in ("1", "true", "yes")
        )
    )
    # whether this deployment's results-api has a protein structure release pointer; a profile
    # outside PROTEIN_STRUCTURE_PROFILES never gets the tools even with this set
    protein_structure_enabled: bool = field(
        default_factory=lambda: (
            os.environ.get("PROTEIN_STRUCTURE_ENABLED", "false").lower() in ("1", "true", "yes")
        )
    )
    # predictions are a deterministic function of the variant and the model, and the Atlas
    # response carries no version identifier, so nothing can detect a model update. A bounded
    # ttl is the only staleness control available; an hour absorbs the repeats inside a chat
    # turn without holding a prediction across a working day.
    alphagenome_cache_ttl: int = field(
        default_factory=lambda: int(os.environ.get("ALPHAGENOME_CACHE_TTL", "3600"))
    )

    # ChEMBL REST API (drug/target mechanisms, indications, bioactivity)
    chembl_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "CHEMBL_API_URL", "https://www.ebi.ac.uk/chembl/api/data"
        )
    )
    # ChEMBL releases quarterly, so a day is safe
    chembl_cache_ttl: int = field(
        default_factory=lambda: int(os.environ.get("CHEMBL_CACHE_TTL", "86400"))
    )

    # database paths
    llm_config_db: str = field(
        default_factory=lambda: os.environ.get("LLM_CONFIG_DB", "/mnt/disks/data/llm_config.db")
    )
    chat_history_db: str = field(
        default_factory=lambda: os.environ.get("CHAT_HISTORY_DB", "/mnt/disks/data/chat_history.db")
    )

    # download storage (for tool result TSV files)
    download_storage_path: str = field(
        default_factory=lambda: os.environ.get("DOWNLOAD_STORAGE_PATH", "/mnt/disks/data/downloads")
    )
    download_ttl_seconds: int = field(
        default_factory=lambda: int(os.environ.get("DOWNLOAD_TTL_SECONDS", "2592000"))
    )

    # attachment storage
    attachment_storage_path: str = field(
        default_factory=lambda: os.environ.get(
            "ATTACHMENT_STORAGE_PATH", "/mnt/disks/data/attachments"
        )
    )
    max_attachment_size: int = field(
        default_factory=lambda: int(os.environ.get("MAX_ATTACHMENT_SIZE", "52428800"))  # 50MB
    )
    # cap on a single user message: typed text length (excludes attachments) and
    # number of attachment blocks (image/document) per message
    max_message_chars: int = field(
        default_factory=lambda: int(os.environ.get("MAX_MESSAGE_CHARS", "50000"))
    )
    max_attachments_per_message: int = field(
        default_factory=lambda: int(os.environ.get("MAX_ATTACHMENTS_PER_MESSAGE", "10"))
    )
    # cap on one "[File: ...]" reference block, in UTF-8 bytes, in any turn. The block is a
    # reference plus a short preview the browser bounds, so one over this
    # is a client inlining the whole file
    max_file_block_bytes: int = field(
        default_factory=lambda: int(os.environ.get("MAX_FILE_BLOCK_BYTES", "8192"))
    )
    # caps on the request as a whole. The per-message caps above only ever saw the newest user
    # message, so a client-sent assistant turn and every replayed history turn were unbounded
    # (genetics-results-suite-e0u). Deliberately generous: replayed tool results are legitimately
    # far larger than a typed message, so these bound the payload rather than police it. Text
    # only — inline image data is counted by max_attachments_per_message, not by length
    max_request_chars: int = field(
        default_factory=lambda: int(os.environ.get("MAX_REQUEST_CHARS", "2000000"))
    )
    max_messages_per_request: int = field(
        default_factory=lambda: int(os.environ.get("MAX_MESSAGES_PER_REQUEST", "500"))
    )

    # auth gate. The single source of truth for REQUIRE_AUTH: auth.dependencies used to snapshot
    # it into a module global at import time while chat_api re-read os.environ per request, so a
    # test moving one left the other behind and /chat/v1/auth could report an admin that
    # admin_required then refused (genetics-results-suite-pol).
    require_auth: bool = field(
        default_factory=lambda: os.environ.get("REQUIRE_AUTH", "").lower() in ("1", "true", "yes")
    )

    # admin page
    enable_admin_page: bool = field(
        default_factory=lambda: (
            os.environ.get("ENABLE_ADMIN_PAGE", "false").lower() in ("1", "true", "yes")
        )
    )
    admin_users: str = field(default_factory=lambda: os.environ.get("ADMIN_USERS", ""))

    # runtime access grants (access_grants.py). The button label doubles as the feature
    # switch: unset means no admin sees a button, no reconciler runs and the grant table is
    # consulted but never written. The deadline is one value for every grant made while it is
    # set — a conference, not a per-person TTL — as an ISO 8601 stamp with an offset.
    access_grant_button_label: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_BUTTON_LABEL", "").strip()
    )
    access_grant_expires_at: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_EXPIRES_AT", "").strip()
    )
    # the oauth2-proxy authenticated-emails ConfigMap the reconciler rewrites; empty disables
    # that target (local dev has no cluster to patch)
    access_grant_configmap: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_CONFIGMAP", "").strip()
    )
    # Keycloak admin REST, reached in-cluster, as a confidential client with service-account
    # roles on realm-management — not the bootstrap admin. The secret is the switch for that
    # target: it exists only where scripts/keycloak-register-access-grants-client.sh has run,
    # so a deployment without a broker never tries
    keycloak_admin_url: str = field(
        default_factory=lambda: os.environ.get("KEYCLOAK_ADMIN_URL", "").rstrip("/")
    )
    keycloak_realm: str = field(
        default_factory=lambda: os.environ.get("KEYCLOAK_REALM") or "genetics"
    )
    keycloak_access_grants_client_id: str = field(
        default_factory=lambda: (
            os.environ.get("KEYCLOAK_ACCESS_GRANTS_CLIENT_ID") or "access-grants"
        )
    )
    keycloak_access_grants_client_secret: str = field(
        default_factory=lambda: os.environ.get("KEYCLOAK_ACCESS_GRANTS_CLIENT_SECRET", "")
    )
    # partner clients that may provision users through POST /provision/{alias}; each is also
    # the alias of the identity provider its jwt-bearer assertions come from
    # (broker_provisioning.py). Empty = the endpoint is 404
    broker_provisioning_clients: set[str] = field(
        default_factory=lambda: {
            c.strip()
            for c in os.environ.get("BROKER_PROVISIONING_CLIENTS", "").split(",")
            if c.strip()
        }
    )
    # notification e-mail over authenticated SMTP (STARTTLS). Unset host = grants are made
    # but nobody is mailed, and the response says so. `or` rather than a default: deploy.sh
    # renders an unset .env variable as "", which int() would refuse at startup
    smtp_host: str = field(default_factory=lambda: os.environ.get("SMTP_HOST", ""))
    smtp_port: int = field(default_factory=lambda: int(os.environ.get("SMTP_PORT") or 587))
    smtp_username: str = field(default_factory=lambda: os.environ.get("SMTP_USERNAME", ""))
    smtp_password: str = field(default_factory=lambda: os.environ.get("SMTP_PASSWORD", ""))
    access_grant_email_from: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_EMAIL_FROM", "")
    )
    access_grant_email_reply_to: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_EMAIL_REPLY_TO", "")
    )
    access_grant_email_subject: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_EMAIL_SUBJECT", "")
    )
    # the body lives in a mounted file so a deployment can word it without a rebuild; `{email}`
    # in it is replaced with the granted address
    access_grant_email_body_file: str = field(
        default_factory=lambda: os.environ.get("ACCESS_GRANT_EMAIL_BODY_FILE", "")
    )

    # bearer token auth: allowed email domains and specific emails
    # mirrors genetics-results-api/app/config/common.py parsing semantics
    allowed_email_domains: set[str] = field(
        default_factory=lambda: {
            d.strip()
            for d in os.environ.get("ALLOWED_EMAIL_DOMAINS", "finngen.fi").split(",")
            if d.strip()
        }
    )
    allowed_emails: set[str] = field(
        default_factory=lambda: {
            e.strip() for e in os.environ.get("ALLOWED_EMAILS", "").split(",") if e.strip()
        }
    )

    # whether the deployment supplied an allow-list at all, as opposed to inheriting the
    # finngen.fi default above. auth.core fails open on the proxied-identity path when this is
    # False: chat-backend only started reading these in genetics-results-suite-th2, so a pod
    # that has not yet picked up the bearer-auth-allowed ConfigMap must not refuse every user
    # of a non-finngen deployment. Enforcement is defence in depth; the trusted-proxy marker
    # is what actually closes the hole.
    allow_list_configured: bool = field(
        default_factory=lambda: bool(
            os.environ.get("ALLOWED_EMAIL_DOMAINS") or os.environ.get("ALLOWED_EMAILS")
        )
    )

    # OAuth client id(s) a Google Identity Token must be addressed to (its `aud` claim).
    # google.oauth2.id_token.verify_oauth2_token skips audience verification entirely when
    # this is None, which means ANY Google-signed id_token belonging to an allow-listed email
    # is accepted — including one minted for an unrelated third-party app the user signed
    # into. Set GOOGLE_TOKEN_AUDIENCE to the client id issued for programmatic access here.
    google_token_audience: list[str] = field(
        default_factory=lambda: [
            a.strip() for a in os.environ.get("GOOGLE_TOKEN_AUDIENCE", "").split(",") if a.strip()
        ]
    )

    # CORS: the frontend sends credentialed requests, and browsers reject a
    # wildcard Access-Control-Allow-Origin on those, so origins must be explicit.
    # only relevant in dev — in prod the frontend and this API share an origin
    # behind the reverse proxy and no CORS preflight happens.
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.environ.get(
                "CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if o.strip()
        ]
    )

    # OAuth 2.1 resource server (optional): trust Keycloak-issued access tokens
    # as a fourth bearer-validation path. inert unless both issuer and resource
    # url are set. token validation reuses allowed_emails / allowed_email_domains.
    oauth_issuer: str | None = field(default_factory=lambda: os.environ.get("OAUTH_ISSUER") or None)
    oauth_resource_url: str | None = field(
        default_factory=lambda: os.environ.get("OAUTH_RESOURCE_URL") or None
    )
    oauth_jwks_uri: str | None = field(
        default_factory=lambda: os.environ.get("OAUTH_JWKS_URI") or None
    )

    @property
    def oauth_enabled(self) -> bool:
        return bool(self.oauth_issuer and self.oauth_resource_url)

    @property
    def resolved_oauth_jwks_uri(self) -> str | None:
        # keycloak exposes its JWKS at a fixed path relative to the realm issuer
        if self.oauth_jwks_uri:
            return self.oauth_jwks_uri
        if self.oauth_issuer:
            return f"{self.oauth_issuer.rstrip('/')}/protocol/openid-connect/certs"
        return None

    @property
    def admin_users_list(self) -> list[str]:
        if not self.admin_users:
            return []
        return [u.strip().lower() for u in self.admin_users.split(",") if u.strip()]

    @property
    def access_grants_enabled(self) -> bool:
        return bool(self.access_grant_button_label)

    # the deployment's data profile (genetics-results-suite configs/datasets.yaml), the same
    # env var schema_docs gates views on. Tools whose data only some profiles serve are
    # withdrawn by `disabled_tools` everywhere else, failing closed when it is unset.
    config_profile: str | None = field(
        default_factory=lambda: os.environ.get("CONFIG_PROFILE") or None
    )

    # subagent settings
    enable_subagents: bool = field(
        default_factory=lambda: (
            os.environ.get("ENABLE_SUBAGENTS", "false").lower() in ("1", "true", "yes")
        )
    )
    subagent_model: str = field(default_factory=lambda: os.environ.get("SUBAGENT_MODEL", ""))
    subagent_timeout: int = field(
        default_factory=lambda: int(os.environ.get("SUBAGENT_TIMEOUT", "120"))
    )
    subagent_allowed_paths: str = field(
        default_factory=lambda: os.environ.get("SUBAGENT_ALLOWED_PATHS", "")
    )

    @property
    def subagent_allowed_paths_list(self) -> list[str]:
        if not self.subagent_allowed_paths:
            return []
        return [p.strip() for p in self.subagent_allowed_paths.split(",") if p.strip()]

    @property
    def protein_structure_offered(self) -> bool:
        return self.protein_structure_enabled and self.config_profile in PROTEIN_STRUCTURE_PROFILES

    @property
    def encode_regulatory_offered(self) -> bool:
        return self.encode_regulatory_enabled and self.config_profile in ENCODE_REGULATORY_PROFILES

    @property
    def disabled_tools(self) -> set[str]:
        disabled = set()
        if not self.enable_credible_sets_stats:
            disabled.add("get_credible_sets_stats")
        if not self.enable_subagents:
            disabled.add("launch_subagents")
        if not self.enable_literature_search:
            disabled.add("search_scientific_literature")
        if not self.alphagenome_enabled or not self.alphagenome_api_key:
            # the flag is the deployment's intent (off means "do not offer this here" even if
            # a key is ever seeded); the key is a second, independent guard, because a
            # deployment with no key must not ADVERTISE the tool: every call would return
            # "ALPHAGENOME_API_KEY is not set", and the opt-in prompt block would still be
            # telling the model when to use it. Withdrawing the name takes the block with it,
            # because default_system_prompt is assembled from the resolved tool names.
            disabled.add("get_alphagenome_variant_predictions")
            disabled.add("compare_alphagenome_with_measured")
        if (
            not self.cell_type_expression_enabled
            or self.config_profile not in CELL_TYPE_EXPRESSION_PROFILES
        ):
            disabled.add("get_cell_type_expression")
        if not self.protein_structure_offered:
            disabled |= PROTEIN_STRUCTURE_TOOLS
        if not self.encode_regulatory_offered:
            disabled |= ENCODE_REGULATORY_TOOLS
        if not self.sandbox_enabled:
            # only run_analysis: list_capabilities and read_artifact are inert without a
            # sandbox rather than broken by it, and neither is a tool the prompt prefers
            disabled.add("run_analysis")
        return disabled


# Claude Opus deprecated the temperature parameter starting with 4.7;
# assume every Opus from that version onward (4.7+, 5.x, …) rejects it.
# Claude Fable models don't support temperature at all.
_OPUS_TEMPERATURE_FLOOR = (4, 7)
# minor version is optional: Opus 5 and later ship as "claude-opus-5", not "claude-opus-5-0"
_OPUS_VERSION_RE = re.compile(r"claude-opus-(\d+)(?:-(\d+))?")
_SONNET_VERSION_RE = re.compile(r"claude-sonnet-(\d+)(?:-(\d+))?")
_FABLE_RE = re.compile(r"claude-fable-")
_MYTHOS_RE = re.compile(r"claude-mythos-")

# adaptive thinking arrived with the 4.6 generation. Earlier models only accept
# the (now removed) budget_tokens form, so sending them adaptive is a 400.
_ADAPTIVE_THINKING_FLOOR = (4, 6)


def model_rejects_temperature(model: str) -> bool:
    """Check if a model doesn't support the temperature parameter."""
    if _FABLE_RE.search(model):
        return True
    match = _OPUS_VERSION_RE.search(model)
    if match:
        version = (int(match.group(1)), int(match.group(2) or 0))
        return version >= _OPUS_TEMPERATURE_FLOOR
    return False


def model_supports_adaptive_thinking(model: str) -> bool:
    """Check if a model accepts `thinking={"type": "adaptive"}`."""
    if _FABLE_RE.search(model) or _MYTHOS_RE.search(model):
        return True
    for pattern in (_OPUS_VERSION_RE, _SONNET_VERSION_RE):
        match = pattern.search(model)
        if match:
            version = (int(match.group(1)), int(match.group(2) or 0))
            return version >= _ADAPTIVE_THINKING_FLOOR
    return False


def model_rejects_disabled_thinking(model: str) -> bool:
    """Check if a model rejects `thinking={"type": "disabled"}`.

    Fable and Mythos always think, so asking them to stop is a 400 — the only
    way to keep a call thinking-free there is to omit the parameter entirely
    (which still thinks; those models just cannot be turned off). Everything
    else accepts `disabled`, though on Opus 5 only at effort `high` or below —
    callers that raise effort above that must not disable thinking.
    """
    return bool(_FABLE_RE.search(model) or _MYTHOS_RE.search(model))


# the models that run refusal classifiers, and so accept the `fallbacks` parameter
_REFUSAL_FALLBACK_OPUS_FLOOR = (5, 0)


def model_supports_refusal_fallback(model: str) -> bool:
    """Check if a model accepts the server-side `fallbacks` parameter."""
    if _FABLE_RE.search(model) or _MYTHOS_RE.search(model):
        return True
    match = _OPUS_VERSION_RE.search(model)
    if match:
        version = (int(match.group(1)), int(match.group(2) or 0))
        return version >= _REFUSAL_FALLBACK_OPUS_FLOOR
    return False


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def warn_unless_gateway_identity_secret(component: str) -> None:
    """Log loudly when the gateway provenance secret is missing. Deliberately NOT fatal.

    genetics-results-suite-4h6.84 requires the unset case to FAIL CLOSED, and it does —
    structurally, at dispatch: `auth.core._expected_gateway_marker` answers None, so
    `is_gateway_caller` answers False for every request and `run_analysis` refuses. That
    refusal is unconditional and needs no startup check to hold; this function only makes the
    misconfiguration legible instead of presenting as "code execution mysteriously stopped".

    A startup refusal (`require_internal_api_secret`'s shape) was considered and rejected on
    blast radius. That secret is load-bearing for EVERY outbound call this process makes, so
    a pod without it is useless and crash-looping is the honest outcome. This one gates ONE
    tool: crashing chat-backend over it would turn a code-execution outage into a total chat
    outage, and it would do so in exactly the window where the gateway leads the backend in a
    rollout. The operator-facing gate lives where it can act before anything is applied —
    scripts/deploy.sh refuses to apply when the `gateway-identity-secret` key of
    genetics-secrets is absent or empty, and k8s/deployments/chat-backend.yaml declares the
    secretKeyRef non-optional so the kubelet holds the pod at CreateContainerConfigError
    rather than starting it blind.
    """
    settings = get_settings()
    if not settings.require_auth:
        return
    secret = settings.gateway_identity_secret
    if not secret.strip():
        logger.error(
            "GATEWAY_IDENTITY_SECRET is unset or empty in %s, so no request can be shown to "
            "have come from auth-gateway and code execution (run_analysis) will refuse every "
            "dispatch. In the cluster this is the gateway-identity-secret key of the "
            "genetics-secrets Secret, mounted by auth-gateway and chat-backend only.",
            component,
        )
    elif not secret.isascii():
        logger.error(
            "GATEWAY_IDENTITY_SECRET contains non-ASCII characters in %s. HTTP clients "
            "disagree on how to encode a non-ASCII header value, so it is treated as unset "
            "and code execution will refuse every dispatch. Rotate it to an ASCII value.",
            component,
        )


def require_internal_api_secret(component: str) -> str:
    """The internal credential, or a startup failure that names the variable.

    genetics-results-suite-618: every call this process makes to results-api and db-api goes
    through one client whose header is built as "bearer if the secret is set, nothing if it is
    not". With the variable unset that fallback is silent, it happens at request time rather
    than at startup, and it is invisible at the far end — on a route that resolves no principal
    an anonymous caller's usage log row is identical to an internal one's (measured: 246/246
    NULL user_email on GET /api/v1/rsid/variants over 90 days). results-api now refuses a
    credential-less request on every data-path route (`ANONYMOUS_SURFACE_MINIMAL`,
    genetics-results-suite-rhh), so the same misconfiguration would present as an unexplained
    401 on every tool call with nothing local saying why.

    Deployed entrypoints call this so the pod fails immediately and says which variable is
    missing. Deliberately NOT enforced at import, in `Settings`, or in `ToolExecutor`: a local
    run against an unauthenticated results-api needs no secret (README documents it as
    optional), and the sandbox image holds no internal credential BY DESIGN — see
    `_PrunedInstallSettings` in tools/executor.py. The contract being enforced is
    genetics-results-suite-4h6.9's "a deployed service never falls back to no credential", not
    "this variable is always set".
    """
    secret = get_settings().internal_api_secret
    if not secret.strip():
        raise RuntimeError(
            f"INTERNAL_API_SECRET is unset or empty, so {component} would send every call to "
            "results-api and db-api with no Authorization header at all — anonymously, and "
            "invisibly in their logs. Set INTERNAL_API_SECRET (in the cluster: the "
            "internal-api-secret key of the genetics-secrets Secret). Only the mcp-server "
            "Deployment marks that secretKeyRef optional: true, so a missing key there leaves "
            "the variable unset and the pod starts — which is how you get here. chat-backend's "
            "does NOT, so a missing key stops that pod at CreateContainerConfigError instead."
        )
    # genetics-results-suite-ctq: the secret must be ASCII, and this is where that becomes real
    # rather than documented. Measured off a real socket, HTTP clients disagree on how to put a
    # non-ASCII header value on the wire — node fetch/undici and python-requests send latin-1,
    # aiohttp sends utf-8, httpx 0.28 (this process's own client) refuses to send one at all —
    # so no server-side codec recovers the same secret from every caller and `is_internal_caller`
    # would be well defined for none of them. Checked here rather than in `Settings` on purpose:
    # the same reasoning as above applies, an unset secret is legitimate for a local run and for
    # the sandbox image, so only the deployed entrypoints enforce anything. The failure mode is
    # the good one — the pod fails readiness and the rollout stalls with the old pods still
    # serving, instead of every internal call 401ing at request time with no local signal.
    if not secret.isascii():
        raise RuntimeError(
            "INTERNAL_API_SECRET contains non-ASCII characters. HTTP clients disagree on how "
            "to encode a non-ASCII header value (node/undici and python-requests send latin-1, "
            "aiohttp sends utf-8, httpx refuses to send one at all), so no server-side decoding "
            "recovers the same secret from every caller. Set INTERNAL_API_SECRET to an ASCII "
            "value — scripts/create-secrets.sh generates one with `openssl rand -base64 32`."
        )
    return secret
