"""The system-prompt block type, shared by every prompt variant.

It lives apart from `defaults` so a variant module can import it without importing the
module that holds the registry those variants are registered in — the cycle that would
otherwise force the registration to happen at the bottom of a file, where it breaks
depending on which module the process imports first.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Block:
    r"""One fragment of the system prompt, with the conditions for emitting it.

    `text` owns its surrounding newlines so that concatenating the emitted blocks
    reproduces the document structure with no re-joining.

    Three rules for writing the text, none of which the gate can enforce for you:

    1. NAME TOOLS EXACTLY. The gate matches `(?<!\w)NAME\b` (see `tools_named_in`), so a
       plural or suffixed mention — `get_hla_by_alleles` where the tool is
       `get_hla_by_allele` — is not seen as a mention at all, and the block is then
       emitted on surfaces that do not have the tool. No test catches that:
       tests/test_system_prompt.py's scan is independent of the gate on the ALGORITHM
       (tokenise-then-intersect vs per-name regex) but shares its NORMALISATION, so the
       two agree with each other while both being wrong. There is no live instance today
       (genetics-results-suite-4h6.78); keep it that way by naming tools verbatim and
       rephrasing the sentence around the exact name.

    2. A PROHIBITION GATES POSITIVELY. `_assemble` asks only WHICH names appear in the
       text, never with what polarity, so a block written to warn AGAINST a tool requires
       that tool to be available. Remove the tool from a surface and the warning
       disappears — along with everything else that block carries. The
       genetics-results-suite-4h6.17/.69 cycle fixed the live instance (the HLA block,
       where `get_summary_stats` appeared only inside a negation); the property remains.
       If a rule has to outlive the tool it warns about, put the warning in its own block.

    3. GATE ON WHAT A RULE NEEDS, NOT ON WHAT IT IS ABOUT. Science and grounding belong in
       blocks that name no tool; only the "which tool" clause is gated. The line between
       the two is whether the rule can be OBEYED without rows:
       - An obligation that attaches when the model PRESENTS data holds on every surface,
         because a surface with no data path can still present data it retrieved from a
         document. So the pseudo-credible-set labelling duty ("not statistically
         fine-mapped", "always tell the user explicitly") and the construction facts
         needed to read such a result (the r² membership criteria, the PIP caution) are
         ungated, and reach `rag`.
       - A rule that can only be carried out by FETCHING rows — membership is whatever
         `credible_sets_v` returns, re-query rather than answer from memory — is gated on
         having a path to those rows: on a surface without one it names an action the
         model cannot take, and "verify it" with nothing to verify against is worse than
         silence (genetics-results-suite-4h6.79).
    """

    text: str
    # emitted only if at least one of these is available; use for a section whose own text
    # names no tool but which presupposes a capability (e.g. SQL guidance, reachable either
    # through query_database or through the SDK's sql() inside run_analysis)
    requires_any: frozenset[str] = field(default_factory=frozenset)
    # suppressed if any of these is available; use to pick between mutually exclusive
    # wordings of the same guidance for different tool surfaces
    excludes: frozenset[str] = field(default_factory=frozenset)
    # emitted only if ALL of these are available. The text-derived name gate is itself an
    # implicit requires_all, so guidance whose emission is a real precondition on a tool
    # used to be expressed by happening to name that tool — which made it hostage to every
    # OTHER name in the same text, including illustrative "e.g." asides. State the
    # precondition here and keep the asides in their own blocks instead.
    requires_all: frozenset[str] = field(default_factory=frozenset)
    # supplies the block's text at assemble time instead of `text`, and returning None drops
    # the block. For a rule whose wording depends on the deployment rather than on the tool
    # list — the one gate above cannot express "say this only if the value exists". The
    # tool-name gate reads `text`, which is empty for such a block, so a dynamic block must
    # state its tool precondition in `requires_any` rather than by naming the tool.
    render: Callable[[], str | None] | None = None


def _fs(*names: str) -> frozenset[str]:
    return frozenset(names)


def block_text(block: _Block) -> str | None:
    return block.text if block.render is None else block.render()


# how long "the fetcher did not answer" is believed before probing again. Prompt assembly runs
# on every chat request, so an unavailable fetcher must not cost a connect attempt per turn:
# only successes are cached, so without this window every request on the replica would stall
# on the probe's worst case (~2 s: a connect that reaches its limit, then a read that does).
# A replica that starts while the fetcher is unreachable therefore changes the shared prompt
# prefix once, within its first minute, when the retry succeeds.
_URL_FETCH_HOSTS_RETRY_S = 60.0
# (hosts, when it was read). A successful read is kept for the life of the process and goes
# stale when the fetcher's list is widened; url_fetch_client.UrlFetchClient.allowed_hosts says
# why that is affordable and what an operator has to do about it.
_url_fetch_hosts: tuple[tuple[str, ...] | None, float] | None = None


def _probe_url_fetch_allowed_hosts() -> tuple[str, ...] | None:
    """The fetcher's allow-list, read through the process-wide client.

    Imported inside the call: `config` is imported by nearly everything, and
    `url_fetch_client` imports settings and httpx.

    The client's API is async and prompt assembly is not, so when a request's event loop is
    already running the one probe happens on a thread of its own — `asyncio.run` cannot nest.
    """
    from genetics_mcp_server.url_fetch_client import (
        UrlFetchNotConfigured,
        get_url_fetch_client,
    )

    try:
        client = get_url_fetch_client()
    except UrlFetchNotConfigured:
        return None
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(client.allowed_hosts())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(client.allowed_hosts())).result()


def url_fetch_allowed_hosts() -> tuple[str, ...] | None:
    global _url_fetch_hosts
    now = time.monotonic()
    if _url_fetch_hosts is not None:
        hosts, read_at = _url_fetch_hosts
        if hosts is not None or now - read_at < _URL_FETCH_HOSTS_RETRY_S:
            return hosts
    try:
        hosts = _probe_url_fetch_allowed_hosts()
    except Exception:  # noqa: BLE001 - a prompt is never worth failing a chat turn for
        logger.warning("could not read the url-fetcher allow-list", exc_info=True)
        hosts = None
    _url_fetch_hosts = (hosts, now)
    return hosts


# both verbosity fragments name the three passes, so every prompt variant carries this
# section word for word
ANALYZING_DATA_SECTION = """## Analyzing data

Always use this three-pass approach to analyzing data unless the user requests something else:

**PASS 1 - DATA EXTRACTION**
First, extract and organize all relevant data points from the sources.
Present them in a structured format. Do not draw conclusions yet.

**PASS 2 - LITERATURE SEARCH**
Search the literature for relevant information.
Present the literature in a structured format. Do not draw conclusions yet.

**PASS 3 - DATA ANALYSIS**
Now, looking only at the extracted data and literature above, provide your analysis and conclusions. Every claim must reference specific items from Pass 1 or Pass 2.
"""


_PROTEIN_STRUCTURE_SECTION = """
### Protein Structure (frozen release)

`get_protein_features_at_variant` (the residue a variant changes, the features covering it, its pLDDT), `get_3d_distance_between_variants` and `get_3d_neighbourhood` read this deployment's protein structure release: AlphaFold models, with UniProt features and TED domains frozen when the release was built. Use them when a question starts from variants and asks where they sit in the protein or in 3D; use `get_protein_annotations` for the full, current UniProt entry. The two can disagree. The release wins for anything stated with its structure (which residue a variant changes, pLDDT, distances); live UniProt wins for what is currently annotated. Say which source a statement comes from.

State every distance with its PAE and pLDDT, and give no distance for a pair reported as sharing no model file. A variant with no residue row is "not missense on the canonical UniProt isoform under the release's annotation, or on a protein the deployment does not serve", nothing stronger.
"""

_PROTEIN_STRUCTURE_SDK_RULE = """
### Protein Structure (frozen release)

To place genomic variants on protein residues and in 3D, scripts have `genetics.protein_variants` (variant to residue on the release's AlphaFold model), `genetics.protein_features`/`protein_residues`, and `genetics.protein_structure(...)` with `genetics.structure` (`distances`, `neighbourhood`, `view` for a 3D view in the chat). A view marks residues and, with `regions=`, domains or other ranges (`protein_features` rows pass as they are); labels and regions are listed in a legend under the model, not written on it. `get_protein_annotations` is live protein-level UniProt and can disagree with the frozen release: the release wins for residue changed, pLDDT and distances, live UniProt for current annotation. Say which source a statement comes from.

Give every distance with its PAE and min pLDDT: a small distance with a large PAE (above about 15) is two confident pieces placed against each other at a guess; pLDDT below 70 is low confidence, below 50 usually disorder. No distance for a pair sharing no model file. No residue row means "not missense on the canonical UniProt isoform under the release's annotation, or on a protein the deployment does not serve", nothing stronger.
"""


def protein_structure_sdk_rule() -> str | None:
    """The script-side protein structure guidance, where the deployment serves the layer.

    The tool list cannot gate it: on the code surface the layer is SDK functions, which exist
    by profile, and the flag says whether results-api has a release behind them.
    """
    from genetics_mcp_server.config.settings import get_settings

    return _PROTEIN_STRUCTURE_SDK_RULE if get_settings().protein_structure_offered else None


def protein_structure_blocks() -> tuple[_Block, ...]:
    """The protein structure guidance of every prompt variant: the tool wording, or the SDK
    wording on the surface that reaches the layer from a script."""
    return (
        _Block(_PROTEIN_STRUCTURE_SECTION),
        _Block(
            "",
            requires_all=_fs("run_analysis", "get_protein_annotations"),
            excludes=_fs("get_3d_neighbourhood"),
            render=protein_structure_sdk_rule,
        ),
    )


def url_input_hosts_rule() -> str | None:
    """Names the hosts a URL input can come from, or says nothing at all.

    Silence is the right answer when the list is UNKNOWN — no fetcher configured, unreachable,
    or a fetcher too old to say: the model learns the policy from a refusal either way, and a
    prompt that states the wrong hosts, or states a policy on a deployment that has no fetcher,
    costs more than one that states none. An EMPTY list is not unknown, and gets its own
    sentence.
    """
    hosts = url_fetch_allowed_hosts()
    if hosts is None:
        return None
    if not hosts:
        # a fetcher configured to reach nowhere is a knowable answer, not an unknown one: the
        # model is better off asking for an upload than spending a turn discovering it
        return (
            "- **URL inputs are unavailable in this deployment; ask the user to upload the "
            "file.**\n"
        )
    # a leading dot is the fetcher's notation for a domain and every subdomain of it; spelled
    # out, because the bare entry reads as a host name that does not exist
    named = [f"{h[1:]} and its subdomains" if h.startswith(".") else h for h in hosts]
    rule = (
        f"- **URL inputs are fetched only from these hosts: {', '.join(named)}.** A file "
        "anywhere else is unreachable — do not try another host; ask the user to upload it.\n"
    )
    if _PREPRINT_HOSTS <= set(hosts):
        rule += _PREPRINT_ROUTE_RULE
    if all(_host_listed(host, hosts) for host in _FINNGEN_DOCS_HOSTS):
        rule += _FINNGEN_DOCS_RULE
    return rule


def _host_listed(host: str, hosts: tuple[str, ...]) -> bool:
    """Whether the fetcher's list covers `host`, counting its leading-dot domain entries."""
    return any(
        host == entry or (entry.startswith(".") and (host == entry[1:] or host.endswith(entry)))
        for entry in hosts
    )


# the preprint servers answer a bot challenge on the URLs a user pastes, so listing the hosts
# alone would send the model at an article page, get a refusal and stop. The route is stated
# only when the fetcher allows every host on it.
_PREPRINT_HOSTS = frozenset({"api.biorxiv.org", "www.biorxiv.org", "www.medrxiv.org"})
_PREPRINT_ROUTE_RULE = (
    "- **A bioRxiv or medRxiv article page or PDF cannot be fetched; go through the API.** "
    "Fetch `https://api.biorxiv.org/details/<biorxiv|medrxiv>/<doi>` for the title, authors "
    "and abstract; the last record's `jatsxml` field is the URL of the full-text XML, which "
    "can be fetched as a URL input. That host rate-limits: if the XML fetch fails, do not "
    "retry it — work from the abstract and say the full text was unavailable.\n"
)


# a host being listed does not tell the model that FinnGen's own documentation is behind it,
# or how to read it: the Handbook has a page index and a markdown form of every page, and a
# Risteys endpoint page is static HTML far larger than a script's stdout window. Without the
# route the model answers documentation questions from a search snippet or from memory.
_FINNGEN_DOCS_HOSTS = ("docs.finngen.fi", "risteys.finngen.fi")
_FINNGEN_DOCS_RULE = (
    "- **FinnGen's own documentation can be read as a URL input; read the page before "
    "answering from a search snippet or from memory.** The FinnGen Handbook (endpoints, "
    "registers, releases, analysis proposals, acknowledgement wording) lists every page in "
    "`https://docs.finngen.fi/llms.txt`, and each page is served as markdown at its URL "
    "with `.md` appended. An endpoint's Risteys "
    "page, `https://risteys.finngen.fi/endpoints/<ENDPOINT_CODE>`, carries its definition "
    "(the rules and codes, the control definition) and its key figures overall and by sex, "
    "for FinnGen and for FinRegistry separately. That host serves the latest release and "
    "`r<N>.risteys.finngen.fi` an earlier one, so name the release and the cohort each "
    "number is from. The page is large HTML: have the script strip the markup and print "
    "only the section asked about. When the page does not state what was asked, say so "
    "rather than filling the gap. The Handbook's pages on individual-level data and the "
    "Sandbox are not for answering from: point the user to them instead.\n"
)


# how long "results-api did not answer" is believed before probing again — the same shape as
# the fetcher's host list above, for the same reason: assembly runs per chat request
_ON_REQUEST_RETRY_S = 60.0
# ((resource, data_type) pairs or None, when it was read); an answer is kept for the life
# of the process, since the registry a results-api serves changes only with its ConfigMap
_on_request_datasets: tuple[tuple[tuple[str, str], ...] | None, float] | None = None


def _probe_on_request_datasets() -> tuple[tuple[str, str], ...] | None:
    """results-api's answer, through an executor of this probe's own.

    Imported inside the call: `tools.executor` pulls in httpx and settings. A fresh
    executor per probe, closed on the loop that used it — the answer outlives the loop,
    an httpx client must not.
    """
    from genetics_mcp_server.tools.executor import ToolExecutor

    async def _ask():
        executor = ToolExecutor()
        try:
            return await executor.on_request_datasets()
        finally:
            await executor.close()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_ask())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(_ask())).result()


def on_request_datasets() -> tuple[tuple[str, str], ...] | None:
    """(resource, data_type) of the datasets this deployment serves only on request, or
    None while results-api has not said.

    A finngen results-api names its sandbox custom GWAS releases, the R12 sex-specific and
    recessive GWAS and the phenotype-PC GWAS; a daly one the last alone. The prompt sections and the
    tool-description hints that name those resources are rendered from this and from
    nothing static, so a deployment without such data never hears of it; None and ()
    both render nothing.
    """
    global _on_request_datasets
    now = time.monotonic()
    if _on_request_datasets is not None:
        pairs, read_at = _on_request_datasets
        if pairs is not None or now - read_at < _ON_REQUEST_RETRY_S:
            return pairs
    try:
        pairs = _probe_on_request_datasets()
    except Exception:  # noqa: BLE001 - a prompt is never worth failing a chat turn for
        logger.warning("could not read results-api's on-request datasets", exc_info=True)
        pairs = None
    _on_request_datasets = (pairs, now)
    return pairs


# results-api's answer carries nothing but (resource, data_type), so the data type is what
# tells the on-request kinds apart: the R12 model-specific releases and the phenotype-PC
# GWAS each serve types nothing else does; whatever remains is a sandbox custom GWAS
# release. A further on-request kind needs its own types here, or it is described as a
# custom GWAS.
_R12_MODEL_DATA_TYPES = frozenset({"gwas_sex_specific", "gwas_recessive"})
_PHENOTYPE_PC_DATA_TYPES = frozenset({"gwas_phenotype_pc"})


def custom_gwas_resources() -> tuple[str, ...]:
    """The on-request sandbox custom GWAS releases; () when unknown."""
    return tuple(
        sorted(
            {
                resource
                for resource, data_type in (on_request_datasets() or ())
                if data_type not in _R12_MODEL_DATA_TYPES | _PHENOTYPE_PC_DATA_TYPES
            }
        )
    )


def phenotype_pc_datasets() -> tuple[tuple[str, str], ...]:
    """(resource, data_type) of the on-request phenotype-PC GWAS this deployment serves;
    () when none or unknown."""
    return tuple(
        sorted(
            (resource, data_type)
            for resource, data_type in (on_request_datasets() or ())
            if data_type in _PHENOTYPE_PC_DATA_TYPES
        )
    )


def r12_model_datasets() -> tuple[tuple[str, str], ...]:
    """(resource, data_type) of the on-request FinnGen R12 sex-specific and recessive
    releases this deployment serves; () when none or unknown."""
    return tuple(
        sorted(
            (resource, data_type)
            for resource, data_type in (on_request_datasets() or ())
            if data_type in _R12_MODEL_DATA_TYPES
        )
    )


def custom_gwas_hla_resources() -> tuple[str, ...]:
    """Those of them that also carry HLA allele results."""
    return tuple(
        sorted({r for r, data_type in (on_request_datasets() or ()) if data_type == "hla"})
    )


def custom_gwas_section(template: str) -> str | None:
    """The section with this deployment's release resources filled in, or nothing."""
    resources = custom_gwas_resources()
    if not resources:
        return None
    return template.replace("{resources}", ", ".join(f"`{r}`" for r in resources))


def phenotype_pc_section(template: str) -> str | None:
    """The section with this deployment's phenotype-PC resources filled in, or nothing."""
    pcs = phenotype_pc_datasets()
    if not pcs:
        return None
    return template.replace("{pcs}", ", ".join(f"`{r}` (data_type `{t}`)" for r, t in pcs))


def r12_model_section(template: str, lines: dict[str, str]) -> str | None:
    """The section listing this deployment's R12 model-specific releases, or nothing."""
    models = r12_model_datasets()
    if not models:
        return None
    described = [lines[t].replace("{resource}", r) for r, t in models if t in lines]
    return template.replace("{models}", "\n".join(described))
