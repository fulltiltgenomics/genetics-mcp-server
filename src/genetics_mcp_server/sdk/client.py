"""Async client behind the `genetics` SDK.

One method per data product. The by-gene / by-variant / by-region / by-phenotype
distinction that produced 42 near-duplicate MCP tools is an *argument* here, not a name:
`credible_sets(gene=...)`, `credible_sets(variant=...)`, `credible_sets(region=...)` all
go through one function that dispatches on which argument was supplied.

Every method is a thin adapter over an existing `ToolExecutor` method — the HTTP, tabix
and BigQuery logic is unchanged and still serves the MCP tool surface. What the adapter
adds is: exactly-one-of dispatch, `{"success": False}` turned into a raised
`GeneticsError`, and a polars DataFrame instead of a nested dict.
"""

import asyncio
import functools
import inspect
import json
import logging
import os
import re
import sys
from typing import Any

import polars as pl

from genetics_mcp_server.sdk.errors import GeneticsError, GeneticsUsageError
from genetics_mcp_server.tools.executor import ToolExecutor
from genetics_mcp_server.tools.sql_safety import SqlValueError, quote_literal, quote_literal_list

# db-api's per-query row ceiling, mirrored from the tool layer. `limit` on the BigQuery
# functions defaults to it rather than to the tool surface's 500: a script consumes rows
# programmatically, and a positional top-N prefix of an ORDER BY is a wrong answer rather
# than a short one.
MAX_ROWS = ToolExecutor._MAX_SQL_LIMIT

_REGION_RE = re.compile(r"^(?:chr)?([0-9]+|[XYxy]|MT|mt)[:_-](\d+)[-_](\d+)$")


# BigQuery scalar types as db-api reports them -> the dtype their JSON values infer to.
# Anything absent (NUMERIC, DATE, BYTES, ... all serialized as strings, and ARRAY / RECORD,
# which have no flat dtype) is left as inferred.
_BQ_DTYPES = {
    "STRING": pl.String,
    "INTEGER": pl.Int64,
    "INT64": pl.Int64,
    "FLOAT": pl.Float64,
    "FLOAT64": pl.Float64,
    "BOOLEAN": pl.Boolean,
    "BOOL": pl.Boolean,
}


def _typed(frame: pl.DataFrame, columns: list[str], types: list[str] | None) -> pl.DataFrame:
    """Give the columns polars could not type the type BigQuery reports for them.

    A column that is NULL in every row, or any column of a result with no rows, is inferred
    as dtype Null, and a script written against the schema docs then fails on a result that
    merely found nothing: `filter(pl.col("is_significant"))` needs Boolean, a join key or a
    `.str` call needs String. Only Null columns are touched — a populated column keeps what
    its values inferred to, so a mismatch between the reported type and the data can never
    turn values into nulls here.
    """
    if not types or len(types) != len(columns):
        return frame
    casts = [
        pl.col(name).cast(_BQ_DTYPES[kind])
        for name, kind in zip(columns, types)
        if kind in _BQ_DTYPES and frame.schema.get(name) == pl.Null
    ]
    return frame.with_columns(casts) if casts else frame


def _frame(
    rows: Any,
    columns: list[str] | None = None,
    empty_columns: list[str] | None = None,
    types: list[str] | None = None,
) -> pl.DataFrame:
    """Build a DataFrame from either row dicts or positional rows plus column names.

    Both shapes occur upstream: the results-api returns JSON objects, while db-api returns
    a list per row with the names in a separate `columns` key. Handing positional rows to
    `pl.from_dicts` does not raise — it silently produces a transposed frame with
    fabricated `column_N` names and stringified values — so `columns`, when the payload
    exposes it, decides which constructor is used rather than being a hint.

    infer_schema_length=None scans every row, so a column that is null in the first rows
    and populated later still gets a usable dtype; strict=False is the fallback for mixed
    types within a column, which the upstream JSON does produce.

    `empty_columns` is the results-api counterpart and is deliberately NOT merged into
    `columns`. Those rows are named dicts that already carry their own schema, so the list
    is needed only when there are none; routing a non-empty results-api result through the
    positional constructor above would give up `from_dicts`' strict=False fallback for the
    mixed-type columns that upstream does produce.

    An ARRAY<STRUCT> column (`gnomad_variant_annotation_v.consequences`) arrives as a list
    of dicts per cell and is inferred as List(Struct) only when some row has an element:
    with every array empty the dtype is List(Null), and with zero rows it is Null, so
    `explode().unnest()` raises InvalidOperationError on exactly the results that found
    nothing. `unnest` also raises DuplicateError when a struct field shares a name with a
    top-level column, which the inner `consequences` list does whenever the array is kept
    beside it. Flatten in SQL — `FROM v, UNNEST(v.consequences) AS c` selecting `c.<field>`
    — and the frame is flat and typed whatever the row count.
    """
    if not rows and not columns and empty_columns:
        return pl.DataFrame({c: [] for c in empty_columns})
    if columns:
        # an empty result still has a schema: a script filtering on a column must get an
        # empty frame, not ColumnNotFoundError, when the gene simply has no hits
        if not rows:
            return _typed(pl.DataFrame({c: [] for c in columns}), columns, types)
        if isinstance(rows, dict):
            rows = [rows]
        if isinstance(rows[0], dict):
            # `columns` still decides order and schema; the dicts are re-flattened against
            # it rather than trusted to iterate in the query's column order
            rows = [[row.get(c) for c in columns] for row in rows]
        return _typed(
            pl.DataFrame(rows, schema=columns, orient="row", infer_schema_length=None),
            columns,
            types,
        )
    if not rows:
        return pl.DataFrame()
    if isinstance(rows, dict):
        rows = [rows]
    try:
        return pl.from_dicts(rows, infer_schema_length=None)
    except Exception:
        return pl.from_dicts(rows, infer_schema_length=None, strict=False)


# the column order of each regulatory_elements_by_variant part, so a position with no
# cCRE still returns a frame a script can filter on
_CCRE_COLUMNS = ["ccre_id", "chr", "ccre_start", "ccre_end", "class", "distance_bp"]
_REGULATORY_PARTS = {
    "genes": [
        *_CCRE_COLUMNS,
        "n_active_biosamples",
        "activity_top_organs",
        "activity_top_biosamples",
        "activity_classes",
        "n_tfs",
        "n_linked_genes",
        "symbol",
        "ensembl_gene_id",
        "distance_to_tss",
        "is_self_promoter",
        "is_nearest_gene",
        "n_biosamples",
        "max_score",
        "top_biosamples",
    ],
    "tfs": [*_CCRE_COLUMNS, "n_tfs", "tf", "n_biosamples_bound", "n_biosamples_tested"],
    "motifs": ["chr", "tf", "motif_id", "strand", "score", "site_start", "site_end", "ccre_id"],
}
_LINK_FIELDS = _REGULATORY_PARTS["genes"][_REGULATORY_PARTS["genes"].index("symbol") :]


def _json_text(value: Any) -> str:
    """A summary list as the compact JSON text BigQuery's TO_JSON_STRING writes.

    Kept as text because a list-of-struct column is one `write_csv` refuses; a script that
    wants the structs back calls `pl.col(name).str.json_decode()`.
    """
    return json.dumps(value or [], separators=(",", ":"))


def _pairs(row: Any) -> str:
    """One row as `column=value` pairs — the line format `show` prints."""
    return " | ".join(f"{k}={v}" for k, v in row.items())


# the statistics an LD entry can carry, in row order; mirrors executor.LD_STATISTICS
_LD_STATISTICS = ("r", "r2", "d_prime")


def _one_of(**candidates: Any) -> tuple[str, Any]:
    """Return the single supplied argument, or raise. This is the grid collapse."""
    given = [(k, v) for k, v in candidates.items() if v is not None]
    if len(given) != 1:
        names = ", ".join(candidates)
        raise GeneticsUsageError(
            f"provide exactly one of: {names} (got {len(given)}: "
            f"{', '.join(k for k, _ in given) or 'none'})"
        )
    return given[0]


def _reject(branch: str, **ignored: Any) -> None:
    """Raise if the branch that was selected cannot honour an argument the caller supplied.

    Dropping a filter silently is worse than refusing it: `exome(gene=..., resources=[...])`
    that ignores `resources` returns MORE rows than the caller asked for, and nothing in
    the returned frame says which arguments were applied.
    """
    supplied = sorted(k for k, v in ignored.items() if v is not None and v is not False)
    if supplied:
        raise GeneticsUsageError(
            f"{branch} does not accept {', '.join(supplied)}; it would be ignored, not applied"
        )


def _csv(value: str | list[str] | None) -> str | None:
    """Accept either a comma-separated string or a list; the executor wants the string."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return ",".join(str(v) for v in value)


def parse_region(region: str) -> tuple[str, int, int]:
    """Split 'chr1:100-200' (or '1:100-200') into (chrom, start, end)."""
    match = _REGION_RE.match(str(region).strip().replace(",", ""))
    if not match:
        raise GeneticsUsageError(
            f"invalid region {region!r}; expected 'chr:start-end', e.g. '19:44900000-44910000'"
        )
    return match.group(1), int(match.group(2)), int(match.group(3))


class GeneticsClient:
    """Async data client. `genetics.<function>` are synchronous wrappers over these."""

    def __init__(self, executor: ToolExecutor | None = None) -> None:
        """Endpoint URLs are read from the environment and are NOT arguments.

        Inside the sandbox the client attaches the PER-EXECUTION token the supervisor
        delivered, audience-bound to the destination it is going to, and never
        INTERNAL_API_SECRET (genetics-results-suite-4h6.44; the machinery is
        `tools/executor.py`'s `_load_sandbox_tokens` and `_SandboxTokenAuth`). That is what
        makes results-api's four per-execution counters apply at all: the shared secret
        satisfies `is_internal_caller` and reaches every handler while resolving no sandbox
        principal, so a request carrying it is served with no accounting whatsoever
        (genetics-results-suite-0lf). Any way for a script to point this at a host of its
        choosing is still a way to hand that token somewhere it should not go, which is why
        the endpoints are not parameters. `executor` remains injectable for the in-process
        callers that already hold a configured one.

        NOT A CONFIDENTIALITY BOUNDARY: a script that can import this module can read the
        token out of the client, out of the supervisor's inherited address space, and — for
        a resident process left by an earlier execution — out of another execution's token
        file. What bounds that is genetics-results-suite-4h6.55, not anything here. The
        token's value is that it is short-lived, scoped, and ATTRIBUTABLE, so the quota
        controls above it are no longer inert.
        """
        # the executor's 500-row inline cap protects the model's context window. A script
        # consumes rows programmatically and can filter them itself, so it gets everything
        # the upstream returned instead of a positional prefix. This is passed to the
        # constructor rather than assigned afterwards: an executor handed in by a caller
        # may be the running service's shared one, and lifting its cap in place would
        # flood the model's context on every MCP call site that relies on it.
        # expose_columns is asked for HERE and not defaulted on in ToolExecutor because
        # the extra key would otherwise land in the MCP tool payload and the chat
        # backend's model input. An INJECTED executor keeps whatever it was built with,
        # so an empty results-api result through one falls back to a bare empty frame.
        #
        # THE UNDERSCORE IS CURATION, NOT ENFORCEMENT. It marks the executor as "not part
        # of the curated SDK surface" so that neither a reader nor a model treats it as a
        # recommended entry point — it does NOT make it unreachable, and nothing here
        # should ever be cited as though it did. `_executor` is one attribute access away
        # from every unwrapped tool method THE SHIPPED EXECUTOR HAS, and a script needs no
        # client at all to get one: `tools/executor.py` is on the SDK_ALLOWLIST in
        # genetics-results-suite `sandbox/prune_venv.py` (it must ship because this module
        # imports ToolExecutor directly), so sandboxed code can just
        # `from genetics_mcp_server.tools.executor import ToolExecutor` and build its own.
        # What it is NOT one attribute access away from is `tools/orchestration.py` — the
        # sandbox gateway, artifact reads and web search — which is a different statement:
        # that code is absent from the image because it cannot run there and the SDK does
        # not need it, not because anything is being withheld from a script.
        # `tools/uniprot.py` is on that same allow-list — a third-party HTTP client ships
        # into the image — so "the third-party tools are unreachable" rests ENTIRELY on
        # egress, with no second layer pruning them out.
        # The real containment boundary, AS SPECIFIED rather than as deployed (the sandbox
        # is not running and the policy is decoration until genetics-results-suite-4h6.7
        # ships a Deployment with the labels it selects), is the sandbox's NETWORK EGRESS
        # ALLOW-LIST — deny-by-default, permitting only db-api:8080 and results-api:4000 —
        # specified in genetics-results-suite `docs/code-execution-security.md`. The
        # constructor PARAMETER stays public (`executor=`) because in-process callers
        # legitimately inject a configured one.
        self._executor = executor or ToolExecutor(row_limit=None, expose_columns=True)

    # Set by `sdk.get_client()` on the process-wide client and on no other: the runner whose
    # loop this client's requests are made on. That client is shared with the synchronous
    # functions, so its connection pool must stay on their loop whoever awaits it (see
    # sdk/_runner.py). A client built directly, or around an injected executor, belongs to
    # the loop its caller uses it from and is left there.
    _home: Any = None

    async def close(self) -> None:
        if self._home is not None and not self._home.on_loop():
            return await self._home.hop(self.close())
        await self._executor.close()

    # ------------------------------------------------------------------ plumbing

    @staticmethod
    def _payload(result: dict[str, Any]) -> dict[str, Any]:
        if not result.get("success"):
            error = GeneticsError(result.get("error") or "request failed")
            # the tool layer's machine-readable reason, for the callers that branch on why
            error.code = result.get("error_code")
            raise error
        return result

    @classmethod
    def _rows(cls, result: dict[str, Any], key: str = "results") -> pl.DataFrame:
        payload = cls._payload(result)
        cls._check_truncation(payload)
        return _frame(
            payload.get(key) or [],
            columns=payload.get("columns"),
            empty_columns=payload.get("column_names"),
            types=payload.get("column_types"),
        )

    @staticmethod
    def _check_truncation(payload: dict[str, Any]) -> None:
        """Refuse to hand back a silently shortened result.

        Truncation is the one failure a script cannot detect for itself: the frame it
        receives is well-formed and simply missing rows, so every downstream count, mean
        and join is wrong with no signal. Raising is the only honest option — the caller
        can lower `limit`, narrow `window` or move to `sql()` once told.
        """
        if not payload.get("truncated"):
            return
        # Two different cuts reach this flag, and they need different advice. `capped_by_server`
        # means db-api itself cut the result set at the row cap for this credential — raising
        # `limit`/`max_rows` past that cap does nothing, which the old message never said.
        # The cap's VALUE is db-api's constant (SANDBOX_MAX_ROWS for a sandbox execution, four
        # times higher for a caller holding INTERNAL_API_SECRET), so it is quoted from the
        # response rather than hardcoded here; a db-api that does not report it, or a payload
        # from another path, simply gets the sentence without a number.
        if payload.get("capped_by_server"):
            cap = payload.get("server_row_cap")
            ceiling = f" of {cap:,} rows" if isinstance(cap, int) and cap > 0 else ""
            raise GeneticsError(
                f"the query hit db-api's row cap{ceiling}, so rows are missing and what came "
                "back is a positional prefix. Raising `max_rows` past that cap does nothing — "
                "aggregate or filter in SQL instead of fetching every row."
            )
        raise GeneticsError(
            "result was truncated, so the rows returned are a positional prefix and "
            "not the whole answer. Narrow the query (smaller window/region, more "
            "specific resource) or raise `limit`."
        )

    # ------------------------------------------------------------------ credible sets

    async def credible_sets(
        self,
        *,
        gene: str | None = None,
        qtl_gene: str | None = None,
        variant: str | None = None,
        region: str | None = None,
        phenotype: str | None = None,
        credible_set_id: str | None = None,
        resource: str | None = None,
        data_types: str | list[str] | None = None,
        window: int | None = None,
        coding_only: bool = False,
        leads_only: bool = False,
    ) -> pl.DataFrame:
        """Fine-mapped credible sets, selected by whichever key is supplied.

        gene      — GWAS/QTL credible sets overlapping the gene region +/- window
        qtl_gene  — QTL credible sets where the gene is the molecular trait
        variant   — credible sets containing the variant
        region    — credible sets overlapping 'chr:start-end'
        phenotype — credible sets for one trait (needs `resource`, default finngen);
                    with `credible_set_id`, the variants of that one set;
                    with `leads_only=True`, one lead variant per set

        Rows identify the variant by `chr`, `pos`, `ref`, `alt`: there is no `variant` column,
        so build one (`pl.concat_str(["chr", "pos", "ref", "alt"], separator=":")`) before
        joining to a frame that has it.
        """
        data_types = _csv(data_types)
        if credible_set_id is not None:
            if phenotype is None:
                raise GeneticsUsageError("credible_set_id requires phenotype")
            _reject(
                "credible_sets(credible_set_id=...)",
                gene=gene,
                qtl_gene=qtl_gene,
                variant=variant,
                region=region,
                data_types=data_types,
                window=window,
                coding_only=coding_only,
                leads_only=leads_only,
            )
            return self._rows(
                await self._executor.get_credible_set_by_id(
                    resource or "finngen", phenotype, credible_set_id
                ),
                key="variants",
            )

        key, value = _one_of(
            gene=gene, qtl_gene=qtl_gene, variant=variant, region=region, phenotype=phenotype
        )
        if key != "gene":
            _reject(f"credible_sets({key}=...)", window=window)
        if key != "region":
            _reject(f"credible_sets({key}=...)", coding_only=coding_only)
        if key != "phenotype":
            _reject(f"credible_sets({key}=...)", leads_only=leads_only)
        if key in ("region", "phenotype"):
            _reject(f"credible_sets({key}=...)", data_types=data_types)

        if key == "gene":
            result = await self._executor.get_credible_sets_by_gene(
                value,
                window=500_000 if window is None else window,
                resource=resource,
                data_types=data_types,
                summarize=False,
            )
        elif key == "qtl_gene":
            result = await self._executor.get_credible_sets_by_qtl_gene(
                value, data_types=data_types, resource=resource, summarize=False
            )
        elif key == "variant":
            result = await self._executor.get_credible_sets_by_variant(
                value, resource=resource, data_types=data_types, summarize=False
            )
        elif key == "region":
            result = await self._executor.get_credible_sets_by_region(
                value, resource=resource, coding_only=coding_only, summarize=False
            )
        elif leads_only:
            result = await self._executor.get_credible_set_leads_by_phenotype(
                value, resource=resource or "finngen"
            )
        else:
            result = await self._executor.get_credible_sets_by_phenotype(
                value, resource=resource or "finngen", summarize=False
            )
        return self._rows(result)

    # ------------------------------------------------------------------ colocalization

    async def colocalization(
        self,
        *,
        variant: str | None = None,
        credible_set_id: str | None = None,
        resource: str | None = None,
        phenotype: str | None = None,
        dual_format: bool = False,
    ) -> pl.DataFrame:
        """Colocalizing credible sets, by variant or by one credible set."""
        if credible_set_id is not None:
            if phenotype is None:
                raise GeneticsUsageError("credible_set_id requires phenotype")
            _reject("colocalization(credible_set_id=...)", variant=variant)
            return self._rows(
                await self._executor.get_colocalization_by_credible_set(
                    resource or "finngen", phenotype, credible_set_id, dual_format=dual_format
                )
            )
        _one_of(variant=variant)
        _reject("colocalization(variant=...)", resource=resource, dual_format=dual_format)
        return self._rows(await self._executor.get_colocalization(variant))

    # ------------------------------------------------------------------ exome / burden

    async def exome(
        self,
        *,
        gene: str | None = None,
        variant: str | None = None,
        region: str | None = None,
        phenotype: str | None = None,
        resource: str | None = None,
        resources: str | list[str] | None = None,
    ) -> pl.DataFrame:
        """Single-variant exome association results."""
        key, value = _one_of(gene=gene, variant=variant, region=region, phenotype=phenotype)
        if key in ("gene", "phenotype"):
            _reject(f"exome({key}=...)", resources=resources)
        if key != "phenotype":
            _reject(f"exome({key}=...)", resource=resource)
        if key == "gene":
            result = await self._executor.get_exome_results_by_gene(value)
        elif key == "variant":
            result = await self._executor.get_exome_results_by_variant(
                value, resources=_csv(resources)
            )
        elif key == "region":
            result = await self._executor.get_exome_results_by_region(
                value, resources=_csv(resources)
            )
        else:
            result = await self._executor.get_exome_results_by_phenotype(
                resource or "finngen", value
            )
        return self._rows(result)

    async def gene_burden(
        self,
        *,
        gene: str | None = None,
        phenotype: str | None = None,
        phenotypes: str | list[str] | None = None,
        resource: str | None = None,
    ) -> pl.DataFrame:
        """Gene-level burden test results (genebass, BRaVa, IBD, BipEx2, SCHEMA, ...).

        gene       — one gene (or 'A,B' for several) across every study and trait. Genebass
                     and BRaVa rows here are only their significant hits (mlog10p_burden > 4),
                     so a gene missing from the frame was not necessarily null — it was
                     filtered.
        gene=... with phenotypes=[...]
                   — the same gene(s) in the named trait codes, UNFILTERED: the row is
                     present whether or not it is significant, which is what "was this
                     gene tested in this trait and what came out" needs. Codes are
                     `trait_original` values (`search_phenotypes` / `phenotypes()` return
                     them), and a BRaVa ancestry stratum is its own code — 'AFib' is the
                     cross-ancestry meta, 'AFib|EUR' the EUR stratum; the server bounds how
                     many one call may name and answers 422 over it.
        phenotype  — every gene tested in one trait, unfiltered, from `resource`
                     (default 'finngen'). A Genebass trait is every gene x annotation and
                     exceeds the sandbox's per-response byte cap: for one gene in a Genebass
                     trait use gene= with phenotypes=, for a genome-wide ranking query
                     `gene_burden_results_v` with the predicates its schema section names.
        """
        key, value = _one_of(gene=gene, phenotype=phenotype)
        if key == "gene":
            _reject("gene_burden(gene=...)", resource=resource)
            traits = [phenotypes] if isinstance(phenotypes, str) else list(phenotypes or [])
            result = await self._executor.get_gene_based_results(value, traits=traits or None)
        else:
            _reject("gene_burden(phenotype=...)", phenotypes=phenotypes)
            result = await self._executor.get_gene_based_results_by_phenotype(
                resource or "finngen", value, summarize=False
            )
        return self._rows(result)

    # ------------------------------------------------------------------ HLA

    async def hla(
        self,
        *,
        phenotype: str | list[str] | None = None,
        allele: str | None = None,
        genes: str | list[str] | None = None,
        resource: str = "finngen",
        min_mlogp: float | None = None,
        min_info: float | None = None,
        limit: int | None = None,
    ) -> pl.DataFrame:
        """Classical HLA allele associations, from whichever end is fixed.

        phenotype — every imputed allele (187 across 10 genes) tested against one or more
                    traits; `genes` narrows to e.g. 'HLA-B,HLA-DQB1'
        allele    — the PheWAS view: every trait one allele is associated with, filtered
                    by `min_mlogp` (default 7.3) and `min_info` (default 0.5; pass 0 to
                    see badly-imputed rare alleles, whose betas are artifacts)

        Pass `allele` gene-stripped and two-field ('B*27:05', 'DQB1*02:01'); the written
        'HLA-B*27:05' form is normalized for you. There is no by-variant shape — an HLA
        allele has no chr:pos:ref:alt identity.

        Both shapes spell the statistics the same way — `mlog10p`, `se`, `af`, `af_cases`,
        `af_controls` — even though they read different stores, so per-column access is
        uniform across the two. The column SETS still differ: `allele=` returns the 11
        columns common to both (`phenotype`, `gene`, `allele`, `mlog10p`, `pval`, `beta`,
        `se`, `af`, `af_cases`, `af_controls`, `info`), while `phenotype=` returns those
        plus `resource`, `version`, `chr` and `pos` — 15 in all. A bare concat of the two
        therefore fails on width; select the 11 shared columns on both sides first. The
        trait column is `phenotype` in both, not `trait` or `phenocode` as the rest of the
        suite uses.

        Rank on `mlog10p` — `pval` underflows to a literal 0 for the strongest signals
        (coeliac DQB1*02:01 is mlog10p 1596). Both shapes carry their column names through
        an empty result, so filtering a no-hit phenotype gives an empty frame rather than
        ColumnNotFoundError.
        """
        key, value = _one_of(phenotype=phenotype, allele=allele)
        if key == "phenotype":
            _reject("hla(phenotype=...)", min_mlogp=min_mlogp, min_info=min_info, limit=limit)
            phenotypes = [value] if isinstance(value, str) else list(value)
            return self._rows(
                await self._executor.get_hla_by_phenotype(
                    phenotypes, genes=_csv(genes), resource=resource
                )
            )
        _reject("hla(allele=...)", genes=_csv(genes))
        return self._rows(
            await self._executor.get_hla_by_allele(
                value,
                min_mlogp=7.3 if min_mlogp is None else min_mlogp,
                min_info=0.5 if min_info is None else min_info,
                resource=resource,
                max_rows=MAX_ROWS if limit is None else limit,
                with_metadata=True,
            )
        )

    # ------------------------------------------------------------------ dosage / rCNV

    async def dosage_sensitivity(
        self, genes: str | list[str], *, limit: int = MAX_ROWS
    ) -> pl.DataFrame:
        """Rare-CNV dosage sensitivity scores (pHaplo, pTriplo) for one or many genes.

        Collins et al. 2022, the reference dosage-sensitivity map: pHaplo is the
        probability that one functional copy is not enough, pTriplo the probability that a
        third copy is harmful, both over 18,641 autosomal protein-coding genes. Columns:
        `symbol`, `symbol_gencode_v19`, `ensembl_gene_id`, `phaplo`, `ptriplo`,
        `haploinsufficient` (pHaplo >= 0.86), `triplosensitive` (pTriplo >= 0.94).

        Accepts current symbols, the GENCODE v19 symbols the paper published, and Ensembl
        gene IDs in one list, matched case-insensitively — a gene renamed since 2013 still
        resolves under either spelling. One row per matched gene, so a symbol that is
        missing from the frame is a gene the map does not score, not a lookup failure;
        joining the result back onto the input list is how you tell them apart.

        This score is per gene, not per disease. For the phenotype a deletion or
        duplication is associated with, use `rcnv()`.
        """
        given = [genes] if isinstance(genes, str) else list(genes)
        return self._rows(
            await self._executor.get_dosage_sensitivity(
                [str(g) for g in given], max_rows=limit, with_metadata=True
            )
        )

    async def rcnv(
        self,
        *,
        gene: str | None = None,
        phenotype: str | None = None,
        cnv_type: str | None = None,
        min_mlog10p: float | None = None,
        max_fdr_q: float | None = None,
        significant_only: bool = False,
        include_no_estimate: bool = False,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """Rare-CNV gene associations: which phenotype a DEL or DUP of a gene is linked to.

        Collins et al. 2022, 54 HPO phenotype groups x {DEL, DUP} x 17,263 genes. At least
        one of `gene` or `phenotype` is required — the whole view is 1.86M rows and there
        is no unfiltered shape. Both may be given.

        `phenotype` takes an HPO id in either spelling ('HP:0012759' or 'HP0012759'), the
        literal 'UNKNOWN', or a case-insensitive substring of the phenotype's name
        ('intellectual disability'). `search()` does not reach this dataset's phenotypes —
        the index it queries does not carry them — so the substring form is how a name
        becomes a filter. 'HP0000118' is every case pooled, overlapping all 53 other
        groups rather than being a peer of them.

        `beta` is ln(odds ratio): OR = exp(beta), and `beta_lower`/`beta_upper` are the 95%
        CI on the same scale. Every gene is present for every phenotype and CNV type,
        including the 65% of rows where the gene was tested but no estimate came out (NULL
        in every statistic column, `beta` through `mlog10_fdr_q_secondary`); those are
        dropped unless `include_no_estimate=True`, so the frame is never mostly nulls by
        accident. Do not use `n_nominal_cohorts` as a proxy
        for that filter — the null rows are not the n_nominal_cohorts=0 rows.

        `significant_only=True` applies the paper's own rule, both tiers with the
        secondary-evidence gate: (FDR < 1% or P <= 2.90e-6) and (>= 2 nominal cohorts or
        the leave-top-cohort-out p-value still nominally significant). A bare cut on
        `mlog10p` or `mlog10_fdr_q` returns a different gene list than the publication.
        Rows come back ranked by `mlog10p`, with `trait_name` joined on for the readable
        phenotype name and the gene's `phaplo`/`ptriplo` on every row.
        """
        return self._rows(
            await self._executor.get_rcnv_associations(
                gene=gene,
                phenotype=phenotype,
                cnv_type=cnv_type,
                min_mlog10p=min_mlog10p,
                max_fdr_q=max_fdr_q,
                significant_only=significant_only,
                include_no_estimate=include_no_estimate,
                limit=limit,
                with_metadata=True,
            )
        )

    # ------------------------------------------------------------------ regulatory

    async def asm_qtl(
        self,
        *,
        variant: str | None = None,
        gene: str | None = None,
        resources: str | list[str] | None = None,
        window: int = 500_000,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """Allele-specific methylation QTL results.

        `limit` is a DISPLAY bound, not a work bound: the executor strips the trailing LIMIT
        before calling db-api, so the full join and ORDER BY still run server-side.
        Lowering it makes the query no cheaper, and a truncated result raises rather than
        returning a prefix.
        """
        key, value = _one_of(variant=variant, gene=gene)
        if key == "variant":
            result = await self._executor.get_asm_qtl_by_variant(value, resources=_csv(resources))
        else:
            result = await self._executor.get_asm_qtl_by_gene(
                value,
                resources=_csv(resources),
                window=window,
                limit=limit,
                with_metadata=True,
            )
        return self._rows(result)

    async def open_chromatin(
        self,
        *,
        variant: str | None = None,
        region: str | None = None,
        peak: str | None = None,
        gene: str | None = None,
        resources: str | list[str] | None = None,
        window: int = 500_000,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """Open-chromatin atlas peaks.

        `limit` is a DISPLAY bound, not a work bound: the executor strips the trailing LIMIT
        before calling db-api, so the full join and ORDER BY still run server-side.
        Lowering it makes the query no cheaper, and a truncated result raises rather than
        returning a prefix.
        """
        key, value = _one_of(variant=variant, region=region, peak=peak, gene=gene)
        if key == "variant":
            result = await self._executor.get_open_chromatin_by_variant(
                value, resources=_csv(resources)
            )
        elif key == "region":
            chrom, start, end = parse_region(value)
            result = await self._executor.get_open_chromatin_by_region(
                chrom, start, end, resources=_csv(resources)
            )
        elif key == "peak":
            result = await self._executor.get_open_chromatin_by_peak(
                value, resources=_csv(resources)
            )
        else:
            result = await self._executor.get_open_chromatin_by_gene(
                value,
                resources=_csv(resources),
                window=window,
                limit=limit,
                with_metadata=True,
            )
        return self._rows(result)

    async def peak_to_gene(
        self,
        *,
        peak: str | None = None,
        gene: str | None = None,
        resources: str | list[str] | None = None,
        gencode_version: str | None = None,
    ) -> pl.DataFrame:
        """Open4Gene peak-to-gene links, from either end."""
        key, value = _one_of(peak=peak, gene=gene)
        method = (
            self._executor.get_peak_to_genes if key == "peak" else self._executor.get_gene_to_peaks
        )
        return self._rows(
            await method(value, resources=_csv(resources), gencode_version=gencode_version)
        )

    # the tool's own ceilings: below them the element list or a per-element list could come
    # back as a prefix, and the method raises rather than hand that back
    _REGULATORY_MAX_ELEMENTS = 100
    _REGULATORY_MAX_PER_ELEMENT = 1000

    async def regulatory_elements_by_variant(
        self,
        variant: str | None = None,
        *,
        chrom: str | int | None = None,
        position: int | None = None,
        part: str = "genes",
        padding: int = 150,
        organ: str | None = None,
        biosample: str | None = None,
        min_motif_score: int = 0,
    ) -> pl.DataFrame:
        """ENCODE candidate cis-regulatory elements at or near a variant, as one flat frame.

        Give `variant` ("21:44057219:G:A" or "21:44057219") or `chrom` + `position` (1-based,
        GRCh38). An element is at the position when `ccre_start < position <= ccre_end`
        (`ccre_start` is 0-based); `padding` (default 150 bp, 0-1000) widens both sides, and
        `distance_bp` is 0 inside the element. `organ` / `biosample` restrict only the
        activity summary and the linked genes' biosample evidence to matching ENCODE
        biosamples; part "tfs" is NOT filtered, so `n_tfs`, `n_biosamples_bound` and
        `n_biosamples_tested` count every biosample whatever the filter says.

        `part` picks the rows:
          "genes"  — one row per (element, linked gene); an element with no linked gene
                     has one row with null gene columns. Element columns repeat on each
                     row: `class`,
                     `n_active_biosamples` (COUNT DISTINCT biosamples where it is active),
                     `activity_top_organs`, `activity_top_biosamples`, `activity_classes`,
                     `n_tfs`, `n_linked_genes`. Gene columns: `symbol`, `ensembl_gene_id`,
                     `distance_to_tss`, `is_self_promoter`, `is_nearest_gene`,
                     `n_biosamples` (biosamples with a link), `max_score`, `top_biosamples`.
          "tfs"    — one row per (element, TF bound by ChIP-seq): `tf`, `n_biosamples_bound`,
                     `n_biosamples_tested`. An element with no bound TF has no row. These
                     counts are distinct biosample terms assayed for that factor, and a TF
                     bound in 1 of 1 tested terms is not evidence of ubiquity.
          "motifs" — one row per TF motif match overlapping the position itself (no
                     padding): `tf`, `motif_id`, `strand`, `score`, `site_start`,
                     `site_end`, `ccre_id`; keep `score >= min_motif_score`.

        MEASURED vs PREDICTED: element `class` and activity, and ChIP-seq TF binding, are
        measured. ENCODE-rE2G gene links and motif matches are PREDICTIONS. Stored motif
        scores reach below the conventional 400 (p <= 1e-4); pass `min_motif_score=400` to
        keep only those.

        The `activity_*` and `top_biosamples` columns are summaries computed in SQL, held as
        JSON text (a list-of-struct column is one `write_csv` refuses); decode one with
        `pl.col("top_biosamples").str.json_decode()`. For every biosample of a link, use
        `sql()` on the ENCODE element-to-gene link view with `UNNEST(biosamples)`, a literal `chr`
        and a `ccre_start` bound, as its schema doc shows.

        Each call reads about 115 MB from BigQuery (measured on chr21; all three parts are
        fetched whichever is asked for), so a loop over thousands of variants will reach the per-execution scan
        cap; for that, write one `sql()` join over the ENCODE element view per chromosome.
        """
        if part not in _REGULATORY_PARTS:
            raise GeneticsUsageError(
                f"part must be one of {', '.join(_REGULATORY_PARTS)}, got {part!r}"
            )
        if variant is not None:
            _reject("variant", chrom=chrom, position=position)
        payload = self._payload(
            await self._executor.get_regulatory_elements_by_variant(
                variant,
                chrom,
                position,
                padding=padding,
                organ=organ,
                biosample=biosample,
                limit=self._REGULATORY_MAX_ELEMENTS,
                max_per_element=self._REGULATORY_MAX_PER_ELEMENT,
                min_motif_score=min_motif_score,
            )
        )
        self._check_truncation(payload)
        columns = _REGULATORY_PARTS[part]
        if part == "motifs":
            rows = [{**site, "chr": payload["chr"]} for site in payload["motif_sites"]]
            return _frame(rows, columns=columns)
        cut = "tfs_truncated" if part == "tfs" else "linked_genes_truncated"
        rows = []
        for el in payload["elements"]:
            if el.get(cut):
                raise GeneticsError(
                    f"element {el['ccre_id']} has more than {self._REGULATORY_MAX_PER_ELEMENT} "
                    f"{part}, so the rows would be a prefix; query it with sql()"
                )
            base = {c: el.get(c) for c in _CCRE_COLUMNS}
            if part == "tfs":
                rows += [{**base, "n_tfs": el.get("n_tfs"), **tf} for tf in el["tfs"]]
                continue
            activity = el["activity"]
            base |= {
                "n_active_biosamples": activity["n_active_biosamples"],
                "activity_top_organs": _json_text(activity["top_organs"]),
                "activity_top_biosamples": _json_text(activity["top_biosamples"]),
                "activity_classes": _json_text(activity["classes"]),
                "n_tfs": el.get("n_tfs"),
                "n_linked_genes": el["n_linked_genes"],
            }
            for gene in el["linked_genes"] or [None]:
                link = {f: gene.get(f) for f in _LINK_FIELDS} if gene else {}
                if gene:
                    link["top_biosamples"] = _json_text(gene.get("top_biosamples"))
                rows.append({**base, **link})
        return _frame(rows, columns=columns)

    async def regulatory_elements_by_gene(
        self,
        gene: str,
        *,
        organ: str | None = None,
        biosample: str | None = None,
        exclude_self_promoter: bool = True,
        min_biosamples: int = 1,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """ENCODE regulatory elements that ENCODE-rE2G predicts regulate a gene, one row per element.

        Columns: `gene` (as asked), `re2g_symbol` (the symbol the links are stored under),
        `ccre_id`, `chr`, `ccre_start` (0-based), `ccre_end`, `class`, `distance_to_tss`,
        `is_self_promoter`, `is_nearest_gene`, `n_biosamples` (COUNT DISTINCT biosamples
        with the link), `max_score`, `top_biosamples` (the best-scoring biosample terms, as
        JSON text: `pl.col("top_biosamples").str.json_decode()`). Ordered by `n_biosamples`
        then `max_score`, highest first; `min_biosamples` drops links seen in fewer
        biosamples. The element at the gene's own promoter is left out unless
        `exclude_self_promoter=False`. `organ` / `biosample` restrict the counts to matching
        ENCODE biosamples.

        The links and their scores are PREDICTIONS; element `class` is measured. rE2G stores
        some genes under an older symbol; a current symbol with no links is resolved
        through its Ensembl id, and `re2g_symbol` then differs from `gene` (comma-joined
        when several match). For every biosample of a link, use `sql()` on the ENCODE
        element-to-gene link view with `UNNEST(biosamples)` and a literal `chr`, as its schema doc
        shows.
        A truncated result raises rather than returning a prefix.
        """
        result = await self._executor.get_regulatory_elements_by_gene(
            gene,
            organ=organ,
            biosample=biosample,
            exclude_self_promoter=exclude_self_promoter,
            min_biosamples=min_biosamples,
            limit=limit,
            with_metadata=True,
        )
        if result.get("success"):
            asked = result.get("gene", gene)
            stored = result.get("re2g_symbol", asked)
            if isinstance(stored, list):
                stored = ",".join(stored)
            result["results"] = [
                {
                    "gene": asked,
                    "re2g_symbol": stored,
                    **row,
                    "top_biosamples": _json_text(row.get("top_biosamples")),
                }
                for row in result["results"]
            ]
            if result.get("columns"):
                result["columns"] = ["gene", "re2g_symbol", *result["columns"]]
        return self._rows(result)

    async def variant_effect(
        self,
        *,
        variant: str | None = None,
        gene: str | None = None,
        resources: str | list[str] | None = None,
        window: int = 500_000,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """In-silico predicted variant effects on chromatin accessibility.

        `limit` is a DISPLAY bound, not a work bound: the executor strips the trailing LIMIT
        before calling db-api, so the full join and ORDER BY still run server-side.
        Lowering it makes the query no cheaper, and a truncated result raises rather than
        returning a prefix.
        """
        key, value = _one_of(variant=variant, gene=gene)
        if key == "variant":
            result = await self._executor.get_variant_effect_by_variant(
                value, resources=_csv(resources)
            )
        else:
            result = await self._executor.get_variant_effect_by_gene(
                value,
                resources=_csv(resources),
                window=window,
                limit=limit,
                with_metadata=True,
            )
        return self._rows(result)

    async def mpra(
        self,
        *,
        variant: str | None = None,
        region: str | None = None,
        gene: str | None = None,
        resources: str | list[str] | None = None,
        window: int = 500_000,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """Measured MPRA cis-regulatory allelic activity (long: one row per cell line).

        `limit` is a DISPLAY bound, not a work bound: the executor strips the trailing LIMIT
        before calling db-api, so the full join and ORDER BY still run server-side.
        Lowering it makes the query no cheaper, and a truncated result raises rather than
        returning a prefix.
        """
        key, value = _one_of(variant=variant, region=region, gene=gene)
        if key == "variant":
            result = await self._executor.get_mpra_by_variant(value, resources=_csv(resources))
        elif key == "region":
            chrom, start, end = parse_region(value)
            result = await self._executor.get_mpra_by_region(
                chrom, start, end, resources=_csv(resources)
            )
        else:
            result = await self._executor.get_mpra_by_gene(
                value,
                resources=_csv(resources),
                window=window,
                limit=limit,
                with_metadata=True,
            )
        return self._rows(result)

    async def mpra_pip_concordance(
        self,
        gene: str,
        *,
        window: int = 500_000,
        resource: str = "finngen",
        min_pip: float = 0.1,
        limit: int = MAX_ROWS,
    ) -> pl.DataFrame:
        """Fine-mapped PIP cross-referenced against measured MPRA emVar calls.

        Separate from `mpra()` rather than a keyword on it: this is a join of two views and
        returns credible-set columns alongside MPRA columns, so the row shape differs.

        `limit` is a DISPLAY bound, not a work bound: the executor strips the trailing LIMIT
        before calling db-api, so the full join and ORDER BY still run server-side.
        Lowering it makes the query no cheaper, and a truncated result raises rather than
        returning a prefix.
        """
        return self._rows(
            await self._executor.get_mpra_pip_concordance_by_gene(
                gene,
                window=window,
                resource=resource,
                min_pip=min_pip,
                limit=limit,
                with_metadata=True,
            )
        )

    # ------------------------------------------------------------------ annotation

    async def variant_annotation(
        self,
        *,
        variant: str | None = None,
        region: str | None = None,
        gene: str | None = None,
        variants: list[str] | None = None,
        source: str = "finngen",
    ) -> pl.DataFrame:
        """Variant annotations (consequence, AF, gene) for one variant, a region, a gene or a batch.

        Rows identify the variant by `chr`, `pos`, `ref`, `alt`: there is no `variant` column,
        so build one (`pl.concat_str(["chr", "pos", "ref", "alt"], separator=":")`) before
        joining to a frame that has it.

        The columns depend on `source`: finngen rows carry AF, AC_Het/AC_Hom, rsid and the
        exome/genome enrichment values. AC_Het and AC_Hom count alt ALLELES, not people: a
        homozygote adds 2 to AC_Hom, so homozygous individuals = AC_Hom / 2 and carriers =
        AC_Het + AC_Hom / 2. gnomad rows carry per-ancestry-group AF_* columns,
        AN, filters, rsids and consequences, and no counts or enrichment. Every value is
        a string on both sources (pos, AF included), so cast before comparing or doing
        arithmetic. The gnomad `consequences` cell is a JSON string (`NA` when the variant
        has no annotation) with the same keys as the typed ARRAY<STRUCT> column of
        `gnomad_variant_annotation_v`; `json.loads` the non-`NA` cells, or — for a list
        of variants, or anything that joins — query the view through `sql()` instead,
        where the array is typed and UNNEST works.
        """
        _one_of(variant=variant, region=region, gene=gene, variants=variants)
        return self._rows(
            await self._executor.get_variant_annotations(
                variant=variant, region=region, gene=gene, variants=variants, source=source
            )
        )

    async def gene_annotations(
        self,
        *,
        region: str | None = None,
        nearest_to: str | None = None,
        group: int | str | None = None,
        gene_type: str = "protein_coding",
        n: int | None = None,
        max_distance: int | None = None,
        gencode_version: str | None = None,
        exclude_olfactory: bool | None = None,
    ) -> pl.DataFrame:
        """Genes, selected by region, by proximity to a variant, or by HGNC gene group.

        `n`/`max_distance` apply to `nearest_to` only and `exclude_olfactory` to `group`
        only; supplying one outside its branch is refused rather than ignored.
        """
        key, value = _one_of(region=region, nearest_to=nearest_to, group=group)
        if key != "nearest_to":
            _reject(f"gene_annotations({key}=...)", n=n, max_distance=max_distance)
        if key != "group":
            _reject(f"gene_annotations({key}=...)", exclude_olfactory=exclude_olfactory)
        if key == "group":
            _reject("gene_annotations(group=...)", gencode_version=gencode_version)
        if key == "region":
            chrom, start, end = parse_region(value)
            return self._rows(
                await self._executor.get_genes_in_region(
                    chrom, start, end, gene_type=gene_type, gencode_version=gencode_version
                ),
                key="genes",
            )
        if key == "nearest_to":
            return self._rows(
                await self._executor.get_nearest_genes(
                    value,
                    gene_type=gene_type,
                    n=3 if n is None else n,
                    max_distance=1_000_000 if max_distance is None else max_distance,
                    gencode_version=gencode_version,
                ),
                key="genes",
            )
        by_id = isinstance(value, int) or (isinstance(value, str) and value.isdigit())
        return self._rows(
            await self._executor.get_gene_group_members(
                group_id=int(value) if by_id else None,
                group_name=None if by_id else value,
                exclude_olfactory=True if exclude_olfactory is None else exclude_olfactory,
            ),
            key="members",
        )

    async def expression(self, gene: str) -> pl.DataFrame:
        """Tissue expression for a gene, across expression resources."""
        return self._rows(await self._executor.get_gene_expression(gene))

    async def cell_type_expression(
        self, gene: str, level: str = "summary", include_low_support: bool = False
    ) -> pl.DataFrame:
        """Single-cell expression by cell type, from CZ CELLxGENE Discover; `expression` is bulk.

        `gene` is a symbol or Ensembl id (a `.N` version is dropped), or a comma-separated
        list. Units are log1p CP10K, not TPM. `mean_log1p_cp10k` and `frac_expressing` are
        the primary metrics; `donor_pseudobulk_mean_cp10k` (linear CP10K) is secondary.
        level="summary" pools normal tissue across datasets per (cell type, tissue), leaving
        out datasets whose donors are all prenatal, and leaves out rows the server marks
        `low_support` (few donors or cells, or a small single-dataset row) unless
        include_low_support=True; level="dataset" is sparse: a row per
        dataset group with at least one expressing cell, so in a dataset with any `present`
        row, a missing group that passes the size thresholds (50 cells and 3 donors) had zero
        expressing cells; a below-threshold group never has a row, so its absence is unknown,
        not zero.
        One `status == "measured_no_row"` row per dataset means it measured the gene and no
        cell in its groups passing the size thresholds expressed it (a real zero). A dataset
        absent from the frame did not measure the gene, or had every group below the
        thresholds (50 cells or 3 donors). Raises GeneticsError on a deployment that does
        not serve this data.
        """
        return self._rows(
            await self._executor.get_cell_type_expression(gene, level, include_low_support)
        )

    async def gene_disease(self, gene: str) -> pl.DataFrame:
        """Mendelian gene-disease associations, from GenCC and the Monarch Initiative."""
        return self._rows(await self._executor.get_gene_disease_associations(gene))

    # ------------------------------------------------------------------ protein structure

    async def protein_models(self, protein: str) -> pl.DataFrame:
        """The model files of a protein in the protein structure release, one row each.

        `protein` is a UniProt accession, a gene name or an ENSG id; a gene name can give
        the rows of more than one accession. A protein longer than one prediction comes as
        overlapping windows: `protein_start`/`protein_end` is the stretch a file covers,
        `owned_start`/`owned_end` the positions it is the per-residue source for, and
        `has_pae` whether the release holds PAE for it. These rows are what
        `genetics.structure.protein()` takes as `models`. Raises GeneticsError with
        `code` "not_found" for a protein the release does not hold, "not_available" on a
        deployment without the structure layer and "release_not_loaded" while the server
        has no release loaded (retry later).
        """
        return self._rows(await self._executor.get_protein_models(protein))

    async def protein_residues(self, protein: str) -> pl.DataFrame:
        """Per-residue rows of a protein's model files: Calpha coordinates, pLDDT, mutation rate.

        A residue is addressed by (`model_file_id`, `file_position`); `protein_position` is
        its position in the protein. A position covered by several windows has a row per
        window, and `is_owner` marks the one to use for a per-residue quantity — filter on
        it before counting or averaging over a protein. `mu` is the summed rate of every
        possible missense SNV at the position, null where none exists. The largest genes
        return about 50,000 rows. Errors as for `protein_models`.
        """
        return self._rows(await self._executor.get_protein_residues(protein))

    async def protein_features(self, protein: str) -> pl.DataFrame:
        """Sequence features of a protein: UniProt features and TED domains, frozen at the release.

        `start`/`end` are protein positions, 1-based inclusive, so the features covering
        position p are `(pl.col("start") <= p) & (pl.col("end") >= p)`. `source` is
        `uniprot` or `ted`; `evidence` keeps the source's ECO codes and `evidence_tier` is
        the strongest tier among them (`unknown` for a code the release does not classify;
        TED domains are `predicted`). A protein with no feature raises GeneticsError with
        `code` "not_found"; other errors as for `protein_models`.
        """
        return self._rows(await self._executor.get_protein_features(protein))

    async def protein_scores(
        self, protein: str, predictors: str | list[str] | None = None
    ) -> pl.DataFrame:
        """Per-residue missense predictor scores of a protein, one row per (predictor, position).

        `predictors` names one or several (`"alphamissense"`, `"esm1b"`); the default is
        every predictor the deployment serves. Columns: the gene columns, `accession`,
        `predictor`, `protein_position`, `aa_ref`, `mean_snv` (mean raw score over the
        substitutions a single-nucleotide change reaches) with `n_snv`, `percentile` (0-100,
        the rank of `mean_snv` among all residues of the release for that predictor),
        `mean_all` (mean over all 19 substitutions) with `n_all`, and three columns the SDK
        adds: `direction` and `licence`, the predictor's own, repeated on each of its rows,
        and `damage_percentile`.

        DIRECTION: `percentile` and the means are RAW and are not turned towards damage.
        `direction` says which end is damaging: "higher_is_more_damaging" (AlphaMissense) or
        "lower_is_more_damaging" (ESM1b, a log-likelihood ratio), so a damaging residue has
        a HIGH AlphaMissense percentile and a LOW ESM1b one. Whenever you want "high = more
        damaging" — to rank, threshold or compare across predictors — use
        `damage_percentile`: it is `percentile` for a higher-is-more-damaging predictor and
        `100 - percentile` for a lower one, and null where the percentile is null or the
        direction unknown. Leave `percentile` as the raw rank and never overwrite either
        column: `genetics.plots.protein_track` reads them as returned and refuses a frame
        in which they disagree. The direction is the server's statement for the response;
        it wins over the SDK's built-in table when both state one, and the table is used
        when the server states none. `direction` is null only for a predictor the server
        did not describe and the SDK does not know; do not interpret its scores' sign.
        `licence` is the predictor's licence tag (ESM1b's is non-commercial); name it when
        showing the scores.

        Positions are per protein, not per model window, so there is one row per position
        however the protein is modelled. `mean_snv` and `percentile` are null where no
        substitution is reachable by a single-nucleotide change; a position with no row has
        no score from that predictor, which says nothing about its tolerance. A protein
        under several genes is returned once, with the first gene's columns.
        `genetics.plots.protein_track(protein, predictors=True)` draws these.

        Raises GeneticsError with `code` "scores_not_available" when the deployment's
        release holds no predictor scores (the rest of the layer still works),
        "invalid_request" for a predictor it does not have (the message lists those it
        has), and as for `protein_models`.
        """
        frame = self._rows(await self._executor.get_protein_scores(protein, predictors))
        from genetics_mcp_server.sdk import _structure_contract as contract

        # a column with no value at all would otherwise come back as Null
        types = {str: pl.Utf8, float: pl.Float64}
        return frame.with_columns(
            pl.col(name).cast(types[kind]) for name, kind in contract.SCORE_SDK_COLUMNS
        )

    async def protein_variants(self, variants: str | list[str]) -> pl.DataFrame:
        """The residue each variant changes, one row per (variant, protein).

        `variants` are `chr:pos:ref:alt` ids (GRCh38). Columns: `variant`, `accession`,
        `gene_id`, `gene_name`, `aa_pos` (the protein position), `aa_ref`, `aa_alt`,
        `model_file_id` and `file_position` (the residue's address in the file that owns
        it) and `mu_snp`; a variant on several proteins has a row for each. A variant
        WITHOUT a row is not missense on the canonical UniProt isoform under the release's
        annotation, or is on a protein this deployment does not serve — nothing stronger,
        so compare the input with the `variant` column rather than assuming every variant
        came back. The same rows, untyped, are
        `variant_annotation(variants=..., source="protein")`. Errors as for `protein_models`.
        """
        variants = [variants] if isinstance(variants, str) else list(variants)
        if not variants:
            raise GeneticsUsageError("protein_variants needs at least one variant")
        return self._rows(await self._executor.get_protein_variant_residues(variants))

    async def protein_structure_file(self, model_file_id: str) -> bytes:
        """One model file of the release as PDB text bytes.

        What `genetics.structure.parse_model()` reads and `genetics.structure.protein()`
        takes in `structures`. `model_file_id` comes from `protein_models` or
        `protein_variants`.
        """
        return self._payload(await self._executor.get_protein_structure_file(model_file_id))[
            "content"
        ]

    async def protein_pae(
        self, model_file_id: str, positions: list[int] | None = None
    ) -> bytes | dict[int, bytes]:
        """PAE of one model file in the release's uint8 encoding (PAE in angstrom = byte / 8).

        Without `positions`: the whole n x n matrix as n*n bytes, row-major. The largest
        models' matrices are over the per-response limit and raise GeneticsError with
        `code` "too_large" — ask for rows instead. With `positions` (file positions, from
        1): {file position: that residue's row of n bytes}, which is all that
        `genetics.structure` needs for distances involving those residues and for their
        neighbourhoods. Either form is what `genetics.structure.protein()` takes in `pae`.
        A protein the release holds no PAE for (`has_pae` false) raises with `code`
        "not_found".
        """
        return self._payload(await self._executor.get_protein_pae(model_file_id, positions))["pae"]

    async def protein_structure(
        self,
        protein: str | None = None,
        *,
        variants: list[str] | None = None,
        positions: list[int] | None = None,
        pae: bool = True,
    ) -> Any:
        """One protein fetched and assembled into a `genetics.structure.Protein`, in one call.

            p = genetics.protein_structure(variants=["7:140753336:A:T", "7:140753337:C:T"])
            genetics.structure.distances(p, [600, 599])
            p = genetics.protein_structure("HBA1", positions=[59])
            genetics.structure.neighbourhood(p, 59)["neighbours"]
            genetics.structure.adjacency(genetics.protein_structure("P69905"))

        The protein is `protein` (a UniProt accession, or a gene with one protein in the
        release), or the one the `variants` change; variants on several proteins need
        `protein=` to choose. `protein_variants(variants)` gives each variant's `aa_pos`,
        the protein position the geometry functions take.

        With `variants` and/or `positions` (protein positions) only the model files
        containing those residues are fetched, and of PAE only those residues' rows:
        enough for `distances` among them and `neighbourhood` of each, not for
        `adjacency` or for any other residue. With neither, every model file and every
        whole PAE matrix is fetched — a matrix over the per-response limit in blocks of
        rows — and PAE is n*n bytes per file, so ask for positions on a long protein.
        `pae=False` fetches no PAE.

        A distance from the result is only as good as its `pae` and `min_plddt`; report
        them with it. Raises GeneticsError: `code` "no_residue_row" when none of the
        variants has a residue row, "ambiguous_protein" when the protein is not unique,
        and as for `protein_models`.
        """
        if protein is None and not variants:
            raise GeneticsUsageError("protein_structure needs `protein` or `variants`")
        payload = self._payload(
            await self._executor.get_protein_structure_inputs(
                protein=protein, variants=variants, positions=positions, pae=pae
            )
        )
        # resolved here rather than at import: it pulls in numpy, which the servers that
        # import this module never need
        import importlib

        structure = importlib.import_module("genetics_mcp_server.sdk.structure")
        return structure.protein(payload["models"], payload["structures"], payload["pae"])

    # ------------------------------------------------------------------ sumstats / LD

    async def summary_stats(
        self,
        *,
        phenotypes: list[str] | str,
        variants: list[str] | None = None,
        region: str | None = None,
        resource: str = "finngen",
        data_type: str = "gwas",
    ) -> pl.DataFrame:
        """Summary statistics, for explicit variant-phenotype pairs or for a whole region.

        Rows identify the variant by `chr`, `pos`, `ref`, `alt`: there is no `variant` column,
        so build one (`pl.concat_str(["chr", "pos", "ref", "alt"], separator=":")`) before
        joining to a frame that has it. The statistics columns
        differ by resource and data type (`af_cases`, `info`, `rsids`, `nearest_genes` are
        each present on some and absent on others), so read `frame.columns` first.

        Rows of data type `gwas_recessive` carry `ac_het` and `ac_hom`. They are the variant
        annotation's counts, not the endpoint's: alt ALLELES across the whole genotyped
        cohort, identical for every endpoint and not split by case status. A homozygote adds
        2 to `ac_hom`, so homozygous individuals = `ac_hom` / 2, and they are homozygous for
        the alt allele, which on a `flipped` row is not the allele the recessive test is on.
        """
        pheno_list = [phenotypes] if isinstance(phenotypes, str) else list(phenotypes)
        key, value = _one_of(variants=variants, region=region)
        if key == "variants":
            result = await self._executor.get_summary_stats(
                value, pheno_list, resource=resource, data_type=data_type
            )
        else:
            result = await self._executor.get_summary_stats_by_region(
                value, pheno_list, resource=resource, data_type=data_type
            )
        return self._rows(result)

    async def ld(
        self,
        variant: str,
        other: str | None = None,
        *,
        window: int | None = None,
        r2_threshold: float | None = None,
        panel: str = "sisu42",
        fields: str | list[str] | None = None,
    ) -> pl.DataFrame:
        """LD from the suite's own panels, or from the FinnGen LD server proxied.

        With `other`, one row for that pair (`variant1`, `variant2`, `in_ld`, the statistics,
        `panel`); without it, one row per variant in LD above the threshold (`variant` and
        the statistics), strongest first. Defaults differ per shape and match the tool layer
        (0.1 for a named pair, 0.6 for a neighbourhood scan); pass `r2_threshold=0` to get a
        pair whenever the panel holds it.

        `window` (neighbourhood scan only, default 1_500_000) is the TOTAL span centred on
        `variant`, not a per-side flank as in the by-gene calls: a partner farther than
        window/2 away is silently absent, not "below threshold" and not cut by a row cap. To
        build an LD matrix over a set of variants, pass at least twice their full span. The
        LD server refuses a window outside 100_000 to 5_000_000, so a set spanning more
        than half the upper bound cannot be covered from one anchor.

        Every call is one request of a second or two, so a matrix built from pairwise
        `ld(a, b)` calls over n variants costs n*(n-1)/2 of them and a few dozen variants
        exhaust the execution's wall clock: scan the neighbourhood of each variant instead
        and read the pairs out of those frames.

        WHICH STATISTICS COME BACK depends on the panel, and `ld_panels()` says which panels
        this deployment serves. The LD server's panels (`sisu42`, the default) carry `r2` and
        `d_prime`. `finngen_r12` — FinnGen R12 in-sample LD from the suite's own matrices, where
        configured — carries SIGNED `r` and `r2`, for the alt alleles as spelled in the ids, for
        every pair within 3 Mb at r2 >= 0.01. It is the only source of r, which a correlated-
        instrument estimator needs and r2 cannot give; a swapped ref/alt is an error naming the
        panel's spelling, never a silently negated r. `fields` picks a subset ("r", or
        ["r", "r2"]); asking a panel for a statistic it lacks raises, naming what it carries.

        On `finngen_r12` an empty pair answer (`in_ld` False) means both variants are in the
        panel and the pair is below the floor — independent, not unknown — because a variant
        the panel lacks raises instead. On the LD server the two cannot be told apart.

        The proxy is what makes this callable from a sandbox script at all: the LD server is
        on the public internet and the sandbox has no DNS and no internet egress, so a direct
        call resolves nothing. A script does not have to know or do anything about that.
        """
        if other is not None:
            _reject("ld(variant, other)", window=window)
            result = self._payload(
                await self._executor.get_ld_between_variants(
                    variant,
                    other,
                    r2_threshold=0.1 if r2_threshold is None else r2_threshold,
                    panel=panel,
                    fields=fields,
                )
            )
            statistics = (
                result.get("fields")
                or [f for f in _LD_STATISTICS if f in result]
                or list(_LD_STATISTICS)
            )
            return _frame(
                [
                    {
                        "variant1": result["variant1"],
                        "variant2": result["variant2"],
                        "in_ld": result["in_ld"],
                        **{f: result.get(f) for f in statistics},
                        "panel": panel,
                    }
                ]
            )
        return self._rows(
            await self._executor.get_variants_in_ld(
                variant,
                window=1_500_000 if window is None else window,
                r2_threshold=0.6 if r2_threshold is None else r2_threshold,
                panel=panel,
                fields=fields,
            ),
            key="variants",
        )

    async def ld_panels(self) -> pl.DataFrame:
        """The LD panels this deployment serves from its own matrices, one row each:
        `panel`, `fields` (the statistics it carries), `r2_floor`, `max_distance`,
        `n_samples`, `description`. Any other panel name goes to the FinnGen LD server,
        which carries r2 and D' only. Empty where no own panel is configured."""
        return self._rows(await self._executor.get_ld_panels(), key="panels")

    # ------------------------------------------------------------------ search / SQL

    async def search(
        self,
        query: str | None = None,
        *,
        kind: str = "phenotypes",
        rsids: str | list[str] | None = None,
        limit: int | None = None,
    ) -> pl.DataFrame:
        """Fuzzy search over the phenotype/gene index, or rsID -> variant id lookup.

        `limit` is per query term and the index refuses one above 100.
        """
        if rsids is not None:
            _reject("search(rsids=...)", query=query, limit=limit)
            return self._rows(
                await self._executor.lookup_variants_by_rsid(_csv(rsids)), key="variants"
            )
        if query is None:
            raise GeneticsUsageError("provide either query= or rsids=")
        if kind == "genes":
            result = await self._executor.search_genes(query, limit=limit or 10)
        elif kind == "phenotypes":
            result = await self._executor.search_phenotypes(query, limit=limit or 100)
        else:
            raise GeneticsUsageError(f"kind must be 'phenotypes' or 'genes', got {kind!r}")
        return self._rows(result, key="results")

    async def sql(self, query: str, *, max_rows: int | None = None) -> pl.DataFrame:
        """Run read-only SQL against the genetics BigQuery views.

        The db-api rejects anything that is not a plain SELECT over the exposed views, so
        this is the escape hatch for joins the typed functions above do not cover. Name every
        table by its bare view name (`FROM credible_sets_v`) — do NOT prefix it with a
        project or dataset, and do not wrap it in backticks. db-api resolves each name
        against the dataset it was configured with, so the same script runs unchanged
        against dev and production data. The schema docs' examples are written that way.

        Like the `limit=` functions, a truncated result RAISES rather than returning a
        prefix — a short frame with no signal would make every downstream count and join
        silently wrong. Two ceilings can trip it, and neither is raised by passing a bigger
        `max_rows`:

          rows  — db-api caps a sandbox execution at 25,000 returned rows regardless of
                  `max_rows`, and reports both the cut and the cap it applied, so the
                  GeneticsError names the ceiling you actually hit.
          bytes — 50 GB scanned per query and 200 GB across one execution; over either is a
                  GeneticsError too, not a short result.

        So aggregate, filter or add the partition predicate in SQL rather than fetching
        every row and reducing in polars.

        Flatten an ARRAY<STRUCT> column in SQL too (`FROM v, UNNEST(v.consequences) AS c`,
        selecting `c.gene_symbol` etc.; LEFT JOIN UNNEST keeps rows whose array is empty).
        Returned as-is it is a List(Struct) column that `write_csv` refuses ("CSV format
        does not support nested data") and whose client-side `explode().unnest()` fails
        on an all-empty or zero-row result and on a field name shared with a top-level
        column; `write_ndjson` or `write_parquet` take nested columns if one must be kept.
        """
        return await self._query(query, max_rows=MAX_ROWS if max_rows is None else max_rows)

    async def _query(self, query: str, *, max_rows: int = 100_000) -> pl.DataFrame:
        # the executor and not self.sql(): every public method is audited, and a typed
        # function that went through sql() would write two lines for one read
        # the query runs as written: the executor's LIMIT stripping serves the chat tool's
        # download link, and here it would turn a bounded query into a full scan that trips
        # the sandbox row cap
        result = self._payload(
            await self._executor.query_database(query, max_rows=max_rows, strip_limit=False)
        )
        self._check_truncation(result)
        return _frame(
            result.get("rows") or [],
            columns=result.get("columns") or None,
            types=result.get("column_types"),
        )

    # ------------------------------------------------------------------ code -> name

    async def phenotypes(
        self,
        *,
        codes: str | list[str] | None = None,
        dataset: str | list[str] | None = None,
        resource: str | None = None,
    ) -> pl.DataFrame:
        """Trait metadata from `phenotypes_v`: name, trait type, source category, sample sizes.

        `codes` are trait codes as the results views' `trait_original` column stores them
        (`H8_HL_IDIOP`, not the display form in `trait`); `dataset` and `resource` narrow the
        rows, and at least one of the three is needed. One row per (dataset, code), so a code
        several datasets share comes back once per dataset — join on both.

        `category` is the source's own grouping — a FinnGen ICD chapter, Kanta's
        Quantitative/Binary, an Open Targets project id, a Genebass trait type — not one
        harmonised across resources. Coverage is partial by design: QTL datasets have no
        rows, so LEFT JOIN when the dataset is not known in advance.
        """
        clauses = []
        try:
            if codes is not None:
                code_list = [codes] if isinstance(codes, str) else list(codes)
                clauses.append(f"trait_original IN ({quote_literal_list(code_list, name='codes')})")
            if dataset is not None:
                dataset_list = [dataset] if isinstance(dataset, str) else list(dataset)
                clauses.append(f"dataset IN ({quote_literal_list(dataset_list, name='dataset')})")
            if resource is not None:
                clauses.append(f"resource = {quote_literal(resource, name='resource')}")
        except SqlValueError as exc:
            raise GeneticsUsageError(str(exc)) from None
        if not clauses:
            raise GeneticsUsageError("phenotypes() needs codes=, dataset= or resource=")
        return await self._query(
            "SELECT dataset, resource, version, trait_original, trait_name, trait_type, "
            "category, n_samples, n_cases, n_controls, coloc_partner_only "
            f"FROM phenotypes_v WHERE {' AND '.join(clauses)}"
        )

    async def lookup_phenotype_names(self, codes: str | list[str]) -> pl.DataFrame:
        """Resolve trait codes ('I9_CHD') to their human-readable names.

        credible_sets, summary_stats and gene_burden all return codes, and
        `search(kind="phenotypes")` is the fuzzy ranked index rather than a lookup, so it
        cannot answer "what is I9_CHD". One row per code; unknown codes come back with the
        upstream's 'Unknown: <code>' placeholder.

        Columns are `phenotype` (the code you passed) and `name`, in that order, so the
        join back onto a results frame is
        `df.join(lookup_phenotype_names(codes), left_on="trait", right_on="phenotype")`.
        """
        code_list = [codes] if isinstance(codes, str) else list(codes)
        names = self._payload(await self._executor.lookup_phenotype_names(code_list))["names"]
        return _frame(
            [[code, names.get(code)] for code in code_list],
            columns=["phenotype", "name"],
        )

    async def get_dataset_display_names(self) -> pl.DataFrame:
        """Display-name overrides keyed by the raw `dataset` column value."""
        mapping = self._payload(await self._executor.get_dataset_display_names())["display_names"]
        return _frame(
            [[key, value] for key, value in mapping.items()],
            columns=["dataset", "display_name"],
        )

    async def normalize_gene_symbols(self, symbols: str | list[str]) -> pl.DataFrame:
        """Resolve aliases and previous symbols to current approved HGNC symbols.

        One row per input rather than mappings plus a separate `unresolved` list: the tidy
        form is a frame, and `df.filter(pl.col("symbol").is_null())` recovers the inputs
        that did not resolve. Canonicalising a user-supplied gene list this way is what
        makes a later `credible_sets(gene=...)` reliable.
        """
        given = [symbols] if isinstance(symbols, str) else list(symbols)
        cleaned = [str(s).strip() for s in given if s and str(s).strip()]
        payload = self._payload(await self._executor.normalize_gene_symbols(cleaned))
        by_input = {m.get("input"): m for m in payload.get("mappings") or []}
        return _frame(
            [
                [
                    symbol,
                    by_input.get(symbol, {}).get("approved"),
                    symbol in by_input,
                    by_input.get(symbol, {}).get("matched_on"),
                ]
                for symbol in cleaned
            ],
            columns=["input", "symbol", "resolved", "matched_on"],
        )

    async def schema(self, table: str | None = None) -> dict[str, Any]:
        """Column-level schema of the BigQuery views. A dict, not a frame: it is nested.

        The shape, so no script has to discover it::

            {"tables": [{"name": "credible_sets_v",
                         "description": str,
                         "row_count": int,
                         "columns": [{"name": str, "type": str, "mode": str,
                                      "description": str,
                                      "allowed_values": [...]}],   # only where enumerable
                         "examples": [{"description": str, "sql": str}]}],
             "resources": {...},
             "warnings": [{"view": str, "error": str}]}

        A column whose allowed values depend on another column carries
        `allowed_values_by_<column>` (a dict keyed by that column's value, e.g.
        `allowed_values_by_resource`) in place of `allowed_values`. A STRUCT column
        (`type` RECORD, such as `gnomad_variant_annotation_v.consequences`) carries
        `fields`: its leaves as `{"name", "type", "mode", "description"}` entries, nested
        again under `fields` where a leaf is itself a STRUCT — the names to spell after
        `UNNEST(col) AS c` as `c.<name>`.

        Columns are therefore `schema(table)["tables"][0]["columns"]`, and every table is
        `{t["name"]: t for t in schema()["tables"]}`.

        READ `examples`. Each view ships worked SQL for the questions it is usually asked -
        the credible-set key, the partition predicate to add, the join that reaches genes -
        and it is the same text as the schema docs in the directory named by
        GENETICS_SCHEMA_DIR. It costs one print and saves writing a query from scratch.

        `allowed_values` is present only on columns with a small enumerable set; where it
        is, use it instead of a `SELECT DISTINCT` round trip.
        """
        return self._payload(await self._executor.get_database_schema(table))["schema"]

    async def resources(self) -> dict[str, Any]:
        """Catalog of available data resources, grouped by data product.

        A dict keyed by product - `credible_sets`, `colocalization`, `expression`,
        `chromatin_peaks`, `exome_results`, `gene_based`, `gene_disease` - each holding a
        list of per-resource entries. It answers "which products exist and who supplies
        them", not "what is in dataset X"; that is `datasets()`.
        """
        return self._payload(await self._executor.get_available_resources())["resources"]

    async def datasets(
        self, resource: str | None = None, include_stats: bool = True
    ) -> list[dict[str, Any]]:
        """Dataset catalog with descriptions and aggregate stats.

        A LIST of dataset dicts, one per dataset - not a dict keyed by name, and not a
        frame. Each carries::

            {"dataset_id", "resource", "version", "description", "author",
             "publication_date", "trait_type", "data_type", "products", "dataset"?,
             "qtl_types"?, "n_samples"?, "n_phenotypes"?, "pseudo_credible_sets"?,
             "cohorts"?, "collection"?, "subdataset_id_field"?, "stats"?, "metadata_endpoint"?}

        The trailing `?` keys are present only when the registry sets them, so read them
        with `.get`. Filter it as a list comprehension over `data_type` or `resource`
        rather than walking it for nested dicts.

        `cohorts` is a list of lowercase tokens naming the sample collections whose
        individuals contributed (["finngen", "ukb"]). Two datasets sharing a token may share
        samples (the overlap fraction is not recorded); a missing key means the provenance is
        unrecorded, not that there is no overlap. Disjoint lists do not establish independent
        samples: consortium tokens such as "iibdgc" or "pgc" may contain FinnGen or UK Biobank
        individuals.

        `dataset_id` is the registry key and `dataset` is the value the results views hold
        in their `dataset` column ("finngen_somascan" vs "FinnGen_SomaScan"): a SQL filter
        takes `dataset`, never the id. It is a list where one entry appears under two labels
        across views, and absent for data no view carries.

        `sql("SELECT ... FROM datasets_v")` answers the same question in SQL and joins
        against the results views; prefer it when the answer is going into a query anyway.
        """
        return self._payload(
            await self._executor.list_datasets(resource=resource, include_stats=include_stats)
        )["datasets"]

    async def resource_metadata(
        self, resource: str, phenotypes: list[str] | None = None
    ) -> pl.DataFrame:
        """Harmonized per-trait metadata for one resource — one row per trait it serves,
        or only the traits named in `phenotypes`.

        `resources()` names the resources and `datasets()` gives the dataset-level
        aggregates; this is the rows behind them: the trait code, its human-readable name,
        the sample sizes, and for a collection like `eqtl_catalogue` the sub-study each
        trait belongs to. The columns are whatever the resource's harmonized metadata
        carries, so they differ between resources — read them off the frame rather than
        assuming a fixed schema.
        """
        return self._rows(
            await self._executor.get_resource_metadata(resource, phenotypes), key="metadata"
        )

    async def show(self, data: Any) -> None:
        """Print every column of every row, one row per line. Nothing is elided.

        polars' repr is built for a terminal — 8 columns and 10 rows by default — so a
        printed frame silently drops columns, and widening the repr only moves the cut to
        the 64 KiB stdout window. This prints `column=value` pairs instead: nothing is
        dropped, and a value is findable by the name of its column. Select or filter first
        when the frame is large; printing everything is the point, not a size guarantee.

        A dict prints one line per key, and a list prints one line per element (a list of
        row dicts prints as rows), so a `schema()`/`resources()`/`datasets()` payload can
        be shown without building a frame first. Anything else prints as itself.
        """
        if isinstance(data, pl.Series):
            data = data.to_frame()
        if isinstance(data, pl.DataFrame):
            if data.height == 0:
                print(f"(0 rows; columns: {', '.join(data.columns) or 'none'})")
                return
            for row in data.iter_rows(named=True):
                print(_pairs(row))
            return
        if isinstance(data, (dict, list, tuple)) and not data:
            print("(empty)")
            return
        if isinstance(data, dict):
            for key, value in data.items():
                print(f"{key}={value}")
            return
        if isinstance(data, (list, tuple)):
            for item in data:
                print(_pairs(item) if isinstance(item, dict) else item)
            return
        print(data)


# --------------------------------------------------------------------------- audit trail

# genetics-results-suite-4h6.12. Today every data access is an MCP tool call and chat-backend
# logs one `Executing tool: <name> with input: <dict>` line per call under a
# `[user=…] [session=…] ` prefix (llm_service.py). Once access moves inside a sandboxed
# script that trail disappears: one `run_analysis` tool call stands for an unbounded number
# of queries. These lines put it back, one per SDK function call, in the same shape so the
# same log queries answer the same questions — `Executing tool:` still matches exactly what
# it matched before, and `Executing SDK function:` is its counterpart for script access.
#
# WHAT THE TRAIL COVERS, AND WHAT IT DOES NOT. These lines cover calls made through the
# curated SDK surface — `GeneticsClient` coroutine methods and the `genetics.<fn>` sync
# wrappers that delegate to them. They do NOT cover `client._executor.<method>()`, which is
# one attribute access away and returns the same data with no line at all (see the
# constructor's note: `tools/executor.py` ships in the sandbox image, so a script can build
# its own executor without a client). Closing that means instrumenting `ToolExecutor`
# itself, which is a much larger change: every MCP tool call goes through the same methods,
# so it would need chat-backend's existing `Executing tool:` line suppressed or deduplicated
# against it. Until then this is "audited if you use the recommended surface", not
# "unbypassable", and nothing should cite it as the latter.
#
# WHERE THE LINE GOES, AND WHAT HAPPENS TO IT THERE. In-process (chat-backend, tests) it is
# an ordinary record on `genetics_mcp_server.sdk.audit` and lands wherever `Executing tool:`
# lands. In the sandbox the SDK runs in a forked child that configures no logging at all, so
# a handler is installed on first use. The two shapes are not equivalent:
#
#   dedicated fd (GENETICS_SDK_AUDIT_FD) — a pipe whose READ END the supervisor holds
#       (genetics-results-suite-4h6.45, `sandbox/supervisor.py` `_AuditForwarder`).
#       Propagation is switched off so inherited handlers cannot put the records back on a
#       shared stream. What the supervisor does with what arrives is the part that matters
#       here: it treats this stream as UNTRUSTED INPUT. Each line is re-parsed, matched whole
#       against the shapes below, and re-emitted in the supervisor's own framing on the POD'S
#       STDOUT — everything before the marker, including the `[user=…] [session=…]
#       [execution=…]` prefix rendered below, is DISCARDED and replaced with the sandbox
#       token's `sub`/`sid`/`jti`. The rate, byte and per-line caps are applied there too. So
#       on this path the identity in the collected record is the supervisor's, and the shape
#       below is what makes a record admissible rather than what makes it true.
#   anything else — the records share a stream (stderr, or the host's logging config) that
#       the audited script writes to itself with `print(..., file=sys.stderr)`. Per-value
#       escaping is irrelevant when the writer owns the stream: a forged line parses cleanly
#       through this repo's own parser and can name any user and session it likes. When no
#       fd is configured the channel says so, once, in the stream itself — see
#       `_warn_shared_stream` — and `scripts/analyze_conversations.py` repeats the warning in
#       any report built from such a log.
#
# WHICH SIDE IS AUTHORITATIVE, since this file and the supervisor both render the identity: ON
# THE FD PATH, THE SUPERVISOR'S STAMP IS. It comes from the token's signed claims; the values
# below come from `SANDBOX_USER`/`SANDBOX_SESSION_ID`/`SANDBOX_EXECUTION_ID`, which the
# supervisor sets from the same claims but the audited script owns and can rewrite between two
# calls. They are still rendered — the in-process path has no supervisor to stamp anything —
# but on the fd path they never leave the pod. THE ENV PREFIX AND THE SIGNED CLAIMS ARE NOT
# THE SAME EVIDENCE, and only one of them survives to a collector.
#
# AND NOTHING IN THIS FILE CAN CHANGE THAT. The audited script shares this address space, so
# every in-process control here is reachable from the code it is supposed to constrain. This
# is not a list of gaps to be patched one by one; it is the consequence of where the code
# runs, and each of these was demonstrated against an earlier revision of this module:
#
#   FORGERY   — `logging.getLogger("genetics_mcp_server.sdk.audit").info(...)` emits a record
#               indistinguishable from ours, and `os.write(int(os.environ["…AUDIT_FD"]), …)`
#               puts arbitrary bytes on the dedicated fd itself. The fd number has to be in
#               the child's environment for the SDK to find it, so the script can find it too.
#   SUPPRESSION — `logger.disabled = True`, `setLevel`, `addFilter`, `removeHandler` all
#               silence real records, from the script, with one line.
#   BUDGET RESET — any per-execution counter keyed on an environment variable is reset by
#               rewriting that variable, which is why the budget below is keyed on nothing
#               the script can write.
#
# SO: THESE RECORDS ARE A BEST-EFFORT OBSERVABILITY SIGNAL, NOT A SECURITY CONTROL. They tell
# an operator what a well-behaved script did. They do not bound what a hostile one can claim,
# hide or emit, and nothing — this repo's docs, a review, an incident write-up — may cite them
# as evidence of what happened under an assumption of compromise. The controls that DO hold
# against a hostile script are the ones outside the process: the sandbox's network policy,
# db-api's own `endpoint_access` lines, and the byte/row quotas.
#
# WHAT ACTUALLY WORKS IS OUT HERE, AND genetics-results-suite-4h6.45 HAS LANDED IT:
#
#   1. THE SUPERVISOR READS THE FD AND ENFORCES ON THE READ END. The child holds only the
#      write end; the rate cap, the byte cap and the per-line length cap are applied by the
#      supervisor as it reads, where no code in the child can raise, reset or bypass them.
#      Overrun is the supervisor's decision — it drops, counts, announces the cut once and
#      emits a per-execution summary — not the child's.
#   2. THE SUPERVISOR STAMPS IDENTITY, from the sandbox token's `sub`/`sid`/`jti`, over
#      whatever `_audit_identity` below rendered. The child is not asked who it is.
#   3. THE CHILD'S FRAMING IS UNTRUSTED INPUT. The supervisor matches each line whole against
#      the record shapes, drops what does not match, and re-emits the rest in its own framing.
#      The sanitisation below reduces the damage a malformed line does in the SHARED-stream
#      case; it is not what makes the collected record safe.
#
# WHAT STILL DOES NOT FOLLOW, so that nothing reads the paragraph above as more than it says:
# these records still do not bound what a hostile script DID. It can emit well-formed records
# for calls it never made, and `_executor` reads nothing here can see. The supervisor bounds
# who a record is attributed to and what shape it may take — not whether it happened.
_audit_logger = logging.getLogger("genetics_mcp_server.sdk.audit")

# A logger with no level of its own inherits root's. A host that leaves root at WARNING would
# therefore discard this entire control with no error and no missing-handler warning, so the
# level is pinned here at import instead of only on the fallback path. (Handler levels in the
# host's own config still apply; nothing here can override those.)
_audit_logger.setLevel(logging.INFO)

# Statements ABOUT the channel — it is shared, it was truncated — go on a child logger. They
# propagate into the same sink, so an operator and the analyzer both see them, but they are
# not data accesses: they must not parse as an SDK call or be counted as one.
_audit_meta_logger = logging.getLogger("genetics_mcp_server.sdk.audit.meta")
_audit_meta_logger.setLevel(logging.INFO)

_AUDIT_FD_ENV = "GENETICS_SDK_AUDIT_FD"

SHARED_STREAM_WARNING = (
    "SDK audit records here are NOT a tamper-evident audit trail: no "
    f"{_AUDIT_FD_ENV} was configured, so they share a stream the audited script can write to "
    "itself. Any line below may be forged, including its user and session. A log collected "
    "from the sandbox does NOT look like this: there the supervisor holds the fd's read end, "
    "re-frames every record and stamps identity from the token (4h6.45), so this warning "
    "appearing at all means the stream came from somewhere else."
)

# WHAT IS BOUNDED, AND WHAT MUST NEVER BE. Only records for calls that NEVER REACHED THE
# EXECUTOR — refusals — are bounded. Records for calls that did reach it are never dropped.
#
# The two are not the same primitive. A refusal costs the script nothing: no socket, no
# upstream, no bytes, just local argument validation raising, which is why 1000 of them were
# driven through in ~50ms. That is the flooding primitive, and it is worth bounding. A call
# that reached the executor is already rate-limited by an HTTP round-trip to db-api and is
# charged against the byte and row quotas the rest of the sandbox's resource controls rely
# on, so it cannot be driven at flood rates in the first place — and a bound on it is not a
# bound at all but a SUPPRESSION PRIMITIVE: an earlier revision counted both against one
# ceiling, so 1001 cheap refusals bought silence for every genuine `sql()` read that followed.
# Silently dropping the records that matter, on demand, is strictly worse than the noisy flood
# the ceiling replaced. Hence: bound the cheap side, never the side that read data.
#
# KEYED ON A MODULE-LEVEL PROCESS COUNTER, deliberately, and on nothing else. Any key the
# script can write is a reset button: keying this on SANDBOX_EXECUTION_ID meant a loop that
# rewrote that variable restored the full flood (19,622 lines/s — higher than before the
# ceiling existed). A process-global counter is not resettable from outside this module, and a
# script that can reach into this module's globals can also just call the logger directly, so
# nothing is lost by not defending that case here. This does mean a supervisor that reuses one
# process across executions shares one refusal budget across them; that is the right trade,
# and the supervisor-side enforcement described above is what removes the need for it.
#
# WHY 1000: refusals are a bug signal, not a workload. The heaviest observed real session is
# 58 tool calls; a script emitting a four-figure count of refusals is looping on a mistake,
# and the first thousand say so as well as a million would.
_AUDIT_MAX_REFUSALS = 1000

# Statements ABOUT the channel are themselves emitted from script-driven paths, so the meta
# channel needs its own process-global bound: the truncation notice used to fire once per
# execution id, and rotating that id produced 3,873 notices in one second. Small, because the
# only things that belong here are the shared-stream warning and the refusal cut, once each.
_AUDIT_MAX_META_RECORDS = 8

_audit_handler_pid: int | None = None
_audit_dedicated_fd = False
_audit_refusals = 0
_audit_meta_records = 0
_audit_emit_failures = 0


def _install_audit_handler(stream: Any) -> None:
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    # marked so a re-check after fork replaces OUR handler and leaves the host's alone
    handler._sdk_audit_owned = True  # type: ignore[attr-defined]
    _audit_logger.addHandler(handler)


def _ensure_audit_handler() -> None:
    """Point the audit logger at a dedicated fd if there is one, else at a shared stream.

    KEYED ON THE PID, not on a one-shot flag. The sandbox child is forked from a supervisor
    that may already have made SDK calls, and both this module's state and the parent's
    handlers survive `fork()` — a one-shot flag therefore left the child writing into the
    parent's inherited sink and never reading GENETICS_SDK_AUDIT_FD at all, which made the
    one separation mechanism unreachable in exactly the shape it was written for.

    A host process (chat-backend, the MCP server, pytest) owns its own logging config, and
    adding a second handler there would duplicate every line into a different sink — so the
    shared-stream branch installs one only when nothing else has configured logging. The
    dedicated-fd branch always installs, and stops propagation: inherited handlers would
    otherwise copy every record back onto the shared stream the fd exists to escape.
    """
    global _audit_handler_pid, _audit_dedicated_fd
    pid = os.getpid()
    if _audit_handler_pid == pid:
        return
    _audit_handler_pid = pid
    _audit_dedicated_fd = False
    for handler in [h for h in _audit_logger.handlers if getattr(h, "_sdk_audit_owned", False)]:
        _audit_logger.removeHandler(handler)

    fd = os.environ.get(_AUDIT_FD_ENV, "").strip()
    if fd.isdigit():
        try:
            # closefd=False: the fd belongs to the supervisor that passed it in
            stream = os.fdopen(int(fd), "w", buffering=1, closefd=False)
        except OSError:
            stream = None
        if stream is not None:
            _install_audit_handler(stream)
            _audit_logger.propagate = False
            _audit_dedicated_fd = True
            return

    _audit_logger.propagate = True
    if not logging.getLogger().handlers and not _audit_logger.handlers:
        _install_audit_handler(sys.stderr)
    _warn_shared_stream()


def _warn_shared_stream() -> None:
    """Say in the stream itself that the stream is not trustworthy.

    Emitted once per process, before any record it qualifies, so a collected log carries its
    own provenance: a reader (or the analyzer) does not have to know how the process was
    launched to know whether the lines below can be forged.
    """
    _emit_meta(SHARED_STREAM_WARNING)


def _emit_meta(message: str) -> None:
    """Emit a statement about the channel, bounded per process, carrying no script-chosen text.

    Both properties are load-bearing. The bound: these are emitted from paths a script drives,
    so an unbounded meta channel is the same flooding primitive one level up. No script-chosen
    text: the truncation notice used to interpolate `[execution=…]`, which is whatever the
    script last wrote to SANDBOX_EXECUTION_ID — chosen bytes on the one channel that exists to
    describe the log rather than to carry the script's input. Callers must pass literals.
    """
    global _audit_meta_records
    if _audit_meta_records >= _AUDIT_MAX_META_RECORDS:
        return
    _audit_meta_records += 1
    _emit(_audit_meta_logger, logging.WARNING, message)


def _emit(logger: logging.Logger, level: int, message: str) -> None:
    """Emit without ever letting logging break the call it describes.

    The wrapper's contract is transparency: a handler that raises (a full disk, a closed fd
    passed by a supervisor that went away) must not turn a SUCCESSFUL data access into a
    failed one. Swallowing silently would be its own defect, so the first failure is reported
    on the process's original stderr — `sys.__stderr__`, not `sys.stderr`, which a sandboxed
    script may have rebound — and the count stays readable for tests and for callers.
    """
    global _audit_emit_failures
    try:
        logger.log(level, message)
    except Exception as exc:
        _audit_emit_failures += 1
        if _audit_emit_failures == 1:
            try:
                print(
                    f"genetics sdk audit: emitting a record failed ({type(exc).__name__}); "
                    "SDK calls are no longer being recorded",
                    file=sys.__stderr__,
                    flush=True,
                )
            except Exception:
                pass


def _audit_refusal_budget() -> bool:
    """False once this PROCESS has spent its refusal budget; announces the cut exactly once.

    Applies only to calls that never reached the executor — see `_AUDIT_MAX_REFUSALS` for why
    reads are deliberately not bounded here, and why the key is a process global rather than
    anything the audited script can write.
    """
    global _audit_refusals
    if _audit_refusals < _AUDIT_MAX_REFUSALS:
        _audit_refusals += 1
        return True
    if _audit_refusals == _AUDIT_MAX_REFUSALS:
        _audit_refusals += 1
        _emit_meta(
            f"SDK audit truncated after {_AUDIT_MAX_REFUSALS} records; further REFUSED SDK "
            "calls in this process are NOT recorded. Calls that reached the executor are "
            "still recorded in full."
        )
    return False


# Identity is read from the environment and the environment is script-writable, so these three
# fields get the SAME treatment as an argument value — they were interpolated raw and unbounded
# until `4h6.12`'s last revision, which is a defect on any architecture and not merely a
# sandbox one. Two consequences were measured: `SANDBOX_USER` of 100 KB put 100,431 bytes on
# the stream for ONE legitimate call, and `SANDBOX_USER = "alice\n[user=admin@finngen.fi"`
# rendered a line this repo's OWN parser (`scripts/analyze_conversations.py`) read back as
# `user='admin@finngen.fi'` — a forged attribution needing no logger access at all.
#
# A value that fails is REPLACED, never truncated. Truncating "admin@finngen.fi.attacker.test"
# to a plausible prefix manufactures a different, credible-looking identity; `<invalid>` is
# unmistakably not a user id, keeps the field's position so the line still parses, and contains
# no `]` so it cannot escape the bracket the parser keys on.
_AUDIT_SAFE_IDENTITY_RE = re.compile(r"\A[A-Za-z0-9_.:/@|+-]{1,64}\Z")
_AUDIT_BAD_IDENTITY = "<invalid>"


def _audit_identifier(value: str) -> str:
    return value if _AUDIT_SAFE_IDENTITY_RE.match(value) else _AUDIT_BAD_IDENTITY


def _audit_identity() -> tuple[str, str, str]:
    """(user, session, execution) for the audit prefix, sanitised.

    Read from the environment per call rather than cached: the supervisor sets them on the
    forked child, and the SDK may well be imported before that happens. Which also means the
    audited script can rewrite them at will — this function reads exactly what the script
    controls, which is why the supervisor, not the child, has to stamp identity (`4h6.45`; see
    the module header). Sanitising here bounds the damage; it does not make the values true.

    IN THE SANDBOX ALL THREE ARE SET AND NONE OF THEM IS WHAT GETS COLLECTED. The supervisor
    puts the sandbox token's `sub`, `sid` and `jti` into the child's environment
    (`ExecutionDirs.child_env`), so the line renders; and then, on the dedicated-fd path, it
    DISCARDS this prefix and re-stamps from the same claims on its own side (`4h6.45`).
    Reading them here is for the in-process path and for the shape of the line — never for
    attribution, because the script owns this environment. `jti` is also the
    `/scratch/<execution-id>` directory name, which is what makes the collected line joinable
    with db-api's `endpoint_access` lines and with chat-backend's own.
    """
    env = os.environ
    return (
        _audit_identifier(env.get("SANDBOX_USER") or "unknown"),
        _audit_identifier(env.get("SANDBOX_SESSION_ID") or "unknown"),
        _audit_identifier(env.get("SANDBOX_EXECUTION_ID") or "unknown"),
    )


# An identifier-shaped string is logged verbatim; anything else is reduced to its type and
# length. This is a DISCLOSURE decision, not formatting. The tool layer logs raw inputs
# because they are model-authored and bounded by a schema; SDK arguments are SCRIPT-authored
# and unbounded, so raw logging would (a) let an injected script write chosen text —
# including forged `\n`-separated log lines — into the operator's log pipeline, and (b) copy
# whole `sql()` query bodies, which carry free text and are the argument most likely to
# embed data, into a sink read by people who did not ask for it. The charset admits gene
# symbols, variant ids, rsids, phenotype codes, regions, dataset and view names — the values
# that answer "what did that script actually read?" — and excludes whitespace, quotes and
# every control character, so the rendered line can be neither forged nor expanded.
#
# `\Z`, NOT `$`. `$` matches before a terminal newline, so `'IL7R\n'` passed as
# identifier-shaped and the verbatim bound was 65 characters rather than 64. Only the `repr()`
# below defanged it, which makes the whole property rest on a formatting choice a future
# readability tweak would drop; `\Z` puts it back in the charset where the comment says it is.
# What it does NOT cover: `sql()` bodies and every list argument fall to `<str:N>`/`<list:N>`,
# so for the two most powerful shapes the line records that a read happened and not what was
# read — see docs/project-spec.md, which states the limitation next to the claim.
_AUDIT_SAFE_VALUE_RE = re.compile(r"\A[A-Za-z0-9_.:/@|+-]{1,64}\Z")


def _summarize_value(value: Any) -> str:
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, str):
        return repr(value) if _AUDIT_SAFE_VALUE_RE.match(value) else f"<str:{len(value)}>"
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        return f"<{type(value).__name__}:{len(value)}>"
    # `__name__` is whatever the caller's class says it is — arbitrary text, including
    # non-ASCII — so this line is NOT a bound, and the charset above does not cover it. The
    # sandbox supervisor's read end is where that is held (printable ASCII minus brackets and
    # backslash); on any shared stream nothing holds it at all.
    return f"<{type(value).__name__}>"


def _summarize_arguments(signature: inspect.Signature, args: tuple, kwargs: dict) -> str:
    """Render the supplied arguments dict-style, mirroring the tool line's `{...}` input.

    Only what the caller actually passed appears, as on the tool side: defaults are the
    SDK's, not the script's, and a line full of them hides the two arguments that mattered.
    """
    try:
        # `signature` is the UNBOUND method's, so `self` has to occupy the first slot or a
        # positional argument binds to it and is then dropped by the filter below
        bound = signature.bind_partial(None, *args, **kwargs)
    except TypeError:
        # the call is about to raise anyway; the attempt is still worth a line
        #
        # THIS SHAPE HAS NO BRACES, and it is on the sandbox supervisor's admit-list for that
        # reason (genetics-results-suite, supervisor.py `_AUDIT_ARGS_RE`): the read end matches
        # every line whole and drops what does not match, so a `{...}`-only pattern there put
        # the record of an ordinary argument mistake — one extra positional, one unknown
        # keyword — into `dropped_unparseable`, which an operator reads as tampering. Changing
        # this string is changing that wire shape.
        return "<unavailable>"
    items = [
        f"{name!r}: {_summarize_value(value)}"
        for name, value in bound.arguments.items()
        if name != "self"
    ]
    return "{" + ", ".join(items) + "}"


def _result_rows(result: Any) -> int:
    """Rows the call returned.

    `schema`/`resources`/`datasets` return nested dicts, where this is the number of
    top-level entries — the only honest count for a non-tabular answer, and still the signal
    that separates "read everything" from "read nothing".
    """
    if isinstance(result, pl.DataFrame):
        return result.height
    if isinstance(result, (list, tuple, set, frozenset, dict)):
        return len(result)
    return 1


def _audit(
    function: str,
    summary: str,
    *,
    rows: int | None,
    error: str | None = None,
    cancelled: bool = False,
) -> None:
    """One record per call. `rows=None` means the call never reached the executor.

    A call refused by local argument validation read NOTHING, so it gets a different marker
    and no `rows:` field at all. Recording it in the same shape as a real data access both
    inflated the flood (the refusal path is the cheap one — no network, no upstream) and
    polluted the answer to "what did that script read?" with calls that read nothing.

    It is also the ONLY branch the budget applies to: a refusal is free to the caller and can
    therefore be driven at flood rates, while a call that reached the executor paid an HTTP
    round-trip and is charged against the sandbox's byte and row quotas. Dropping the latter
    is not a flood control, it is a way for a script to buy silence — see `_AUDIT_MAX_REFUSALS`.
    """
    _ensure_audit_handler()
    user, session, execution = _audit_identity()
    prefix = f"[user={user}] [session={session}] [execution={execution}] "
    if rows is None:
        if not _audit_refusal_budget():
            return
        _emit(
            _audit_logger,
            logging.INFO,
            f"{prefix}Rejected SDK function: {function} with input: {summary} error: {error}",
        )
        return
    line = f"{prefix}Executing SDK function: {function} with input: {summary} rows: {rows}"
    if error:
        line = f"{line} error: {error}"
    if cancelled:
        line = f"{line} cancelled"
    _emit(_audit_logger, logging.INFO, line)


def _audited(method):
    """Wrap one `GeneticsClient` coroutine method so every call emits exactly one line.

    functools.wraps plus an untouched `__signature__` is load-bearing, not hygiene:
    `list_capabilities` renders the SDK catalogue out of these live objects with `inspect`,
    and `sdk._make_sync` builds the sync surface by slicing the same signature.
    """
    signature = inspect.signature(method)

    @functools.wraps(method)
    async def wrapper(self, *args: Any, **kwargs: Any):
        if self._home is not None and not self._home.on_loop():
            # re-entered on the home loop, which is where the one audit line is written
            return await self._home.hop(wrapper(self, *args, **kwargs))
        summary = _summarize_arguments(signature, args, kwargs)
        try:
            result = await method(self, *args, **kwargs)
        except GeneticsUsageError as e:
            # every GeneticsUsageError in this module is raised by _one_of / _reject /
            # parse_region BEFORE any executor call, so this branch is exactly "the call
            # never reached the executor" and is recorded as a refusal, not as a read
            _audit(method.__name__, summary, rows=None, error=type(e).__name__)
            raise
        except asyncio.CancelledError:
            # a cancelled call is not a failed read — the task was taken away from it, and
            # `error: CancelledError` would file every shutdown and timeout as a failure
            _audit(method.__name__, summary, rows=0, cancelled=True)
            raise
        except BaseException as e:
            # the exception TYPE only: upstream error strings are not ours to copy into a
            # sink read by people who did not ask for them
            _audit(method.__name__, summary, rows=0, error=type(e).__name__)
            raise
        _audit(method.__name__, summary, rows=_result_rows(result))
        return result

    return wrapper


def _instrument(cls: type) -> None:
    """Instrument at the client, not at `sdk._make_sync`: the sync functions delegate here,
    so one wrapper covers both surfaces and neither double-counts."""
    # `show` is exempt because it reaches no executor: a record for it would put a display
    # call in the same stream as the reads, counted as a one-row read by anything tallying
    # them.
    for name, method in list(vars(cls).items()):
        if (
            name.startswith("_")
            or name in ("close", "show")
            or not inspect.iscoroutinefunction(method)
        ):
            continue
        setattr(cls, name, _audited(method))


_instrument(GeneticsClient)
