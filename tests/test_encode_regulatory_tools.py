"""get_regulatory_elements_by_variant / _by_gene: the SQL they send, how they shape it, where offered.

query_database is replaced by a recorder that answers canned db-api payloads keyed on the
view each statement reads, so the statements themselves are what is asserted on. The shape
rules come from the views' schema docs: every statement on a partitioned ENCODE view carries
a literal chr, none uses SELECT *, and the 0-based half-open coordinates take the padded
predicate the worked examples use.
"""

import re

import pytest
from helpers import code_surface_tool_names

from genetics_mcp_server.config.settings import (
    ENCODE_REGULATORY_PROFILES,
    ENCODE_REGULATORY_TOOLS,
    Settings,
)
from genetics_mcp_server.tools.definitions import (
    TOOL_DEFINITIONS,
    get_anthropic_tools,
    register_mcp_tools,
)
from genetics_mcp_server.tools.executor import ToolExecutor

BY_VARIANT = "get_regulatory_elements_by_variant"
BY_GENE = "get_regulatory_elements_by_gene"
PARTITIONED = ("ccre_v", "ccre_gene_links_v", "tf_motif_sites_v")

ELEMENT_COLUMNS = [
    "ccre_id",
    "chr",
    "ccre_start",
    "ccre_end",
    "class",
    "distance_bp",
    "n_active_biosamples",
    "top_organs",
    "top_biosamples",
    "activity_classes",
    "n_tfs",
    "tfs",
]
ELEMENT_ROW = [
    "EH38E2145917",
    21,
    44056977,
    44057252,
    "dELS",
    0,
    18,
    '[{"organ":"blood","n_biosamples":12}]',
    '[{"biosample_term":"activated T-cell","n_biosamples":2}]',
    '[{"class":"High-H3K27ac","n_biosamples":16}]',
    4,
    '[{"tf":"CEBPB","n_biosamples_bound":6,"n_biosamples_tested":10},'
    '{"tf":"SUPT5H","n_biosamples_bound":1,"n_biosamples_tested":1}]',
]
LINK_COLUMNS = [
    "ccre_id",
    "symbol",
    "ensembl_gene_id",
    "distance_to_tss",
    "is_self_promoter",
    "is_nearest_gene",
    "n_biosamples",
    "max_score",
    "top_biosamples",
]
LINK_ROWS = [
    [
        "EH38E2145917",
        "PWP2",
        "ENSG00000241945",
        50075,
        False,
        False,
        2,
        0.239,
        '[{"biosample_term":"T-helper 2 cell","score":0.218}]',
    ],
    ["EH38E2145917", "ICOSLG", "ENSG00000160223", 0, True, True, 40, 0.9, "[]"],
    ["EH38E0000000", "OTHER", None, 10, False, False, 1, 0.5, "[]"],
]
MOTIF_COLUMNS = ["tf", "motif_id", "strand", "score", "site_start", "site_end", "ccre_id"]
MOTIF_ROWS = [["CEBPG", "MA0838.1", "+", 462, 44057243, 44057253, "EH38E2145917"]]
GENE_COLUMNS = [
    "ccre_id",
    "chr",
    "ccre_start",
    "ccre_end",
    "class",
    "distance_to_tss",
    "is_self_promoter",
    "is_nearest_gene",
    "n_biosamples",
    "max_score",
    "top_biosamples",
]
GENE_ROW = [
    "EH38E3632274",
    5,
    35924895,
    35925245,
    "dELS",
    68021,
    False,
    False,
    526,
    0.965,
    '[{"biosample_term":"AG08395","score":0.965}]',
]


def _ok(columns, rows, **extra):
    return {"success": True, "columns": columns, "rows": rows, **extra}


class _Recorder:
    """Answers query_database by the view a statement reads, and keeps every statement.

    `link_symbols` are the symbols the link table has rows under (None: any), `link_chroms`
    what the by-symbol chr lookup on it finds, `alt_symbols` what the by-Ensembl-id lookup
    finds.
    """

    def __init__(
        self,
        gene_rows=((5, "ENSG00000168685"),),
        gene_total=1,
        link_symbols=None,
        link_chroms=(),
        alt_symbols=(),
    ):
        self.sql: list[str] = []
        self.gene_rows = [list(r) for r in gene_rows]
        self.gene_total = gene_total
        self.link_symbols = link_symbols
        self.link_chroms = [[c] for c in link_chroms]
        self.alt_symbols = [[s] for s in alt_symbols]

    async def __call__(self, sql, max_rows=1000, **kwargs):
        self.sql.append(sql)
        if "FROM gene_annotations_v" in sql and "ccre" not in sql:
            return _ok(["chr", "ensembl_gene_id"], self.gene_rows)
        if sql.startswith("SELECT DISTINCT symbol FROM ccre_gene_links_v"):
            return _ok(["symbol"], self.alt_symbols)
        if sql.startswith("SELECT DISTINCT chr FROM ccre_gene_links_v"):
            return _ok(["chr"], self.link_chroms)
        if sql.startswith("WITH c AS"):
            return _ok(ELEMENT_COLUMNS, [ELEMENT_ROW], total_rows=1)
        if "FROM tf_motif_sites_v" in sql:
            return _ok(MOTIF_COLUMNS, MOTIF_ROWS)
        if m := re.search(r"symbol (?:= '([^']+)'|IN \('([^']+)'\))", sql):
            symbol = m.group(1) or m.group(2)
            if self.link_symbols is not None and symbol not in self.link_symbols:
                return _ok(GENE_COLUMNS, [], total_rows=0, truncated=False)
            return _ok(GENE_COLUMNS, [GENE_ROW], total_rows=self.gene_total, truncated=False)
        return _ok(LINK_COLUMNS, LINK_ROWS)


@pytest.fixture
async def executor():
    ex = ToolExecutor(bigquery_api_url="http://unused.test")
    ex.query_database = _Recorder()
    yield ex
    await ex.close()


def _cte(sql, name):
    """The body of CTE `name`, found by balancing parentheses from its `name AS (`."""
    start = re.search(rf"(?:WITH |, ){name} AS \(", sql)
    assert start, f"no CTE {name}"
    depth, i = 1, start.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(sql[i], 0)
        i += 1
    return sql[start.end() : i - 1]


def _literal_after(sql, prefix):
    """Unescape the BigQuery string literal opened right after `prefix`; return it and the rest."""
    i = sql.index(prefix) + len(prefix)
    assert sql[i] == "'"
    out, i = [], i + 1
    while sql[i] != "'":
        if sql[i] == "\\":
            i += 1
        out.append(sql[i])
        i += 1
    return "".join(out), sql[i + 1 :]


def _views(sql):
    return set(re.findall(r"\b(?:FROM|JOIN)\s+([a-z_]+_v)\b", sql))


def _assert_partition_rules(statements):
    for sql in statements:
        assert "SELECT *" not in sql.upper().replace("SELECT * EXCEPT", ""), sql
        assert not re.search(r"\.\*", sql), sql
        if _views(sql) & set(PARTITIONED):
            assert re.search(r"\bchr (?:= \d+|IN \(\d+(?:, \d+)*\))", sql), sql


async def test_by_variant_sends_three_pruned_statements_with_the_padded_predicate(executor):
    await executor.get_regulatory_elements_by_variant("21:44057219:G:A")
    statements = executor.query_database.sql
    assert len(statements) == 3
    _assert_partition_rules(statements)
    elements, links, motifs = statements
    assert {"ccre_v", "encode_biosamples_v"} <= _views(elements)
    assert {"ccre_gene_links_v", "encode_biosamples_v"} <= _views(links)
    assert _views(motifs) == {"tf_motif_sites_v"}
    for sql in (elements, links):
        assert "chr = 21 " in sql
        # p - 350 - padding .. p + padding bounds the clustering key; the padded
        # half-open test is the inclusion rule
        assert "ccre_start BETWEEN 44056719 AND 44057369" in sql
        assert "ccre_start - 150 < 44057219 AND 44057219 <= ccre_end + 150" in sql
    assert "GREATEST(ccre_start + 1 - 44057219, 44057219 - ccre_end, 0)" in elements
    assert "site_start BETWEEN 44057119 AND 44057219" in motifs
    assert "site_start < 44057219 AND 44057219 <= site_end" in motifs
    # arrays are summarised in SQL and biosamples counted distinct
    assert "UNNEST(c.activity)" in elements and "UNNEST(l.biosamples)" in links
    assert "COUNT(DISTINCT biosample_id)" in elements
    assert "COUNT(DISTINCT biosample_id)" in links


@pytest.mark.parametrize(
    ("kwargs", "chr_lit", "pos"),
    [
        ({"variant": "chrX:1000:A:G"}, 23, 1000),
        ({"variant": "22-500-C-T"}, 22, 500),
        ({"chrom": "y", "position": 77}, 24, 77),
        ({"chrom": "7", "position": 1000}, 7, 1000),
    ],
)
async def test_by_variant_resolves_chr_to_an_integer_literal(executor, kwargs, chr_lit, pos):
    result = await executor.get_regulatory_elements_by_variant(padding=0, **kwargs)
    assert result["chr"] == chr_lit and result["position"] == pos
    elements = executor.query_database.sql[0]
    assert f"chr = {chr_lit} AND ccre_start BETWEEN {pos - 350} AND {pos} " in elements
    assert f"ccre_start - 0 < {pos} AND {pos} <= ccre_end + 0" in elements


@pytest.mark.parametrize(
    "kwargs",
    [
        {"variant": "21:abc:G:A"},
        {"variant": "rs123"},
        {"variant": "25:100:A:G"},
        {"chrom": "21"},
        {},
        {"variant": "21:100:G:A", "padding": 5000},
        {"variant": "21:100:G:A", "biosample": "x'; DROP"},
        {"variant": "21:100:G:A", "organ": "blood\\' OR TRUE"},
        {"variant": "21:100:G:A", "organ": 'blood" OR TRUE'},
        {"variant": "21:100:G:A", "organ": "'"},
        {"chrom": "1", "position": 248_956_423},
        {"chrom": "21", "position": 0},
        {"variant": "21:100:G:A", "min_motif_score": -1},
        {"variant": "21:100:G:A", "min_motif_score": 1001},
    ],
)
async def test_by_variant_refuses_bad_input_before_querying(executor, kwargs):
    result = await executor.get_regulatory_elements_by_variant(**kwargs)
    assert result["success"] is False
    assert executor.query_database.sql == []


async def test_by_variant_shapes_elements_links_tfs_and_motifs(executor):
    result = await executor.get_regulatory_elements_by_variant("21:44057219:G:A", max_per_element=1)
    assert result["success"] is True
    assert result["padding"] == 150 and result["total_count"] == 1
    (el,) = result["elements"]
    assert el["activity"] == {
        "n_active_biosamples": 18,
        "top_organs": [{"organ": "blood", "n_biosamples": 12}],
        "top_biosamples": [{"biosample_term": "activated T-cell", "n_biosamples": 2}],
        "classes": [{"class": "High-H3K27ac", "n_biosamples": 16}],
    }
    assert el["tfs"][0]["tf"] == "CEBPB" and el["n_tfs"] == 4 and el["tfs_truncated"] is True
    # links are attached to their own cCRE only, capped per element with the total kept
    assert el["n_linked_genes"] == 2 and el["linked_genes_truncated"] is True
    (gene,) = el["linked_genes"]
    assert gene["symbol"] == "PWP2" and "ccre_id" not in gene
    assert gene["top_biosamples"] == [{"biosample_term": "T-helper 2 cell", "score": 0.218}]
    assert result["motif_sites"][0]["motif_id"] == "MA0838.1"


async def test_by_variant_returns_self_promoter_links_flagged(executor):
    result = await executor.get_regulatory_elements_by_variant("21:44057219:G:A")
    links = executor.query_database.sql[1]
    assert "is_self_promoter" in links and "NOT is_self_promoter" not in links
    genes = {g["symbol"]: g for g in result["elements"][0]["linked_genes"]}
    assert genes["ICOSLG"]["is_self_promoter"] is True
    assert genes["PWP2"]["is_self_promoter"] is False


async def test_organ_and_biosample_filter_the_biosample_join_exactly(executor):
    await executor.get_regulatory_elements_by_variant(
        "21:44057219:G:A", organ="Blood", biosample="thoracic aorta"
    )
    for sql in executor.query_database.sql[:2]:
        assert "LOWER('Blood') IN UNNEST(SPLIT(LOWER(IFNULL(b.organ, '')), ';'))" in sql
        assert "LOWER(b.biosample_term) = LOWER('thoracic aorta')" in sql
        assert "%" not in sql


async def test_by_variant_fails_when_any_statement_fails(executor):
    async def failing(sql, max_rows=1000, **kwargs):
        if "tf_motif_sites_v" in sql:
            return {"success": False, "error": "HTTP 403: outside the exposed set"}
        return await _Recorder()(sql, max_rows)

    executor.query_database = failing
    result = await executor.get_regulatory_elements_by_variant("21:44057219:G:A")
    assert result == {"success": False, "error": "HTTP 403: outside the exposed set"}


async def test_by_gene_resolves_chr_first_and_prunes_every_partitioned_read(executor):
    await executor.get_regulatory_elements_by_gene("IL7R")
    resolve, sql = executor.query_database.sql
    assert _views(resolve) == {"gene_annotations_v"} and "symbol = 'IL7R'" in resolve
    _assert_partition_rules([sql])
    assert (
        "FROM ccre_gene_links_v WHERE chr = 5 AND symbol = 'IL7R' AND NOT is_self_promoter" in sql
    )
    assert "FROM ccre_v WHERE chr = 5" in sql
    assert "COUNT(DISTINCT biosample_id)" in sql
    assert "agg.n_biosamples >= 1" in sql
    assert sql.endswith("LIMIT 50")


async def test_by_gene_keeps_self_promoters_when_asked(executor):
    await executor.get_regulatory_elements_by_gene(
        "IL7R", exclude_self_promoter=False, min_biosamples=10, limit=5
    )
    sql = executor.query_database.sql[1]
    assert "NOT is_self_promoter" not in sql
    assert "agg.n_biosamples >= 10" in sql and sql.endswith("LIMIT 5")


async def test_by_gene_on_two_chromosomes_uses_an_in_list_of_literals(executor):
    executor.query_database = _Recorder(
        gene_rows=((23, "ENSG00000198223"), (24, "ENSG00000198223"))
    )
    result = await executor.get_regulatory_elements_by_gene("CSF2RA")
    assert "chr IN (23, 24)" in executor.query_database.sql[1]
    assert result["chr"] == [23, 24]


async def test_by_gene_shapes_rows_and_reports_the_total_when_capped(executor):
    executor.query_database = _Recorder(gene_total=291)
    result = await executor.get_regulatory_elements_by_gene("IL7R", limit=1)
    assert result["success"] is True
    assert result["total_count"] == 291 and result["chr"] == 5
    (row,) = result["results"]
    assert row["ccre_id"] == "EH38E3632274" and row["n_biosamples"] == 526
    assert row["top_biosamples"] == [{"biosample_term": "AG08395", "score": 0.965}]
    assert result["_download_data"]["filename"] == "IL7R_regulatory_elements.tsv"


async def test_by_gene_refuses_injected_gene(executor):
    result = await executor.get_regulatory_elements_by_gene("IL7R' OR TRUE --")
    assert result["success"] is False and "invalid gene" in result["error"]
    assert executor.query_database.sql == []


# -- descriptions ----------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ENCODE_REGULATORY_TOOLS))
def test_description_separates_prediction_from_measurement(name):
    text = next(t for t in TOOL_DEFINITIONS if t["name"] == name)["description"]
    assert "PREDICTED" in text or "PREDICTIONS" in text
    assert "measured" in text.lower()
    # the tool is listed only where it is offered, so the description names no deployment
    assert "daly" not in text and "finngen" not in text
    assert "loaded" not in text


def test_by_variant_description_warns_that_one_of_one_is_not_ubiquity():
    text = next(t for t in TOOL_DEFINITIONS if t["name"] == BY_VARIANT)["description"]
    assert "1 of 1" in text and "ubiquity" in text


# -- where they are offered ------------------------------------------------------------


@pytest.mark.parametrize(
    ("profile", "enabled", "offered"),
    [
        ("daly", True, True),
        ("finngen", True, True),
        ("daly", False, False),
        ("finngen", False, False),
        (None, True, False),
        ("unknown", True, False),
    ],
)
def test_offered_only_with_the_flag_on_an_allowed_profile(profile, enabled, offered):
    disabled = Settings(config_profile=profile, encode_regulatory_enabled=enabled).disabled_tools
    names = {t["name"] for t in get_anthropic_tools(code_execution=False, disabled_tools=disabled)}
    assert (ENCODE_REGULATORY_TOOLS <= names) is offered
    assert bool(ENCODE_REGULATORY_TOOLS & names) is offered


def test_profile_set_is_daly_and_finngen():
    assert ENCODE_REGULATORY_PROFILES == {"daly", "finngen"}


def test_reads_profile_and_flag_from_the_environment(monkeypatch):
    monkeypatch.setenv("CONFIG_PROFILE", "finngen")
    monkeypatch.setenv("ENCODE_REGULATORY_ENABLED", "true")
    assert not ENCODE_REGULATORY_TOOLS & Settings().disabled_tools
    monkeypatch.setenv("ENCODE_REGULATORY_ENABLED", "false")
    assert ENCODE_REGULATORY_TOOLS <= Settings().disabled_tools
    # unset means off
    monkeypatch.delenv("ENCODE_REGULATORY_ENABLED")
    assert ENCODE_REGULATORY_TOOLS <= Settings().disabled_tools
    monkeypatch.setenv("ENCODE_REGULATORY_ENABLED", "true")
    monkeypatch.delenv("CONFIG_PROFILE")
    assert ENCODE_REGULATORY_TOOLS <= Settings().disabled_tools


@pytest.mark.parametrize(
    ("profile", "enabled", "registered"),
    [("daly", True, True), ("finngen", True, True), ("daly", False, False)],
)
def test_mcp_registration_follows_profile_and_flag(executor, profile, enabled, registered):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("test")
    if not hasattr(server, "_tool_manager"):
        pytest.skip("FastMCP version exposes no _tool_manager; cannot introspect tools")
    disabled = Settings(config_profile=profile, encode_regulatory_enabled=enabled).disabled_tools
    register_mcp_tools(server, executor, disabled_tools=disabled)
    names = set(server._tool_manager._tools)
    assert (ENCODE_REGULATORY_TOOLS <= names) is registered
    assert bool(ENCODE_REGULATORY_TOOLS & names) is registered


def test_sdk_replaceable_so_the_code_surface_leaves_them_out():
    assert not ENCODE_REGULATORY_TOOLS & code_surface_tool_names()


# -- organ / biosample filter and summary counts -----------------------------------------


@pytest.mark.parametrize(("organ", "biosample"), [("blood", None), (None, "K562")])
async def test_by_gene_filters_the_biosample_join(executor, organ, biosample):
    await executor.get_regulatory_elements_by_gene("IL7R", organ=organ, biosample=biosample)
    joined = _cte(executor.query_database.sql[1], "s")
    assert "JOIN encode_biosamples_v b" in joined
    if organ:
        assert "LOWER('blood') IN UNNEST(SPLIT(LOWER(IFNULL(b.organ, '')), ';'))" in joined
    else:
        assert "LOWER(b.biosample_term) = LOWER('K562')" in joined


@pytest.mark.parametrize("name", ["n", "o", "t", "k"])
async def test_by_variant_activity_summaries_count_distinct_biosamples(executor, name):
    # one biosample can sit under several organs or carry several rows, so each summary
    # must count it once
    await executor.get_regulatory_elements_by_variant("21:44057219:G:A")
    body = _cte(executor.query_database.sql[0], name)
    assert "COUNT(DISTINCT biosample_id)" in body
    assert not re.search(r"COUNT\((?!DISTINCT )", body)


@pytest.mark.parametrize(
    ("field", "term"), [("biosample", "Peyer's patch"), ("organ", "Ammon's horn")]
)
async def test_apostrophe_terms_are_accepted_and_escaped(executor, field, term):
    result = await executor.get_regulatory_elements_by_variant("21:44057219:G:A", **{field: term})
    assert result["success"] is True
    escaped = term.replace("'", "\\'")
    for sql in executor.query_database.sql[:2]:
        assert f"LOWER('{escaped}')" in sql


@pytest.mark.parametrize(
    "value",
    ["blood' OR TRUE --", "x' OR 'a' IS NOT NULL --", "Peyer's patch') OR (TRUE", "a'' OR TRUE"],
)
async def test_apostrophe_cannot_close_the_literal(executor, value):
    await executor.get_regulatory_elements_by_variant("21:44057219:G:A", organ=value)
    await executor.get_regulatory_elements_by_gene("IL7R", biosample=value)
    by_variant_elements, _, _, _, by_gene = executor.query_database.sql
    for sql, prefix in (
        (by_variant_elements, " AND LOWER("),
        (by_gene, "LOWER(b.biosample_term) = LOWER("),
    ):
        literal, rest = _literal_after(sql, prefix)
        assert literal == value
        assert rest.startswith(")")


# -- motif score --------------------------------------------------------------------------


async def test_motif_sites_default_to_every_stored_site_strongest_first(executor):
    result = await executor.get_regulatory_elements_by_variant("21:44057219:G:A")
    motifs = executor.query_database.sql[2]
    assert "AND score >= 0 " in motifs
    assert motifs.endswith("ORDER BY score DESC, tf, motif_id")
    assert result["min_motif_score"] == 0


async def test_min_motif_score_reaches_the_motif_statement_only(executor):
    result = await executor.get_regulatory_elements_by_variant(
        "21:44057219:G:A", min_motif_score=400
    )
    elements, links, motifs = executor.query_database.sql
    assert "AND score >= 400 " in motifs
    assert "score >= 400" not in elements and "score >= 400" not in links
    assert result["min_motif_score"] == 400


def test_by_variant_description_says_stored_motifs_go_below_400():
    text = next(t for t in TOOL_DEFINITIONS if t["name"] == BY_VARIANT)["description"]
    assert "conventional" in text and "below" in text and "min_motif_score" in text
    assert "inside a ChIP-seq peak of the same factor" in text
    assert "top_organs" in text and "more than one organ" in text


async def test_position_at_the_longest_chromosome_end_is_accepted(executor):
    result = await executor.get_regulatory_elements_by_variant(chrom="1", position=248_956_422)
    assert result["success"] is True


# -- symbols rE2G spells differently -------------------------------------------------------


async def test_symbol_only_re2g_knows_resolves_chr_from_the_link_table(executor):
    executor.query_database = _Recorder(gene_rows=(), link_chroms=(21,))
    result = await executor.get_regulatory_elements_by_gene("ATP5O")
    resolve, link_chr, sql = executor.query_database.sql
    assert link_chr == (
        "SELECT DISTINCT chr FROM ccre_gene_links_v WHERE symbol = 'ATP5O' ORDER BY chr"
    )
    assert "FROM ccre_gene_links_v WHERE chr = 21 AND symbol = 'ATP5O'" in sql
    assert result["success"] is True and result["chr"] == 21
    assert "re2g_symbol" not in result


@pytest.mark.parametrize("value", ["blood\n'", "'\tblood", "a" + "'" * 200])
async def test_whitespace_or_length_hidden_by_an_apostrophe_is_refused(executor, value):
    # a newline inside the literal is BigQuery's "Unclosed string literal", not a refusal
    result = await executor.get_regulatory_elements_by_variant("21:44057219:G:A", organ=value)
    assert result["success"] is False and "invalid organ" in result["error"]
    assert executor.query_database.sql == []


async def test_non_decimal_digit_chromosome_is_refused(executor):
    result = await executor.get_regulatory_elements_by_variant(chrom="\u00b2", position=100)
    assert result["success"] is False and "invalid chromosome" in result["error"]
    assert executor.query_database.sql == []


async def test_unsafe_symbol_read_back_from_the_link_table_is_refused(executor):
    executor.query_database = _Recorder(
        gene_rows=((21, "ENSG00000241837"),), link_symbols={"ATP5O"}, alt_symbols=("ATP5O'; --",)
    )
    result = await executor.get_regulatory_elements_by_gene("ATP5PO")
    assert result["success"] is False and "ATP5O'; --" in result["error"]
    # the gene table, the first link query and the alt-symbol lookup; no retry is sent
    assert len(executor.query_database.sql) == 3


async def test_unknown_everywhere_is_still_not_found(executor):
    executor.query_database = _Recorder(gene_rows=())
    result = await executor.get_regulatory_elements_by_gene("NOPE1")
    assert result["success"] is False and "Not found" in result["error"]
    assert "NOPE1" in result["error"]
    # the gene table and the link table's chr lookup, and no link query
    assert len(executor.query_database.sql) == 2


async def test_current_symbol_finds_rows_stored_under_the_old_one_by_ensembl_id(executor):
    executor.query_database = _Recorder(
        gene_rows=((21, "ENSG00000241837.5"),), link_symbols={"ATP5O"}, alt_symbols=("ATP5O",)
    )
    result = await executor.get_regulatory_elements_by_gene("ATP5PO")
    resolve, first, alt, retry = executor.query_database.sql
    assert "symbol = 'ATP5PO'" in first
    # the version is dropped: rE2G stores bare ids
    assert alt == (
        "SELECT DISTINCT symbol FROM ccre_gene_links_v WHERE chr = 21 "
        "AND ensembl_gene_id IN ('ENSG00000241837') AND symbol != 'ATP5PO' ORDER BY symbol"
    )
    assert "FROM ccre_gene_links_v WHERE chr = 21 AND symbol IN ('ATP5O')" in retry
    _assert_partition_rules([first, alt, retry])
    assert result["success"] is True and result["gene"] == "ATP5PO"
    assert result["re2g_symbol"] == "ATP5O" and "ATP5O" in result["note"]
    assert [r["ccre_id"] for r in result["results"]] == ["EH38E3632274"]


async def test_symbol_with_rows_does_not_look_up_other_symbols(executor):
    result = await executor.get_regulatory_elements_by_gene("IL7R")
    assert len(executor.query_database.sql) == 2
    assert "re2g_symbol" not in result
