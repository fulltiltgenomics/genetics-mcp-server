"""genetics.regulatory_elements_by_variant / _by_gene: flat frames over the ENCODE tools.

The SDK goes through the executor's tools rather than a second copy of their SQL, so the
statements are asserted on the same canned db-api recorder the tool tests use; what is new
here is the flattening, which must leave no nested column for `write_csv` to refuse.
"""

import io

import polars as pl
import pytest
from test_encode_regulatory_tools import (
    ELEMENT_COLUMNS,
    ELEMENT_ROW,
    LINK_COLUMNS,
    LINK_ROWS,
    _ok,
    _Recorder,
)

from genetics_mcp_server.config.settings import ENCODE_REGULATORY_PROFILES
from genetics_mcp_server.sdk.client import _REGULATORY_PARTS, GeneticsClient
from genetics_mcp_server.sdk.errors import GeneticsError, GeneticsUsageError
from genetics_mcp_server.tools.executor import ToolExecutor

SDK_FUNCTIONS = ("regulatory_elements_by_variant", "regulatory_elements_by_gene")


class _NoLinks(_Recorder):
    async def __call__(self, sql, max_rows=1000, **kwargs):
        if "FROM ccre_gene_links_v WHERE" in sql and sql.startswith("WITH l AS"):
            self.sql.append(sql)
            return _ok(["ccre_id"], [])
        return await super().__call__(sql, max_rows, **kwargs)


class _NTfs(_Recorder):
    """The canned element with `n_tfs` set; the shared row lists 2 of its 4 TFs."""

    def __init__(self, n_tfs):
        super().__init__()
        self.n_tfs = n_tfs

    async def __call__(self, sql, max_rows=1000, **kwargs):
        if sql.startswith("WITH c AS"):
            self.sql.append(sql)
            row = list(ELEMENT_ROW)
            row[ELEMENT_COLUMNS.index("n_tfs")] = self.n_tfs
            return _ok(ELEMENT_COLUMNS, [row], total_rows=1)
        return await super().__call__(sql, max_rows, **kwargs)


class _CutElements(_Recorder):
    """The element statement hit its row cap, so whole elements are missing."""

    async def __call__(self, sql, max_rows=1000, **kwargs):
        if sql.startswith("WITH c AS"):
            self.sql.append(sql)
            return _ok(ELEMENT_COLUMNS, [ELEMENT_ROW], total_rows=500, truncated=True)
        return await super().__call__(sql, max_rows, **kwargs)


class _ManyLinks(_NTfs):
    """One element with more linked genes than the SDK keeps per element."""

    async def __call__(self, sql, max_rows=1000, **kwargs):
        if sql.startswith("WITH l AS"):
            self.sql.append(sql)
            return _ok(LINK_COLUMNS, [LINK_ROWS[0]] * 1001)
        return await super().__call__(sql, max_rows, **kwargs)


@pytest.fixture
async def make():
    executors = []

    def _make(recorder=None):
        ex = ToolExecutor(bigquery_api_url="http://unused.test")
        ex.query_database = recorder or _Recorder()
        executors.append(ex)
        return GeneticsClient(executor=ex), ex.query_database

    yield _make
    for ex in executors:
        await ex.close()


def _assert_flat(frame: pl.DataFrame) -> None:
    nested = [c for c, t in frame.schema.items() if isinstance(t, (pl.List, pl.Struct))]
    assert not nested
    frame.write_csv(io.StringIO())


async def test_genes_part_is_one_row_per_ccre_and_linked_gene(make):
    client, rec = make()
    frame = await client.regulatory_elements_by_variant("21:44057219:G:A")
    assert frame.columns == _REGULATORY_PARTS["genes"]
    # the canned link on another cCRE is not one of the returned elements and is dropped
    assert frame["symbol"].to_list() == ["PWP2", "ICOSLG"]
    assert set(frame["ccre_id"]) == {"EH38E2145917"}
    assert frame["n_linked_genes"].to_list() == [2, 2]
    assert frame["activity_top_organs"][0] == '[{"organ":"blood","n_biosamples":12}]'
    assert frame["top_biosamples"][1] == "[]"
    _assert_flat(frame)


async def test_every_statement_keeps_the_measured_query_rules(make):
    client, rec = make()
    await client.regulatory_elements_by_variant(chrom="21", position=44057219)
    assert len(rec.sql) == 3
    for sql in rec.sql:
        assert "chr = 21" in sql
        assert "SELECT *" not in sql
    elements, links = rec.sql[0], rec.sql[1]
    # 150 bp default padding on the 0-based half-open interval
    assert "ccre_start - 150 < 44057219 AND 44057219 <= ccre_end + 150" in elements
    assert "COUNT(DISTINCT biosample_id)" in elements
    assert "COUNT(DISTINCT biosample_id)" in links


async def test_a_ccre_with_no_linked_gene_keeps_one_row(make):
    client, _ = make(_NoLinks())
    frame = await client.regulatory_elements_by_variant("21:44057219")
    assert frame.height == 1
    assert frame["symbol"].to_list() == [None]
    assert frame["n_linked_genes"].to_list() == [0]
    _assert_flat(frame)


async def test_tfs_and_motifs_parts_are_flat(make):
    client, _ = make(_NTfs(2))
    tfs = await client.regulatory_elements_by_variant("21:44057219", part="tfs")
    assert tfs.columns == _REGULATORY_PARTS["tfs"]
    assert tfs["tf"].to_list() == ["CEBPB", "SUPT5H"]
    _assert_flat(tfs)
    motifs = await client.regulatory_elements_by_variant("21:44057219", part="motifs")
    assert motifs.columns == _REGULATORY_PARTS["motifs"]
    assert motifs.rows() == [
        (21, "CEBPG", "MA0838.1", "+", 462, 44057243, 44057253, "EH38E2145917")
    ]
    _assert_flat(motifs)


async def test_a_capped_per_element_list_raises_rather_than_returning_a_prefix(make):
    client, _ = make(_NTfs(5000))
    with pytest.raises(GeneticsError, match="prefix"):
        await client.regulatory_elements_by_variant("21:44057219", part="tfs")


@pytest.mark.parametrize("part", ["genes", "tfs", "motifs"])
async def test_a_cut_element_list_raises_for_every_part(make, part):
    client, _ = make(_CutElements())
    with pytest.raises(GeneticsError, match="truncated"):
        await client.regulatory_elements_by_variant("21:44057219", part=part)


async def test_capped_linked_genes_raise_for_genes_but_not_for_tfs(make):
    client, _ = make(_ManyLinks(2))
    with pytest.raises(GeneticsError, match="prefix"):
        await client.regulatory_elements_by_variant("21:44057219", part="genes")
    tfs = await client.regulatory_elements_by_variant("21:44057219", part="tfs")
    assert tfs["tf"].to_list() == ["CEBPB", "SUPT5H"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"variant": "21:44057219", "part": "elements"},
        {"variant": "21:44057219", "chrom": "21"},
    ],
)
async def test_usage_errors_send_no_query(make, kwargs):
    client, rec = make()
    with pytest.raises(GeneticsUsageError):
        await client.regulatory_elements_by_variant(**kwargs)
    assert rec.sql == []


async def test_by_gene_is_one_flat_row_per_linked_ccre(make):
    client, rec = make()
    frame = await client.regulatory_elements_by_gene("IL7R")
    assert frame.columns[:3] == ["gene", "re2g_symbol", "ccre_id"]
    assert frame["re2g_symbol"].to_list() == ["IL7R"]
    assert frame["top_biosamples"].to_list() == ['[{"biosample_term":"AG08395","score":0.965}]']
    _assert_flat(frame)
    links = [s for s in rec.sql if s.startswith("WITH l AS")]
    assert links and all("chr = 5" in s and "SELECT *" not in s for s in links)


async def test_by_gene_names_the_older_symbol_the_links_are_stored_under(make):
    client, _ = make(_Recorder(link_symbols={"OLD1"}, alt_symbols=("OLD1",)))
    frame = await client.regulatory_elements_by_gene("NEW1")
    assert frame["gene"].to_list() == ["NEW1"]
    assert frame["re2g_symbol"].to_list() == ["OLD1"]


async def test_by_gene_with_no_links_keeps_its_columns(make):
    client, _ = make(_Recorder(link_symbols=set()))
    frame = await client.regulatory_elements_by_gene("IL7R")
    assert frame.is_empty()
    assert frame.columns[:3] == ["gene", "re2g_symbol", "ccre_id"]


def test_sdk_binds_them_on_the_profiles_that_hold_the_tables(sdk_for_profile):
    for profile in ("daly", "finngen"):
        sdk = sdk_for_profile(profile)
        assert set(SDK_FUNCTIONS) <= set(sdk.__all__)
        assert all(callable(getattr(sdk, name)) for name in SDK_FUNCTIONS)
    for profile in (None, "unknown"):
        sdk = sdk_for_profile(profile)
        assert not set(SDK_FUNCTIONS) & set(sdk.__all__)
        assert not set(SDK_FUNCTIONS) & set(dir(sdk))


def test_sdk_gating_table_is_within_the_tool_profile_rule():
    import genetics_mcp_server.sdk as sdk

    # the SDK follows the views, the tools also the flag
    for name in SDK_FUNCTIONS:
        assert set(sdk._PROFILE_GATED[name]) <= set(ENCODE_REGULATORY_PROFILES)
