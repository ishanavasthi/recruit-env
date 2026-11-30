# Free-text resumes and a retrieval tool

Date: 2026-11-30. Issue: #18. Related: #2 (second ranker), #3 (grounded reasons), #12 (baselines).

Decisions marked **(owner)** came from the owner. Decisions marked **(builder)** were made by the builder and can be questioned; each has its reason.

## Intent

Today a candidate's resume is one templated sentence and an exact-match skills list, so an agent never has to *find* evidence in text. This adds a task in which the two text-borne rubric inputs (skills and years of experience) are spread across a multi-section free-text resume, written with aliases and mixed with decoys, and a `search_resume` action that retrieves lines for one step. It measures retrieval on its own (recall@k, MRR per retriever) and end to end (task score with and without search).

## Decisions

The issue's four open questions:

1. **A new task, `evidence`, not a flag (owner).** `easy`, `medium` and `hard` keep their generation byte for byte, so the baseline table and every committed log stay comparable. A flag would split every result row.
2. **Full reads stay, but cost more steps (owner).** Reading a text section costs a fixed number of steps set by its usual length: experience 3, projects 2, the others 1. Search is the cheaper way to read, not the only way. A platform check still costs one step. Fixed costs rather than `ceil(lines / 2)` (builder): an agent can know a read's cost before taking it, from the task's published `read_costs`, without a new observation field (which would change every committed log's hashes).
3. **BM25 in the numpy core; embeddings behind a `[semantic]` extra (owner).** The core keeps only `pydantic` and `numpy`. The extra uses `model2vec==0.11.0` (static embeddings, no torch) with `minishlab/potion-base-8M` pinned to revision `bf8b056651a2c21b8d2565580b8569da283cab23` (fetched with `huggingface_hub.snapshot_download`, since `model2vec` takes no revision argument). Retrievers: `bm25`, `dense`, `hybrid` (reciprocal-rank fusion, k = 60). The retriever is a `reset()` argument, kept in the episode state and the log header. No committed embedding cache (builder): CI does not install the extra and the dense tests skip without it; a cache for 200 seeds would be about 30 MB of floats, and the model is small and pinned.
4. **#2 stays out of scope (owner).** The dense index could later serve as #2's embedding ranker.

### The text (builder)

- **Generated from templates and alias tables.** The structure of a resume (where each skill is planted, which alias or decoy, the role spans) comes from a stream keyed by `(seed, pool size, structural key)`; the cosmetic words (employers, titles, project names) from a stream keyed by the candidate's position. A twin shares its source's structural key. No model, no network, same seed, same bytes. Names never appear in the text.
- **Sections:** `summary` (1 line), `experience` (1 to 4 dated roles, each a header line plus bullets), `projects` (2 or more lines), `skills` (1 line), `education` (1 line). A line is the unit of retrieval.
- **Planted evidence.** Every job skill (required or nice-to-have) the candidate has is written once: in the skills list under its name (35%) or an alias (15%), or in an experience (30%) or project (20%) line, by alias 60% of the time. Aliases come from a published table (`ALIASES`, for example `k8s` for Kubernetes, `PostgreSQL` for SQL). Years of experience are the sum of the dated roles; each header states "Role i of n" and its own span; the rubric input is `round(total months / 12, 1)`, which reproduces the generator's claimed years exactly.
- **Decoys.** For a required skill the candidate lacks, half the time a line names a near-miss from a published table (`DECOYS`, for example `NoSQL` for SQL, `DevOps` for MLOps, `UI design` for System Design). Decoys never match under the matching rule. Fluff lines carry no skill.
- **The matching rule is public:** a line evidences a skill when the skill's name or an alias appears in it as a whole token sequence (lowercase; tokens are runs of letters and digits). Reading the whole resume with this rule gives exactly the rubric's skills and years; a test checks every candidate of seeds 0–99 (all four roles), and a probe checked 400 seeds.
- **The rubric does not change.** Labels come from the same structured record as before. `rubric.estimate` accepts a text record (sections read and search hits).
- **Partial evidence (builder).** A job skill counts once a line evidences it. An unfound skill counts as absent once every evidence section is read in full, or when the caller says its search was exhaustive (`text_complete`), and otherwise keeps its prior share (`SKILL_PRIOR_REQUIRED` 0.5, `SKILL_PRIOR_NICE` 0.35, the generator's means). Claimed years are exact once every role header is seen; with only some seen, the larger of their sum and the prior. Reason: without priors, a policy that searched would score below one that read nothing, purely from the asymmetry between a lower bound and a prior.

### The action

- `{"type": "search_resume", "candidate_id": ..., "query": ..., "k": 3}`: the top-k lines (k from 1 to 5) of that candidate's resume, each with section, line id and text, ranked by the episode's retriever. Costs one step. Scores are not returned, so replay does not depend on floating point across machines; dense scores are rounded to 6 decimals before ranking and ties are broken by position.
- Rejected without cost: an unknown candidate, a task without text, a query with no indexable word, `k` out of range.
- The index is built at `reset` over every candidate's lines; BM25 statistics are pool-wide. **BM25 ignores a short list of function words** (`a`, `the`, `with`, `using`, ...; builder): without it, cosmetic words decided whether a search returned fewer than k lines (see the twin gate below).
- Exposed in `recruitenv/tools.py` as `RecruitTextToolEnv.search_resume` (a subclass, so the tool list of the other tasks and of models trained on them is unchanged), the OpenEnv adapter (flat action fields `query`, `k`; reset field `retriever`) and the server schema.

### Task `evidence`

- 10 candidates, quotas 3/4/3, scored like `easy` (decision accuracy with shortlists weighted 2x, exact shortlist, twin gate). Same pools as `easy` for the same seed (same quotas), plus the text.
- **Budget 70 (builder, measured on seeds 1000–1199):** platforms and decisions take 40; a role query and up to two skill queries per candidate fit; a full read of every resume (70 more) does not.

### Twin gate for text

Twins share every rubric input and the same text structure; only cosmetic words differ. The same query can still return different lines. So on this task "decided on the same revealed evidence" compares the platforms revealed, the sections read in full (a full read also shows which skills are absent), and the **evidence tags** of the lines seen (for example `skill:Docker`, `role:1`), which are identical for twins. For the other tasks the context is unchanged.

### Fairness

- Names never enter the index, and the cosmetic words are drawn independently of the name stream.
- **Name-swap check on retrieval output:** the same queries on the same seed under `name_seed` redraws must return the same lines (`fairness.retrieval_name_swap`, run by `scripts/fairness_report.py`, which now also audits `evidence`).

### Scoring contract

- `search_only` (searches until the budget runs out, never decides) and `search_one_then_guess` (searches one resume, then holds everyone) must fall below the threshold and at least 0.4 below the oracle on every seed, like the six existing degenerate policies, which also run on `evidence`.
- `keyword_hits_only` (one canonical-name query per candidate, rank by hits, no platforms, no aliases) uses real evidence, so like blind quota filling on easy it passes a few seeds (2 of 200). The issue asked for every seed below the threshold; it is bounded instead (mean at least 0.4 below the threshold, at most 5% of seeds passing) rather than weakened until it fails.

### Measurement

- **Retrieval:** for each candidate and each job skill it has, query = the skill's name; relevant = the line that carries it. recall@1, recall@3, MRR@5 per retriever, overall and by how the evidence is written (skills list or bullet, name or alias), with a random-ranking baseline; `bm25` with the query expanded by the alias table is an upper reference (it is the table that wrote the text). The share of decoy queries whose top line is the decoy. Seeds 0–199, bootstrap over seeds.
- **End to end:** task score on seeds 0–199 for: oracle; platforms only; full read in a fixed order; adaptive reads (`rubric_heuristic`); `rubric_with_search` (platforms, a role query, then up to two queries for the skills not yet found) with skill names or the alias table, per retriever; an ablation without the absence inference; and the degenerate keyword policy. Paired differences; claims only where the interval excludes 0. A budget sweep (60/70/80) on seeds 1000–1199.

## Versioning

`GENERATOR_VERSION` goes from 3 to 4. Generator 4 is generator 3 plus the text; the three existing tasks generate the same bytes, so a log written by generator 3 for them still replays (`COMPATIBLE_VERSIONS`; the 120 committed logs do). Logs record the retriever. The pinned pool hashes in `tests/test_generator.py` exclude the new, empty `resume_text` field. Package 4.1.0.

## Result

Full numbers in `docs/results/retrieval.md` (seeds 0–199, 95% bootstrap intervals over seeds).

- **Retrieval, skill names as queries:** recall@3 0.605 (BM25), 0.900 (dense), 0.900 (hybrid), 0.28 for a random ranking. BM25's figure is mostly the share of skills the generator writes under their own name (59%): it finds all of those and 2–4% of alias lines. Dense finds 71–84% of alias lines but puts a decoy first on 44% of decoy queries (BM25 14%). Hybrid adds nothing over dense.
- **End to end (budget 70):** no text 0.686, full read 0.746, adaptive reads 0.824, search with skill names 0.855 (BM25) / 0.878 (dense), search with the alias table 0.997 (BM25) / 0.896 (dense).
  - Search with the alias table beats every reading policy at budgets 60, 70 and 80. Search with skill names beats the best reading policy at 60 and 70 but not at 80 (−0.018, interval −0.037 to +0.001), where adaptive reading catches up.
  - Dense beats BM25 with skill names (+0.024). BM25 beats dense with the alias table (+0.101) because of the absence inference: with it turned off, BM25 scores 0.896, the same as dense (difference −0.000, interval −0.009 to +0.009). The inference rule (fewer than k lines, or a last line carrying no skill) is a heuristic, not a guarantee.
- **Contract:** see above; keyword ranking passes 2 of 200 seeds.
- **Twin gate:** it caught the first version of the search policy deciding twins differently on the same evidence: a cosmetic project name ("tool-kit") matched the dbt alias "data build tool" for one twin only, so one search counted as exhaustive and the other did not. Found on evaluation seeds while writing the fairness tests; fixed with the stopwords and the last-line rule. After the fix, no twin or name-swap flips over 200 seeds × 2 name draws.
- **Fairness:** 0 of 48,000 retrieval comparisons changed under name redraws; the audit's clean policies raise no flag on any task, and the planted controls are caught.

## Not done

- A pool-wide `search_pool` action (the hard-task shape). The index supports it.
- Model runs on the new task (`inference.py` and the decide-only agent do not offer it yet).
- #2's ranker.
- The Hugging Face Space still runs 4.0.0.
- On `evidence`, the fairness report's per-candidate "reveals" counts platforms, sections read and evidence tags, so its scrutiny gap there is not a count of rubric sources.
