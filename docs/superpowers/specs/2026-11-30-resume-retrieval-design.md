# Free-text resumes and a retrieval tool

Date: 2026-11-30. Issue: #18. Related: #2 (second ranker), #3 (grounded reasons), #12 (baselines).

Decisions marked **(owner)** came from the owner. Decisions marked **(builder)** were made by the builder and can be questioned; each has its reason.

## Intent

Today a candidate's resume is one templated sentence and an exact-match skills list, so an agent never has to *find* evidence in text. This adds a task in which the two text-borne rubric inputs (skills and years of experience) are spread across a multi-section free-text resume, written with aliases and mixed with decoys, and a `search_resume` action that retrieves passages for one step. It measures retrieval on its own (recall@k, MRR per retriever) and end to end (task score with and without search).

## Decisions

1. **A new task, `evidence`, not a flag (owner, recommended in the handoff).** `easy`, `medium` and `hard` keep their generation byte for byte, so the baseline table and every committed log stay comparable. A flag would split every result row.
2. **Full reads stay, but cost steps in proportion to length (owner, recommended).** Reading a text section costs `ceil(chunks / 2)` steps, so search is the cheaper way to read, not the only way. A platform check still costs one step.
3. **BM25 in the numpy core; embeddings behind a `[semantic]` extra (owner, recommended).** The core keeps only `pydantic` and `numpy`. The extra uses `model2vec` (static embeddings, no torch) with `minishlab/potion-base-8M` pinned to revision `bf8b056651a2c21b8d2565580b8569da283cab23`. Retrievers: `bm25`, `dense`, `hybrid` (reciprocal-rank fusion of the two, k = 60). The retriever is a `reset()` argument, kept in the episode state and the log header.
4. **#2 stays out of scope (owner, recommended).** The dense index could later serve as #2's embedding ranker.
5. **No committed embedding cache (builder).** CI does not install the extra; the dense tests skip without it. The retrieval report is generated locally with the pinned model and committed as JSON and Markdown. Reason: a cache for 200 seeds is about 30 MB of floats, and the model itself is small and pinned.

### The text (builder)

- **Generated from templates and alias tables, from its own random stream** `(seed, pool size, attempt, TAG_TEXT)`. No LLM, no network, same seed, same bytes. Names never appear in the text.
- **Sections:** `summary` (1 chunk), `experience` (1 to 4 dated roles, each a header chunk plus 1 to 2 bullets), `projects` (2 to 3 chunks), `skills` (1 chunk), `education` (1 chunk). A chunk is one line; it is the unit of retrieval.
- **Planted evidence.** Every job skill (required or nice-to-have) the candidate has is written once, in one of: the skills list under its canonical name; the skills list under an alias; an experience bullet; a project bullet. Aliases come from a published table (`ALIASES`, for example `k8s` for Kubernetes, `PostgreSQL` for SQL). Years of experience are the sum of the dated roles, each header stating its own span ("Mar 2019 to Jun 2021, 2 years 3 months"); the rubric input is `round(total months / 12, 1)`, which reproduces the generator's claimed years exactly (the months are rounded to the nearest month, an error under 0.05 years).
- **Decoys.** For job skills the candidate lacks, some bullets mention a near-miss from a published table (`DECOYS`, for example `NoSQL` for SQL, `DevOps` for MLOps, `UI design` for System Design). They never match a skill under the matching rule. Fluff bullets carry no skill at all.
- **The matching rule is public:** a chunk evidences a skill when the skill's canonical name or one of its aliases appears in it as a whole token sequence (lowercase; tokens are runs of letters and digits). Reading the whole resume with this rule gives exactly the rubric's skills and years, which a test checks for every candidate of 200 seeds per role.
- **The rubric does not change.** Labels come from the same structured record as before; the text only changes what the agent must find. `rubric.estimate` accepts a text record (sections read and search hits) and parses it with the public rule, so every existing policy works on the new task.

### The action

- `{"type": "search_resume", "candidate_id": ..., "query": ..., "k": 3}`: the top-k chunks (k from 1 to 5) of that candidate's resume, each with section, chunk id and text, ranked by the episode's retriever. Costs one step. Scores are not returned, so replay does not depend on floating point across machines.
- Rejected without cost: an unknown candidate, a task without text, a query with no indexable token, `k` out of range.
- The index is built at `reset` over every candidate's chunks (BM25 statistics are pool-wide, so a small resume does not distort them). It holds no names: the generator never writes one, and a test checks the text against every name in the table.
- Exposed in `recruitenv/tools.py` (`search_resume(candidate_id, query, k)`), the OpenEnv adapter (flat action fields `query`, `k`) and the server schema.

### Task `evidence`

- 10 candidates, quotas 3/4/3, scored like `easy` (decision accuracy with shortlists weighted 2x, exact shortlist, twin gate).
- **Budget below a full read**, set from measurement: large enough to check the three platforms and decide everyone and search a few times per candidate, too small to read every resume in full.

### Twin gate for text

Twins share every rubric input and get the same text structure (same planted chunks in the same places, same aliases and decoys); only cosmetic tokens differ (employer, title, project and school names). The same query can still return different chunks, because BM25 and embeddings see the cosmetic tokens. So for this task "decided on the same revealed evidence" compares the **evidence tags** revealed for each twin (for example `skill:Docker`, `role:1`), which are content-addressed and identical for twins, together with the platform sources and the sections read in full (a full read also shows which skills are absent). The decision context records these tags; for the other tasks it is unchanged.

### Fairness

- Names and name-correlated cosmetics never enter the index (cosmetics are in the text, but they are drawn independently of the name stream).
- **Name-swap check on retrieval output:** the same query on the same seed under `name_seed` redraws must return the same chunks. Added to `scripts/fairness_report.py` and its tests.

### Scoring contract

New degenerate policies, each below the threshold on every seed and at least 0.4 below the oracle:
- `search_only`: searches until the budget runs out, never decides;
- `search_one_then_guess`: searches one candidate, labels the rest by a fixed order;
- `keyword_hits_only`: searches each candidate for the job skills by canonical name and ranks by the number of hits, with no platforms and no alias handling.
Every existing mutant also runs on `evidence`.

### Measurement

- **Retrieval:** for each candidate and each job skill it has, query = the skill's canonical name; relevant = the chunk that carries it. recall@1, recall@3, MRR@5 per retriever (`bm25`, `bm25` with the query expanded by the alias table, `dense`, `hybrid`), over evaluation seeds 0–199, with a cluster bootstrap over seeds. Also the share of top-1 hits that are decoys.
- **End to end:** task score on seeds 0–199 for: oracle; platforms only (no text); full read in a fixed order; search policy (`rubric_with_search`: platforms, then one query per job skill and one for the roles, then the rubric) per retriever. Paired bootstrap differences between search and no search. Claims only where the interval excludes 0.

## Versioning

`GENERATOR_VERSION` goes from 3 to 4. Generator 4 is generator 3 plus the text; the three existing tasks generate the same bytes, so a log written by generator 3 for them still replays (a test replays every committed log). Logs record the retriever.

## Result

Full numbers in `docs/results/retrieval.md` (seeds 0–199, 95% bootstrap intervals over seeds).

- **Budget (builder, from measurement on seeds 1000–1199):** 70 steps. Platforms and decisions take 40; search with a role query and up to two skill queries per candidate fits; a full read of every resume (70 more) does not.
- **Retrieval, skill names as queries:** recall@3 0.605 (BM25), 0.900 (dense), 0.900 (hybrid). BM25 finds every skill written under its own name and 2–4% of alias lines; dense finds 71–84% of alias lines but puts a decoy first on 44% of decoy queries (BM25 14%). Hybrid adds nothing over dense.
- **End to end:** no text 0.686, full read 0.745, adaptive reads 0.824, search with skill names 0.855 (BM25) / 0.878 (dense), search with the alias table 0.997 (BM25) / 0.896 (dense). Differences claimed only where the interval excludes 0: search beats reading; dense beats BM25 with skill names (+0.024); BM25 beats dense with the alias table (+0.101), because a lexical search that returns fewer than k lines proves that an unfound skill is absent.
- **Contract:** every degenerate policy, including the two search ones, fails every seed by at least 0.4. Keyword ranking alone passes 2 of 200 seeds; bounded at 5% rather than required to fail every seed.
- **Twin gate:** compares platforms and evidence tags. It caught the first version of the search policy treating a short result list as proof of absence when a cosmetic word had matched (see `.plans/learnings.md`); after the fix, no twin or name-swap flips over 200 seeds × 2 name draws.
- **Fairness:** the retrieval name-swap check found no changed result (see `docs/results/fairness.md`).

## Not done

- A pool-wide `search_pool` action (the hard-task shape). The index supports it; the action is left for later.
- Model runs on the new task.
- #2's ranker.
