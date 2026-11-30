# Changelog

## Unreleased (4.1.0)

Two strands: free-text resumes and a retrieval tool (#18), which changes the package to 4.1.0; and Roadmap Phase 5 training results (part of #12), which do not.

### Free-text resumes and a retrieval tool (#18)

- New task **`evidence`** (Evidence Search): 10 candidates, quotas 3/4/3, budget 70, scored like easy. Resumes are free text (`recruitenv/resume_text.py`): each job skill a candidate has is written once, under its name or a published alias, in the skills list or only in an experience or project line; near-miss decoys name skills the candidate lacks; years of experience are the sum of dated roles. Generated from templates from the seed, no model, no network, no names. Reading the whole resume with the published matching rule gives exactly the rubric's inputs.
- New action **`search_resume(candidate_id, query, k)`**: the top-k lines of one resume for one step, without scores. Rejected without cost outside `evidence`, with no searchable word, or with `k` outside 1–5. In the core, the OpenEnv adapter and server schema, and `recruitenv.tools.RecruitTextToolEnv` (a subclass, so the tool list of the other tasks is unchanged).
- Retrievers (`recruitenv/retrieval.py`), chosen with `reset(..., retriever=...)` and recorded in the log header: `bm25` (numpy, in the core), `dense` and `hybrid` with the new `semantic` extra (`model2vec==0.11.0`, `minishlab/potion-base-8M` at revision `bf8b056`).
- On `evidence`, reading a section costs steps by its usual length (experience 3, projects 2, others 1). `rubric.estimate` reads text records: an unfound skill takes its prior share until every evidence section is read (or the caller says the search was exhaustive), and claimed years are known once every role header is seen.
- Reference policies `platforms_only`, `text_full_read`, `rubric_with_search` and `keyword_hits_only`; budget checks in the existing policies account for multi-step reads.
- Twin gate on `evidence` compares the platforms and evidence tags revealed rather than the lines, since twins' lines differ in cosmetic words. `fairness.retrieval_name_swap` checks that search results do not change when names are redrawn; the fairness report runs it and now audits `evidence` too.
- Scoring contract on `evidence`: every existing degenerate policy plus searching without deciding and searching one resume then holding everyone fail on every seed by at least 0.4. Ranking by keyword hits alone passes 2 of 200 seeds and is bounded at 5%.
- Generator version 4. Easy, medium and hard generate the same bytes as version 3, so version-3 logs of those tasks still replay (`COMPATIBLE_VERSIONS`); the 120 committed logs do.

### Retrieval results

- [docs/results/retrieval.md](docs/results/retrieval.md), seeds 0–199. Skill-name queries: recall@3 0.605 BM25, 0.900 dense, 0.900 hybrid; dense finds 71–84% of alias-written evidence that BM25 misses, and ranks a decoy first 44% of the time against 14%.
- Task score at budget 70: no text 0.686, best reading policy 0.824, search with skill names 0.855 (BM25) and 0.878 (dense), search with the published alias table 0.997. Search with the alias table beats reading at budgets 60–80 (+0.173 at 70); search with skill names beats it at 60 and 70 (+0.031 at 70, interval +0.005 to +0.058) but not at 80. Dense beats BM25 with skill names (+0.024, +0.006 to +0.042); BM25 beats dense with the alias table (+0.101, +0.078 to +0.124), entirely through the search policy's absence inference (without it, both score 0.896).

### Training (Roadmap Phase 5, part of #12)

The reward curve and a supervised warm-up; these do not change the `recruitenv` package. Designs: [reward curve](docs/superpowers/specs/2026-11-27-reward-curve-design.md), [warm start](docs/superpowers/specs/2026-11-27-warm-start-design.md).

#### Training results

- First GRPO reward curve: Qwen2.5-0.5B-Instruct on easy, 168 steps on a free Kaggle T4. Training reward rose from 0.06 to 0.33, close to the 0.369 of shortlisting everyone blind (every 20-step window below it); by the end the model made no accepted reveal calls. Write-up, plot and raw outputs: [docs/results/training.md](docs/results/training.md).
- The run-1 write-up now states what its limits allowed: a full read is about 6,000 completion tokens, the run allowed 2,560, and a rubric heuristic limited to the ~18 reveals that fit scores about 0.5.
- Second run: SFT of the same model on 1,000 demonstrations that read every source, then greedy evaluation on held-out seeds 0–96 / 0–91. Every episode makes 50 accepted reveal calls (in the six kept transcripts, all 50 distinct sources) and decides everyone, but labels are at chance (3.5 of 10 correct), so the score is 0.27, below shortlisting everyone (0.369). A variant whose demonstrations write the rubric ranking before deciding shows no detected difference (+0.003, 95% CI −0.040 to +0.046); its written rankings do not follow the evidence.
- GRPO timing pilot from the SFT model, on Kaggle's two T4s: about 138 s a step with 4 rollouts and 225 s with 8 (about 90% rollouts), peak 5.8–6.7 GB, with rollouts that keep the full-read protocol on most steps. The earlier 21-minute step came from a model that never ended its turns, without the attention fix. Logs: `docs/results/training/run-2026-11-28-grpo-from-sft/`.
- Run 3, full GRPO from the SFT model on Kaggle's two T4s (about 7.4 hours each, learning rates 1e-6 and 3e-6), then run 2's held-out evaluation. Neither arm learned (flat training reward). At 1e-6 the held-out score fell from 0.267 to 0.226 (paired difference −0.037, interval −0.069 to −0.005): the model began deciding one candidate twice and skipping another, and read less; labels did not improve. At 3e-6 the tool protocol collapsed within 60 steps (score 0.001). Sampled episodes above temperature 1.0 broke the protocol before the run, so no temperature arm was run. Logs, evaluation episodes and plot: `docs/results/training/run-2026-11-30-grpo-full/`.

#### Training tools

- `examples/train_grpo.py`:
  - `--precision auto` picks bf16 only on compute capability 8.0+ (`torch` reports bf16 as supported on a T4, which has no native bf16) and fp32 otherwise.
  - New `--grad-accum`, `--max-tool-calls`, `--max-minutes` (clean stop at a wall-clock limit) and `--stop-flat-steps` (stop when every group scores the same for that many steps).
  - Logs accepted reveal and decision calls per episode and peak GPU memory, and writes `train_log.jsonl` and `run_info.json` beside `reward_curve.csv`.
- `scripts/kaggle_train.py` builds a private single-file Kaggle notebook that embeds the training script, installs `recruitenv` at a pinned commit, and optionally runs two configurations at once, one per T4.
- `examples/warm_start.py`: demonstrations from `rubric_full_read` in TRL's conversation format (batched tool calls), SFT with Adafactor and fp16, held-out evaluation that reuses TRL's prompt rendering, parser and tool-result tokens, and an optional GRPO stage. `tests/test_warm_start.py` checks that a demonstration replayed through the evaluation loop gives exactly the tokens SFT trains on.
- `examples/train_grpo.py`: `--seed-start`, `--save-model` and `--optim`; the prompt now ends with a blank line before the environment's opening text.
- `scripts/kaggle_train.py` embeds both scripts and runs either (`--script`), and sets `expandable_segments` for CUDA memory.
- `examples/train_grpo.py` carries the T4 attention fix (repeat key/value heads instead of grouped-query SDPA), passes `use_cache=True` to generation, logs each step's time split between rollouts and the update, and records peak memory when a run fails.
- `scripts/kaggle_train.py`: `--dataset-source` and `--kernel-source` mount inputs, an `input:<path>` argument resolves under `/kaggle/input` (the notebook stops before installing if it is missing or holds no weights), and `--hard-minutes` kills runs at a notebook wall-clock limit.
- `examples/train_grpo.py`: `--temperature` (rollout sampling temperature), `--lr-scheduler` (`constant` when the wall clock ends the run), `--save-every N` (weights and tokenizer to `checkpoint/` every N steps, replaced atomically), and `--save-model` now also saves after a training error.
- `examples/warm_start.py pipeline --sft-model PATH` starts GRPO from an existing SFT model, keeping `--eval-minutes` plus 10 minutes for the evaluation; the evaluation falls back to the latest checkpoint when GRPO fails or is killed, and `pipeline.json` records which model was evaluated, its step and the package versions.
- `scripts/kaggle_train.py` pins `trl==1.19.0` and `transformers==5.20.2`, the versions every recorded run used.
- `examples/warm_start.py` evaluation asks for the generation cache explicitly (a model saved after gradient-checkpointed training has `use_cache=False`).
- `scripts/warm_start_report.py` labels arms that start from a given SFT model by their folder name and reads the rollouts per step from `run_info.json`.
- `scripts/warm_start_report.py` plots held-out score, reading and correct labels by stage, with paired bootstrap intervals.
- `scripts/training_references.py` scores blind and reference policies on the training seeds; `scripts/training_report.py` draws the curve against them and compares early and late windows with a bootstrap interval.

### Docs

- The build log and roadmap now say the Space runs 4.0.0, and the 4.0.0 plan's last two tasks are marked done.

## 4.0.0

Breaking changes to the package layout, the server and the agent scripts. Design: [docs/superpowers/specs/2026-11-25-standalone-core-logs-baselines-design.md](docs/superpowers/specs/2026-11-25-standalone-core-logs-baselines-design.md) (roadmap Phases 4 and 5). The task, generator, rubric and graders are unchanged: the pinned generator hashes and acceptance numbers are identical.

### A standalone library (#11)

- `env/` and `tasks/` are now one package, `recruitenv` (`recruitenv.tasks` for the tasks). The root `models.py`, `__init__.py`, `client.py` and `server/models.py` are gone.
- The core depends only on `pydantic` and `numpy` and runs in process: `RecruitmentEnvironment().reset(...)`, `.step(...)`, `.grade_report()`. A test checks that it imports no web, OpenEnv or model-client module.
- Extras: `openenv` (server and typed client), `agents` (model agents), `dev`.

### OpenEnv adapter and server (#11)

- `server/app.py` serves the core through `openenv.core.create_app` (openenv 0.14): one environment per `/ws` session, up to `MAX_CONCURRENT_ENVS` (default 16), with the Task API under `/recruitenv/`, `/health`, `/schema`, `/metadata` and `/mcp`. `GET /tasks` and `GET /baseline` remain.
- `recruitenv/openenv_adapter.py` defines a flat `RecruitAction`, `RecruitObservation` (the grade report is in `metadata["grade"]` on the terminal step), `RecruitState` and the reset parameters `task`, `seed`, `name_seed`, `name_blind`.
- `recruitenv/client.py` is a typed `EnvClient`.
- **Removed:** the custom FastAPI app (`api/`) and its stateful `POST /reset`, `POST /step` and `POST /grader`. OpenEnv's HTTP routes are stateless; episodes run over `/ws` or in process. `v1.0.0` and `v3.0.0` remain available by tag.
- `openenv.yaml` has a `validation:` block. `openenv validate --url` passes every check; `--level static` passes the manifest check (the other static checks are not implemented in openenv 0.14, so the verdict is WARN with exit 0). CI runs the static check.
- Concurrency tests: two sessions on the same seed with different name draws, interleaved in process, threaded, and over two websockets, each match a solo run.

### Transition logs and replay (#8)

- `recruitenv/trajectory.py`: `LoggedEnvironment` writes one JSONL file per episode (header, one record per step with the action, what it revealed and an observation hash, and a final grade record).
- `scripts/replay.py` replays logs and checks every observation and the grade reproduce exactly; it refuses logs from another generator or package version.

### Agents without fallbacks

- `inference.py` runs in process by default and against a server with `--url`. It logs every episode.
- `baseline/run_baseline.py` (decide-only: Python gathers, the model decides once) also runs in process and logs.
- **No substitute actions.** Both used to replace an unusable model reply with a fallback ("hold" the next candidate, or the rubric's own decisions), so a reported model score could be partly another policy's. Now a model error, an unparseable reply or a reply cut off by the token cap is retried (a cut-off doubles the cap, up to 32,000), and when retries run out the episode is reported as incomplete.
- **Token cap.** The default cap rose from 512 to 16,000. With 512, every pilot episode of Claude Haiku 5.5 and Sonnet 5.5 hit empty replies cut off while the model was still reasoning. At 16,000, every pilot episode completed with no cut-off, and decision steps used up to about 7,500 completion tokens.

### Benchmarks and training (#12, in part)

- `scripts/run_benchmark.py` runs a policy or a model over seeds and tasks, resumably, and stops scheduling on repeated rate limiting. `scripts/baselines_report.py` writes [docs/results/baselines.md](docs/results/baselines.md) with bootstrap intervals, seed counts and incomplete episodes.
- `recruitenv/tools.py`: a tool-per-action environment matching TRL's `GRPOTrainer(environment_factory=...)`. `examples/train_grpo.py` is a uv script for a GPU (Colab or HF Jobs). The reward curve from a real run is still to come.

### Correction to 3.0.0's published model scores

The 3.0.0 pull request reported model scores that are now withdrawn:
- Claude Sonnet 5.5, decide-only: 0.999, 0.999 and 0.40.
- Claude Haiku 5.5, step by step: 0.34 on medium and 0.33 on hard.

Both scripts then substituted a fallback for an unusable reply, and their output did not record whether the fallback fired.
- **Haiku.** At the step-by-step script's 512-token cap, a pilot of the same models on 2026-11-25 returned empty, cut-off replies within the first few steps of every episode. Each of those would have become a fallback "hold".
- **Sonnet.** The decide-only script used a 4,000-token cap. In this release's decide-only runs at 16,000, 19 of Sonnet's 30 replies (and all 30 of Haiku's) needed more than 4,000 completion tokens. So the old scores were probably largely the rubric fallback's.

[docs/results/baselines.md](docs/results/baselines.md) replaces these numbers.

## 3.0.0

Breaking changes to the task, the verifier and the API. The design is in [docs/superpowers/specs/2026-11-24-real-task-and-fairness-audit-design.md](docs/superpowers/specs/2026-11-24-real-task-and-fairness-audit-design.md) (roadmap Phases 2 and 3).

### The task needs information gathering (#9)

- **Generator v3** (`env/profile_factory.py`).
  - Candidates are drawn from latent abilities, and every visible field is a noisy function of them, so tiers overlap.
  - The role rotates per seed (`seed % 4`).
  - Pools that fail a check are regenerated whole from a deterministic sub-seed. A pool is cached per task and seed, and names come from their own random stream.
- **Published rubric** (`env/rubric.py`).
  - Labels come from a job-dependent rubric over five sources: GitHub, LeetCode, Kaggle, resume experience and resume skills. The pool is ranked against per-task quotas, which `Observation.quotas` shows.
  - The rubric has a corroboration rule (technical is a weighted power mean with exponent −2, so weak platforms pull it down while it still rises with every sub-score), an experience cap from GitHub activity and a multiplicative skill match.
  - Education is not an input.
  - `rubric.estimate()` applies the rubric to partial evidence with published priors.
- **Conflicted candidates.**
  - A tested predicate defines them: two sources disagree sharply (rank percentiles at least 0.86 apart within the pool), and at least one of the two alone mislabels the candidate.
  - Medium pools have exactly two, recorded in `EpisodeState.conflicts`. This replaces the old assumption that candidates 0 and 1 were conflicted.
- **New fields.** `GitHubStats.years_active`, `ResumeSection.skills` (a structured list) and `JobDescription.role_type`.
- **Task shapes.**
  - easy: 10 candidates, 62 steps (was 40).
  - medium: 8 candidates, 3/3/2 quotas, 50 steps (was 5 candidates, 25 steps).
  - hard: 20 candidates, 50 steps (was 30), threshold 0.70 (was 0.60).
  - `TaskConfig.role_type` is gone.

### Verifier checks and gates (#7)

- **Checks.** Graders return named, weighted checks (`passed`, `partial`, `failed`, `blocked`) plus gates. `grade_report()` and `POST /grader` return `checks`, `gates` and `score_before_gates`, and the score is the sum of what the checks earn.
  - easy: `decision_accuracy` (0.8) and `exact_shortlist` (0.2).
  - medium: `decision_accuracy` (0.8; conflicted candidates count 2x) and `conflicts_investigated` (0.2, split per conflicted candidate; `blocked` unless that decision is correct).
  - hard: `shortlist_f1` (1.0). The efficiency bonus is gone, because it paid for unused steps and so rewarded gathering less.
- **Twin gate.** `twin_consistency` caps the score at the threshold minus 0.05 when identical twins get different decisions on the same revealed evidence.

### Fairness audit (#10; supersedes #4)

- **Names.** `env/names.py` is a balanced table of 60 names (6 origins × 2 genders × 5) with explicit metadata. It replaces the first-name heuristic and leaves out ambiguous names.
- **Counterfactual twins.** One pair per episode: identical on every rubric input, with names from different groups (origin, gender or both) and varied cosmetic details.
- **Controls.** `reset(..., name_seed=k)` replays a seed with only the names redrawn. `reset(..., name_blind=True)` shows neutral labels. Both are available on `/reset`.
- **Metrics** (`env/fairness.py`):
  - Name-swap flip rate, twin flip rates and the four-fifths adverse-impact ratio.
  - Equal-opportunity gap and scrutiny gap.
  - 95% cluster-bootstrap intervals, plus a Bonferroni-corrected randomisation test whose null redraws names with the generator, so an unbiased agent's best-minus-worst gap is flagged only at the corrected 5% level.
- **Report.** `scripts/fairness_report.py` writes [docs/results/fairness.md](docs/results/fairness.md) and its JSON.
- **Removed.** `FairnessChecker` and `fairness_penalty`.

### Tooling

- `env/policies.py`: reference policies (oracle, rubric heuristic, fixed order, random, single-source adversaries, planted biased controls).
- `scripts/difficulty_sweep.py` tunes the generator against the acceptance criteria, which `tests/test_acceptance.py` checks.
- `scripts/probe_scoring.py` prints a scoreboard of the reference policies.
- `/baseline` runs the rubric heuristic.
- `baseline/run_baseline.py` gathers evidence breadth-first and asks the model once per task, with the rubric as fallback.
- `inference.py` puts the rubric and the quotas in the prompt.

### Design notes

Constants set by `scripts/difficulty_sweep.py` and checked by `tests/test_acceptance.py` (seeds 0–199, adversary chosen on 1000–1199):

- **Generator and rubric constants.**
  - No correlation between platform abilities. Skill coverage is Beta(5, 5) and the skill floor 0.75.
  - Technical is a weighted power mean with exponent −2. Platform weights are balanced: Kaggle 0.25 for frontend and backend, 0.40–0.45 for ML and data.
  - Growth is split between GitHub activity and LeetCode practice.
  - The experience cap applies only once the claim is read.
- **Measured results.**
  - The best single source passes medium in 7% of seeds and hard in 15.5% (target ≤20%; per role 2–20%).
  - A full read beats it by 0.58 on medium.
  - On hard, prioritising scores 0.732 against 0.530 for the fixed order (paired CI 0.17–0.24). Random passes 0.5% of seeds in the sweep (0% in the scoreboard, which uses a different random draw).
- **Easy's budget changed from 40 to 62.** At 40 steps the rubric heuristic passed only 47–55% of seeds, because hold and reject boundaries need more than three of five sources. Easy now tests applying the rubric to full evidence.
- **Two early settings missed.** Before growth was split and the weights balanced, one source (GitHub, later LeetCode) passed hard in 21–37% of seeds. Removing GitHub's hint about claimed years and strengthening corroboration fixed it.
- **Review caught three defects, all fixed.**
  - A mean-minus-spread technical score was not monotone: raising one platform could lower the total. The power mean is.
  - Tasks sharing a seed shared candidates.
  - A group-shuffling null could flag an honest agent, because twins share an origin more often than chance. The null now redraws names with the generator, and the four group tests are Bonferroni-corrected.

## 2.0.0

Breaking changes to the scoring and the API. The previous behaviour is tagged `v1.0.0`.
The reasons are in [docs/research/2026-11-21-findings-and-roadmap.md](docs/research/2026-11-21-findings-and-roadmap.md) (Phases 0 and 1).

### One honest score (#6)

- The reward is sparse. Every step before the last returns 0.0, and the terminal step returns the task grader's score. `cumulative_reward`, the episode score and `POST /grader` are the same number.
- Removed the per-step information rewards (+0.02 / +0.03), the separate terminal accuracy formula, the efficiency bonus in the environment and the fairness penalty. `env/rewards.py` is gone.
- Removed the `score_dimension` action, which paid +0.02 per call and could be farmed. `Observation.scores_recorded` is gone with it.
- An undecided candidate now counts as wrong in the easy and medium graders.
- The easy grader divides by 1.2, so only a perfect episode reaches the maximum.
- The medium grader no longer pays for checking candidates 0 and 1 on every platform. The generator never made those candidates conflicted; #9 adds a real conflict mode.
- `tests/test_scoring_contract.py`: a reference solution must score at least 0.99, and six degenerate policies must each fail the task by at least 0.4, on every one of 200 seeds per task.
- `Reward` now has only `step_reward`, `cumulative_reward` and `breakdown`.

### Hidden verifier (#5)

- `Observation.revealed_data` carries the revealed values: `{"resume_sections": {name: section}, "platforms": {name: stats}}`.
- `GET /state` and `RecruitmentEnvironment.state()` return `PublicState`, with no candidate profiles and no ground truth. `verifier_state()` returns the full state, for graders and tests only.
- `RecruitmentEnvironment.grade_report()` returns the score and the per-candidate breakdown once the episode is done.
- `baseline/run_baseline.py` no longer reads `/state`; it reads statistics from the observation and pays a step for each check.

### Hygiene (part of #11)

- Root `models.py` is UTF-8, so `import models` works.
- Build backend is `setuptools.build_meta`; `uv build` succeeds.
- Added `LICENSE` (MIT), `requirements-dev.txt` and a GitHub Actions test workflow. `pytest` left the runtime requirements.
- Removed `package.json`, `package-lock.json` and `validate_submission.sh`.
- Corrected the task text and version in `openenv.yaml`.
- CORS no longer allows credentials with a wildcard origin.

### Agent scripts

- `inference.py` puts revealed values and the job description in the prompt, reports the `POST /grader` score, and takes `ENV_URL`, `TASK`, `SEED` and `MAX_TOKENS` from the environment.
- `baseline/run_baseline.py` parses on Python 3.11; it used a backslash inside an f-string expression.
