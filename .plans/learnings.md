# Learnings

Newest first.

## 2026-11-30: full GRPO from the warm-up model does not learn the labels

- **What:** about 7.4 hours of GRPO per arm on a Kaggle T4 from run 2's SFT model, learning rates 1e-6 (191 steps) and 3e-6 (60 steps), then run 2's held-out evaluation. Training reward stayed flat in both. At 1e-6 the held-out score fell from 0.267 to 0.226: 94 of 100 episodes decided one candidate twice and skipped another, and reading turns went missing; labels did not improve. At 3e-6 the protocol collapsed (completions to the length limit, no decisions).
- **Why:** the timing pilot said a full run fits a free session; this was that run.
- **Gotchas:**
  - Probe sampling settings before spending a GPU arm on them. A few CPU episodes showed temperatures above 1.0 breaking the protocol, so the second arm changed the learning rate instead.
  - Save the model during training and evaluate whatever was saved: a run that crashes or is killed otherwise yields nothing to evaluate. Both arms here finished, but the 3e-6 steps slowed fivefold as completions grew, which a step-count budget would not have survived.
  - With a constant learning rate and a wall-clock stop, the schedule does not depend on how many steps fit; a linear decay to `max_steps` does.
  - `pgrep -f` in a wait loop matches the loop itself; wait on the process instead.
  - A plot script written for one experiment mislabelled the next one's arms (both "plain SFT", "8 rollouts"). Label from the run's own records.
- **Takeaway:** with a sparse episode score over 60 tool calls and near-zero entropy, GRPO's updates reached the protocol before the labels. The next attempt needs a denser signal (per-decision reward, or a penalty for repeated and malformed calls).

## 2026-11-30: free-text resumes and search (#18)

- **What:** an `evidence` task where skills and years are written into free-text resumes (aliases, project-only mentions, decoys, dated roles) and a `search_resume` action. On seeds 0–199, search beats every reading policy, dense retrieval finds alias-written evidence BM25 misses (recall@3 0.900 against 0.605), and with the published alias table BM25 wins end to end (0.997 against 0.896 dense) because a short lexical result list proves absence.
- **Why:** the old resume was one templated sentence and an exact-match skills list, so retrieval had nothing to find.
- **Gotchas:**
  - The twin gate caught the reference search policy deciding twins differently on the same evidence: it treated "fewer than k results" as an exhaustive search, and a cosmetic project name ("tool-kit") matched the dbt alias "data build tool" for one twin only. Fixed with BM25 stopwords and by counting a search as exhaustive only when its lowest line carries no skill. Any signal a policy infers from result counts can leak cosmetic words.
  - Adding a field to a model changes every hash of its dump. The pinned generator hashes now exclude the new empty `resume_text`, and the field lives on the verifier-only profile, not the observation, so committed logs still replay.
  - Multi-step actions break policies that reserve budget assuming each action costs one step; they need the action's cost before acting.
  - `model2vec`'s `from_pretrained` has no revision argument: pin with `huggingface_hub.snapshot_download(revision=...)` and load the local path.
  - Keyword ranking with no platforms uses real evidence (skills are a rubric input), so like blind quota filling it passes a few seeds (2 of 200); bound it rather than require it to fail every seed.
  - Check an explanation with an ablation before writing it down. "BM25 beats dense because a short lexical result list proves absence" held: with that inference off, the two tie (0.896 each). And check a comparison at more than one budget: search with skill names beats adaptive reading at 60 and 70 steps but not at 80.
  - `pgrep -f pattern` inside a `bash -c` loop matches the loop's own command line, so a "wait until the process is gone" loop never ends. Wait on the process itself (run it in the background) instead.
- **Takeaway:** measure retrieval separately from the score, and by how the evidence is written. The overall recall mostly reflects the mix of canonical and alias lines the generator chose; the per-stratum table shows what each retriever can and cannot find.

## 2026-11-28: GRPO from the warm-up model is affordable on a T4

- **What:** a 42-minute Kaggle pilot of GRPO from run 2's plain SFT model, 4 against 8 rollouts a step on the notebook's two T4s. About 138 s a step with 4 rollouts and 225 s with 8, about 90% of it rollouts; peak memory 5.8 and 6.7 GB. Rollouts kept the full-read protocol on most steps (no completion cut off, every step's group had reward spread); the 4-rollout arm drifted on its last two steps.
- **Why:** run 2 dropped GRPO after one pilot step took 21 minutes. That pilot used a model that never ended its turns and ran before the attention fix, so the number was not a fair timing.
- **Gotchas:**
  - Both pilot versions (one mounting another notebook's output, one a private dataset) queued for hours with no error, while a GPU notebook with internet off started at once; the cause is unknown. Queued versions count toward Kaggle's limit of two batch GPU sessions, and the CLI cannot cancel them, so do not push a second version while one is queued.
  - A model saved after gradient-checkpointed training has `use_cache=False` in its config. `train_grpo.py` now passes `use_cache=True` for generation explicitly.
  - The SFT model's per-token entropy at TRL's default temperature (1.0) is about 0.005, so rollouts of one seed differ in only a few label choices.
  - A 2 GB download into `/tmp` filled the tmpfs and blocked every shell command. Download large files to a disk-backed folder.
- **Takeaway:** time a stage with the model that will actually run it. The earlier 21-minute figure was about ten times this one; that pilot differed in its model (rollouts to the length limit), the attention fix and the micro-batch, and the pilots did not separate those effects.

## 2026-11-28: supervised warm-up reads everything but labels at chance

- **What:** SFT of Qwen2.5-0.5B-Instruct on 1,000 episodes of `rubric_full_read`, two arms on two Kaggle T4s, then greedy evaluation on held-out seeds. Every episode made 50 accepted reveal calls (in the six kept transcripts, all 50 distinct sources) and decided everyone, with no failed calls. Labels were at chance (3.5 of 10 correct), so the score (0.27) sits below shortlisting everyone (0.369). An arm whose demonstrations write the rubric ranking before deciding showed no detected difference, and its written rankings did not follow the evidence.
- **Why:** run 1 settled near the blind line. Its 2,560-token limit only allowed about 18 of 50 reveals, which was found only when sizing this run.
- **Gotchas:**
  - Check that the episode limits allow the behaviour you want before training. A full read is about 6,000 completion tokens.
  - On a T4, Qwen2.5 without a padding mask makes transformers request grouped-query SDPA, which falls back to the math kernel and its full score matrix. Repeat the key/value heads instead, and allow only the memory-efficient kernel, so a fallback fails instead of eating memory.
  - Full fine-tuning with AdamW does not fit a T4 at ~6,600 tokens; Adafactor does. fp16 mixed precision was about 4× faster than fp32.
  - One pilot GRPO step took 21 minutes on a T4, but from a model that never ended its turns and before the attention fix, so it was dropped from this run without a fair timing.
  - Count what the logs measure: "accepted reveal calls" is not "distinct sources read" (the environment accepts repeats). Check the transcripts before saying "read everything".
  - Store tool-calling conversations pre-tokenized: an Arrow table merges every tool's arguments into every call.
  - Kaggle releases output files only when a notebook ends, and `kaggle kernels output --file-pattern` skips the model weights.
- **Takeaway:** imitation teaches a small model the protocol quickly, here 60 tool calls in order from 1,000 examples, but not the aggregation the score rewards. The score tells the three kinds of policy apart: blind, reading then guessing, and reading then weighing the evidence.

## 2026-11-27: first reward curve, on a free Kaggle T4

- **What:** GRPO on easy with Qwen2.5-0.5B-Instruct, 168 steps in 10 hours. Training reward rose from 0.06 to 0.33, close to 0.369, the score of shortlisting everyone without reading (every 20-step window below it, 3 single steps above). By the end the model made no accepted reveal calls. A second arm at 3e-6 ran out of GPU memory at step 8.
- **Why:** roadmap Phase 5 asks for a reward curve from a real run. The owner chose Kaggle because it is free.
- **Gotchas:**
  - `torch.cuda.is_bf16_supported()` is True on a T4, which has no native bf16. Check the compute capability instead (8.0+). bf16 was not tried.
  - TRL counts every turn and tool result against `max_completion_length`, so the budget is for the whole episode.
  - GPU memory follows the longest episode in a step. Episodes got longer as training went on, so a 5-step smoke test at 10.2 GB did not predict the crash.
  - The Kaggle CLI 2.2.5 from `uvx` needs `--with six`. Kaggle keeps output files when a notebook fails.
  - The Kaggle status API sometimes returns a transient "problem on Kaggle's side" error. A watcher must not treat that as the end of the run.
- **Takeaway:** compute the blind policies' scores before reading a curve. Without the 0.369 line, a rise from 0.06 to 0.33 looks like learning the task. It was learning the format.

## 2026-11-25: 4.0.0 redeployed to the Space

- **What:** the Space `heyavasthi/recruitenv` now runs 4.0.0 (Space commit `f15a1ca`), deployed the same way as 3.0.0. `openenv validate --url` passes against it.

## 2026-11-25: 4.0.0 — standalone core, OpenEnv adapter, logs, honest model runs (PR C)

- **What:**
  - `recruitenv` is now one package, with a core that imports nothing from the web.
  - An OpenEnv 0.14 server gives one environment per websocket session and exposes the Task API.
  - Episodes are written as JSONL logs, and a replay checks every observation hash and the grade.
  - Agents no longer have fallbacks.
  - A resumable benchmark runner and a TRL tool environment were added.
- **Why:** the roadmap's Phases 4 and 5. Training needs parallel sessions, and published model numbers have to be attributable to the model.
- **Gotchas:**
  - OpenEnv's HTTP `/reset` and `/step` are stateless, so episodes need `/ws`.
  - `action_cls` must be one class, not a union.
  - `openenv validate --level static` reads WARN with exit 0 even when it passes.
  - The worst one: at `max_tokens=512`, both Claude models spent the cap reasoning and returned empty text. `inference.py` silently turned each of those replies into "hold".
    - The scripts never recorded when a fallback fired, so the model scores published with 3.0.0 cannot be attributed to the models, and they are withdrawn.
    - Evidence: the 512-token pilot was cut off within a few steps of every episode. At 16,000 tokens, 19 of 30 Sonnet decide-only replies needed more than the old 4,000 cap.
- **Takeaway:** a fallback in an evaluation harness is a measurement bug. Count failures; never substitute for them. Pilot a few full episodes before committing to a large model run.

## 2026-11-25: first model baselines (10 seeds)

- **What:** 120 model episodes, step by step and decide-only, for Claude Haiku 5.5 and Sonnet 5.5. None were incomplete, there were no cut-offs or API errors, and every log replays. They used about 17M tokens and about 1 h 50 min at concurrency 3 per model.
- **Finding:** applying the rubric is easy for both models. Choosing what to read step by step costs them 0.10–0.22 on easy and medium against the rule-based heuristic.
- **Gotcha:** `git filter-branch` removed regenerable outputs from history, but its final checkout also deleted them from disk.
- **Takeaway:** never `git add -A` while a run is writing files into the repo. Ignore output directories first.
- **Still open:** #12 asks for 50+ seeds. The runner is resumable, so more seeds can be added later.

## 2026-11-25: Space redeployed to 3.0.0

- **What:** the Hugging Face Space ran the v1 code from April. It now runs 3.0.0, uploaded from a clean `git archive` of `main` with `hf upload --delete "*"`. That also removed stale files, including a committed `node_modules/`.
- **Why:** nothing used the v1 API (the owner confirmed on 2026-11-24), and the public demo should match the repo.
- **Gotcha:** the Hugging Face account is `heyavasthi`, which differs from the GitHub account.
- **Takeaway:** deploying from `git archive` means only tracked files ship.

## 2026-11-24: 3.0.0, real task and fairness audit (PR #14)

- **What:** generator v3, published rubric, conflicts, twins, name-swap replays, fairness metrics with a generator-redraw null, verifier checks and gates.
- **Why:** in 2.0.0, one field solved every task (roadmap F1), and the fairness penalty punished correct agents (F5).
- **Gotchas:**
  - Tuning was iterative: each fix to a single-source exploit exposed the next strongest source.
  - Two review rounds found real bugs: non-monotone scoring, tasks sharing candidates, and a fairness null that flagged honest agents.
  - Deep-copying `env.state()` on every step made the policies 70× slower.
- **Takeaway:** state numeric targets before tuning, and keep a test per target (`tests/test_acceptance.py`). Count each tuning round and each evidence regeneration as its own stage when estimating time.

## 2026-11-24: 2.0.0, one honest score (PR #13)

- **What:** the grader became the terminal reward. Ground-truth leaks were removed, contract tests added, and the package fixed.
- **Why:** two disagreeing scores existed, and lazy policies passed.
- **Takeaway:** build the measuring instrument (oracle and lazy-policy tests) before changing the task.
