# Warm start: supervised demonstrations before RL, with a held-out evaluation

Date: 2026-11-27. Roadmap: Phase 5, "show learning". Follows the first reward curve (`2026-11-27-reward-curve-design.md`). Issue: #12 (part).

Decisions marked **(owner)** were the owner's. Decisions marked **(delegate)** came from the owner's Fable delegate, through the advisor tool. Decisions marked **(builder)** were made by the builder from measurements and can be questioned.

## Intent

The first GRPO run ended near the score of labelling the pool blind. The question for this run: if a 0.5B model is first shown episodes that read every candidate's evidence, does it read on held-out seeds, and do its labels beat the blind line?

## Decisions

1. **A second free Kaggle run of about 10 GPU hours (owner).** Approved after the first run's write-up proposed a warm-up or a larger model.
2. **Measure what run 1 could reach before building (delegate).** A full read is 60 tool calls and about 6,000 completion tokens; run 1 allowed 2,560. A rubric heuristic limited to the reveals that fit (about 18) scores about 0.5. That correction went into the run-1 write-up.
3. **Supervised fine-tuning (SFT) and a held-out evaluation are the deliverable; GRPO after SFT is conditional (delegate).** A pilot then measured one GRPO step at 21 minutes, and the second step ran out of memory, so this run has no GRPO stage (builder). That pilot started from a 16-demonstration model that did not end its turns and ran before the attention fix (decision 9), so it says little about GRPO from the final model. A follow-up pilot re-measured it (see below). The pipeline keeps a `--grpo` option, untested beyond that one step.
4. **Demonstrations from `rubric_full_read`, not the adaptive heuristic (delegate).** Its read order is fixed per role, so only the final labels need judgement. Every demonstration scores 0.999.
5. **Batched calls (builder).** TRL runs every tool call in one assistant turn, so a demonstration reveals all five sources of a candidate in one turn and makes the ten decisions in one turn: 11 tool turns instead of 60, and far fewer generation calls.
6. **Two arms, one per T4 (delegate).**
   - **plain:** the demonstrations as above.
   - **ranking:** the decision turn first writes the candidates ranked by the rubric estimate. This tests whether showing the aggregation step helps the labels.
7. **Token parity is a test (delegate).** `tests/test_warm_start.py` replays a demonstration through the evaluation loop and checks that the tokens are exactly those SFT trains on, and that SFT's loss covers exactly the tokens the model generates. The loop reuses TRL's own prompt rendering, response parser and tool-result tokens. It needs the Qwen tokenizer locally, so CI skips it.
8. **Evaluation (delegate).**
   - Seeds 0–99 (evaluation seeds; training and demonstration seeds start at 10,000), greedy, one episode per seed.
   - The instruct model before SFT is the control.
   - The limits are 20 tool turns and 7,000 completion tokens, so a full read fits.
   - Behaviour is reported separately from the score: reveals, decisions, correct labels. A model that reads everything but labels at chance scores below the blind line, and the report must show that this is what happened rather than look like a regression.
9. **Memory fixes found by pilots (builder).**
   - Full fine-tuning with AdamW ran out of memory on a T4 at ~6,600 tokens. Adafactor keeps almost no optimiser state.
   - The remaining out-of-memory came from attention. Qwen2.5's grouped-query attention without a padding mask made transformers ask SDPA for `enable_gqa`, which a T4 can only run with the math kernel and its full score matrix (about 2.3 GB per layer). The script now makes transformers repeat the key/value heads, and allows only the memory-efficient kernel during SFT so any fallback fails at once.
   - Peak memory went from 13.9 GB (then out of memory) to 5.4 GB.
10. **fp16 mixed precision for SFT (builder).** About 4 s per demonstration against 17 s in fp32, with no overflow in the pilot. Evaluation stays fp32.
11. **Size (builder).** 1,000 demonstrations (seeds 10,000–10,999), 2 epochs, learning rate 1e-5 with cosine decay, effective batch 8.

## Result

See `docs/results/training.md`, "Run 2". In short:
- After SFT, every held-out episode made 50 accepted reveal calls (in the six kept transcripts, the 50 distinct rubric sources), decided all 10 candidates and made no failed tool call. The instruct model made 2 reveals and 0.8 decisions per episode.
- Labels were at chance (3.5 and 3.3 of 10 correct), so the scores (0.267 and 0.269) sit on the random-labels line and below shortlisting everyone (0.369).
- The ranking arm wrote well-formed rankings unrelated to the evidence (rank correlation −0.02 to 0.16 in the three kept transcripts).
- Each evaluation hit its 120-minute limit after 97 and 92 of 100 seeds (about 75 s an episode).

## Follow-up: GRPO timing pilot (2026-11-28)

Approved by the owner after this run's write-up: under one GPU hour, to find out whether GRPO from the final SFT model is affordable on a T4.

12. **Measure cost and behaviour only (delegate).** GRPO from the plain SFT model on both T4s, with only the rollouts per step differing (4 against 8). Everything else matches the SFT regime: 7,000 completion tokens, 20 tool turns, Adafactor, fp16, micro-batch 1, training seeds from 20,000.
    - Rollout time is logged separately from the update.
    - Peak memory is written even on a crash.
    - The kernel kills every run 52 minutes after the notebook starts.
    - Gate: if step 1 had not shown about 50 reveals and 10 decisions per episode, the timing would not have counted.
13. **The attention fix moves into `train_grpo.py` (builder).** `warm_start.py` imports it. Generation passes `use_cache=True`, because the saved SFT model has `use_cache=False`.
14. **The SFT model is mounted as a private Kaggle dataset (builder).** The first version mounted the warm-start notebook's output directly. Both versions queued for hours with no error, while a GPU notebook with internet off started at once, so the cause is unknown. The dataset version is the one that ran; `--kernel-source` was never seen running.

Result (`docs/results/training.md`, "GRPO timing pilot"):
- A step took about 138 s with 4 rollouts and 225 s with 8, about 90% of it rollouts.
- Peak memory was 5.8 and 6.7 GB.
- The rollouts kept the full-read protocol on most steps; the 4-rollout arm drifted on its last two.
- At the measured rate, and if episodes stay this length, a full GRPO run of about 1,000 training episodes would fit in one free Kaggle session.

## Follow-up: full GRPO run (2026-11-30)

Approved by the owner after the pilot ("go ahead"): one free Kaggle session.

15. **GRPO from the given SFT model, then the same evaluation (builder).** `warm_start.py pipeline --sft-model` skips SFT; the evaluation is kept to `--eval-minutes` plus 10 minutes. The model is saved every 20 steps and after a training error, and the evaluation uses whatever was saved, so a crash still yields an evaluated model. Constant learning rate, because a wall-clock stop would cut a linear decay short. TRL and transformers pinned to the versions of every recorded run.
16. **Second arm: learning rate, not temperature (delegate, from a probe).** Sampled CPU episodes from the SFT model broke the protocol above temperature 1.0 (1 of 3 complete at 1.2, none at 1.35, 1.5 or 2.0), so the arms were 1e-6 (the pilot's) and 3e-6, both at 1.0 with 4 rollouts.
17. **Evaluation asks for the generation cache (builder).** The saved models have `use_cache=False`; seed 0 of the SFT model gives the same episode with the cache.

Result (`docs/results/training.md`, "Run 3"):
- Neither arm learned: training reward flat over 191 steps (1e-6) and 60 steps (3e-6).
- Held-out score: 0.226 at 1e-6 against the SFT model's 0.267 (paired −0.037, interval −0.069 to −0.005), because the model began deciding one candidate twice and skipping another and read less; labels did not improve. 0.001 at 3e-6, where the protocol collapsed.

## Not done

- GRPO with a denser reward (per decision, or penalising repeated and malformed calls).
- A larger model.
- Medium and hard.
