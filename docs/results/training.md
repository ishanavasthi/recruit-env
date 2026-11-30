# Training on RecruitEnv

Three runs of Qwen2.5-0.5B-Instruct on the **easy** task, each on a free Kaggle T4 notebook, and a timing pilot.

- **Run 1, GRPO from the instruct model (2026-11-26/27).** Training reward rose from 0.06 to 0.33 and stopped just below the score of shortlisting everyone blind (0.369). The model learned to label the pool without reading. Its episode limits only allowed about 18 of 50 reveals.
- **Run 2, supervised warm-up on reading demonstrations (2026-11-27/28).** On held-out seeds the model makes 50 accepted reveal calls and decides everyone in every episode, but its labels are no better than chance: 0.27, below the blind line. Reading is learnable by imitation; judging the evidence was not, at this size and with this data.
- **GRPO timing pilot from the warm-up model (2026-11-28).** One GRPO step takes about 2.3 minutes with 4 rollouts and 3.8 minutes with 8 on a T4, at 5.8–6.7 GB peak memory, and the rollouts still read the whole pool. At that rate, and if episodes stay this length, a full GRPO run after the warm-up would fit in one free Kaggle session. The pilot was too short to say anything about learning.
- **Run 3, full GRPO from the warm-up model (2026-11-30).** About 7.4 hours of GRPO per arm at two learning rates, then the held-out evaluation of run 2. Neither arm learned: training reward stayed flat, and on held-out seeds both scored below the warm-up model. At 1e-6 the score fell from 0.267 to 0.226 (paired difference −0.037, interval −0.069 to −0.005), mostly because the model started repeating a decision and skipping a candidate; at 3e-6 the protocol collapsed within 60 steps and the score fell to 0.001.

## Run 1: GRPO from the instruct model

One GRPO run of Qwen2.5-0.5B-Instruct on the **easy** task, on a free Kaggle T4, 2026-11-26/27. All numbers are **training reward on training seeds** (10,000 onwards; every step draws a fresh seed, so each step's episode is unseen when it is played). This is not a held-out evaluation.

![Reward curve](training/reward_curve.png)

### Result

**The model learned to label the pool. It did not learn to triage.** Its score rose from 0.06 to about 0.33, close to 0.369, the score of shortlisting every candidate without reading anything. Every 20-step window averages below that line; 3 single steps of 168 went above it (at most 0.385), with 0–1 accepted reveal calls per episode. By the end the model made no accepted reveal calls.

| Steps | Mean score | Within-group spread | Accepted reveal calls per episode | Accepted decision calls per episode | Steps where all 8 rollouts scored exactly 0.3692 |
|---|---|---|---|---|---|
| 1–20 | 0.056 | 0.081 | 3.64 | 1.46 | 0 |
| 21–40 | 0.266 | 0.125 | 0.30 | 7.22 | 0 |
| 41–60 | 0.304 | 0.108 | 0.02 | 8.21 | 2 |
| 61–80 | 0.310 | 0.099 | 0.00 | 8.49 | 5 |
| 81–100 | 0.316 | 0.113 | 0.04 | 8.66 | 1 |
| 101–120 | 0.265 | 0.133 | 2.57 | 8.46 | 0 |
| 121–140 | 0.264 | 0.127 | 13.72 | 7.80 | 0 |
| 141–160 | 0.316 | 0.100 | 0.06 | 8.61 | 3 |
| 161–168 | 0.348 | 0.049 | 0.00 | 9.45 | 3 |

- **Early versus late.** The last 20 steps average 0.271 more than the first 20 (95% bootstrap interval over steps +0.242 to +0.298). The interval treats steps as independent, which they are not quite, so it is somewhat optimistic. The rise itself is not in doubt.
- **Blind labelling.** Shortlisting everyone scores exactly 0.3692 on every one of the 1,000 training seeds. In 14 of the 168 steps, all 8 rollouts scored exactly that, including 5 of the last 20.
- **A reveal burst.** Around steps 110–145, accepted reveal calls rose to about 20 per episode, the score dipped to about 0.25, and then they went back to zero. No rollouts were saved in this run, so the logs cannot say what the model did with what it read.
- **Many failed calls.** From step 40 on, the model made a median of 24 tool calls per episode (10–60), and a median of 59% of them failed (22–79%). TRL counts as failed both calls the environment refused and malformed calls that never reached it; the logs record the rate, not the reasons. Completions grew to a median of about 900 tokens, and a step took a median of 180 s, against 74 s for the first step.

#### What this says about the environment

- The reward gives GRPO a usable signal from a weak start. Within-group spread was above zero on 150 of 168 steps.
- Blind labelling does poorly on easy. The blind policies measured here average at most 0.369 and pass (score ≥ 0.5) on 0–3% of seeds, while the rubric heuristic, which reads, scores 0.999 and passes every seed. A model that stops near the blind line has learned the format, not the job, and the score shows it.
- In this one run, a pretrained 0.5B instruct model fine-tuned with GRPO, without a supervised warm-up, settled just below the blind line (0.30–0.35) within about 40 steps and did not get past it in 168.

#### What the run's limits allowed

**A model could not have read everything in this run.** Reading every source of every candidate takes 50 reveal calls and 10 decisions; that episode is about 6,000 completion tokens. The run allowed 2,560 completion tokens (all turns and tool results) per episode.

How much reading fitted: the rubric heuristic, stopped after *k* reveals and then labelling everyone by its estimates, rendered the way TRL renders it (one call per turn), on training seeds 10,000–10,099:

| Reveals before deciding | Completion tokens (median, max) | Mean score | Pass rate (≥ 0.5) |
|---|---|---|---|
| 10 | 1,536, 1,548 | 0.430 | 0.30 |
| 14 | 1,931, 2,045 | 0.466 | 0.32 |
| 16 | 2,129, 2,283 | 0.490 | 0.32 |
| 18 | 2,349, 2,551 | 0.515 | 0.41 |
| 20 | 2,562, 2,767 | 0.516 | 0.37 |

So about 18 reveals fitted, and a good reading policy within the limits scores about 0.5, not 0.999. The heuristic is not proven optimal for a fixed number of reveals, so 0.5 is a reference, not a ceiling. The run therefore left a gap of about 0.15 between the blind line (0.369) and what reading could reach, not 0.63. The second run (below) raises the limits so a full read fits.

### Reference scores on the training seeds

From `scripts/training_references.py --task easy --seeds 10000:11000` ([references.json](training/references.json)):

| Policy | Mean score | Pass rate (≥ 0.5) |
|---|---|---|
| Idle (no decisions) | 0.001 | 0.00 |
| Shortlist everyone | 0.369 | 0.00 |
| Hold everyone | 0.246 | 0.00 |
| Reject everyone | 0.185 | 0.00 |
| Blind quota fill (id order) | 0.267 | 0.03 |
| Random labels | 0.269 | 0.02 |
| Rubric heuristic | 0.999 | 1.00 |
| Oracle | 0.999 | 1.00 |

### Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, full fine-tune, fp32, gradient checkpointing |
| Precision note | The T4 has no native bf16, though `torch.cuda.is_bf16_supported()` returns True on it. bf16 was not tried; `--precision auto` uses fp32 below compute capability 8.0. |
| Algorithm | TRL 1.19.0 `GRPOTrainer` with `environment_factory=RecruitToolEnv` (tool-calling rollouts) |
| Per step | one fresh seed, 8 rollouts (`num_generations 8`, micro-batch 4, gradient accumulation 2) |
| Limits | 2,560 completion tokens per episode (all turns and tool results), 40 tool-calling turns |
| Learning rate | 1e-6 (the 3e-6 arm crashed, see below) |
| Hardware | Kaggle notebook, 2 × Tesla T4 (one arm per GPU), private |
| Software | Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, TRL 1.19.0, recruitenv 4.0.0 |
| Wall clock | 600 minutes of training (the `--max-minutes` limit), 168 steps |
| Peak GPU memory | 11.5 GB |

The script that ran is byte-identical to `examples/train_grpo.py` at commit `47fc093`. The launch command was:

```
python scripts/kaggle_train.py push --slug recruitenv-grpo-easy \
  --arm "lr1e-6=--learning-rate 1e-6" --arm "lr3e-6=--learning-rate 3e-6" -- \
  --task easy --max-steps 1000 --episodes 1000 --num-generations 8 --batch-size 4 \
  --grad-accum 2 --max-completion-length 2560 --max-tool-calls 40 \
  --stop-flat-steps 30 --max-minutes 600
```

Raw outputs for both arms (curve CSV, every logged metric, run info, console log) are in [`training/run-2026-11-27/`](training/run-2026-11-27/). The plot and [summary.json](training/summary.json) are regenerated with:

```
uv run scripts/training_report.py --run docs/results/training/run-2026-11-27 \
  --references docs/results/training/references.json --out docs/results/training
```

### What did not work

- **The 3e-6 arm ran out of GPU memory at step 8**, 46 minutes in. GPU memory grows with the longest episode in a step, and episodes grew later, after the 5-step smoke test had passed at 10.2 GB. It says nothing about the learning rate.
- **1e-5 collapsed in a 5-step smoke test**: by step 4 all 8 rollouts made the same single decision and scored the same, so there was no gradient. That is one short run, not a sweep.

## Run 2: supervised warm-up, then a held-out evaluation

Design record: [2026-11-27-warm-start-design.md](../superpowers/specs/2026-11-27-warm-start-design.md).

![Warm start: held-out score, evidence read and correct labels](training/warm_start.png)

### What was trained

- **Demonstrations.** `rubric_full_read` plays seeds 10,000–10,999: it reads all five rubric sources of each candidate in a fixed order per role, then labels everyone by the rubric. Every demonstration scores 0.999. Each is written as the conversation TRL would build: one assistant turn per candidate with five tool calls, one turn with the ten decisions, and a closing line (11 tool turns, about 6,500 tokens).
- **Two arms, one per T4.**
  - **plain:** the demonstrations as they are.
  - **ranking:** the decision turn first writes the candidates ranked by the rubric estimate, for example `Ranking by the rubric: candidate_009 0.38, candidate_010 0.35, ...`. This shows the model the aggregation step.
- **SFT.** Full fine-tune, 2 epochs, 250 optimizer steps of 8 demonstrations. Learning rate 1e-5 with cosine decay, Adafactor, fp16 mixed precision, gradient checkpointing. 133 minutes (plain) and 129 minutes (ranking), peak GPU memory 5.4 GB. Loss on assistant tokens fell from 0.071 to 0.005 (plain) and from 0.130 to 0.021 (ranking).
- **Evaluation.** Held-out seeds from 0 (evaluation seeds; no overlap with training seeds), greedy decoding, one episode per seed. Limits: 20 tool turns, 7,000 completion tokens, 512 tokens per assistant turn. Each evaluation had a 120-minute limit and stopped after 97 (plain) and 92 (ranking) episodes, at about 75 seconds an episode. The instruct model before SFT is the control (100 episodes).

### Result

| Model | Episodes | Mean score (95% CI) | Minus shortlist-everyone (95% CI) | Pass rate (≥ 0.5) | Accepted reveals | Decided | Correct labels (of 10) | True shortlists among its 3 | Failed tool calls |
|---|---|---|---|---|---|---|---|---|---|
| Instruct model | 100 | 0.019 (0.014–0.025) | −0.350 | 0.00 | 2.0 | 0.8 | 0.3 | 0.0 | 44% |
| plain SFT | 97 | 0.267 (0.241–0.293) | −0.103 (−0.128 to −0.077) | 0.05 | 50.0 | 10.0 | 3.5 | 0.9 | 0% |
| SFT with ranking line | 92 | 0.269 (0.238–0.301) | −0.101 (−0.132 to −0.068) | 0.07 | 50.0 | 10.0 | 3.3 | 1.0 | 0% |

References on the same seeds (`scripts/training_references.py --seeds 0:100`, [references_eval.json](training/references_eval.json)): shortlist everyone 0.369, random labels 0.275, blind quota fill 0.263, rubric heuristic 0.999. Uniform random labels get 3.3 of 10 right on average, and a random shortlist of 3 holds 0.9 true shortlists.

- **The format and the reading transferred.** After SFT, every evaluated episode made 50 accepted reveal calls and all 10 decisions, made no failed tool call and closed with a final message. The evaluation counts accepted calls, and the environment also accepts repeated reveals; in the six transcripts the evaluation kept (seeds 0–2 of each arm), the 50 calls were the 50 distinct rubric sources, and the labels matched the quotas exactly (3 shortlist, 4 hold, 3 reject). Against the instruct model on the same seeds, the score rose by 0.247 (plain, 95% CI +0.220 to +0.273) and 0.248 (ranking, +0.216 to +0.282).
- **The judgement did not.** Both arms label at chance: 3.5 and 3.3 correct labels of 10, and 0.9 and 1.0 true shortlists among their three. Their scores (0.27) sit on the random-labels line and below shortlisting everyone (0.369); on easy, reading everything and then labelling at random scores worse than not reading and shortlisting everyone.
- **The ranking line was imitated, not computed.** The ranking arm writes a well-formed ranking with plausible numbers before every decision turn. In the three episodes whose full text the evaluation kept (seeds 0–2), the rank correlation between the model's ranking and the true rubric ranking was −0.02, 0.07 and 0.16, and the model's rankings on seeds 0 and 2 list the candidates in nearly the same order.
- **No difference between the arms was detected.** On the 92 seeds both evaluated, ranking minus plain is +0.003 (95% CI −0.040 to +0.046).

### What did not work, and pilots

Four short pilots (about 2.2 GPU hours) came before the full run:

- **Full fine-tuning with AdamW ran out of memory** on a T4 at about 6,600 tokens. Adafactor, which keeps almost no optimizer state, fixed the optimizer part.
- **Attention ran out of memory.** With no padding mask, transformers asks SDPA for grouped-query attention (`enable_gqa`; Qwen2.5 has 14 query heads and 2 key/value heads). On a T4 that only runs on the math kernel, which builds the full score matrix: about 2.3 GB per layer at 6,600 tokens. `examples/warm_start.py` now makes transformers repeat the key/value heads, and allows only the memory-efficient kernel during SFT. Peak memory fell from 13.9 GB (then out of memory) to 5.4 GB.
- **fp32 SFT was slow:** about 17 seconds per demonstration against about 4 in fp16 mixed precision.
- **GRPO after SFT was not tried in the full run.** In one pilot, one GRPO step (8 rollouts, 2 per micro-batch, up to 7,000 completion tokens) took 21 minutes, and the second step ran out of memory in attention. That pilot started from a model trained on only 16 demonstrations, which did not end its turns, so its rollouts ran to the length limit, and it ran before the attention fix above. The [timing pilot](#grpo-timing-pilot-from-the-warm-up-model) re-measured it from the final model.
- **An SFT model trained on 16 demonstrations** read the first candidate's five sources and then repeated reads without stopping. After 64 demonstrations, 8 pilot episodes each made 50 accepted reveal calls, and 5 of the 8 went on to decide.

### Reproduce

```
python scripts/kaggle_train.py push --slug recruitenv-warm-start --script warm_start.py \
  --arm "plain=--base-eval" --arm "ranking=--ranking" -- \
  --sft-episodes 1000 --sft-epochs 2 --sft-grad-accum 8 --sft-precision fp16 --seeds 0:100 --eval-minutes 120
```

The notebook ran 274 minutes. Raw outputs for both arms (pipeline status, SFT log, every evaluated episode with three full transcripts, console logs) are in [`training/run-2026-11-28-warm/`](training/run-2026-11-28-warm/). The trained weights stay in the private Kaggle notebook's output; the plain SFT model is also a private Kaggle dataset, used by the timing pilot. The plot and [warm_start_summary.json](training/warm_start_summary.json) are regenerated with:

```
uv run scripts/warm_start_report.py --run docs/results/training/run-2026-11-28-warm \
  --references docs/results/training/references_eval.json --out docs/results/training
```

## GRPO timing pilot from the warm-up model

Run 2 left one question open: is GRPO from the warm-up model affordable on a free T4? This pilot ran GRPO from run 2's plain SFT model on both of a Kaggle notebook's T4s, 2026-11-28, with only the number of rollouts per step differing between them. It measured cost and checked that the rollouts behave like the warm-up model; at 10–16 steps it says nothing about learning.

| | 4 rollouts a step | 8 rollouts a step |
|---|---|---|
| Steps in 38 minutes of training | 16 | 10 |
| Seconds per step, median (range) | 138 (132–209) | 225 (220–305) |
| Share of the step spent on rollouts (generation, tool calls, reward) | 91% | 90% |
| Seconds per rollout | 34 | 28 |
| Peak GPU memory | 5.8 GB | 6.7 GB |
| Steps where every rollout made 50 reveals and 10 decisions | 8 of 16 | 8 of 10 |
| Steps with no reward spread within the group | 0 | 0 |
| Training reward, mean over all steps | 0.26 | 0.27 |

- **Cost.** About 2.3 minutes a step with 4 rollouts and 3.8 with 8, almost all of it generation. At the measured rate, a 9-hour session holds roughly 230 steps of 4 or 140 steps of 8, both about 1,000 training episodes, if episodes stay this length. Run 1 showed that they may not: its episodes grew during training and a short test did not predict the crash. A step of eight rollouts takes 1.6 times as long as a step of four, because generation runs as one batch.
- **Behaviour.** Rollouts kept the warm-up model's protocol on most steps: 50 accepted reveals and all 10 decisions in every rollout on 8 of 16 and 8 of 10 steps, and no completion cut off at the length limit. The 4-rollout arm's last two steps drifted: step 15 averaged 69 tool calls an episode with 13% failing and took 209 s, and step 16 averaged 47.5 reveals and 7.5 decisions. Training reward stayed where run 2's held-out score was (about 0.27), as expected after so few steps.
- **Low entropy.** The model's per-token entropy was about 0.005 at TRL's default sampling temperature of 1.0, so rollouts of the same seed differ mainly in a few label choices. The groups still had reward spread on every step, but exploration will be narrow. A higher sampling temperature looked like the first thing to try if a full run stayed flat. `train_grpo.py` now has `--temperature`, but sampled episodes above 1.0 broke the protocol (see run 3), so run 3 kept 1.0.
- **Against the earlier pilot's 21-minute step.** That pilot differed in several ways, and this one did not separate their effects. Its model did not end its turns, so its rollouts ran to the 7,000-token episode limit (which counts tool results). The final model ends its turns, generating about 1,660 tokens of its own per episode (TRL's `completions/mean_length`, which excludes tool results; with them a full read is about 6,000). The earlier pilot also ran without the attention fix (now in `train_grpo.py`) and with 2 rollouts per micro-batch instead of 1.

Settings:
- learning rate 1e-6, Adafactor, fp16 mixed precision, micro-batch 1 with gradient accumulation equal to the rollouts per step;
- up to 7,000 completion tokens and 20 tool-calling turns;
- training seeds from 20,000, away from the demonstrations (10,000–10,999) and the evaluation seeds.

Both versions of the notebook queued for hours with no error: the first mounted run 2's notebook output, the second the same model uploaded as a private Kaggle dataset. Meanwhile a GPU notebook with internet off started at once. The second version ran about 5½ hours after it was pushed; the cause of the wait is unknown.

Reproduce:

```
python scripts/kaggle_train.py push --slug recruitenv-grpo-from-sft \
  --dataset-source <owner>/recruitenv-sft-plain --hard-minutes 52 \
  --arm "g4=--num-generations 4 --grad-accum 4" --arm "g8=--num-generations 8 --grad-accum 8" \
  -- --model input:recruitenv-sft-plain --seed-start 20000 --batch-size 1 --optim adafactor \
     --precision fp16 --max-completion-length 7000 --max-tool-calls 20 --max-minutes 38
```

The notebook ran 42 minutes. Per-step logs (time split between rollouts and the update, reward, reveals, decisions, peak memory) for both arms are in [`training/run-2026-11-28-grpo-from-sft/`](training/run-2026-11-28-grpo-from-sft/).

## Run 3: full GRPO from the warm-up model

GRPO from run 2's plain SFT model on both T4s of one Kaggle notebook, 2026-11-30, then the same held-out evaluation as run 2. The two arms differed only in learning rate.

![Run 3: held-out score, reading and labels, and the GRPO curve](training/run-2026-11-30-grpo-full/warm_start.png)

| | Warm-up model (run 2) | GRPO, learning rate 1e-6 | GRPO, learning rate 3e-6 |
|---|---|---|---|
| GRPO steps (time limit 440 minutes) | — | 191 | 60 |
| Held-out score, mean [95% CI] | 0.267 [0.241, 0.293] | 0.226 [0.199, 0.256] | 0.001 |
| Paired difference from the warm-up model (97 seeds) | — | −0.037 [−0.069, −0.005] | −0.266 [−0.292, −0.240] |
| Correct labels per episode (of 10) | 3.5 | 2.8 | 0 |
| Accepted reveal calls per episode | 50 | 38.5 | 11.2 |
| Decision calls per episode | 10 | 8.9 | 0 |
| Episodes that decided all 10 candidates | 97 of 97 | 0 of 100 | 0 of 100 |
| Share of tool calls that failed | 0 | 14% | 10% |
| Training reward, last minus first 20 steps (10 at 3e-6) | — | −0.027 [−0.076, +0.026] | −0.030 [−0.103, +0.044] |
| Peak GPU memory | — | 5.6 GB | 5.8 GB |

- **Learning rate 1e-6: no learning, and the protocol wore down.** Training reward stayed between 0.22 and 0.28 (20-step means) for all 191 steps, with reward spread in every group. Rollouts kept the full read until about step 150; after that, failed tool calls rose to 12–19% and reveals fell to about 40. On held-out seeds, 94 of 100 episodes decided one candidate twice in the final turn and left another undecided, and reveals clustered at 22, 32 or 50, so whole reading turns went missing. Labels did not get better: 31% of decided candidates were labelled correctly, against 35% for the warm-up model.
- **Learning rate 3e-6: collapse.** Within 10 steps rollouts decided only about 6.5 of 10 candidates and 15% of tool calls failed. Completions then grew until most were cut off at the length limit, steps slowed from about 190 to 1,000 seconds, and by step 60 rollouts made 18 reveals and almost no decision. Every held-out episode stopped at the per-turn token limit without a decision.
- **What this says about GRPO here.** The group reward spread was real at the start (the warm-up model's rollouts of one seed score differently), but it did not point the policy towards better labels. With a sparse score over 60 tool calls and per-token entropy near 0.005, the updates mainly changed the protocol, and only for the worse. This is one run per setting, so it rules out neither smaller steps over more episodes nor a denser reward.

**Sampling temperature.** The plan was a second arm at a higher sampling temperature. Before the run, sampled episodes from the warm-up model on CPU (seeds 20,001–20,005, 512 tokens per turn) broke the protocol above 1.0: 1 of 1 complete episodes at 1.0, 1 of 3 at 1.2, 0 of 3 at 1.35, 0 of 2 at 1.5 and 0 of 2 at 2.0 (those two runs were stopped early); the failures made no valid tool call on the first turn or ran out of tokens. So the second arm changed the learning rate instead. The episodes are in [`training/run-2026-11-30-grpo-full/temperature_probe.jsonl`](training/run-2026-11-30-grpo-full/temperature_probe.jsonl). This is a handful of episodes, not a measurement of the best temperature.

Settings:
- 4 rollouts a step (micro-batch 1, gradient accumulation 4), Adafactor, fp16 mixed precision, constant learning rate, sampling temperature 1.0, up to 7,000 completion tokens and 20 tool-calling turns;
- training seeds from 20,000; GRPO stopped by its 440-minute limit; the model saved every 20 steps and at the end;
- evaluation as in run 2: seeds 0–99, greedy, a 150-minute limit (both arms finished all 100 seeds); the paired comparison uses the 97 seeds run 2 evaluated;
- TRL 1.19.0, transformers 5.20.2 and torch 2.11.0 (recorded in `pipeline.json`). Run 2 recorded no versions; run 1 and the timing pilot, before and after it, used these same versions.

The evaluation now asks for the generation cache explicitly, because a model saved after gradient-checkpointed training has `use_cache=False` in its config. On CPU, seed 0 of the warm-up model gives the same episode as run 2's evaluation (score 0.369, 5,238 tokens). Evaluation took about 63 seconds an episode at 1e-6 against 75 in run 2.

Reproduce:

```
G="--batch-size 1 --precision fp16 --num-generations 4 --grad-accum 4 --episodes 1000 --max-steps 1000 --lr-scheduler constant --save-every 20 --temperature 1.0"
python scripts/kaggle_train.py push --slug recruitenv-grpo-full --script warm_start.py \
  --dataset-source <owner>/recruitenv-sft-plain --hard-minutes 660 \
  --arm "lr1e-6=\"--grpo-args=$G --learning-rate 1e-6\"" --arm "lr3e-6=\"--grpo-args=$G --learning-rate 3e-6\"" \
  -- --sft-model input:recruitenv-sft-plain --grpo --deadline-minutes 600 --eval-minutes 150
```

The notebook ran about 9 hours 10 minutes. Per-step logs, the evaluation episodes and the pipeline record for each arm are in [`training/run-2026-11-30-grpo-full/`](training/run-2026-11-30-grpo-full/). The plot and paired summary come from `scripts/warm_start_report.py` on a folder that adds run 2's `eval_base` and `eval_sft` to each arm; the trained weights are not published.

## What the runs say about the environment

- **The score separates reading from judging.** The blind policies measured average at most 0.369 (and pass on 0–4% of seeds); one that reads everything and labels at random scores about 0.27; only a model that weighs the evidence passes. Neither run reached the third kind, and the score says so.
- **The hard part is the aggregation.** Imitation taught a 0.5B model the whole tool protocol, including 60 calls in the right order, from 1,000 examples. It did not teach it to turn 50 revealed numbers into the rubric's ranking, even when the demonstrations wrote that ranking out.
- **The episode score is too sparse a signal for GRPO at this scale.** About 1,000 rollouts from the warm-up model moved the protocol (for the worse) but not the labels. The reward does give a group spread, so the signal exists; it does not say which of 60 calls made the difference.

## Next steps (not done here)

- **Teach the aggregation with a denser signal.** For example SFT on the ranking line alone, with many more examples than episodes, or a reward on the ranking's rank correlation before the decisions.
- **A larger model** (1.5B–3B with LoRA) for the same SFT. This needs a GPU with more memory or LoRA plus the attention fix above.
- **A denser reward for GRPO.** Run 3 suggests the sparse episode score does not reach the labels. Options: reward each decision against the rubric's label, or penalise malformed and repeated calls, so the protocol does not drift while the labels are learned.
- **Medium and hard**, where the budget does not cover a full read, so choosing what to read matters.
- **Run 1's failed tool calls.** Save rollouts (`--log-completions`) to find out why most late calls failed.
