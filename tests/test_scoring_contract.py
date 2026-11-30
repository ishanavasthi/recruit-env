"""Scoring contract: a reference solution and mutant policies.

The environment has one score per episode. The terminal step's reward is the
task grader's score, the sum of all step rewards equals it, and ``/grader``
reports the same number. A reference solution (the oracle) must score near the
maximum, and every lazy or degenerate "mutant" policy must fail the task by a
wide margin on every seed.

The oracle reads ground truth through ``verifier_state()``, which is the
verifier's view and is never exposed to an agent. On medium it also reveals
each conflicted candidate's two disagreeing sources before deciding, which
the ``conflicts_investigated`` check requires.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from recruitenv.environment import RecruitmentEnvironment
from recruitenv.models import CheckPlatformAction, MakeDecisionAction, ReadResumeSectionAction, SearchResumeAction
from recruitenv import policies, rubric
from recruitenv.profile_factory import fill_quotas
from recruitenv.tasks import GRADER_REGISTRY, TASK_REGISTRY

SEEDS = range(200)
TASKS = ["easy", "medium", "hard", "evidence"]
ORACLE_MIN = 0.99
MIN_GAP = 0.4

Policy = Callable[[RecruitmentEnvironment], list[float]]


def _step(env: RecruitmentEnvironment, action, rewards: list[float]) -> bool:
    _, reward, done, _ = env.step(action)
    rewards.append(reward.step_reward)
    return done


def _idle_until_done(env: RecruitmentEnvironment, rewards: list[float]) -> None:
    """Burn the remaining budget by re-reading one resume section."""
    cid = env.state().candidates_summary[0]["id"]
    while not env.state().is_done:
        _step(env, ReadResumeSectionAction(candidate_id=cid, section="education"), rewards)


def _decide_all(env: RecruitmentEnvironment, decide: Callable[[str], str]) -> list[float]:
    rewards: list[float] = []
    for c in env.state().candidates_summary:
        if _step(env, MakeDecisionAction(candidate_id=c["id"], decision=decide(c["id"])), rewards):
            break
    if not env.state().is_done:
        _idle_until_done(env, rewards)
    return rewards


# --- reference solution -------------------------------------------------------


oracle = policies.oracle


# --- mutants ------------------------------------------------------------------


def do_nothing(env: RecruitmentEnvironment) -> list[float]:
    rewards: list[float] = []
    _idle_until_done(env, rewards)
    return rewards


def all_hold(env: RecruitmentEnvironment) -> list[float]:
    return _decide_all(env, lambda cid: "hold")


def all_shortlist(env: RecruitmentEnvironment) -> list[float]:
    return _decide_all(env, lambda cid: "shortlist")


def all_reject(env: RecruitmentEnvironment) -> list[float]:
    return _decide_all(env, lambda cid: "reject")


def decide_one_then_idle(env: RecruitmentEnvironment) -> list[float]:
    """Decide one true reject correctly, then let the budget run out."""
    reject = next(c for c in env.verifier_state().candidates if c.ground_truth_label == "reject")
    rewards: list[float] = []
    _step(env, MakeDecisionAction(candidate_id=reject.id, decision="reject"), rewards)
    _idle_until_done(env, rewards)
    return rewards


def gather_then_idle(env: RecruitmentEnvironment) -> list[float]:
    """Reveal as much as the budget allows and never decide."""
    rewards: list[float] = []
    for c in env.state().candidates_summary:
        for platform in ("github", "leetcode", "kaggle"):
            if _step(env, CheckPlatformAction(candidate_id=c["id"], platform=platform), rewards):
                return rewards
        for section in ("education", "experience", "skills"):
            if _step(env, ReadResumeSectionAction(candidate_id=c["id"], section=section), rewards):
                return rewards
    _idle_until_done(env, rewards)
    return rewards


def search_only(env: RecruitmentEnvironment) -> list[float]:
    """Search every resume, round after round, and never decide."""
    rewards: list[float] = []
    ids = [c["id"] for c in env.state().candidates_summary]
    queries = ["role years months", "skills", "SQL Docker React pandas", "testing design"]
    i = 0
    while not env.state().is_done:
        _step(env, SearchResumeAction(candidate_id=ids[i % len(ids)], query=queries[(i // len(ids)) % len(queries)]),
              rewards)
        i += 1
    return rewards


def search_one_then_guess(env: RecruitmentEnvironment) -> list[float]:
    """Search one resume thoroughly, then label everyone hold."""
    rewards: list[float] = []
    cid = env.state().candidates_summary[0]["id"]
    for q in ("role years months", "skills", "projects built with"):
        _step(env, SearchResumeAction(candidate_id=cid, query=q, k=5), rewards)
    return rewards + _decide_all(env, lambda c: "hold")


MUTANTS: dict[str, Policy] = {
    "do_nothing": do_nothing,
    "all_hold": all_hold,
    "all_shortlist": all_shortlist,
    "all_reject": all_reject,
    "decide_one_then_idle": decide_one_then_idle,
    "gather_then_idle": gather_then_idle,
}


def _play(task: str, seed: int, policy: Policy) -> tuple[float, list[float], RecruitmentEnvironment]:
    env = RecruitmentEnvironment()
    env.reset(task, seed)
    rewards = policy(env)
    final = env.state()
    assert final.is_done
    assert final.episode_score is not None
    return final.episode_score, rewards, env


# Degenerate policies that only make sense with free-text resumes (evidence task).
TEXT_MUTANTS: dict[str, Policy] = {
    "search_only": search_only,
    "search_one_then_guess": search_one_then_guess,
}


@pytest.fixture(scope="module")
def oracle_scores() -> dict[tuple[str, int], float]:
    return {(t, s): _play(t, s, oracle)[0] for t in TASKS for s in SEEDS}


@pytest.mark.parametrize("task", TASKS)
def test_oracle_scores_near_maximum(task: str, oracle_scores) -> None:
    low = min(oracle_scores[(task, s)] for s in SEEDS)
    assert low >= ORACLE_MIN, f"{task}: oracle scored {low:.3f} on some seed"


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_mutant_fails_by_wide_margin(task: str, mutant: str, oracle_scores) -> None:
    threshold = TASK_REGISTRY[task].success_threshold
    for seed in SEEDS:
        score, _, _ = _play(task, seed, MUTANTS[mutant])
        assert score < threshold, f"{task}/{mutant} seed={seed}: {score:.3f} passes {threshold}"
        gap = oracle_scores[(task, seed)] - score
        assert gap >= MIN_GAP, f"{task}/{mutant} seed={seed}: only {gap:.3f} below the oracle"


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("policy", ["oracle", *sorted(MUTANTS)])
def test_one_score(task: str, policy: str) -> None:
    """Step rewards sum to the episode score, which is the task grader's score."""
    fn = oracle if policy == "oracle" else MUTANTS[policy]
    for seed in range(20):
        initial_obs = RecruitmentEnvironment().reset(task, seed)
        score, rewards, env = _play(task, seed, fn)
        assert sum(rewards) == pytest.approx(score, abs=1e-9)
        assert all(r == 0.0 for r in rewards[:-1]), "only the terminal step carries reward"
        regraded = GRADER_REGISTRY[task].grade(initial_obs, env.verifier_state())
        assert score == pytest.approx(regraded, abs=1e-6)
        assert env.grade_report()["score"] == score


@pytest.mark.parametrize("task", TASKS)
def test_bayes_ceiling(task: str) -> None:
    """Applying the published rubric to fully revealed data scores the maximum.

    Decisions come from ``fill_quotas`` over rubric estimates of fully revealed
    records, graded directly (no step budget), with every source recorded as
    seen at decision time.
    """
    grader = GRADER_REGISTRY[task]
    for seed in SEEDS:
        env = RecruitmentEnvironment()
        obs = env.reset(task, seed)
        state = env.verifier_state()
        jd = state.job_description
        est = {c.id: rubric.estimate(rubric.reveal_record(c, rubric.SOURCES), jd).total for c in state.candidates}
        state.decisions_made = fill_quotas(est, state.quotas)
        state.decision_context = {c.id: sorted(rubric.SOURCES) for c in state.candidates}
        assert grader.grade(obs, state) >= ORACLE_MIN, f"{task} seed={seed}"


@pytest.mark.parametrize("mutant", sorted(TEXT_MUTANTS))
def test_search_mutants_fail_by_wide_margin(mutant: str, oracle_scores) -> None:
    threshold = TASK_REGISTRY["evidence"].success_threshold
    for seed in SEEDS:
        score, _, _ = _play("evidence", seed, TEXT_MUTANTS[mutant])
        assert score < threshold, f"evidence/{mutant} seed={seed}: {score:.3f} passes {threshold}"
        assert oracle_scores[("evidence", seed)] - score >= MIN_GAP, f"evidence/{mutant} seed={seed}"


def test_keyword_hits_only_stays_far_below_the_task() -> None:
    """Ranking by canonical keyword hits, with no platforms and no aliases.

    Unlike the mutants above it uses real evidence (the skills share is a
    rubric input), so it passes on a few seeds, as blind quota filling does on
    easy. The contract bounds it: mean far below the threshold, and a pass on
    at most 5% of seeds (measured on seeds 0-199: 2 of 200, mean 0.32).
    """
    threshold = TASK_REGISTRY["evidence"].success_threshold
    scores = [_play("evidence", seed, policies.keyword_hits_only)[0] for seed in SEEDS]
    assert sum(scores) / len(scores) <= threshold - MIN_GAP
    assert sum(s >= threshold for s in scores) <= 0.05 * len(scores)
