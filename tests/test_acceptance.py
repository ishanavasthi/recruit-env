"""Acceptance criteria for the 3.0.0 task design (spec sections 7 and 10).

Measured with the committed constants over evaluation seeds 0-199; the
single-source adversary is chosen per role on training seeds 1000-1199.
The same numbers are printed by ``python scripts/difficulty_sweep.py --seeds 200 --current``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import difficulty_sweep  # noqa: E402

N = 200


@pytest.fixture(scope="module")
def criteria() -> dict:
    return difficulty_sweep.measure(N)


def test_c2_no_single_source_solves_medium_or_hard(criteria) -> None:
    assert criteria["C2_medium_best_single_pass"] <= 0.20
    assert criteria["C2_hard_best_single_pass"] <= 0.20


def test_c3_full_read_beats_best_single_source_on_medium(criteria) -> None:
    assert criteria["C3_medium_full_minus_best_single"] >= 0.2


def test_c4_hard_rewards_prioritising(criteria) -> None:
    diff, lo, _ = criteria["C4_hard_diff_ci"]
    assert diff >= 0.05 and lo > 0
    assert 0.5 <= criteria["C4_hard_prioritising_mean"] <= 0.85
    assert criteria["C4_hard_random_pass"] < 0.05


def test_c17_easy_heuristic_passes(criteria) -> None:
    assert criteria["C17_easy_heuristic_pass"] >= 0.90


def test_generation_is_cheap(criteria) -> None:
    mean, worst = criteria["attempts_mean_max"]
    assert mean <= 5 and worst < 100


# ---------------------------------------------------------------------------
# evidence task (#18): search must pay off, and the committed report must say so
# ---------------------------------------------------------------------------


def _evidence_scores(policy) -> list[float]:
    from recruitenv.environment import RecruitmentEnvironment

    out = []
    for seed in range(N):
        env = RecruitmentEnvironment()
        env.reset("evidence", seed)
        policy(env)
        out.append(env.state().episode_score)
    return out


def _paired_ci(a: list[float], b: list[float], boot: int = 1000) -> tuple[float, float, float]:
    import numpy as np

    d = np.array(a) - np.array(b)
    rng = np.random.default_rng(0)
    means = d[rng.integers(0, len(d), size=(boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def test_evidence_search_beats_reading_and_no_text() -> None:
    from recruitenv import policies

    search = _evidence_scores(policies.rubric_with_search)
    assert sum(search) / N >= 0.95
    for baseline in (policies.platforms_only, policies.text_full_read, policies.rubric_heuristic):
        diff, lo, _ = _paired_ci(search, _evidence_scores(baseline))
        assert diff > 0 and lo > 0, baseline.__name__


REPORT = Path(__file__).resolve().parent.parent / "docs" / "results" / "retrieval.json"


@pytest.mark.skipif(not REPORT.exists(), reason="run scripts/retrieval_report.py")
def test_committed_retrieval_report_backs_the_readme() -> None:
    import json

    r = json.loads(REPORT.read_text())
    assert r["provenance"]["seeds"] >= 200
    ret = r["retrieval"]
    assert ret["by_retriever"]["dense"]["recall@3"]["value"] > ret["by_retriever"]["bm25"]["recall@3"]["value"]
    assert ret["paired_differences"]["dense - bm25"]["recall@3"]["excludes_zero"]
    diffs = r["end_to_end"]["paired_differences"]
    for claim in (
        "search, alias-table queries, bm25 vs platforms only (no text)",
        "search, alias-table queries, bm25 vs adaptive reads (rubric_heuristic)",
        "search, canonical queries, bm25 vs adaptive reads (rubric_heuristic)",
        "search, canonical queries, dense vs search, canonical queries, bm25",
        "search, alias-table queries, bm25 vs search, alias-table queries, dense",
        "search, alias-table queries, bm25 vs search, alias-table queries, bm25, no absence inference",
    ):
        assert diffs[claim]["excludes_zero"] and diffs[claim]["diff"] > 0, claim
    # the README's explanation: without the absence inference, BM25 and dense tie
    assert not diffs["search, alias-table queries, bm25, no absence inference vs search, alias-table queries, dense"][
        "excludes_zero"]
    sweep = r["budget_sweep"]["budgets"]
    assert all(row["vs_reading"]["search, alias-table queries, bm25"]["excludes_zero"] for row in sweep.values())
